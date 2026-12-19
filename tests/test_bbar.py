"""The mean dilatation of the hex8 (B-bar): ``Setup.elements(..., integration="bbar")`` (step B of the plan
``docs/plans/2026-11-27-pin-disc.md``, decision ``docs/decisions/2026-11-27-pin-disc.md``).

One rule, the 2 x 2 x 2 rule of full integration, and the dilatation tr(grad u) of each point replaced by its mean over
the cell (the volume-weighted mean of the shape-function gradients): the stiffness, the strain energy, the internal
forces, the lifting and the stresses take it; the mass, the gravity and ``cell_volume`` are those of full integration.
What is checked, and against what:

* the stiffness against an independent hex8 written by hand in NumPy with the 6-row strain matrix of the decision
  (``oracle/hex8_numpy.py``: B-bar_a[i, k] = B_a[i, k] + (m_ak - dN_a/dx_k) / 3 on the normal rows), on a distorted
  mesh, a modulus per cell;
* the patch test (K u vanishes at the interior nodes of a linear field) and a linear field imposed by lifting, its
  stresses exact at the points and the nodes; K the Hessian of the energy, the internal forces its gradient;
* the free spectrum: exactly the 6 rigid modes, for a cell alone and a column one cell across too (no spurious mode);
* the volumetric locking lifted as nu tends to 0.5, on Lame's tube in plane strain (closed form): the full rule locks
  (5.9 % of the displacement at nu = 0.4999), the mean dilatation keeps the error of nu = 0.3, of order h^2, and one
  pressure per cell close to the exact one; the shear locking in bending stays (a coarse cantilever);
* the mass, ``cell_volume`` and the gravity equal bit for bit to those of full integration, and a block in full
  integration beside it unchanged;
* the declaration (normalized, written, read back), its refusals on other cells, the log of the build;
* ``jax.vmap`` and ``jax.grad`` (values and coordinates) against loops, identities and central finite differences;
* a free vibration in the first mode of the mean dilatation by central differences and Tsit5 against its closed
  form, the automatic step below the exact critical one;
* with ``--slow`` and ``HYTWIN_PINDISC``, the disc of the pin-disc of the author's thesis: its stiffness against that of
  ANSYS at the round-off and the frequencies of the clamped disc against those of ANSYS's matrices.
"""
import json
import logging
import os
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
import hex8_numpy
from box import box, rectangle, tube
from dyna_jax.analysis import _explicit
from dyna_jax.elements import solid
from dyna_jax.model import Mesh, ProductTree, Setup
from helpers import directional_fd, relative_error

UNIT = {"E": 1.0, "nu": 0.25}
#: Steel in SI units.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def built(mesh, integration, material=UNIT, **declarations):
    """The structure of ``mesh``: one material, every cell in one elements declaration of this integration."""
    setup = Setup(mesh)
    setup.material("unit", **material)
    setup.elements("all", integration=integration)
    for name, (kind, region, values) in declarations.items():
        getattr(setup, kind)(name, region, **values)
    return setup.build()


def moved(mesh, amplitude, seed):
    """``mesh`` with its interior nodes moved at random by ``amplitude`` (in the unit cube)."""
    nodes = mesh.nodes.copy()
    inside = np.flatnonzero(np.all((nodes > 1e-9) & (nodes < 1 - 1e-9), axis=1))
    nodes[inside] += amplitude * np.random.default_rng(seed).uniform(-1, 1, (inside.size, 3))
    return Mesh(nodes, mesh.cells, mesh.node_sets)


def dense(structure, values=None):
    return structure.stiffness(values).to_scipy().toarray()


def zero_modes(structure) -> int:
    """The number of zero eigenvalues of the stiffness on its free dofs (dense, to 1e-9 of the largest)."""
    w = np.linalg.eigvalsh(dense(structure))
    return int((np.abs(w) < 1e-9 * np.abs(w).max()).sum())


# ------------------------------------------------------------------------------------------- the oracle
def test_the_stiffness_equals_an_independent_numpy_hex8():
    """3 x 3 x 3 hex8 whose interior nodes are moved, one modulus per cell: the stiffness of the mean dilatation is
    that of the NumPy hex8 of the decision (``oracle/hex8_numpy.py``, its 6-row B) to the round-off (measured 4.9e-16
    of its largest term), and full integration that of the oracle without the mean; the two differ by 22 % (the oracle
    tells them apart)."""
    mesh = moved(box(3, 3, 3), 0.08, 1)
    E = 1000.0 * (1.0 + np.arange(mesh.n_cells) / mesh.n_cells)
    x, conn = mesh.nodes[mesh.cells["hex8"]], mesh.cells["hex8"]
    K = {}
    for integration, bbar in (("bbar", True), ("full", False)):
        K[integration] = dense(built(mesh, integration, {"E": E, "nu": 0.3}))
        reference = hex8_numpy.assembled(conn, hex8_numpy.element_stiffness(x, hex8_numpy.isotropic(E, 0.3), bbar),
                                         mesh.n_nodes).toarray()
        assert np.abs(K[integration] - reference).max() < 1e-14 * np.abs(reference).max(), integration
        assert np.abs(K[integration] - K[integration].T).max() < 1e-15 * np.abs(reference).max()
    assert np.abs(K["full"] - K["bbar"]).max() > 0.1 * np.abs(K["bbar"]).max()


# ------------------------------------------------------------------------------------------- patch test
def test_the_patch_test_the_lifting_and_the_stresses_of_a_linear_field():
    """A linear displacement on 3 x 3 x 3 distorted hex8: K u vanishes at the interior nodes (measured 8e-16 of the
    largest force); imposed on the boundary by lifting, it is the solution of the static analysis, and its stresses at
    the 8 points of every cell and at the nodes are the exact constant stress; the Hessian of the strain energy is the
    stiffness, its gradient the internal forces K u on the free dofs."""
    mesh = moved(box(3, 3, 3), 0.08, 2)
    inside = np.all((mesh.nodes > 1e-9) & (mesh.nodes < 1 - 1e-9), axis=1)
    A = np.array([[1e-3, 2e-4, 0.0], [0.0, -5e-4, 1e-4], [3e-4, 0.0, 2e-3]])
    exact = mesh.nodes @ A.T
    free = built(mesh, "bbar", {"E": 1000.0, "nu": 0.3})
    forces = (dense(free) @ exact.reshape(-1)).reshape(-1, 3)
    assert np.abs(forces[inside]).max() < 1e-12 * np.abs(forces).max()
    boundary = np.flatnonzero(~inside)
    field = np.zeros_like(exact)
    field[boundary] = exact[boundary]
    setup = Setup(mesh)
    setup.material("unit", E=1000.0, nu=0.3)
    setup.elements("all", integration="bbar")
    setup.displacement("skin", nodes=boundary, x=field[:, 0], y=field[:, 1], z=field[:, 2])
    structure = setup.build()
    u = np.asarray(dj.analysis.static_analysis(structure).displacement)
    assert np.abs(u - exact).max() < 1e-13
    eps = 0.5 * (A + A.T)
    lam, mu = 1000.0 * 0.3 / (1.3 * 0.4), 1000.0 / 2.6
    sigma = lam * np.trace(eps) * np.eye(3) + 2 * mu * eps
    state = structure.stress_state(u)
    assert state.point_stress[0].shape == (27, 8, 3, 3)
    np.testing.assert_allclose(np.asarray(state.point_stress[0]), np.broadcast_to(sigma, (27, 8, 3, 3)), atol=1e-12)
    np.testing.assert_allclose(np.asarray(state.stress), np.broadcast_to(sigma, (mesh.n_nodes, 3, 3)), atol=1e-12)
    expand = free.dofmap.expand
    energy = lambda u_f: free.strain_energy(expand(u_f).reshape(-1, 3))
    H = jax.hessian(energy)(jnp.zeros(free.dofmap.n_free))
    np.testing.assert_allclose(np.asarray(H), dense(free), atol=1e-13 * np.abs(dense(free)).max())
    u_f = jnp.asarray(np.random.default_rng(3).standard_normal(free.dofmap.n_free))
    np.testing.assert_allclose(np.asarray(jax.grad(energy)(u_f)), dense(free) @ np.asarray(u_f), rtol=1e-12,
                               atol=1e-12 * float(np.abs(dense(free) @ np.asarray(u_f)).max()))


def test_the_free_spectrum_has_the_six_rigid_modes_only():
    """Zero eigenvalues of K of free blocks of hex8: exactly 6 in full integration and with the mean dilatation, for a
    cell alone, a row, a column one cell across (1 x 1 x 4) and 2 x 2 x 2 cells; distorted cells too."""
    for counts in [(1, 1, 1), (3, 1, 1), (1, 1, 4), (2, 2, 2)]:
        mesh = box(*counts, *counts)
        assert zero_modes(built(mesh, "full")) == 6, counts
        assert zero_modes(built(mesh, "bbar")) == 6, counts
    assert zero_modes(built(moved(box(2, 2, 2), 0.1, 4), "bbar")) == 6


# ------------------------------------------------------------------------------------------- locking
def lame_tube(n, nu, integration, a=1.0, b=2.0, p=1.0, E=1000.0):
    """A quarter of Lame's tube a <= r <= b in plane strain (u_z = 0 on its two faces), n x n x 1 hex8, under the inner
    pressure p: the mesh, the structure, its displacements and the closed form u_r(r) and sigma_rr + sigma_tt +
    sigma_zz (= 2 (1 + nu) p a^2 / (b^2 - a^2), constant)."""
    mesh = tube(n, n, 1, a, b, 0.25)
    setup = Setup(mesh)
    setup.material("rubber", E=E, nu=nu)
    setup.elements("tube", integration=integration)
    setup.displacement("start", nodes="start", y=0.0)
    setup.displacement("end", nodes="end", x=0.0)
    setup.displacement("plane", nodes=["z0", "z1"], z=0.0)
    setup.pressure("inside", facets="inner", p=p)
    structure = setup.build()
    u = np.asarray(dj.analysis.static_analysis(structure).displacement)
    A = p * a ** 2 / (b ** 2 - a ** 2)
    return mesh, structure, u, (lambda r: (1 + nu) / E * A * ((1 - 2 * nu) * r + b ** 2 / r)), 2 * (1 + nu) * A


@pytest.mark.slow
def test_the_volumetric_locking_is_lifted_as_nu_tends_to_one_half():
    """Lame's tube in plane strain (`lame_tube`), 4 x 4 and 8 x 8 hex8: in full integration the mean radial displacement
    of the inner face falls to 0.385, 0.059 and 0.006 of the exact one at nu = 0.499, 0.4999 and 0.49999 (4 x 4; 0.198
    at 0.4999 on 8 x 8), the volumetric locking; with the mean dilatation it stays 0.983 to 0.984 (4 x 4) and 0.996 (8 x
    8) whatever nu, its largest error of order h^2 (1.7e-2 and 4.3e-3; 1.6e-2 and 3.9e-3 at nu = 0.3, where full
    integration has 2.2e-2 and 5.5e-3). The pressure of each cell (one per cell: the trace of the stress the same at its
    8 points) is the exact one to 2 % at nu = 0.4999, where the trace of full integration is off by more than its
    size."""
    errors = {}
    for n in (4, 8):
        mesh, *_ = lame_tube(n, 0.3, "full")
        r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
        inner = mesh.node_sets["inner"]
        for nu in (0.3, 0.499, 0.4999, 0.49999):
            for integration in ("full", "bbar"):
                _, structure, u, exact, trace = lame_tube(n, nu, integration)
                u_r = (u[:, 0] * mesh.nodes[:, 0] + u[:, 1] * mesh.nodes[:, 1]) / r
                ratio = u_r[inner].mean() / exact(r[inner]).mean()
                errors[n, nu, integration] = np.abs(u_r - exact(r)).max() / np.abs(exact(r)).max()
                if integration == "bbar":
                    assert 0.98 < ratio < 1.0, (n, nu, ratio)
                elif nu == 0.3:
                    assert 0.97 < ratio < 1.0, (n, ratio)
                if nu != 0.4999:
                    continue
                sigma = np.asarray(structure.stress_state(u).point_stress[0])
                points = np.trace(sigma, axis1=-2, axis2=-1)                       # [cells, 8]
                if integration == "bbar":
                    assert np.abs(points - points[:, :1]).max() < 1e-10 * abs(trace)      # one pressure per cell
                    assert np.abs(points - trace).max() < 0.02 * abs(trace)
                else:
                    assert ratio < (0.07 if n == 4 else 0.21) and np.abs(points - trace).max() > abs(trace)
        assert errors[n, 0.4999, "full"] > 0.8 and errors[n, 0.49999, "full"] > 0.97
    for nu in (0.3, 0.499, 0.4999, 0.49999):
        assert errors[4, nu, "bbar"] < 0.02 and errors[8, nu, "bbar"] < 0.005
        assert 3.8 < errors[4, nu, "bbar"] / errors[8, nu, "bbar"] < 4.2                 # h^2
        assert errors[8, nu, "bbar"] == pytest.approx(errors[8, 0.3, "bbar"], rel=0.15)


def test_the_shear_locking_in_bending_stays():
    """Tip load on a cantilever L / h = 10 of 4 x 2 x 2 hex8: the mean dilatation is a little softer than full
    integration and as far from Timoshenko's deflection (measured 0.299 and 0.285 of it, nu = 0.3; 0.875 and 0.849
    on 16 x 4 x 4 cells): it lifts the volumetric locking, not the shear locking of the hex8 in bending (several
    cells through the thickness)."""
    E, nu, P, L, h = 210e3, 0.3, 1.0, 10.0, 1.0
    G = E / (2 * (1 + nu))
    timoshenko = P * L ** 3 / (3 * E * h ** 4 / 12) + P * L / (5 / 6 * G * h * h)
    ratios = {}
    for integration in ("full", "bbar"):
        mesh = box(4, 2, 2, L, h, h)
        setup = Setup(mesh)
        setup.material("steel", E=E, nu=nu)
        setup.elements("beam", integration=integration)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.force("tip", nodes="x1", z=-P, total=True)
        u = dj.analysis.static_analysis(setup.build()).displacement
        ratios[integration] = -float(u[mesh.node_sets["x1"], 2].mean()) / timoshenko
    assert 0.28 < ratios["full"] < ratios["bbar"] < 0.31


# ------------------------------------------------------------------------------------------- the one rule
def test_the_mass_the_volumes_and_the_gravity_are_those_of_full_integration():
    """The plate of 4 x 2 x 1 hex8 with the mean dilatation on its half x < 2, full integration on the other half (two
    blocks), against both halves in full integration: the same blocks, the same geometry; M, ``cell_volume`` and the
    load of a gravity identical bit for bit, and they follow the nodes alike (`with_nodes`); the stiffness differs, and
    the element matrices of the block in full integration are identical bit for bit."""
    mesh = box(4, 2, 1, 4.0, 2.0, 0.5)
    left = np.flatnonzero(mesh.nodes[mesh.cells["hex8"]].mean(axis=1)[:, 0] < 2.0)
    right = np.setdiff1d(np.arange(mesh.n_cells), left)
    models = {}
    for integration in ("full", "bbar"):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("left", cells=left, integration=integration)
        setup.elements("right", cells=right)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.gravity("weight", z=-9.81)
        models[integration] = setup.build()
    full, bbar = models["full"], models["bbar"]
    assert bbar.topology.integrations == ("bbar", "full") and full.topology.integrations == ("full", "full")
    assert bbar.topology.references == full.topology.references == bbar.topology.full_references
    assert bbar.full_dV == (None, None)
    for a, b in zip(jax.tree_util.tree_leaves(full.geometry), jax.tree_util.tree_leaves(bbar.geometry)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for a, b in [(full.mass().values, bbar.mass().values), (full.mass(lumped=True).values,
                 bbar.mass(lumped=True).values), (full.cell_volume, bbar.cell_volume), (full.load(), bbar.load())]:
        np.testing.assert_array_equal(np.asarray(b), np.asarray(a))
    assert not np.array_equal(np.asarray(full.stiffness().values), np.asarray(bbar.stiffness().values))
    params = full._params(None, "stiffness")
    np.testing.assert_array_equal(np.asarray(bbar._element_stiffness(params)[1]),
                                  np.asarray(full._element_stiffness(params)[1]))
    nodes = jnp.asarray(mesh.nodes) * jnp.array([1.1, 1.0, 0.9])
    np.testing.assert_array_equal(np.asarray(bbar.with_nodes(nodes).mass().values),
                                  np.asarray(full.with_nodes(nodes).mass().values))
    np.testing.assert_array_equal(np.asarray(bbar.with_nodes(nodes).cell_volume),
                                  np.asarray(full.with_nodes(nodes).cell_volume))


# ------------------------------------------------------------------------------------------- the declaration
def test_the_integration_is_written_and_read_back_and_logged(caplog):
    """"bbar" goes through `to_mapping`, JSON and `from_mapping`, and `repr`; the log of the build counts the cells of
    the mean dilatation."""
    mesh = box(2, 2, 2)
    setup = Setup(mesh)
    setup.material("unit", **UNIT)
    setup.elements("all", integration="bbar")
    assert setup.to_mapping()["declarations"][1] == {"kind": "elements", "name": "all", "formulation": "solid",
                                                       "integration": "bbar", "values": {}}
    assert "elements 'all' (formulation='solid', integration='bbar')" in repr(setup)
    again = Setup.from_mapping(json.loads(json.dumps(setup.to_mapping())), mesh)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        structure = again.build()
    assert structure.topology.integrations == ("bbar",)
    assert "8 cells (8 hex8, 8 in mean dilatation); 1 material;" in caplog.text
    np.testing.assert_array_equal(dense(structure), dense(setup.build()))


def test_the_mean_dilatation_is_refused_on_other_cells():
    """Refused with a message: tet4, hex20, hex8 beside tet4 in one declaration, quad4 (planar); accepted on the hex8
    of a mixed mesh when cells= gives them alone; the kernels refuse the mean of a planar cell."""
    for mesh, types in [(box(1, 1, 1, cell_type="tet4"), ["tet4"]), (box(1, 1, 1).with_degree(2), ["hex20"]),
                        (box(2, 1, 1, 2.0, 1.0, 1.0, tet_from_x=1.0), ["tet4"])]:
        with raises(ValueError, f"elements 'all': integration='bbar' is the mean dilatation of the hex8 cells, and the "
                                f"declaration holds {types} cells: give cells= the hex8 only (the other cells keep "
                                "their rule in their own elements declaration)"):
            Setup(mesh).elements("all", integration="bbar")
    with raises(ValueError, "integration='bbar' is the mean dilatation of the hex8 cells, and the declaration holds "
                            "['quad4'] cells"):
        Setup(rectangle(2, 2)).elements("all", formulation="plane_strain", integration="bbar")
    with raises(ValueError, "elements 'all': integration= is one of ('full', 'reduced', 'bbar') (None: 'full'), got "
                            "'Bbar'"):
        Setup(box(1, 1, 1)).elements("all", integration="Bbar")
    mixed = box(2, 1, 1, 2.0, 1.0, 1.0, tet_from_x=1.0)
    setup = Setup(mixed)
    setup.material("unit", **UNIT)
    setup.elements("hexes", cells=np.arange(mixed.cells["hex8"].shape[0]), integration="bbar")
    structure = setup.build()
    assert structure.topology.integrations == ("bbar", "full") and zero_modes(structure) == 6
    ref = dj.elements.reference_element("quad4")
    dN_dx, dV = solid.geometry(ref, rectangle(1, 1).nodes[:, :2])
    with raises(ValueError, "the mean dilatation (mean=) is that of a solid cell (3D), without hoop=; this cell has 2 "
                            "components"):
        solid.stiffness_matrix(dN_dx, dV, 1.0, 0.3, mean=solid._mean_gradients(dN_dx, dV))


# ------------------------------------------------------------------------------------------- JAX
@pytest.mark.slow
def test_vmap_and_grad_through_the_mean_dilatation():
    """A cantilever of 4 x 2 x 2 hex8 with the mean dilatation: `jax.vmap` of the static analysis over nu equals the
    loop; the derivative of the tip deflection in E is exactly -w / E, in nu and in the coordinates (`with_nodes`: the
    mean of the gradients follows them) that of central finite differences; the derivative of the first frequency in
    rho is exactly -f / (2 rho); the stresses under `jax.jit` and their derivative in nu against finite differences."""
    mesh = box(4, 2, 2, 4.0, 1.0, 0.6)
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.45, rho=7.85e-9)
    setup.elements("beam", integration="bbar")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1.0, total=True)
    structure = setup.build()
    tip = mesh.node_sets["x1"]
    static = dj.analysis.static_analysis

    def deflection(values, s=structure):
        return static(s, values).displacement[tip, 2].mean()

    ratios = jnp.array([0.3, 0.45, 0.499])
    mapped = jax.vmap(lambda nu: deflection({"steel.nu": nu}))(ratios)
    np.testing.assert_allclose(np.asarray(mapped), [float(deflection({"steel.nu": nu})) for nu in ratios], rtol=1e-10)
    w, dw = jax.value_and_grad(lambda E: deflection({"steel.E": E}))(210e3)
    assert float(dw) * 210e3 == pytest.approx(-float(w), rel=1e-10)
    of_nu = lambda nu: deflection({"steel.nu": nu})
    assert relative_error(float(jax.grad(of_nu)(0.45)), (float(of_nu(0.45 + 1e-6)) - float(of_nu(0.45 - 1e-6))) / 2e-6
                          ) < 1e-6

    def f1(values, s=structure):
        return dj.analysis.modal_analysis(s.stiffness(values), s.mass(values), 1).frequencies[0]

    f, df = jax.value_and_grad(lambda rho: f1({"steel.rho": rho}))(7.85e-9)
    assert float(df) * 7.85e-9 == pytest.approx(-0.5 * float(f), rel=1e-8)
    nodes = jnp.asarray(mesh.nodes)
    shape = lambda x: deflection(None, structure.with_nodes(x)) + 1e-3 * f1(None, structure.with_nodes(x))
    direction = np.random.default_rng(0).standard_normal(nodes.shape) * (mesh.nodes[:, :1] > 0)
    exact = float(jnp.vdot(jax.grad(shape)(nodes), direction))
    assert relative_error(exact, directional_fd(shape, nodes, direction, 1e-5)) < 1e-6
    u = static(structure).displacement
    von_mises = jax.jit(lambda nu: jnp.sum(dj.elements.materials.von_mises(
        structure.stress_state(u, {"steel.nu": nu}).stress)))
    fd = (float(von_mises(0.45 + 1e-6)) - float(von_mises(0.45 - 1e-6))) / 2e-6
    assert relative_error(float(jax.grad(von_mises)(0.45)), fd) < 1e-6


# ------------------------------------------------------------------------------------------- in time
def test_a_free_vibration_by_central_differences_and_tsit5():
    """A hex8 cantilever 0.4 x 0.05 x 0.08 m of 4 x 1 x 1 cells with the mean dilatation, released from its first mode
    (that of its stiffness and lumped mass, at rest): the motion is that mode times cos(omega_1 t), exactly, which
    central differences at their automatic step and Tsit5 (rtol 1e-10) follow over a period (measured 4.5e-5 and
    8.7e-13 of the amplitude; the internal forces those of the mean dilatation); the automatic step below the exact
    critical step of those matrices, and not below that of full integration (the mean dilatation is softer; equal
    here to the round-off: the highest mode of each box cell has a uniform dilatation, on which the two rules
    agree)."""
    mesh = box(4, 1, 1, 0.4, 0.05, 0.08)
    beams = {}
    for integration in ("full", "bbar"):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("beam", integration=integration)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        beams[integration] = setup.build()
    beam, full = beams["bbar"], beams["full"]
    w2, phi = scipy.linalg.eigh(dense(beam), np.asarray(beam.mass(lumped=True).todense()))
    u0 = 1e-5 * phi[:, 0] / np.abs(phi[:, 0]).max()
    t = np.linspace(0.0, 2 * np.pi / np.sqrt(w2[0]), 21)
    exact = np.cos(np.sqrt(w2[0]) * t)[:, None] * u0
    step = float(_explicit._stable_step(beam, beam._params(None, "test"), lumped=True))
    assert step < 2.0 / np.sqrt(w2[-1])
    assert step >= (1 - 1e-12) * float(_explicit._stable_step(full, full._params(None, "test"), lumped=True))
    start = {"displacement": beam.dofmap.expand(u0), "velocity": beam.dofmap.expand(np.zeros_like(u0))}
    for scheme, extra, tolerance in [("central-difference", {}, 2e-4),
                                     ("Tsit5", {"rtol": 1e-10, "atol": 1e-16}, 1e-9)]:
        run = dj.analysis.transient_analysis(beam, None, {"time": t}, start,
                                             settings=dj.analysis.transient_settings(scheme=scheme, **extra))
        got = np.asarray(jax.vmap(beam.dofmap.restrict)(run.displacement))
        assert np.abs(got - exact).max() < tolerance * np.abs(u0).max(), scheme


# ------------------------------------------------------------------------------------------- the pin-disc
def pindisc_data() -> Path:
    """The folder of the data of the pin-disc of the author's thesis (``HYTWIN_PINDISC``: the folder holding
    ``ansys/model.cdb``, ``full/K.npz``, ``full/M.npz`` and ``model_info.npz``); skipped without it."""
    root = os.environ.get("HYTWIN_PINDISC")
    needed = ("ansys/model.cdb", "full/K.npz", "full/M.npz", "model_info.npz")
    if not root or not all((Path(root) / name).is_file() for name in needed):
        pytest.skip(f"real data absent: set HYTWIN_PINDISC to the folder holding {', '.join(needed)}")
    return Path(root)


@pytest.mark.slow
def test_the_disc_of_the_pin_disc_against_ansys():
    """The disc of the pin-disc model of the author's thesis (30,960 hex8 of the deck, cast iron E = 130 GPa, nu = 0.21,
    rho = 7110 kg/m^3; a body of its own, which touches the others only by the contact): with the mean dilatation its
    stiffness is the disc block of the matrix exported by ANSYS to the round-off (measured 1.06e-13 relative in
    Frobenius norm, 4.6e-13 at most entry by entry), 20 % away in full integration; clamped on CL_DISC (107,460 free
    dofs), its 10 lowest frequencies (770.21 to 3231.86 Hz) are those of ANSYS's stiffness and mass on the same dofs,
    through the same `modal_analysis` (measured 7.5e-12 against SciPy's Lanczos on ANSYS's pair)."""
    import scipy.sparse as sp
    root = pindisc_data()
    deck = dj.exchange.read_deck(root / "ansys" / "model.cdb", units="m")
    mesh, tree = Mesh.from_deck(deck), ProductTree.from_deck(deck)
    cells = tree.cells("model/DISC", mesh)
    disc = Mesh(mesh.nodes, {"hex8": mesh.cells["hex8"][cells]}, {"CL_DISC": mesh.node_sets["CL_DISC"]})
    disc_nodes = np.load(root / "model_info.npz")["disc"]
    K_ansys = sp.load_npz(root / "full" / "K.npz").tocsr()

    def structure(integration, held):
        setup = Setup(disc)
        setup.material("cast_iron", E=130e9, nu=0.21, rho=7110.0)
        setup.elements("disc", integration=integration)
        if held:
            setup.displacement("clamp", nodes="CL_DISC", x=0.0, y=0.0, z=0.0)
        return setup.build()

    def gap(built):
        free = built.dofmap.free
        reference = K_ansys[free][:, free]
        difference = (built.stiffness().to_scipy().tocsr() - reference).tocoo()
        return (np.sqrt((difference.data ** 2).sum() / (reference.data ** 2).sum()),
                np.abs(difference.data).max() / np.abs(reference.data).max())

    K_free = structure("bbar", False)
    assert np.array_equal(K_free.dofmap.free, np.sort((3 * disc_nodes[:, None] + np.arange(3)).ravel()))
    frobenius, largest = gap(K_free)
    assert frobenius < 1e-12 and largest < 2e-12, (frobenius, largest)
    assert gap(structure("full", False))[0] > 0.15
    held = structure("bbar", True)
    K, M = held.stiffness(), held.mass()
    free = held.dofmap.free
    rows, cols = np.asarray(K.pattern.rows), np.asarray(K.pattern.cols)
    on_pattern = lambda A: jnp.asarray(np.asarray(A[free][:, free][rows, cols]).ravel())
    M_ansys = sp.load_npz(root / "full" / "M.npz").tocsr()
    ansys = dj.analysis.modal_analysis(K.with_values(on_pattern(K_ansys)), M.with_values(on_pattern(M_ansys)), 10)
    mine = dj.analysis.modal_analysis(K, M, 10)
    f, f_ansys = np.asarray(mine.frequencies), np.asarray(ansys.frequencies)
    assert np.abs(f / f_ansys - 1).max() < 1e-9 and 770.0 < f_ansys[0] < 771.0 and 3231.0 < f_ansys[-1] < 3232.0
