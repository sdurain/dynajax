"""The model of the dynamics, step D of the plan ``docs/plans/2026-11-26-time-integration.md`` (decision
``docs/decisions/2026-11-26-time-integration.md``): the lumped mass (``Structure.mass(lumped=True)``), the inertia on
every dof without a matrix (``Structure._inertia``), Rayleigh's damping (``Setup.damping``, ``Structure._damping``),
the initial velocities (``Setup.initial_velocity``, ``Structure._velocity``), the values that a path of instants
refuses (``Structure._path(..., analysis="transient")``) and their mapping (`SCHEMA`).

The references are independent of the library: the lumped masses of one cell in closed form (the row sums of the
linear cells, rho t A / n and rho V / n, and in axisymmetry pi rho A (r_a + r_a + r_b + r_c) / 6 on a tri3; the
diagonal scaled of the quadratic ones from the diagonal of the consistent mass of an affine cell, 6 and 32 over 180
for the tri6 and the quad8 and over 420 for the tet10, and for the hex20 from its serendipity shape functions written
here and a Gauss rule of numpy); the axial vibration of a bar, omega_n = (2n - 1) pi c / (2 L), with the eigenvalues
of scipy; the modal projection of Rayleigh's damping, Phi^T C Phi = diag(alpha + beta omega^2) (``scipy.linalg.eigh``);
the kinetic energy of a rigid translation, m v^2 / 2; the full mass matrix of the same model without supports for the
inertia of the prescribed dofs.
"""
import json
import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.model import Mesh, Setup
from dyna_jax.model.setup import SCHEMA
from helpers import directional_fd

PLANAR = ["quad4", "tri3", "quad8", "tri6"]
SOLID = ["hex8", "tet4", "hex20", "tet10"]
LINEAR = {"quad8": "quad4", "tri6": "tri3", "hex20": "hex8", "tet10": "tet4"}
#: Steel in N, mm, s (t / mm^3).
STEEL = {"E": 210e3, "nu": 0.3, "rho": 7.85e-9}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def mesh_of(cell_type, n=(1, 1, 1), lengths=(2.0, 1.0, 3.0), origin=(0.0, 0.0, 0.0), distort=0.0, curved=False,
            seed=0):
    """A rectangle or a box of ``cell_type`` cells, ``n`` per direction; ``distort`` moves the interior corners by that
    fraction of a cell (the edges straight), and ``curved`` the middle nodes of a quadratic mesh too (curved edges)."""
    linear = LINEAR.get(cell_type, cell_type)
    if cell_type in PLANAR:
        mesh = rectangle(n[0], n[1], lengths[0], lengths[1], origin[:2], cell_type=linear)
    else:
        mesh = box(*n, *lengths, origin=origin, cell_type=linear)
    dim = 2 if cell_type in PLANAR else 3
    rng = np.random.default_rng(seed)

    def moved(m):
        nodes = m.nodes.copy()
        lo, hi = np.array(origin[:dim]), np.array(origin[:dim]) + lengths[:dim]
        inside = np.flatnonzero(np.all((nodes[:, :dim] > lo + 1e-9) & (nodes[:, :dim] < hi - 1e-9), axis=1))
        step = distort * min(length / k for length, k in zip(lengths[:dim], n[:dim]))
        nodes[inside, :dim] += step * rng.uniform(-1.0, 1.0, (inside.size, dim))
        return Mesh(nodes, m.cells, m.node_sets)

    if cell_type == linear:
        return moved(mesh)
    return moved(mesh.with_degree(2)) if curved else moved(mesh).with_degree(2)


def setup_of(mesh, hypothesis=None, material=STEEL, **parameters):
    """The setup of ``mesh``: the material "steel" on every cell, and in plane the elements "plate" of every cell under
    ``hypothesis`` with its ``parameters``."""
    setup = Setup(mesh)
    setup.material("steel", **material)
    if hypothesis is not None:
        setup.elements("plate", formulation=hypothesis, **parameters)
    return setup


def nodal_masses(structure):
    """The lumped mass of every node [n_nodes] read from ``mass(lumped=True)`` (each dof of a node the same)."""
    masses = np.asarray(structure.dofmap.expand(structure.mass(lumped=True).diagonal()))
    assert np.array_equal(masses, np.repeat(masses[:, :1], masses.shape[1], axis=1))
    return masses[:, 0]


def hex20_diagonal():
    """(int N_c^2, int N_m^2) over the cube [-1, 1]^3 of a corner and a middle node of the serendipity hex20, its shape
    functions written here, by a Gauss rule of 4 points per direction (numpy)."""
    x, w = np.polynomial.legendre.leggauss(4)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    weights = w[:, None, None] * w[None, :, None] * w[None, None, :]
    corner = (1 + X) * (1 + Y) * (1 + Z) * (X + Y + Z - 2) / 8          # the corner (1, 1, 1)
    middle = (1 - X ** 2) * (1 + Y) * (1 + Z) / 4                         # the middle of the edge (0, 1, 1)
    return float(np.sum(weights * corner ** 2)), float(np.sum(weights * middle ** 2))


# ------------------------------------------------------------------------------------------ the lumped mass
@pytest.mark.parametrize("cell_type", PLANAR + SOLID)
def test_the_lumped_mass_of_one_cell_in_closed_form(cell_type):
    """One affine cell: the row sums of a linear cell give each node the mass over the number of nodes; the diagonal of
    the consistent mass of a quadratic one (6 at a corner and 32 at a middle node over 180 or 420; the hex20 from its
    shape functions written here), scaled to the mass of the cell; the thickness in plane. The lumped mass is diagonal
    on the pattern of K: its other entries are zero."""
    mesh = mesh_of(cell_type)
    if cell_type in ("tri3", "tri6", "tet4", "tet10"):                      # one simplex of the split
        mesh = Mesh(mesh.nodes, {cell_type: mesh.cells[cell_type][:1]}, {})
    planar = cell_type in PLANAR
    structure = (setup_of(mesh, "plane_stress", thickness=0.5) if planar else setup_of(mesh)).build()
    conn = next(iter(mesh.cells.values()))[0]
    x = mesh.nodes[conn[:3 if planar else 4]][:, :2 if planar else 3]
    simplex = abs(np.linalg.det(x[1:] - x[0])) / (2 if planar else 6)
    volume = {"quad4": 2.0 * 0.5, "quad8": 2.0 * 0.5, "hex8": 6.0, "hex20": 6.0}.get(cell_type, simplex * (
        0.5 if planar else 1.0))
    mass = STEEL["rho"] * volume
    corners = 4 if cell_type in ("tet4", "tet10") else 3 if cell_type in ("tri3", "tri6") else 2 ** (2 if planar else 3)
    if cell_type in LINEAR:
        c, m = hex20_diagonal() if cell_type == "hex20" else (6.0, 32.0)
        middles = conn.size - corners
        expected = np.array([c] * corners + [m] * middles) / (corners * c + middles * m) * mass
    else:
        expected = np.full(corners, mass / corners)
    got = nodal_masses(structure)
    np.testing.assert_allclose(got[conn], expected, rtol=1e-13)
    assert np.delete(got, conn).sum() == 0.0                                 # the nodes of no cell
    M = structure.mass(lumped=True)
    rows, cols = np.asarray(M.pattern.rows), np.asarray(M.pattern.cols)
    assert np.all(np.asarray(M.values)[rows != cols] == 0.0) and M.pattern is structure.stiffness().pattern


def test_the_hex20_diagonal_written_here_is_seven_to_sixteen():
    """The independent reference of the hex20: the diagonal of its consistent mass on a cube is 7 at a corner to 16 at
    a middle node, so that its lumped masses are 7/248 and 16/248 of the mass of the cell."""
    c, m = hex20_diagonal()
    assert c / m == pytest.approx(7.0 / 16.0, rel=1e-13)


def test_the_lumped_mass_of_an_axisymmetric_tri3_carries_2_pi_r():
    """The row sums of a tri3 in axisymmetry: 2 pi rho int N_a r dA = pi rho A (2 r_a + r_b + r_c) / 6."""
    mesh = mesh_of("tri3", lengths=(1.0, 0.7, 1.0), origin=(0.4, 0.0, 0.0))
    mesh = Mesh(mesh.nodes, {"tri3": mesh.cells["tri3"][1:2]}, {})
    structure = setup_of(mesh, "axisymmetric").build()
    conn = mesh.cells["tri3"][0]
    x = mesh.nodes[conn, :2]
    area = abs(np.linalg.det(x[1:] - x[0])) / 2
    r = x[:, 0]
    expected = np.pi * STEEL["rho"] * area * (r + r.sum()) / 6
    np.testing.assert_allclose(nodal_masses(structure)[conn], expected, rtol=1e-13)


@pytest.mark.parametrize("cell_type, hypothesis", [(c, h) for c in PLANAR for h in ("plane_strain", "plane_stress",
                                                                                   "axisymmetric")] +
                         [(c, None) for c in SOLID])
def test_the_lumped_mass_carries_the_total_mass_with_a_positive_diagonal(cell_type, hypothesis):
    """On a distorted mesh with straight edges, the lumped masses sum to rho V exactly: V = t A in plane (t = 0.02),
    pi (r1^2 - r0^2) h in axisymmetry (the mesh on the axis, r0 = 0), the volume of the box in 3D; the consistent mass
    carries the same (a translation, v^T M v); with curved edges too, every lumped mass is positive."""
    planar = cell_type in PLANAR
    n, lengths = ((4, 3, 1), (0.4, 0.3, 1.0)) if planar else ((3, 3, 3), (0.4, 0.3, 0.5))
    thickness = {"thickness": 0.02} if hypothesis in ("plane_strain", "plane_stress") else {}
    volume = (np.pi * lengths[0] ** 2 * lengths[1] if hypothesis == "axisymmetric" else 0.02 * lengths[0] * lengths[1]
              if planar else np.prod(lengths))
    for curved in (False, True) if cell_type in LINEAR else (False,):
        mesh = mesh_of(cell_type, n, lengths, distort=0.15, curved=curved)
        structure = setup_of(mesh, hypothesis, **thickness).build()
        masses = nodal_masses(structure)
        assert (masses > 0.0).all()
        if curved:
            continue
        assert masses.sum() == pytest.approx(STEEL["rho"] * volume, rel=1e-12)
        M = np.asarray(structure.mass().todense())
        translation = np.zeros((mesh.n_nodes, 2 if planar else 3))
        translation[:, 0] = 1.0
        assert translation.ravel() @ M @ translation.ravel() == pytest.approx(STEEL["rho"] * volume, rel=1e-12)


def test_mass_takes_lumped_as_a_bool_and_the_values():
    """``lumped`` is True or False; the values given (rho, the thickness) scale the lumped mass as the consistent
    one."""
    structure = setup_of(mesh_of("quad8", (2, 2, 1)), "plane_stress", thickness=1.0).build()
    with raises(TypeError, "mass: lumped is True or False, got 'yes'"):
        structure.mass(lumped="yes")
    base = np.asarray(structure.mass(lumped=True).values)
    scaled = structure.mass({"steel.rho": 2.0 * STEEL["rho"], "plate.thickness": 3.0}, lumped=True)
    np.testing.assert_allclose(np.asarray(scaled.values), 6.0 * base, rtol=1e-14)
    with raises(ValueError, "mass: the value 'steel.rho' is >= 0, got -1"):
        structure.mass({"steel.rho": -1.0}, lumped=True)


@pytest.mark.parametrize("cell_type", ["hex20", "tet10", "quad8", "tri6", "hex8"])
def test_a_massless_material_gives_zero_lumped_masses(cell_type):
    """rho = 0 (allowed: >= 0) gives zero lumped masses, quadratic cells too (the scale of their diagonal is a ratio
    of the geometry alone, not of rho dV), and zero inertia; the total, rho V, has the derivative V at rho = 0; a
    massless region beside a heavy one: zero on its own nodes only."""
    planar = cell_type in PLANAR
    mesh = mesh_of(cell_type, (2, 2, 2), (0.4, 0.3, 0.2), distort=0.1)
    structure = setup_of(mesh, "plane_strain" if planar else None, **({"thickness": 0.5} if planar else {})).build()
    volume = 0.4 * 0.3 * (0.5 if planar else 0.2)
    massless = {"steel.rho": 0.0}
    M = structure.mass(massless, lumped=True)
    assert np.all(np.asarray(M.values) == 0.0)
    a = jnp.ones((mesh.n_nodes, structure.dofmap.dofs_per_node))
    assert np.all(np.asarray(structure._inertia(structure._params(massless, "test"), a, lumped=True)) == 0.0)
    total = lambda rho: jnp.sum(structure.mass({"steel.rho": rho}, lumped=True).diagonal()) / a.shape[1]
    assert float(jax.grad(total)(0.0)) == pytest.approx(volume, rel=1e-12)
    rho = np.where(mesh.cell_centers()[:, 0] < 0.2, 0.0, STEEL["rho"])
    masses = np.asarray(structure.dofmap.expand(structure.mass({"steel.rho": rho}, lumped=True).diagonal()))[:, 0]
    heavy = np.unique(mesh.cells[cell_type][rho > 0.0])                   # the nodes of the heavy cells
    assert (masses[heavy] > 0.0).all() and np.all(np.delete(masses, heavy) == 0.0)
    assert np.isfinite(masses).all()


def axial_bar(cell_type, n):
    """A steel bar of 100 x 20 (x 20) mm, 5n x n (x n) cells, nu = 0, its transverse dofs held and its end x = 0
    clamped: its axial vibration, omega_n = (2n - 1) pi c / (2 L), c = sqrt(E / rho)."""
    planar = cell_type in PLANAR
    mesh = mesh_of(cell_type, (5 * n, n, n), (100.0, 20.0, 20.0))
    setup = setup_of(mesh, "plane_stress" if planar else None, {**STEEL, "nu": 0.0},
                     **({"thickness": 20.0} if planar else {}))
    held = {"y": 0.0} if planar else {"y": 0.0, "z": 0.0}
    setup.displacement("slide", nodes=np.arange(mesh.n_nodes), **held)
    setup.displacement("clamp", nodes="x0", x=0.0)
    return setup.build()


@pytest.mark.parametrize("cell_type", PLANAR + SOLID)
def test_the_frequencies_with_the_lumped_mass_converge(cell_type):
    """The first three axial frequencies of the bar, mesh refined in every direction (n = 2 then 4), against
    omega_n = (2n - 1) pi c / (2 L) (scipy's eigsh on K and M): with the lumped mass below it, with the consistent
    mass above it (Rayleigh-Ritz); the lumped error divided by 3.8 to 4.3 when the cells are halved (second order;
    measured 3.84 to 4.26 for every type and mode), below 1.5e-2 at n = 4 (measured at most 1.2e-2, the third mode of
    the hex20)."""
    c = np.sqrt(STEEL["E"] / STEEL["rho"])
    exact = (2 * np.arange(1, 4) - 1) * np.pi * c / 200.0
    errors = {}
    for n in (2, 4):
        structure = axial_bar(cell_type, n)
        K = structure.stiffness().to_scipy()
        for lumped in (True, False):
            M = structure.mass(lumped=lumped).to_scipy()
            omega = np.sqrt(np.sort(scipy.sparse.linalg.eigsh(K, 3, M, sigma=0, which="LM",
                                                              return_eigenvectors=False)))
            errors[n, lumped] = omega / exact - 1.0
    for n in (2, 4):
        assert (errors[n, True] < 0.0).all() and (errors[n, False] > 0.0).all()
    ratio = errors[2, True] / errors[4, True]
    assert ((ratio > 3.8) & (ratio < 4.3)).all(), ratio
    assert np.abs(errors[4, True]).max() < 1.5e-2


# ------------------------------------------------------------------------------------------ the inertia
@pytest.mark.parametrize("cell_type, hypothesis, integration", [("quad8", "axisymmetric", None),
                                                               ("hex20", None, "reduced"), ("tet4", None, None)])
def test_the_inertia_on_every_dof_couples_the_prescribed_ones(cell_type, hypothesis, integration):
    """``_inertia(params, a)`` without a matrix, on every dof: M a with M the full mass of the same model without
    supports (every dof free), consistent and lumped, the accelerations of the clamped dofs included (their coupling
    M_fp a_p on the free rows, the inertia of the reactions on the clamped ones); zero on a node of no cell; a block in
    reduced integration takes the full rule; linear in rho."""
    mesh = mesh_of(cell_type, (3, 2, 2), (0.4, 0.3, 0.2), origin=(0.1, 0.0, 0.0), distort=0.1)
    mesh = Mesh(np.vstack([mesh.nodes, [[9.0, 9.0, 0.0]]]), mesh.cells, mesh.node_sets)       # a node of no cell

    def model(clamped):
        setup = setup_of(mesh, hypothesis)
        if integration is not None:
            setup.elements("block", integration=integration)
        if clamped:
            setup.displacement("clamp", nodes="x0", **{c: 0.0 for c in "xyz"[:2 if hypothesis else 3]})
        return setup.build()

    free, clamped = model(False), model(True)
    a = np.random.default_rng(1).standard_normal((mesh.n_nodes, free.dofmap.dofs_per_node))
    params = clamped._params(None, "test")
    for lumped in (False, True):
        M = np.asarray(free.mass(lumped=lumped).todense())                   # the n_nodes - 1 nodes in cells
        expected = free.dofmap.expand(M @ free.dofmap.restrict(a))
        got = clamped._inertia(params, jnp.asarray(a), lumped=lumped)
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=0,
                                   atol=1e-13 * np.abs(np.asarray(expected)).max())
        assert np.all(np.asarray(got)[-1] == 0.0)
        double = clamped._inertia({**params, "steel.rho": 2.0 * params["steel.rho"]}, jnp.asarray(a), lumped=lumped)
        np.testing.assert_allclose(np.asarray(double), 2.0 * np.asarray(got), rtol=1e-14)


# ------------------------------------------------------------------------------------------ the damping
def cantilever(damping=True, **values):
    """A plane-stress steel cantilever of 100 x 20 mm in quad8 (8 x 2 cells), clamped at x = 0; with ``damping``, the
    damping of the structure of ``values``."""
    setup = setup_of(mesh_of("quad8", (8, 2, 1), (100.0, 20.0, 1.0)), "plane_stress", thickness=5.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    if damping:
        setup.damping(**values)
    return setup.build()


def test_rayleigh_damping_is_alpha_m_plus_beta_k_in_the_modal_basis():
    """C = alpha M + beta K (``_damping``, consistent or lumped M): in the modes of (K, M), normalized to M (scipy's
    eigh), Phi^T C Phi = diag(alpha + beta omega^2) to 1e-10 of its largest entry, with the declared values and with
    values given; without a damping declaration, no damping (None)."""
    structure = cantilever(mass=20.0, stiffness=2e-7)
    assert [np.asarray(c).tolist() for c in structure._rayleigh(structure._params(None, "test"))] == [[20.0], [2e-7]]
    K = np.asarray(structure.stiffness().todense())
    for values in (None, {"damping.mass": 3.0, "damping.stiffness": 1e-6}):
        params = structure._params(values, "test")
        alpha, beta = (float(params[f"damping.{k}"]) for k in ("mass", "stiffness"))
        for lumped in (False, True):
            M = np.asarray(structure.mass(values, lumped=lumped).todense())
            omega2, phi = scipy.linalg.eigh(K, M)
            C = structure._damping(params, lumped=lumped)
            assert C.pattern is structure.stiffness().pattern
            modal = phi.T @ np.asarray(C.todense()) @ phi
            expected = np.diag(alpha + beta * omega2)
            assert np.abs(modal - expected).max() < 1e-10 * np.abs(expected).max()
    none = cantilever(damping=False)
    params = none._params(None, "test")
    assert none._rayleigh(params) is None and none._damping(params) is None
    zero = cantilever()
    assert zero.values["damping.mass"] == 0.0 and zero.values["damping.stiffness"] == 0.0


def test_the_damping_declaration_and_its_refusals(caplog):
    """``damping(*, mass=0.0, stiffness=0.0, ratio=0.0)``, the damping of the structure: its values named
    ``"damping.<keyword>"``, numbers >= 0 (at the declaration and when given); declared again it replaces itself
    (said at INFO level; the dampings of the materials in tests/test_damping_regions.py and
    tests/test_material_damping.py)."""
    setup = setup_of(mesh_of("quad4", (2, 1, 1)), "plane_strain")
    setup.damping(stiffness=1e-6)
    assert dict(setup._declarations["damping"].values) == {"mass": 0.0, "stiffness": 1e-6, "ratio": 0.0}
    with raises(ValueError, "damping 'damping': stiffness= is >= 0, got -1"):
        setup.damping(stiffness=-1.0)
    with raises(ValueError, "damping 'damping': mass= is a number, got shape [6]"):
        setup.damping(mass=np.ones(6))
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.damping(mass=5.0)
    assert "damping 'damping' declared again" in caplog.text
    structure = setup.build()
    assert {k: float(v) for k, v in structure.values.items() if k.startswith("damping")} == \
        {"damping.mass": 5.0, "damping.stiffness": 0.0, "damping.ratio": 0.0}
    with raises(ValueError, "mass: the value 'damping.stiffness' is >= 0, got -2"):
        structure.mass({"damping.stiffness": -2.0})


# ------------------------------------------------------------------------------------------ the initial velocity
def test_the_initial_velocities_on_the_free_dofs(caplog):
    """``initial_velocity(name, nodes, *, x, y, z)``: a number or a field per node, on the free dofs of its nodes;
    the first declaration of a dof holds it, a prescribed dof and a node of no cell are left out (said at INFO
    level); the other dofs start at rest (``_velocity``). Refused: no component, z in a planar model, an initial
    velocity that gives no free dof."""
    mesh = mesh_of("quad4", (3, 2, 1), (3.0, 2.0, 1.0))
    mesh = Mesh(np.vstack([mesh.nodes, [[9.0, 9.0, 0.0]]]), mesh.cells,
                {**mesh.node_sets, "LOOSE": np.array([mesh.n_nodes])})
    setup = setup_of(mesh, "plane_strain")
    setup.displacement("clamp", nodes="x0", x=0.0)
    field = np.arange(mesh.n_nodes, dtype=float)
    setup.initial_velocity("throw", nodes=["x0", "y1", "LOOSE"], x=field, y=-2.0)
    setup.initial_velocity("spin", nodes="x1", y=7.0)
    with raises(TypeError, "initial_velocity 'nothing': give at least one of x=, y=, z="):
        setup.initial_velocity("nothing", nodes="x1")
    with raises(ValueError, "initial_velocity 'up': z= in a planar model"):
        setup.initial_velocity("up", nodes="x1", z=1.0)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        structure = setup.build()
    assert "initial_velocity 'spin': 1 dofs y are already given by 'throw', which holds them" in caplog.text
    assert "initial_velocity 'throw': 3 of its dofs are prescribed by a displacement, which imposes their motion: " \
           "left out" in caplog.text
    v = np.asarray(structure._velocity(structure._params(None, "test")))
    expected = np.zeros((mesh.n_nodes, 2))
    throw = np.union1d(mesh.node_sets["x0"], mesh.node_sets["y1"])
    expected[throw, 0], expected[throw, 1] = field[throw], -2.0
    expected[mesh.node_sets["x0"], 0] = 0.0                                   # clamped in x
    spin = np.setdiff1d(mesh.node_sets["x1"], throw)
    expected[spin, 1] = 7.0
    assert np.array_equal(v, expected)
    v = structure._velocity(structure._params({"spin.y": 1.0}, "test"))
    assert np.asarray(v)[spin, 1].tolist() == [1.0] * spin.size
    held = setup_of(mesh, "plane_strain")
    held.displacement("clamp", nodes="x0", x=0.0)
    held.initial_velocity("push", nodes=["x0", "LOOSE"], x=1.0)
    with raises(ValueError, "initial_velocity 'push': every dof it gives is prescribed by a displacement, given by an "
                            "earlier initial velocity or on a node in no cell; it would start nothing"):
        held.build()
    rest = setup_of(mesh, "plane_strain").build()._velocity({})
    assert np.array_equal(np.asarray(rest), np.zeros((mesh.n_nodes, 2)))


# ------------------------------------------------------------------------------------------ vmap and grad
def test_vmap_and_grad_over_the_new_values():
    """The new values are leaves: the kinetic energy of a free block thrown at (vx, vy), T = sum v . M v / 2 by
    ``_inertia`` (consistent and lumped), is m (vx^2 + vy^2) / 2 under ``jax.vmap`` over vx, its gradient in vx is m
    vx; f = u . C u has the gradients u . M u in alpha and u . K u in beta, and ``jax.vmap`` over beta; the total of the
    lumped mass is rho V under ``jax.vmap`` over rho, its gradient in rho V; the lumped masses are differentiable in the
    coordinates (``with_nodes``, against central differences)."""
    mesh = mesh_of("quad8", (3, 2, 1), (0.3, 0.2, 1.0), distort=0.1)
    setup = setup_of(mesh, "plane_stress", thickness=0.01)
    setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), x=1.0, y=-3.0)
    setup.damping(mass=10.0, stiffness=1e-6)
    structure = setup.build()
    m = STEEL["rho"] * 0.01 * 0.3 * 0.2

    def kinetic(structure, values, lumped):
        params = structure._params(values, "test")
        v = structure._velocity(params)
        return 0.5 * jnp.sum(v * structure._inertia(params, v, lumped=lumped))

    vx = jnp.array([0.5, 2.0, -4.0])
    for lumped in (False, True):
        energy = jax.jit(jax.vmap(lambda s, values: kinetic(s, values, lumped), in_axes=(None, 0)))
        np.testing.assert_allclose(np.asarray(energy(structure, {"throw.x": vx})),
                                   0.5 * m * (np.asarray(vx) ** 2 + 9.0), rtol=1e-12)
        slope = jax.grad(lambda x: kinetic(structure, {"throw.x": x}, lumped))(2.0)
        assert float(slope) == pytest.approx(2.0 * m, rel=1e-12)

    u = jnp.asarray(np.random.default_rng(2).standard_normal(structure.dofmap.n_free))

    def damped(alpha, beta):
        C = structure._damping(structure._params({"damping.mass": alpha, "damping.stiffness": beta}, "test"))
        return u @ (C @ u)

    d_alpha, d_beta = jax.grad(damped, argnums=(0, 1))(10.0, 1e-6)
    assert float(d_alpha) == pytest.approx(float(u @ (structure.mass() @ u)), rel=1e-12)
    assert float(d_beta) == pytest.approx(float(u @ (structure.stiffness() @ u)), rel=1e-12)
    betas = jnp.array([0.0, 1e-6, 3e-6])
    np.testing.assert_allclose(np.asarray(jax.vmap(damped, in_axes=(None, 0))(0.0, betas)),
                               np.asarray(betas) * float(u @ (structure.stiffness() @ u)), rtol=1e-12)

    total = lambda rho: jnp.sum(structure.mass({"steel.rho": rho}, lumped=True).diagonal()) / 2
    rhos = jnp.array([1e-9, 7.85e-9])
    np.testing.assert_allclose(np.asarray(jax.vmap(total)(rhos)), np.asarray(rhos) * 0.01 * 0.06, rtol=1e-12)
    assert float(jax.grad(total)(7.85e-9)) == pytest.approx(0.01 * 0.06, rel=1e-12)

    def spread(x):
        return jnp.sum(structure.with_nodes(x).mass(lumped=True).diagonal() ** 2) / STEEL["rho"] ** 2

    x = jnp.asarray(mesh.nodes)
    direction = jnp.asarray(np.random.default_rng(3).standard_normal(mesh.nodes.shape)) * jnp.array([1.0, 1.0, 0.0])
    automatic = float(jnp.vdot(jax.grad(spread)(x), direction))
    assert automatic == pytest.approx(float(directional_fd(spread, x, direction, 1e-6)), rel=1e-7)


# ------------------------------------------------------------------------------------------ the paths
def test_a_path_of_instants_refuses_the_values_that_stay_the_same():
    """``_path(path, given, what, analysis="transient")``: the values of the materials (rho too: M) and of the elements
    (K), of the damping (C) and of the initial velocities (the start) are refused, each with why; a force, a gravity,
    an imposed displacement pass; an empty path (the instants alone) gives {}. A load path (statics) keeps rho (the
    gravity) and refuses the damping and the initial velocities, which a static analysis does not take."""
    mesh = mesh_of("quad4", (3, 2, 1))
    setup = setup_of(mesh, "plane_stress", thickness=1.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.displacement("lift", nodes="x1", y=0.0)
    setup.force("push", nodes="y1", x=1.0)
    setup.gravity("weight", y=-9810.0)
    setup.damping(stiffness=1e-6)
    setup.initial_velocity("throw", nodes="y1", x=1.0)
    structure = setup.build()
    three = np.ones(3)
    sweep = "give it in values (jax.vmap over values for a sweep)"
    refused = {"steel.E": f"a value of the material 'steel' enters K, the same at every instant: {sweep}",
               "plate.thickness": f"a value of the elements 'plate' enters K, the same at every instant: {sweep}",
               "steel.rho": f"the density of the material 'steel' enters M, the same at every instant: {sweep}",
               "damping.mass": f"a value of the damping 'damping' enters C, the same at every instant: {sweep}",
               "throw.x": f"the initial velocity 'throw' is that of the start: {sweep}"}
    for key, why in refused.items():
        with raises(ValueError, f"transient_analysis: {key!r} cannot be on the path: {why}"):
            structure._path({key: three}, {}, "transient_analysis", analysis="transient")
    path = structure._path({"push.x": three, "weight.y": three, "lift.y": three}, {}, "transient_analysis",
                           analysis="transient")
    assert sorted(path) == ["lift.y", "push.x", "weight.y"]
    assert structure._path({}, {}, "transient_analysis", analysis="transient") == {}
    with raises(ValueError, "transient_analysis: the value 'push.x' is given in values and on the path"):
        structure._path({"push.x": three}, {"push.x": 1.0}, "transient_analysis", analysis="transient")
    assert list(structure._path({"steel.rho": three}, {}, "static_analysis")) == ["steel.rho"]
    with raises(ValueError, "static_analysis: 'damping.stiffness' cannot be on the path: a static analysis takes no "
                            "damping (damping.stiffness)"):
        dj.analysis.static_analysis(structure, None, {"damping.stiffness": three})
    with raises(ValueError, "static_analysis: 'throw.x' cannot be on the path: a static analysis takes no initial "
                            "velocity (the initial_velocity 'throw')"):
        structure._path({"throw.x": three}, {}, "static_analysis")
    with raises(ValueError, "harmonic_analysis: 'throw.x' cannot be on the path: a harmonic analysis takes no "
                            "initial velocity (the initial_velocity 'throw')"):
        structure._path({"throw.x": three}, {}, "harmonic_analysis", analysis="harmonic")
    with raises(ValueError, "static_analysis: 'steel.E' cannot be on the path: a value of the material 'steel' "
                            f"enters K, the same at every increment: {sweep}"):
        structure._path({"steel.E": three}, {}, "static_analysis")
    with raises(ValueError, "static_analysis: the path is empty"):
        structure._path({}, {}, "static_analysis")


# ------------------------------------------------------------------------------------------ the mapping
def test_the_mapping_writes_and_reads_the_initial_velocities_and_the_damping():
    """``to_mapping`` writes `SCHEMA` with the initial velocities (a region and a field per node) and the damping of
    the structure (its values, no cells); through JSON ``from_mapping`` gives the same setup and structure values
    (exact)."""
    mesh = mesh_of("quad4", (3, 2, 1))
    setup = setup_of(mesh, "plane_strain")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.force("push", nodes="y1", y=-1.0, total=True)
    plain = setup.to_mapping()
    setup.initial_velocity("throw", nodes=["y1", ("node", "x1")], x=np.linspace(0.0, 1.0, mesh.n_nodes), y=2.0)
    setup.damping(stiffness=2e-6)
    mapping = setup.to_mapping()
    assert mapping["schema"] == plain["schema"] == SCHEMA
    throw, damping = mapping["declarations"][-2:]
    assert throw["kind"] == "initial_velocity" and throw["nodes"] == ["y1", {"kind": "node", "name": "x1"}]
    assert damping == {"kind": "damping", "name": "damping", "values": {"mass": 0.0, "stiffness": 2e-6}}
    text = json.dumps(mapping)
    back = Setup.from_mapping(json.loads(text), mesh)
    assert json.dumps(back.to_mapping()) == text
    built, again = setup.build(), back.build()
    assert list(built.values) == list(again.values)
    for key, value in built.values.items():
        assert np.array_equal(np.asarray(value), np.asarray(again.values[key]))
