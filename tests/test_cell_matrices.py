"""The cell matrices of the linear laws (task P5, decision ``docs/decisions/2026-11-29-cell-matrices.md``): an analysis
computes the stiffness K_e of the cells of a linear law once (``Structure._cell_matrices``) and takes its internal
forces as K_e u_e scattered on the nodes (``Structure._internal_force``), instead of the gradient of the strain energy
at the quadrature points; K, C and the bound of the stable step come from the same K_e.

The references are independent of the product K_e u_e: the gradient of the strain energy (``jax.grad`` of
``Structure._energy``, the path of before, kept for the other laws and beyond the budget ``_CELL_MATRIX_BYTES``, which
the tests set to 0 to take it); the hex8 written by hand in NumPy (``oracle/hex8_numpy.py``: its element stiffness,
full and with the mean dilatation, and its assembly by SciPy); central finite differences; the loop over the cases of
a ``jax.vmap``; the operators of main before this task (``tests/data/cell_matrices_main.npz``, written by `operators`
with the library of main ``d9bc0c3``), bit for bit.

The cell matrices shared by a batch over E (task P12, decision ``docs/decisions/2026-11-30-shared-cell-matrices.md``):
a block of a law with a scale (``materials._SCALES``: E of the isotropic law, psi(eps; E, nu) = E psi(eps; 1, nu))
keeps its K_e at E = 1 and E of each cell apart (``structure._Scaled``), its forces E_c (K_e(1) u_e), Irons' bound of
its cells (E_c / rho_c) lambda(K_e(1), M_e(1)); under ``jax.vmap`` over E and rho the unit K_e is not batched. The
references: the analyses with K_e whole (``materials._SCALES`` emptied: the path before P12), the loop over the cases
of a ``jax.vmap``, central finite differences, the jaxpr of the batch (what JAX batches).
"""
import importlib.util
import logging
import sys
from pathlib import Path

import jax
import jax.extend
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import _explicit
from dyna_jax.elements import materials, solid
from dyna_jax.model import Mesh, Setup
from dyna_jax.model import setup as declarations
from dyna_jax.model import structure as structure_module

#: Steel in SI units.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
ELASTIC = {"E": STEEL["E"], "nu": STEEL["nu"]}
ORTHO = "orthotropic_elastic"
#: A strongly orthotropic material, every value distinct (that of ``tests/test_orthotropic.py``), with a density.
COMPOSITE = dict(Ex=150e9, Ey=10e9, Ez=12e9, nu_xy=0.3, nu_yz=0.45, nu_xz=0.25, G_xy=5e9, G_yz=3.5e9, G_xz=4.5e9)
#: The operators of main before this task, bit for bit (`operators`).
MAIN = Path(__file__).parent / "data" / "cell_matrices_main.npz"


@pytest.fixture(autouse=True)
def _released():
    yield
    jax.clear_caches()


def relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def energy_path(monkeypatch):
    """Every analysis by the gradient of the energy from now on (the budget 0), the compiled programs released."""
    monkeypatch.setattr(structure_module, "_CELL_MATRIX_BYTES", 0)
    jax.clear_caches()


def jittered(mesh, amplitude, seed=3):
    """``mesh`` with its strictly interior nodes moved at random (``tests/test_orthotropic.py``)."""
    d = 2 if all(t in ("quad4", "tri3", "quad8", "tri6") for t in mesh.cells) else 3
    nodes = np.asarray(mesh.nodes, dtype=float).copy()
    low, high = nodes[:, :d].min(axis=0), nodes[:, :d].max(axis=0)
    inside = np.flatnonzero(np.all((nodes[:, :d] > low + 1e-9) & (nodes[:, :d] < high - 1e-9), axis=1))
    nodes[inside, :d] += amplitude * np.random.default_rng(seed).uniform(-1.0, 1.0, (inside.size, d))
    return Mesh(nodes, mesh.cells, mesh.node_sets)


# ------------------------------------------------------------------------------------------- the models
def _solid(mesh, *, law=None, integration=None, values=None):
    setup = Setup(mesh)
    setup.material("m", law=law, **(values or (COMPOSITE if law == ORTHO else ELASTIC)), rho=STEEL["rho"])
    if integration is not None:
        setup.elements("all", integration=integration)
    return setup.build()


def _planar(mesh, formulation, *, integration=None, thickness=None):
    setup = Setup(mesh)
    setup.material("m", **STEEL)
    extra = {} if thickness is None else {"thickness": thickness}
    setup.elements("all", formulation=formulation, integration=integration, **extra)
    return setup.build()


def model(kind):
    """``(structure, weights)``: a small structure of each kind of block, the weights of its cells or None."""
    hexes = jittered(box(3, 2, 2, 0.3, 0.2, 0.2), 0.02)
    if kind == "hex8":
        return _solid(hexes), None
    if kind == "hex8-bbar":
        return _solid(hexes, integration="bbar"), None
    if kind == "hex8-orthotropic":
        return _solid(hexes, law=ORTHO), None
    if kind == "tet4":
        return _solid(jittered(box(2, 2, 2, 0.2, 0.2, 0.2, cell_type="tet4"), 0.02)), None
    if kind == "tet10":
        return _solid(jittered(box(2, 2, 2, 0.2, 0.2, 0.2, cell_type="tet4"), 0.02).with_degree(2)), None
    if kind == "hex20":
        return _solid(jittered(box(2, 2, 2, 0.2, 0.2, 0.2), 0.02).with_degree(2)), None
    if kind == "hex20-reduced":
        return _solid(jittered(box(2, 2, 2, 0.2, 0.2, 0.2), 0.02).with_degree(2), integration="reduced"), None
    if kind == "quad4-plane-strain":
        return _planar(jittered(rectangle(4, 3, 0.4, 0.3), 0.03), "plane_strain"), None
    if kind == "quad4-plane-stress-thickness":
        mesh = jittered(rectangle(4, 3, 0.4, 0.3), 0.03)
        return _planar(mesh, "plane_stress", thickness=np.linspace(0.01, 0.03, mesh.n_cells)), None
    if kind == "quad8-reduced":
        return _planar(jittered(rectangle(2, 2, 0.2, 0.2), 0.02).with_degree(2), "plane_strain",
                       integration="reduced"), None
    if kind == "tri3-axisymmetric":
        return _planar(jittered(rectangle(3, 3, 0.3, 0.3, origin=(0.1, 0.0), cell_type="tri3"), 0.02),
                       "axisymmetric"), None
    if kind == "tri6-axisymmetric":
        return _planar(jittered(rectangle(2, 2, 0.2, 0.2, origin=(0.1, 0.0), cell_type="tri3"), 0.02).with_degree(2),
                       "axisymmetric"), None
    if kind == "two-laws":
        setup = Setup(hexes)
        setup.material("steel", **STEEL)
        setup.assign("steel", cells=np.arange(6))
        setup.material("composite", law=ORTHO, rho=1500.0, **COMPOSITE)
        setup.assign("composite", cells=np.arange(6, hexes.n_cells))
        return setup.build(), None
    if kind == "per-cell":
        n = hexes.n_cells
        return _solid(hexes, values={"E": np.linspace(100e9, 300e9, n), "nu": np.linspace(0.2, 0.45, n)}), None
    if kind == "weights":
        structure = _solid(hexes, integration="bbar")
        rng = np.random.default_rng(7)
        return structure, [jnp.asarray(rng.uniform(0.5, 2.0, conn.shape[0]))
                           for conn in structure.topology.connectivities]
    raise ValueError(kind)


KINDS = ["hex8", "hex8-bbar", "hex8-orthotropic", "tet4", "tet10", "hex20", "hex20-reduced", "quad4-plane-strain",
         "quad4-plane-stress-thickness", "quad8-reduced", "tri3-axisymmetric", "tri6-axisymmetric", "two-laws",
         "per-cell", "weights"]


@pytest.mark.parametrize("kind", KINDS)
def test_the_force_of_the_cell_matrices_is_the_gradient_of_the_energy(kind):
    """The guard: for every block of a linear law (each kind of cell, rule and formulation of the library, two blocks of
    two laws, E and nu per cell, weights per cell), K_e u_e of the cell matrices equals the gradient of the strain
    energy at a random u, the prescribed dofs included, to 1e-12 of the largest force (measured 1.6e-16 to 4.3e-16;
    with the isotropic blocks as E_c (K_e(1) u_e), task P12: 1.6e-16 to 4.3e-16).
    A term added to ``Structure._energy`` alone (an initial strain) makes it fail: it must be added to
    ``_internal_force`` too."""
    structure, weights = model(kind)
    assert all(structure.topology.linear)
    params = structure._params(None, "test")
    cells = structure._cell_matrices(params)
    assert all(K_e is not None for K_e in cells)
    assert [isinstance(K_e, structure_module._Scaled) for K_e in cells] == \
        [law in materials._SCALES for law in structure.topology.laws]          # the isotropic blocks: E_c K_e(1)
    shape = (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
    u = jax.random.normal(jax.random.PRNGKey(11), shape, jnp.float64) * 1e-3
    got = structure._internal_force(params, u, cells, weights)
    expected = jax.grad(structure._energy, argnums=1)(params, u, weights)
    gap = relative(got, expected)
    print(f"{kind}: {gap:.1e}")
    assert gap < 1e-12
    assert np.array_equal(np.asarray(structure._internal_force(params, u, None, weights)), np.asarray(expected))


# ------------------------------------------------------------------------------------------- the oracle
def _orthotropic_D(Ex, Ey, Ez, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz):
    """D [6, 6] in the Voigt order of the oracle (xx, yy, zz, xy, yz, xz, engineering shears), from the compliance."""
    S = np.array(materials._normal_compliance(Ex, Ey, Ez, nu_xy, nu_yz, nu_xz))
    D = np.zeros((6, 6))
    D[:3, :3] = np.linalg.inv(S)
    D[3, 3], D[4, 4], D[5, 5] = G_xy, G_yz, G_xz
    return D


@pytest.mark.parametrize("bbar", [False, True])
@pytest.mark.parametrize("law", [None, ORTHO])
def test_the_cell_matrix_of_a_distorted_hex8_is_the_oracle(law, bbar):
    """The K_e of a distorted hex8 (its 8 corners moved at random by up to 0.15 of its side), full and with the mean
    dilatation, isotropic and orthotropic, against the hex8 written by hand in NumPy (``oracle/hex8_numpy.py``) to
    1e-12 of its largest entry (measured 8.8e-16 to 1.2e-15; the isotropic one as E K_e(1) of task P12: 7.3e-16 and
    9.0e-16)."""
    from hex8_numpy import element_stiffness, isotropic

    cube = box(1, 1, 1, 0.1, 0.1, 0.1)
    nodes = np.asarray(cube.nodes, dtype=float) + 0.015 * np.random.default_rng(2).uniform(-1.0, 1.0, (8, 3))
    mesh = Mesh(nodes, cube.cells)
    structure = _solid(mesh, law=law, integration="bbar" if bbar else None)
    cell = structure._cell_matrices(structure._params(None, "test"))[0]                         # the cells last
    if isinstance(cell, structure_module._Scaled):                     # the isotropic law: E_c K_e(1) (task P12)
        cell = cell.scale[None, None] * cell.matrix
    K_e = np.asarray(cell[..., 0])
    D = _orthotropic_D(**COMPOSITE) if law == ORTHO else isotropic(STEEL["E"], STEEL["nu"])
    expected = element_stiffness(nodes[np.asarray(cube.cells["hex8"])], D, bbar)[0]
    gap = relative(K_e, expected)
    print(f"{law}, bbar {bbar}: {gap:.1e}")
    assert gap < 1e-12


def test_the_force_of_a_cantilever_is_the_assembled_oracle():
    """The internal forces of a distorted hex8 cantilever (6 x 2 x 2 cells, B-bar) on every dof at a random u, against
    K u with K the oracle's element matrices summed by SciPy (``oracle/hex8_numpy.py::assembled``) to 1e-12 of the
    largest force (measured 1.4e-15)."""
    from hex8_numpy import assembled, element_stiffness, isotropic

    mesh = jittered(box(6, 2, 2, 0.6, 0.2, 0.2), 0.02)
    structure = _solid(mesh, integration="bbar")
    params = structure._params(None, "test")
    u = np.random.default_rng(4).normal(size=(mesh.n_nodes, 3)) * 1e-3
    got = structure._internal_force(params, jnp.asarray(u), structure._cell_matrices(params))
    conn = np.asarray(mesh.cells["hex8"])
    K = assembled(conn, element_stiffness(np.asarray(mesh.nodes)[conn], isotropic(STEEL["E"], STEEL["nu"]), True),
                  mesh.n_nodes)
    gap = relative(np.asarray(got).reshape(-1), K @ u.reshape(-1))
    print(f"cantilever: {gap:.1e}")
    assert gap < 1e-12


# ------------------------------------------------------------------------------------------- the analyses
def beam(n=4, *, damping=False, bbar=False):
    """``(structure, tip)``: the beam of the suite of performance, box(4 n, n, n) of 4 x 1 x 1 m in steel, clamped on
    x0, a total tip force of -1 MN along z; with ``damping`` two dampings by region, two damped materials of steel
    ("root" on the first half of the cells, "free" on the rest; "steel" on every cell without)."""
    mesh = box(4 * n, n, n, 4.0, 1.0, 1.0)
    setup = Setup(mesh)
    if damping:
        half = mesh.n_cells // 2
        setup.material("root", **STEEL, damping_mass=20.0, damping_stiffness=2e-6)
        setup.assign("root", np.arange(half))
        setup.material("free", **STEEL, damping_mass=5.0, damping_stiffness=5e-6)
        setup.assign("free", np.arange(half, mesh.n_cells))
    else:
        setup.material("steel", **STEEL)
    if bbar:
        setup.elements("beam", integration="bbar")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1e6, total=True)
    nodes = np.asarray(mesh.nodes)
    x1 = np.asarray(mesh.node_sets["x1"])
    tip = int(x1[np.argmin(np.abs(nodes[x1, 1] - 0.5) + np.abs(nodes[x1, 2] - 0.5))])
    return setup.build(), tip


def explicit_time(structure, steps, n_save=10):
    """The instants of ``n_save`` intervals of ``steps // n_save`` stable steps each: their length is that many
    steps less a half, so that a relative change of 1e-6 of a value (finite differences) keeps the same steps."""
    step = float(_explicit._stable_step(structure, structure._params(None, "test"), lumped=True))
    return jnp.arange(n_save + 1) * (steps // n_save - 0.5) * step


def explicit_tip(structure, tip, time, values=None, start=None, derivatives="reverse"):
    settings = dj.analysis.transient_settings(scheme="central-difference", derivatives=derivatives)
    return dj.analysis.transient_analysis(structure, values, {"time": time}, start, settings=settings,
                                          observe={"tip": lambda r: r.displacement[tip, 2]})


@pytest.mark.parametrize("damping", [False, True])
def test_central_differences_by_the_cell_matrices_equal_those_by_the_energy(damping, monkeypatch):
    """The tip deflection of the beam of 1200 free dofs over 1000 steps of central differences, the cell matrices
    against the gradient of the energy, to 1e-11 of its largest value (measured 2.0e-15 and 2.2e-15; the audit of
    28/11: 2.5e-12 at most, without the equilibrium of the cells), undamped and with two dampings by region; the
    same steps."""
    structure, tip = beam(damping=damping)
    time = explicit_time(structure, 1000)
    cells = explicit_tip(structure, tip, time)
    energy_path(monkeypatch)
    energy = explicit_tip(structure, tip, time)
    assert np.asarray(cells.steps).tolist() == np.asarray(energy.steps).tolist() == [0] + [100] * 10
    gap = relative(cells.observed["tip"], energy.observed["tip"])
    print(f"damping {damping}: {gap:.1e}")
    assert gap < 1e-11


def test_a_free_vibration_in_mean_dilatation_by_both_paths(monkeypatch):
    """The free vibration of ``tests/test_bbar.py`` (a hex8 cantilever 4 x 1 x 1 cells with the mean dilatation,
    released from its first mode) by central differences over a period: the cell matrices against the energy, to 1e-11
    of the largest displacement (measured 3.0e-14)."""
    import scipy.linalg

    setup = Setup(box(4, 1, 1, 0.4, 0.05, 0.08))
    setup.material("steel", **STEEL)
    setup.elements("beam", integration="bbar")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    K = np.asarray(structure.stiffness().todense())
    w2, phi = scipy.linalg.eigh(K, np.asarray(structure.mass(lumped=True).todense()))
    u0 = 1e-5 * phi[:, 0] / np.abs(phi[:, 0]).max()
    t = np.linspace(0.0, 2 * np.pi / np.sqrt(w2[0]), 21)
    start = {"displacement": structure.dofmap.expand(u0), "velocity": structure.dofmap.expand(np.zeros_like(u0))}
    settings = dj.analysis.transient_settings(scheme="central-difference")
    cells = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=settings).displacement
    energy_path(monkeypatch)
    energy = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=settings).displacement
    gap = relative(cells, energy)
    print(f"bbar vibration: {gap:.1e}")
    assert gap < 1e-11


def test_generalized_alpha_by_the_cell_matrices_equals_that_by_the_energy(monkeypatch):
    """50 steps of generalized-alpha on the beam with two dampings by region, the cell matrices against the energy:
    the displacements to 1e-11 of the largest (measured 5.2e-16), the reactions to 1e-11 (measured 1.1e-15)."""
    structure, _ = beam(damping=True)
    time = jnp.linspace(0.0, 5e-3, 51)
    cells = dj.analysis.transient_analysis(structure, None, {"time": time})
    energy_path(monkeypatch)
    energy = dj.analysis.transient_analysis(structure, None, {"time": time})
    gaps = relative(cells.displacement, energy.displacement), relative(cells.reactions, energy.reactions)
    print(f"alpha: {gaps[0]:.1e} {gaps[1]:.1e}")
    assert max(gaps) < 1e-11


@pytest.fixture(scope="module")
def lifted_beam():
    """The beam of n = 2 with an imposed displacement of its tip (the lifting) beside its force."""
    mesh = box(8, 2, 2, 4.0, 1.0, 1.0)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("lift", nodes="x1", z=-1e-3)
    setup.force("side", nodes="y1", y=2e5, total=True)
    return setup.build()


@pytest.mark.parametrize("preconditioner", ["factorization", "jacobi"])
def test_the_statics_keep_the_gradient_of_the_energy(lifted_beam, preconditioner, monkeypatch):
    """The static equilibrium evaluates its internal forces a few times an increment (b of the imposed displacement,
    the reactions, the scales): it takes no cell matrix (they would hold their K_e through the solve: 20 % more
    temporaries in the compiled analysis of the beam of 55 488 dofs, 38 % under ``jax.vmap`` of 16 cases over E,
    measured, for no measured time). ``Structure._cell_matrices`` is not called, and the displacements and reactions
    with an imposed displacement are those of the budget 0, bit for bit. The factorization by SuperLU, given: on the GPU
    the default, cuDSS, is not deterministic (two factorizations of one matrix differ by 2.9e-14 of the largest value,
    decision ``2026-11-29-gpu-direct-solver.md``), and the two analyses compared here would not be equal bit for bit
    for that reason alone."""
    calls = []
    original = structure_module.Structure._cell_matrices

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(structure_module.Structure, "_cell_matrices", counted)
    backend = "superlu" if preconditioner == "factorization" else None
    jax.clear_caches()
    result = dj.analysis.static_analysis(lifted_beam, preconditioner=preconditioner, backend=backend)
    assert calls == []
    energy_path(monkeypatch)
    energy = dj.analysis.static_analysis(lifted_beam, preconditioner=preconditioner, backend=backend)
    assert np.array_equal(np.asarray(result.displacement), np.asarray(energy.displacement))
    assert np.array_equal(np.asarray(result.reactions), np.asarray(energy.reactions))


# ------------------------------------------------------------------------------------------- the derivatives
@pytest.fixture(scope="module")
def short_beam():
    structure, tip = beam(n=2)
    return structure, tip, explicit_time(structure, 200)


def _fd(fun, x, step):
    return (float(fun(x + step)) - float(fun(x - step))) / (2.0 * step)


def test_the_gradients_through_central_differences(short_beam, monkeypatch):
    """The tip deflection after 200 steps of central differences of the beam of n = 2, its derivative in E and in nu by
    ``jax.grad`` through the cell matrices: against central finite differences (relative step 1e-6) to 1e-6 (measured
    3.8e-10 and 1.3e-10), ``jax.jvp`` (the forward mode, by the energy: `test_the_forward_mode_keeps_the_gradient_of_
    the_energy`) equal to ``jax.grad`` to 1e-10 (measured 1.4e-14 and 1.0e-13), and equal to the gradient by the
    energy to 1e-10 (measured 1.4e-14 and 1.0e-13)."""
    structure, tip, time = short_beam

    def deflection(key, derivatives="reverse"):
        return lambda x: explicit_tip(structure, tip, time, {key: x}, derivatives=derivatives).observed["tip"][-1]

    grads = {}
    for key, value in (("steel.E", STEEL["E"]), ("steel.nu", STEEL["nu"])):
        f = deflection(key)
        grad = float(jax.grad(f)(value))
        _, tangent = jax.jvp(deflection(key, "forward"), (jnp.float64(value),), (jnp.float64(1.0),))
        fd = _fd(f, value, 1e-6 * value)
        print(f"{key}: fd {abs(grad - fd) / abs(fd):.1e}, jvp {abs(grad - float(tangent)) / abs(grad):.1e}")
        assert abs(grad - fd) < 1e-6 * abs(fd)
        assert abs(grad - float(tangent)) < 1e-10 * abs(grad)
        grads[key] = grad
    energy_path(monkeypatch)
    for key, value in (("steel.E", STEEL["E"]), ("steel.nu", STEEL["nu"])):
        by_energy = float(jax.grad(deflection(key))(value))
        print(f"{key}: energy {abs(grads[key] - by_energy) / abs(by_energy):.1e}")
        assert abs(grads[key] - by_energy) < 1e-10 * abs(by_energy)


def test_the_forward_mode_keeps_the_gradient_of_the_energy(short_beam, monkeypatch):
    """``derivatives="forward"`` (central differences) and ``"both"`` (generalized-alpha) take no cell matrices
    (``Structure._cell_matrices`` not called at the tracing: their tangents would hold one K_e per direction through the
    loop, N + 1 copies under ``jax.jacfwd`` over N values, which no budget sees), ``"reverse"`` takes them; the
    tangent of ``jax.jvp`` in E is that of the energy (the budget 0) bit for bit."""
    structure, tip, time = short_beam
    calls = []
    original = structure_module.Structure._cell_matrices

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(structure_module.Structure, "_cell_matrices", counted)

    def tangent():
        def deflection(E):
            return explicit_tip(structure, tip, time, {"steel.E": E}, derivatives="forward").observed["tip"][-1]
        return jax.jvp(deflection, (jnp.float64(STEEL["E"]),), (jnp.float64(1.0),))[1]

    alpha = jnp.linspace(0.0, 5e-4, 6)
    for derivatives, expected in (("forward", 0), ("both", 0), ("reverse", 1)):
        calls.clear()
        jax.clear_caches()
        settings = dj.analysis.transient_settings(derivatives=derivatives)
        dj.analysis.transient_analysis(structure, None, {"time": alpha}, settings=settings)
        assert len(calls) == expected, derivatives
    jax.clear_caches()
    forward = tangent()
    energy_path(monkeypatch)
    assert np.array_equal(np.asarray(forward), np.asarray(tangent()))


def test_the_gradient_in_an_orthotropic_shear_modulus_and_in_a_thickness(monkeypatch):
    """Through 200 steps of central differences: the tip deflection of an orthotropic hex8 beam in G_xy, and that of
    a quad4 beam in plane stress in its thickness, by ``jax.grad`` through the cell matrices, against central finite
    differences (relative step 1e-6) to 1e-6 (measured 5.5e-8 and 2.4e-10) and against the gradient by the energy
    to 1e-10 (measured 3.4e-14 and 5.3e-15)."""
    mesh = box(8, 2, 2, 4.0, 1.0, 1.0)
    setup = Setup(mesh)
    setup.material("composite", law=ORTHO, rho=1500.0, **COMPOSITE)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", y=-1e5, z=-1e6, total=True)
    ortho = setup.build()
    plane_mesh = rectangle(16, 4, 4.0, 1.0)
    setup = Setup(plane_mesh)
    setup.material("steel", **STEEL)
    setup.elements("plate", formulation="plane_stress", thickness=0.1)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.force("tip", nodes="x1", y=-1e5, total=True)
    plate = setup.build()
    cases = [(ortho, int(mesh.node_sets["x1"][-1]), "composite.G_xy", COMPOSITE["G_xy"], 2),
             (plate, int(plane_mesh.node_sets["x1"][-1]), "plate.thickness", 0.1, 1)]
    found = []
    for structure, node, key, value, component in cases:
        time = explicit_time(structure, 200)
        settings = dj.analysis.transient_settings(scheme="central-difference")

        def f(x, structure=structure, node=node, key=key, time=time, component=component):
            return dj.analysis.transient_analysis(structure, {key: x}, {"time": time}, settings=settings).displacement[
                -1, node, component]

        grad = float(jax.grad(f)(value))
        fd = _fd(f, value, 1e-6 * value)
        print(f"{key}: fd {abs(grad - fd) / abs(fd):.1e}")
        assert abs(grad - fd) < 1e-6 * abs(fd)
        found.append((f, value, grad))
    energy_path(monkeypatch)
    for f, value, grad in found:
        by_energy = float(jax.grad(f)(value))
        print(f"energy {abs(grad - by_energy) / abs(by_energy):.1e}")
        assert abs(grad - by_energy) < 1e-10 * abs(by_energy)


def test_a_shape_derivative_through_the_cell_matrices(short_beam):
    """The tip deflection after 200 steps of central differences, its derivative along a smooth change of the shape of
    the beam (``with_nodes``: the height grown in proportion to x), by ``jax.grad`` through the cell matrices (their
    geometry follows the nodes), against central finite differences (step 1e-6 of the height) to 1e-6 (measured
    2.7e-9)."""
    structure, tip, time = short_beam
    nodes = jnp.asarray(structure.mesh.nodes)
    direction = jnp.zeros_like(nodes).at[:, 2].set(nodes[:, 0] * nodes[:, 2] / 4.0)

    def f(s):
        return explicit_tip(structure.with_nodes(nodes + s * direction), tip, time).observed["tip"][-1]

    tangent = jax.grad(f)(0.0)
    fd = _fd(f, 0.0, 1e-6)
    print(f"{abs(float(tangent) - fd) / abs(fd):.1e}")
    assert abs(float(tangent) - fd) < 1e-6 * abs(fd)


# ------------------------------------------------------------------------------------------- jax.vmap
def test_vmap_over_moduli_and_over_initial_velocities_equals_the_loop(short_beam):
    """``jax.vmap`` of central differences over 4 values of E and over 4 initial velocities equals the loop over the
    cases to 1e-13 of the largest deflection (measured 7.2e-16 and 5.7e-16; 4.5e-16 and 4.3e-16 with the unit K_e
    of task P12). Over the velocities the cell matrices are not mapped (``jax.vmap(..., out_axes=None)`` of
    ``_cell_matrices`` takes them all); over E, since task P12, their unit K_e is not mapped either (one for the
    batch), and E of each cell is (``out_axes=None`` refuses it): before P12 each case had its own K_e."""
    structure, tip, time = short_beam
    mesh = structure.mesh
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.initial_velocity("throw", nodes="x1", z=0.0)
    thrown = setup.build()
    n_cells = mesh.n_cells
    for s, key, values in ((structure, "steel.E", jnp.linspace(0.9, 1.1, 4) * STEEL["E"]),
                           (thrown, "throw.z", jnp.linspace(-1.0, 1.0, 4))):
        run = jax.jit(lambda v, s=s, key=key: explicit_tip(s, tip, time, {key: v}).observed["tip"])
        batched = np.asarray(jax.vmap(run)(values))
        loop = np.stack([np.asarray(run(v)) for v in values])
        gap = relative(batched, loop)
        print(f"{key}: {gap:.1e}")
        assert gap < 1e-13
        def cells(v, s=s, key=key):
            return s._cell_matrices(s._params({key: v}, "test"))

        if key == "steel.E":
            shared = jax.vmap(lambda v: cells(v)[0].matrix, out_axes=None)(values)
            assert shared.shape == (24, 24, n_cells)                                       # one, the cells last
            with pytest.raises(ValueError, match="out_axes"):
                jax.vmap(lambda v: cells(v)[0].scale, out_axes=None)(values)
            assert jax.vmap(lambda v: cells(v)[0].scale)(values).shape == (4, n_cells)
        else:
            assert jax.vmap(cells, out_axes=None)(values)[0].matrix.shape == (24, 24, n_cells)     # the cells last


# ------------------------------------------------------------------------------------------- the budget
def test_beyond_the_budget_the_energy_gives_the_same_result(short_beam, monkeypatch, caplog):
    """A structure whose cell matrices exceed the budget (``_CELL_MATRIX_BYTES`` lowered below its 32 x 4608 bytes)
    takes the gradient of the energy for every block, says so at INFO level once per analysis compiled, and gives the
    deflection of the cell matrices to 1e-12 (measured 1.8e-15); the count of the bytes of a hex20 model is 8 n_cells
    60^2."""
    structure, tip, time = short_beam
    cells = explicit_tip(structure, tip, time).observed["tip"]
    size = structure.n_cells * 4608
    assert structure._cell_matrix_bytes() == size
    monkeypatch.setattr(structure_module, "_CELL_MATRIX_BYTES", size - 1)
    jax.clear_caches()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.structure"):
        assert structure._cell_matrices(structure._params(None, "test")) == (None,)
        caplog.clear()
        energy = explicit_tip(structure, tip, time).observed["tip"]
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("cell matrices:")]
    assert said == [f"cell matrices: {size / 1e9:.3g} GB > {(size - 1) / 1e9:.3g} GB (_CELL_MATRIX_BYTES): the "
                    "internal forces by the strain energy"]
    gap = relative(cells, energy)
    print(f"budget: {gap:.1e}")
    assert gap < 1e-12
    quadratic = _solid(box(3, 2, 1, 0.3, 0.2, 0.1).with_degree(2))
    assert quadratic._cell_matrix_bytes() == 8 * 6 * 60 ** 2


def test_a_nonlinear_law_keeps_the_gradient_of_its_energy(monkeypatch):
    """A law of the test, isotropic plus E tr(eps)^4 (not quadratic: not in ``materials._LINEAR``), added to the laws
    of the setup: its blocks are not linear, have no cell matrix, and their internal forces are the gradient of their
    energy, bit for bit, not the tangent at zero times u (which differs by 0.99 of the force at this u)."""
    def quartic(eps, E, nu):
        return materials.isotropic_elastic(eps, E, nu) + E * jnp.trace(eps) ** 4

    monkeypatch.setitem(declarations._LAWS, "test_quartic", quartic)
    setup = Setup(box(2, 2, 2, 0.2, 0.2, 0.2))
    setup.material("m", law="test_quartic", **STEEL)
    structure = setup.build()
    assert structure.topology.linear == (False,)
    params = structure._params(None, "test")
    assert structure._cell_matrices(params) == (None,)
    u = 0.2 * jax.random.normal(jax.random.PRNGKey(1), (structure.dofmap.n_nodes, 3), jnp.float64)
    got = structure._internal_force(params, u, structure._cell_matrices(params))
    assert np.array_equal(np.asarray(got), np.asarray(jax.grad(structure._energy, argnums=1)(params, u)))
    K_e = structure._element_stiffness(params)[0]
    conn = structure.topology.connectivities[0]
    tangent = jnp.zeros_like(u).at[conn].add(jnp.einsum("cij,cj->ci", K_e, u[conn].reshape(8, -1)).reshape(8, 8, 3))
    print(f"{relative(tangent, got):.2f}")
    assert relative(tangent, got) > 0.1


@pytest.mark.parametrize("weighed", [False, True])
def test_a_linear_and_a_nonlinear_block_in_one_structure(monkeypatch, weighed):
    """Two blocks of one structure, steel on 6 cells (cell matrices) and the quartic law of the test on the other 6
    (the gradient of its energy alone: ``_energy(..., blocks=)``), with and without weights per cell (the stiffness
    term of the damping by region): the sum of the two parts is the gradient of the energy of the whole, to 1e-12 of
    the largest force (measured 1.4e-16, and 1.0e-16 weighed), and without cell matrices bit for bit."""
    def quartic(eps, E, nu):
        return materials.isotropic_elastic(eps, E, nu) + E * jnp.trace(eps) ** 4

    monkeypatch.setitem(declarations._LAWS, "test_quartic", quartic)
    mesh = jittered(box(3, 2, 2, 0.3, 0.2, 0.2), 0.02)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.assign("steel", cells=np.arange(6))
    setup.material("quartic", law="test_quartic", **STEEL)
    setup.assign("quartic", cells=np.arange(6, mesh.n_cells))
    structure = setup.build()
    assert structure.topology.linear == (True, False)
    params = structure._params(None, "test")
    cells = structure._cell_matrices(params)
    assert cells[0] is not None and cells[1] is None
    rng = np.random.default_rng(5)
    weights = [jnp.asarray(rng.uniform(0.5, 2.0, conn.shape[0])) for conn in structure.topology.connectivities] \
        if weighed else None
    u = 0.05 * jax.random.normal(jax.random.PRNGKey(2), (structure.dofmap.n_nodes, 3), jnp.float64)
    expected = jax.grad(structure._energy, argnums=1)(params, u, weights)
    gap = relative(structure._internal_force(params, u, cells, weights), expected)
    print(f"mixed, weighed {weighed}: {gap:.1e}")
    assert gap < 1e-12
    assert np.array_equal(np.asarray(structure._internal_force(params, u, None, weights)), np.asarray(expected))


def test_one_cell_matrix_per_block_and_analysis(monkeypatch, caplog):
    """The element stiffness of each block is computed once in a damped analysis by central differences (K, C, the
    bound of the stable step and the forces of the steps: three times before) and once in a static analysis (K and
    the internal forces), counted at the tracing of ``solid._stiffness_matrices``; the INFO messages off (they compute
    the stable step of their own, eagerly)."""
    calls = []
    original = solid._stiffness_matrices

    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(solid, "_stiffness_matrices", counted)
    caplog.set_level(logging.WARNING, logger="dyna_jax")
    structure, tip = beam(n=2, damping=True)
    jax.clear_caches()
    explicit_tip(structure, tip, jnp.linspace(0.0, 1e-4, 3))
    assert len(calls) == 1
    calls.clear()
    dj.analysis.static_analysis(structure)
    assert len(calls) == 1


def operators():
    """The operators of the analyses of a mixed model (hex8 and tet4, a damping on part of it) that this task must not
    change: K, the consistent and lumped M, C, the load with an imposed displacement, and the first 6 frequencies."""
    mesh = box(4, 2, 2, 0.4, 0.2, 0.2, tet_from_x=0.25)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.material("root", **STEEL, damping_mass=3.0, damping_stiffness=1e-6)
    setup.assign("root", np.arange(4))
    setup.assign("steel", np.arange(4, mesh.n_cells))
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("lift", nodes="x1", z=1e-4)
    structure = setup.build()
    params = structure._params(None, "test")
    K, M = structure.stiffness(), structure.mass()
    return {"K": np.asarray(K.values), "M": np.asarray(M.values),
            "lumped": np.asarray(structure.mass(lumped=True).values),
            "C": np.asarray(structure._damping(params).values), "load": np.asarray(structure.load()),
            "frequencies": np.asarray(dj.analysis.modal_analysis(K, M, 6).frequencies)}


def test_the_operators_are_those_of_main():
    """K, M (consistent and lumped), C, the load (with its lifting, now by `Structure._internal_force`) and the modal
    frequencies of a mixed hex8 and tet4 model, those of main before this task (``MAIN``, on the CPU): to 1e-14 of the
    largest value, 1e-10 for the frequencies (measured 0, bit for bit, on the machine that wrote the file; with the
    instructions AVX2 alone 1.5e-17 for K and 4.6e-16 for the frequencies)."""
    with jax.default_device(jax.devices("cpu")[0]):
        got = operators()
    main = np.load(MAIN)
    assert sorted(main.files) == sorted(got)
    for key, value in got.items():
        error = np.abs(value - main[key]).max() / np.abs(main[key]).max()
        print(f"{key}: {error:.1e}")
        assert error <= (1e-10 if key == "frequencies" else 1e-14), key


def test_the_case_internal_force_of_the_harness():
    """The case ``internal_force`` of ``bench/cases.py`` (the force of dyna_jax alone in the leapfrog by hand, the
    measure of this task) on the beam of n = 2, both paths: its oracle, the deflection of `HandLeapfrog` at the same
    steps, within its tolerance 1e-11 (measured 6.1e-16 by the energy, 2.4e-15 by the cell matrices). On the CPU in
    both modes of the tests."""
    name = "bench_cases"                                   # as tests/test_bench.py imports it, once
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "bench" / "cases.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    cases = sys.modules[name]
    with jax.default_device(jax.devices("cpu")[0]):
        for path in ("energy", "cells"):
            measured = cases.CASES["internal_force"].prepare(2, {"path": path}, "cpu")
            oracle = measured.oracle(jax.block_until_ready(measured.run()))
            print(f"{path}: {oracle['gap']:.1e}")
            assert oracle["gap"] <= oracle["tol"] == 1e-11


# ------------------------------------------------------------------------- the scale of a law (task P12)
#: The other parameters of every law of ``materials._SCALES``, for the guard of its homogeneity: a law added to the
#: registry needs its line here.
SCALE_VALUES = {materials.isotropic_elastic: {"nu": 0.3}}


def homogeneity_gap(law, name, others, hypothesis=None):
    """The largest |psi(eps; s) - s psi(eps; 1)| / |psi(eps; s)| of ``law`` (its plane-stress form with ``hypothesis``)
    in its parameter ``name``, the others ``others``, over 5 random strains (seed 0) and two scales."""
    density = materials.plane_stress(law) if hypothesis == "plane_stress" else law
    names = materials._parameters(law)
    rng = np.random.default_rng(0)
    worst = 0.0
    for scale in (210e9, 3.7):
        for _ in range(5):
            g = rng.normal(size=(3, 3)) * 1e-3
            eps = jnp.asarray(0.5 * (g + g.T))
            at = [lambda s, n=n: s if n == name else others[n] for n in names]
            psi = float(density(eps, *[f(scale) for f in at]))
            unit = scale * float(density(eps, *[f(1.0) for f in at]))
            worst = max(worst, abs(psi - unit) / abs(psi))
    return worst


@pytest.mark.parametrize("hypothesis", [None, "plane_stress"])
def test_the_energy_of_a_law_with_a_scale_is_proportional_to_it(hypothesis):
    """The guard of ``materials._SCALES``: for every law there, psi(eps; ..., E, ...) = E psi(eps; ..., 1, ...) at 5
    random strains (seed 0) and two values of E, in 3D and under plane stress (the condensed law), to 1e-15 relative
    (measured 2.5e-16 and 3.7e-16 for the isotropic law). A law put there by mistake fails it: the orthotropic law in
    Ex alone (its ratios of moduli enter K_e) is off by more than 0.1 (measured 1.2e11 and 1.7e11: Ex at 1 Pa beside
    moduli of GPa)."""
    assert set(materials._SCALES) == set(SCALE_VALUES)                  # a law added needs its values here
    for law, name in materials._SCALES.items():
        gap = homogeneity_gap(law, name, SCALE_VALUES[law], hypothesis)
        print(f"{law.__name__} in {name}, {hypothesis}: {gap:.1e}")
        assert gap < 1e-15
    wrong = homogeneity_gap(materials.orthotropic_elastic, "Ex", COMPOSITE, hypothesis)
    print(f"orthotropic in Ex, {hypothesis}: {wrong:.2g}")
    assert wrong > 0.1


@pytest.mark.parametrize("kind", KINDS)
def test_the_scaled_element_stiffness_is_that_of_the_law(kind):
    """``Structure._element_stiffness(params, scaled=True)`` (the analyses in time, task P12): a block of the isotropic
    law gives its K_e at E = 1 and E of each cell (``_Scaled``), whose E_c K_e(1) equals its K_e (that of K, without
    ``scaled``) to 1e-15 of the largest entry (measured 1.9e-16 to 5.7e-16), on every kind of block of the guard (E
    and nu per cell, plane stress with a thickness per cell, axisymmetry, mean dilatation, reduced integration); an
    orthotropic block gives its K_e, bit for bit. The cell matrices of `_cell_matrices` (the cells last) carry
    ``last``, and ``_whole`` refuses them (a block of 24 hex8 cells has n_cells = d n: the layout is never guessed)."""
    structure, _ = model(kind)
    params = structure._params(None, "test")
    whole = structure._element_stiffness(params)
    scaled = structure._element_stiffness(params, scaled=True)
    gaps = []
    for b, (law, K_e, entry) in enumerate(zip(structure.topology.laws, whole, scaled)):
        if law in materials._SCALES:
            assert isinstance(entry, structure_module._Scaled)
            E = structure._law_values(params)[b][structure.topology.parameters[b].index("E")]
            assert np.array_equal(np.asarray(entry.scale), np.asarray(E))
            gaps.append(relative(structure_module._whole(entry), K_e))
        else:
            assert np.array_equal(np.asarray(entry), np.asarray(K_e))
    print(f"{kind}: {max(gaps, default=0.0):.1e}")
    assert max(gaps, default=0.0) < 1e-15
    for entry in structure._cell_matrices(params):                   # the cells last: flagged, never assembled
        if isinstance(entry, structure_module._Scaled):
            assert entry.last
            with pytest.raises(ValueError, match="cells last"):
                structure_module._whole(entry)


def whole_path(monkeypatch):
    """Every analysis with its K_e whole from now on (``materials._SCALES`` emptied: the path before task P12), the
    compiled programs released."""
    monkeypatch.setattr(materials, "_SCALES", {})
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["beam", "damped", "bbar", "alpha"])
def test_the_unit_cell_matrices_against_the_whole_ones(kind, monkeypatch):
    """The beam of 1200 free dofs over 1000 steps of central differences, undamped, damped by two regions and in mean
    dilatation, and 50 steps of generalized-alpha damped by two regions: the unit K_e of task P12 (E_c (K_e(1) u_e), K,
    C and Irons' bound from them) against the K_e whole (``materials._SCALES`` emptied), the deflection (the
    displacements and the reactions in generalized-alpha) to 1e-12 of the largest (measured 9.6e-16, 3.7e-16,
    6.6e-16; 3.4e-16 and 9.5e-16), the same steps, and the stable step to 1e-14 (measured 1.2e-16 to 1.4e-16)."""
    structure, tip = beam(damping=kind in ("damped", "alpha"), bbar=kind == "bbar")
    params = structure._params(None, "test")
    if kind == "alpha":
        time = jnp.linspace(0.0, 5e-3, 51)
        unit = dj.analysis.transient_analysis(structure, None, {"time": time})
        whole_path(monkeypatch)
        whole = dj.analysis.transient_analysis(structure, None, {"time": time})
        gaps = relative(unit.displacement, whole.displacement), relative(unit.reactions, whole.reactions)
        print(f"{kind}: {gaps[0]:.1e} {gaps[1]:.1e}")
        assert max(gaps) < 1e-12
        return
    time = explicit_time(structure, 1000)
    step = float(_explicit._stable_step(structure, params, lumped=True))
    unit = explicit_tip(structure, tip, time)
    whole_path(monkeypatch)
    whole_step = float(_explicit._stable_step(structure, params, lumped=True))
    whole = explicit_tip(structure, tip, time)
    gap = relative(unit.observed["tip"], whole.observed["tip"])
    print(f"{kind}: {gap:.1e}, the stable step {abs(step - whole_step) / whole_step:.1e}")
    assert abs(step - whole_step) <= 1e-14 * whole_step
    assert np.asarray(unit.steps).tolist() == np.asarray(whole.steps).tolist()
    assert gap < 1e-12


def batched_shapes(fn, *args, primitives=("eigh", "tridiagonal")):
    """The shapes of the operands of the ``primitives`` in the jaxpr of ``fn(*args)``, sub-jaxprs included."""
    found = []

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name in primitives:
                found.append(tuple(eqn.invars[0].aval.shape))
            for value in eqn.params.values():
                for sub in value if isinstance(value, (tuple, list)) else (value,):
                    if isinstance(sub, jax.extend.core.ClosedJaxpr):
                        walk(sub.jaxpr)
                    elif isinstance(sub, jax.extend.core.Jaxpr):
                        walk(sub)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return found


def test_what_jax_batches_over_the_values_of_a_law(short_beam):
    """What ``jax.vmap`` maps, read from the values and the jaxpr: over E (4 cases), over E and rho together, the unit
    K_e of the cell matrices is one for the batch (``out_axes=None`` takes it) and the eigenvalues of Irons' bound are
    computed on [256, 24, 24] chunks of one case (the cells of the beam), not on [4, 256, 24, 24]; over nu the unit
    K_e is mapped (``out_axes=None`` refuses it: one per case, the fallback) and so are the eigenvalues. Two blocks,
    steel (isotropic) and a composite (orthotropic), under ``jax.vmap`` over the two moduli: the unit K_e of the steel
    is one, the K_e of the composite one per case."""
    structure, _, _ = short_beam
    n_cells = structure.n_cells

    def params(values):
        return structure._params(values, "test")

    E = jnp.linspace(0.9, 1.1, 4) * STEEL["E"]
    rho = jnp.linspace(0.9, 1.1, 4) * STEEL["rho"]
    nu = jnp.linspace(0.25, 0.35, 4)
    for name, values in (("E", lambda i: {"steel.E": E[i]}), ("E and rho", lambda i: {"steel.E": E[i],
                                                                                       "steel.rho": rho[i]})):
        def matrix(i, values=values):
            return structure._cell_matrices(params(values(i)))[0].matrix

        assert jax.vmap(matrix, out_axes=None)(jnp.arange(4)).shape == (24, 24, n_cells), name
        shapes = batched_shapes(jax.vmap(lambda i, values=values: _explicit._cells_square(
            structure, params(values(i)), lumped=True)), jnp.arange(4))
        assert shapes and all(shape == (n_cells, 24, 24) for shape in shapes), (name, shapes)
    with pytest.raises(ValueError, match="out_axes"):
        jax.vmap(lambda v: structure._cell_matrices(params({"steel.nu": v}))[0].matrix, out_axes=None)(nu)
    shapes = batched_shapes(jax.vmap(lambda v: _explicit._cells_square(structure, params({"steel.nu": v}),
                                                                       lumped=True)), nu)
    assert shapes and all(shape == (4, n_cells, 24, 24) for shape in shapes), shapes
    two, _ = model("two-laws")
    assert [isinstance(K_e, structure_module._Scaled) for K_e in two._cell_matrices(two._params(None, "test"))] == \
        [True, False]

    def blocks(x):
        return two._cell_matrices(two._params({"steel.E": x * STEEL["E"], "composite.Ex": x * COMPOSITE["Ex"]},
                                              "test"))

    x = jnp.linspace(0.9, 1.1, 4)
    assert jax.vmap(lambda x: blocks(x)[0].matrix, out_axes=None)(x).shape == (24, 24, 6)
    with pytest.raises(ValueError, match="out_axes"):
        jax.vmap(lambda x: blocks(x)[1], out_axes=None)(x)
    assert jax.vmap(lambda x: blocks(x)[1])(x).shape == (4, 24, 24, 6)


def field_beam(n=2):
    """The beam of n = 2 with E given cell by cell, from 0.8 to 1.2 times that of steel along its cells."""
    mesh = box(4 * n, n, n, 4.0, 1.0, 1.0)
    setup = Setup(mesh)
    setup.material("steel", E=np.linspace(0.8, 1.2, mesh.n_cells) * STEEL["E"], nu=STEEL["nu"], rho=STEEL["rho"])
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1e6, total=True)
    return setup.build()


@pytest.mark.parametrize("batch", ["E", "E with a floor", "E and rho", "nu", "a field of E", "E damped"])
def test_a_batch_over_the_values_of_a_law_equals_its_loop(short_beam, batch):
    """``jax.vmap`` of 200 steps of central differences over 8 cases, the tip at 10 instants: over E (0.8 to 1.2
    times that of steel; by default each case its steps, and with the floor of task P6, ``substeps`` the steps of the
    stiffest), over E and rho together, over nu (0.2 to 0.4: the unit K_e mapped, one per case), over a factor of a
    field of E given cell by cell, and over E with two dampings by region: equal to the loop over the cases, case by
    case, to 1e-12 of the largest deflection (measured 4.8e-16, 6.4e-16, 4.9e-16, 5.9e-16, 7.2e-16, 3.3e-16), the
    same steps (each case its own by default: 18 to 22 per interval over E, 16 to 28 over nu; 22 with the floor)."""
    structure, tip, time = short_beam
    x = jnp.linspace(0.8, 1.2, 8)
    settings = dj.analysis.transient_settings(scheme="central-difference")
    if batch == "E with a floor":
        k = int(explicit_tip(structure, tip, time, {"steel.E": 1.2 * STEEL["E"]}).steps.max())
        settings = dj.analysis.transient_settings(scheme="central-difference", substeps=k)
    if batch == "a field of E":
        structure = field_beam()
        field = jnp.asarray(structure.values["steel.E"])
    if batch == "E damped":
        structure, tip = beam(n=2, damping=True)
    values = {"E": lambda x: {"steel.E": x * STEEL["E"]}, "E with a floor": lambda x: {"steel.E": x * STEEL["E"]},
              "E and rho": lambda x: {"steel.E": x * STEEL["E"], "steel.rho": (2.0 - x) * STEEL["rho"]},
              "nu": lambda x: {"steel.nu": 0.3 + (x - 1.0) / 2.0}, "a field of E": lambda x: {"steel.E": x * field},
              "E damped": lambda x: {"root.E": x * STEEL["E"], "free.E": x * STEEL["E"]}}[batch]

    def run(x):
        result = dj.analysis.transient_analysis(structure, values(x), {"time": time}, settings=settings,
                                                observe={"tip": lambda r: r.displacement[tip, 2]})
        return result.observed["tip"], result.steps

    compiled = jax.jit(run)
    tips, steps = jax.jit(jax.vmap(run))(x)
    loop = [compiled(xi) for xi in x]
    gap = relative(tips, np.stack([np.asarray(o[0]) for o in loop]))
    print(f"{batch}: {gap:.1e}, steps {sorted(set(np.asarray(steps)[:, 1:].ravel().tolist()))}")
    assert gap < 1e-12
    np.testing.assert_array_equal(np.asarray(steps), np.stack([np.asarray(o[1]) for o in loop]))


@pytest.mark.slow
def test_the_derivatives_of_a_batch_over_e(short_beam, monkeypatch):
    """The tip after 200 steps of central differences in E (x = E / 210 GPa): ``jax.vmap(jax.grad(f))`` over 4 moduli
    equal to ``jax.grad(f)`` case by case to 1e-12 (measured 7.1e-15), and ``jax.grad(f)`` with the unit K_e equal to
    that with the K_e whole (``materials._SCALES`` emptied) to 1e-10 (measured 6.9e-15). The gradients in E and nu
    against central differences, ``jax.jvp`` and the energy: `test_the_gradients_through_central_differences` (the
    cell matrices there are those of task P12). 22 s on the CPU (three programs of ``jax.grad``)."""
    structure, tip, time = short_beam

    def f(x):
        return explicit_tip(structure, tip, time, {"steel.E": x * STEEL["E"]}).observed["tip"][-1] / 1e-6

    x = jnp.linspace(0.8, 1.2, 4)
    grad = jax.jit(jax.grad(f))
    batch = np.asarray(jax.jit(jax.vmap(jax.grad(f)))(x))
    loop = np.array([float(grad(xi)) for xi in x])
    gap = np.abs(batch - loop).max() / np.abs(loop).max()
    whole_path(monkeypatch)
    whole = np.array([float(g) for g in jax.vmap(jax.grad(f))(x)])
    to_whole = np.abs(loop - whole).max() / np.abs(whole).max()
    print(f"vmap against the loop {gap:.1e}, against the K_e whole {to_whole:.1e}")
    assert gap < 1e-12
    assert to_whole < 1e-10


# ------------------------------------------------------------------------------------------- GPU and size
@pytest.mark.gpu
def test_central_differences_on_the_gpu_equal_the_cpu():
    """The 1000 steps of central differences of the beam of 1200 free dofs by the cell matrices on the GPU (V100S, the
    einsum of the cells last) equal those of the CPU (the product and sum) to 1e-12 of the largest deflection
    (measured 6.2e-16). Times, the first call with its compilation, then the second (the GPU mode of the tests,
    XLA's deterministic operations): CPU 2.7 s and 0.39 s, GPU 6.0 s and 0.25 s."""
    from devices import gpu_equals_cpu

    structure, tip = beam()
    time = explicit_time(structure, 1000)
    settings = dj.analysis.transient_settings(scheme="central-difference")
    observe = {"tip": lambda r: r.displacement[tip, 2]}            # one function: compiled once

    def deflection(t):
        return dj.analysis.transient_analysis(structure, None, {"time": t}, settings=settings,
                                              observe=observe).observed["tip"]

    times = gpu_equals_cpu(deflection, time, rtol=1e-12)
    gap = relative(times["gpu"].result, times["cpu"].result)
    print(f"gpu against cpu: {gap:.1e}", {device: (round(t.first_s, 2), round(t.warm_s, 3))
                                          for device, t in times.items()})


@pytest.mark.gpu
def test_a_batch_over_e_on_the_gpu_equals_the_cpu():
    """``jax.vmap`` over 256 moduli (0.8 to 1.2 times that of steel) of 200 steps of central differences on the beam of
    1200 free dofs, with the floor of task P6 (``substeps`` the steps of the stiffest case: every case the same), one
    unit K_e for the batch (task P12): the tips of the GPU (the einsum of a shared K_e by the displacements of the
    batch) equal those of the CPU to 1e-9 (measured 8.9e-16, k = 22). Times printed, not asserted (the GPU mode of the
    tests, XLA's deterministic operations; the harness measures, ``explicit_batch``): the first call and the second,
    CPU 10.4 s and 7.26 s, GPU 5.7 s and 1.16 s."""
    from devices import gpu_equals_cpu

    structure, tip = beam()
    time = explicit_time(structure, 200)
    k = int(explicit_tip(structure, tip, time, {"steel.E": 1.2 * STEEL["E"]}).steps.max())
    settings = dj.analysis.transient_settings(scheme="central-difference", substeps=k)
    observe = {"tip": lambda r: r.displacement[tip, 2]}

    def one(E):
        return dj.analysis.transient_analysis(structure, {"steel.E": E}, {"time": time}, settings=settings,
                                              observe=observe).observed["tip"]

    batch = jax.jit(jax.vmap(one))
    times = gpu_equals_cpu(batch, jnp.linspace(0.8, 1.2, 256) * STEEL["E"], rtol=1e-9, atol=1e-12)
    gap = relative(times["gpu"].result, times["cpu"].result)
    print(f"gpu against cpu: {gap:.1e}, k = {k}", {device: (round(t.first_s, 2), round(t.warm_s, 3))
                                                  for device, t in times.items()})
    assert gap < 1e-9


@pytest.mark.slow
def test_a_large_beam_by_both_paths(monkeypatch):
    """The beam of n = 16 (55 488 free dofs, 16 384 hex8, 75 MB of cell matrices) over 1000 steps of central
    differences: the cell matrices against the energy, to 1e-11 of the largest deflection (measured 2.2e-16). Times on
    the CPU (socket 1, one BLAS thread, a load of 7 to 16; the first call, then the second): 12.8 s and 12.3 s by the
    cell matrices, 42.0 s and 41.9 s by the energy."""
    structure, tip = beam(n=16)
    time = explicit_time(structure, 1000)
    cells = explicit_tip(structure, tip, time).observed["tip"]
    energy_path(monkeypatch)
    energy = explicit_tip(structure, tip, time).observed["tip"]
    gap = relative(cells, energy)
    print(f"large: {gap:.1e}")
    assert gap < 1e-11
