"""The multigrid preconditioner: `linalg._multigrid` and ``preconditioner="multigrid"`` of the static and transient
analyses (decision ``docs/decisions/2026-11-28-multigrid-preconditioner.md``).

The references are independent of the multigrid: the rigid modes have no energy (analytic); the products written here
in dense NumPy (the Galerkin product, the prolongator); lineax's conjugate gradient alone and preconditioned by Jacobi
(the iterations); SciPy's direct solve and the factorization path of the analyses (the solutions); centred finite
differences (the derivatives); the loop over the cases (``jax.vmap``). The small models get a hierarchy of several
levels by a smaller `COARSEST` (the fixture ``coarse``): with the default one they would be factorized densely, a
single level.
"""
from functools import partial

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.sparse.linalg as spla

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import static
from dyna_jax.linalg import _multigrid
from helpers import STEEL, clamped_beam, pressed_block, relative_error

pytestmark = pytest.mark.usefixtures("on_the_cpu")
SPD = (lx.symmetric_tag, lx.positive_semidefinite_tag)
#: The steel of the cantilevers of the measures of Jacobi (decision 2026-11-26-time-integration.md): mm, N, t.
STEEL_MM = {"E": 210e3, "nu": 0.3, "rho": 7.85e-9}


@pytest.fixture
def coarse(monkeypatch):
    """A hierarchy of several levels on the small models: `COARSEST` = 40 (the cache of the hierarchies is keyed on
    it, so the default one is not reused)."""
    monkeypatch.setattr(_multigrid, "COARSEST", 40)


def console(nx, ny, nz, lx_=1000.0, ly=200.0, lz=200.0):
    """``(mesh, structure)``: a hex8 cantilever of steel (mm, N, t), clamped on x = 0, under its gravity along -z (the
    cantilevers of the measures of Jacobi: 40 x 8 x 8 cells for 9720 free dofs, 80 x 16 x 16 for 69 360)."""
    mesh = box(nx, ny, nz, lx_, ly, lz)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL_MM)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.gravity("weight", z=-9810.0)
    return mesh, setup.build()


def levels_of(structure, coarsest=None):
    """The hierarchy of K of ``structure`` (the analyses' `static._hierarchy`), on the CPU."""
    from dyna_jax.analysis.static import _hierarchy
    if coarsest is None:
        return _hierarchy(structure, "cpu")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_multigrid, "COARSEST", coarsest)
        return _hierarchy(structure, "cpu")


def free_part(structure, field):
    return np.asarray(field).reshape(-1)[structure.dofmap.free]


@partial(jax.jit, static_argnames="multigrid")
def _cg(K, levels, values, b, multigrid=True):
    """The CG of the analyses (`static._PreconditionedCG`: lineax's, its test in the max norm, its round-off floor;
    lineax's own test, component by component, never passes on a random right-hand side: decision of 26/11) on K at
    1e-10, preconditioned by the V-cycle or by Jacobi: (x, its iterations)."""
    shape = jax.ShapeDtypeStruct(b.shape, b.dtype)
    A = lx.FunctionLinearOperator(lambda x: K @ x, shape, tags=SPD)
    if multigrid:
        P = lx.FunctionLinearOperator(lambda r: _multigrid.cycle(levels, values, K, r), shape, tags=SPD)
    else:
        inverse = 1.0 / K.diagonal()
        P = lx.FunctionLinearOperator(lambda r: inverse * r, shape, tags=SPD)
    absolute = K.with_values(jnp.abs(K.values))
    magnitude = lx.FunctionLinearOperator(lambda z: absolute @ z, shape)
    solver = static._PreconditionedCG(1e-10, 0.0, 20 * b.shape[0], P, magnitude, throw=False)
    solution = lx.linear_solve(A, b, solver, throw=False)
    return solution.value, solution.stats["num_steps"]


def iterations(structure, levels):
    """The iterations of the CG with the V-cycle and with Jacobi, on a random right-hand side (fixed) and on the
    gravity: ``{(rhs, "multigrid" | "jacobi"): iterations}`` and ``{rhs: max |x_multigrid - x_jacobi| /
    max |x_jacobi|}`` (two solutions of independent preconditioners)."""
    K = structure.stiffness()
    values = jax.jit(lambda K: _multigrid.built(levels, K, "not definite"))(K)
    counts, gaps = {}, {}
    for name, b in (("random", jax.random.normal(jax.random.PRNGKey(0), (K.n,))),
                    ("gravity", jnp.asarray(structure.load()))):
        x = {}
        for kind in ("multigrid", "jacobi"):
            x[kind], count = _cg(K, levels, values, b, multigrid=kind == "multigrid")
            counts[name, kind] = int(count)
        gaps[name] = relative_error(x["multigrid"], x["jacobi"])
    return counts, gaps


# ------------------------------------------------------------------------------- 1. the near-null space
@pytest.mark.parametrize("model", ["hex8", "quad4 plane strain", "quad8 axisymmetric"])
def test_the_rigid_modes_have_no_energy(model):
    """The rigid modes of `rigid_modes` on a free structure (no support: every dof free): six in 3D, three in plane,
    one in axisymmetry (the translation along z), of full rank, and K B = 0: max |K B| <= 1e-9 max |K| max |B|
    (measured 1.4e-16, 2.9e-16 and 3.2e-16 of it)."""
    if model == "hex8":
        mesh, hypothesis, k = box(4, 2, 2), None, 6
    elif model == "quad4 plane strain":
        mesh, hypothesis, k = rectangle(6, 2, 0.6, 0.15), "plane_strain", 3
    else:
        mesh, hypothesis, k = rectangle(6, 2, 0.6, 0.15, origin=(0.2, 0.0)).with_degree(2), "axisymmetric", 1
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    if hypothesis is not None:
        setup.elements("plate", formulation=hypothesis)
    structure = setup.build()
    dofmap = structure.dofmap
    d = dofmap.dofs_per_node
    assert dofmap.n_free == dofmap.n_dofs
    node, component = dofmap.free // d, dofmap.free % d
    B = _multigrid.rigid_modes(np.asarray(mesh.nodes)[:, :d], node, component,
                               axisymmetric=hypothesis == "axisymmetric")
    K = structure.stiffness().to_scipy()
    assert B.shape == (dofmap.n_free, k) and np.linalg.matrix_rank(B) == k
    assert np.abs(K @ B).max() <= 1e-9 * abs(K).max() * np.abs(B).max()


# ------------------------------------------------------------------------------- 2. the aggregates
def test_the_aggregates_partition_the_nodes_and_the_tentative_prolongator_is_orthonormal():
    """On the cantilever 16 x 4 x 4 (1200 free dofs) with `COARSEST` = 50, at every level but the coarsest: every node
    is in one aggregate and every aggregate has a node; T^T T = I (1e-13; measured 1.6e-15); T B_c = B, the near-null
    space of the level reproduced by that of the next (1e-12 of max |B|; measured 2.8e-15)."""
    _, structure = console(16, 4, 4)
    levels = levels_of(structure, 50)
    assert len(levels.sizes) >= 3
    for level, n_c in zip(levels.host.levels, levels.sizes[1:]):
        aggregate = level.aggregate
        assert aggregate.min() == 0 and np.all(np.bincount(aggregate) > 0)
        assert aggregate.size == level.node.max() + 1
        T = level.T.toarray()
        assert T.shape[1] == n_c
        np.testing.assert_allclose(T.T @ T, np.eye(n_c), rtol=0, atol=1e-13)
        np.testing.assert_allclose(T @ level.coarse, level.modes, rtol=0, atol=1e-12 * np.abs(level.modes).max())


# ------------------------------------------------------------------------------- 3. the Galerkin product
def test_the_prolongator_and_the_galerkin_product_are_those_of_dense_numpy(coarse):
    """On `clamped_beam` (216 free dofs, two levels): rho_0 is 1.1 times the largest eigenvalue of D^-1 K (dense
    NumPy, 1e-12; measured 2.2e-16, the dense path of this size), P_0 = (I - 4 / (3 rho_0) D^-1 K) T_0 and A_1 =
    P_0^T K P_0 written here in dense NumPy (1e-12 of their largest entry; measured 2.8e-16 and 2.9e-16)."""
    _, structure = clamped_beam()
    levels = levels_of(structure)
    assert len(levels.sizes) == 2
    K = structure.stiffness()
    values = _multigrid.built(levels, K, "not definite")
    Kd = K.to_scipy().toarray()
    d = np.diag(Kd)
    lam = np.linalg.eigvalsh(Kd / np.sqrt(np.outer(d, d)))[-1]
    np.testing.assert_allclose(float(values.rho[0]), 1.1 * lam, rtol=1e-12)
    level = levels.host.levels[0]
    T = level.T.toarray()
    P = T - (4.0 / (3.0 * float(values.rho[0]))) * (Kd / d[:, None]) @ T
    rows, cols = level.P.indices, level.P.columns()
    got = np.zeros(level.P.shape)
    got[rows, cols] = np.asarray(values.prolongations[0])
    np.testing.assert_allclose(got, P, rtol=0, atol=1e-12 * np.abs(P).max())
    A1 = P.T @ Kd @ P
    rows, cols = level.A.indices, level.A.columns()
    coarse_matrix = np.zeros(level.A.shape)
    coarse_matrix[rows, cols] = np.asarray(values.matrices[0])
    np.testing.assert_allclose(coarse_matrix, A1, rtol=0, atol=1e-12 * np.abs(A1).max())


# ------------------------------------------------------------------------------- 4. the V-cycle
def test_the_v_cycle_is_symmetric_positive_definite_and_contracts():
    """On the cantilever 16 x 4 x 4 (1200 free dofs, `COARSEST` = 50, three levels): |x^T V y - y^T V x| <= 1e-12 |x|
    |V y| on 20 random pairs (measured 1.1e-16), x^T V x > 0; the convergence factor of the stationary iteration,
    rho(I - V K) estimated by 50 power iterations in the K norm, below 0.9 (measured 0.81 with three levels; 0.64
    with two; the 0.5 of the task needs a Chebyshev degree 3 to 6 on a bi-grid, slower: see the decision)."""
    _, structure = console(16, 4, 4)
    levels = levels_of(structure, 50)
    assert len(levels.sizes) >= 3
    K = structure.stiffness()
    values = _multigrid.built(levels, K, "not definite")
    V = jax.jit(lambda levels, values, K, r: _multigrid.cycle(levels, values, K, r))
    keys = jax.random.split(jax.random.PRNGKey(1), 40)
    for i in range(20):
        x, y = jax.random.normal(keys[2 * i], (K.n,)), jax.random.normal(keys[2 * i + 1], (K.n,))
        Vy, Vx = V(levels, values, K, y), V(levels, values, K, x)
        assert abs(float(x @ Vy - y @ Vx)) <= 1e-12 * float(jnp.linalg.norm(x) * jnp.linalg.norm(Vy))
        assert float(x @ Vx) > 0
    e = jax.random.normal(jax.random.PRNGKey(2), (K.n,))
    factor = 0.0
    for _ in range(50):
        new = e - V(levels, values, K, K @ e)
        factor = float(jnp.sqrt((new @ (K @ new)) / (e @ (K @ e))))
        e = new / jnp.sqrt(new @ (K @ new))
    assert factor < 0.9, factor


# ------------------------------------------------------------------------------- 5. the iterations
def test_the_multigrid_takes_five_times_fewer_iterations_than_jacobi():
    """The cantilever 40 x 8 x 8 (9720 free dofs, the default `COARSEST`: two levels of 9720 and 756 unknowns), the
    CG of the analyses at 1e-10 on a random right-hand side and on the gravity: measured 16 and 16 iterations with
    the V-cycle, 345 and 204 with Jacobi (decision of 26/11: 202 to 346), at least 5 times fewer; the two solutions
    within 1e-7 of each other (measured 4.7e-12 and 1.4e-12)."""
    _, structure = console(40, 8, 8)
    counts, gaps = iterations(structure, levels_of(structure))
    for rhs in ("random", "gravity"):
        assert 5 * counts[rhs, "multigrid"] <= counts[rhs, "jacobi"], counts
        assert gaps[rhs] < 1e-7, gaps


@pytest.mark.slow
def test_the_iterations_of_the_multigrid_hardly_grow_with_the_mesh():
    """The cantilevers 40 x 8 x 8 (9720 free dofs) and 80 x 16 x 16 (69 360, three levels): the iterations of the CG
    with the V-cycle grow by at most 1.6 times (measured 16 to 17), and stay 5 times fewer than Jacobi's (measured 17
    against 681 and 416 at 69 360); the solutions within 1e-7 of Jacobi's."""
    _, small = console(40, 8, 8)
    _, large = console(80, 16, 16)
    (a, _), (b, gaps) = iterations(small, levels_of(small)), iterations(large, levels_of(large))
    for rhs in ("random", "gravity"):
        assert b[rhs, "multigrid"] <= 1.6 * a[rhs, "multigrid"], (a, b)
        assert 5 * b[rhs, "multigrid"] <= b[rhs, "jacobi"], b
        assert gaps[rhs] < 1e-7, gaps
    jax.clear_caches()


# ------------------------------------------------------------------------------- 6. the solutions
def slender():
    """A hex8 cantilever of slenderness 32, ``box(64, 2, 2, 3.2, 0.1, 0.1)`` of steel, under its tip load."""
    mesh = box(64, 2, 2, 3.2, 0.1, 0.1)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    return mesh, setup.build()


@pytest.mark.parametrize("model", ["clamped_beam", "slender"])
def test_the_static_solution_is_scipy_s(coarse, model):
    """`static_analysis` with ``preconditioner="multigrid"`` against SciPy's ``spsolve`` (1e-8 relative; measured
    7.2e-14 on `clamped_beam`, 2 levels, and 1.3e-10 on the slender cantilever, slenderness 32, 1728 free dofs, 4
    levels with `COARSEST` = 40)."""
    _, structure = clamped_beam() if model == "clamped_beam" else slender()
    K, f = structure.stiffness().to_scipy().tocsc(), np.asarray(structure.load())
    reference = spla.spsolve(K, f)
    result = dj.analysis.static_analysis(structure, preconditioner="multigrid")
    assert relative_error(free_part(structure, result.displacement), reference) < 1e-8


def test_the_derivatives_go_through_the_linear_equation(coarse):
    """d u_tip / dE by ``jax.grad`` through the multigrid path (the hierarchy built on stop_gradient values): against
    centred finite differences (step 1e-6 relative, 1e-6; measured 4.0e-8), against the factorization path (1e-8;
    measured 2.8e-13), and ``jax.jvp`` equal to it (1e-12; measured 3.2e-13)."""
    mesh, structure = clamped_beam()
    tip = mesh.node_sets["x1"][0]

    def deflection(E, preconditioner="multigrid"):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner=preconditioner).displacement[
            tip, 2]

    E = STEEL["E"]
    grad = float(jax.grad(deflection)(E))
    h = 1e-6 * E
    fd = (float(deflection(E + h)) - float(deflection(E - h))) / (2 * h)
    assert abs(grad - fd) <= 1e-6 * abs(fd)
    factorized = float(jax.grad(lambda E: deflection(E, "factorization"))(E))
    assert abs(grad - factorized) <= 1e-8 * abs(factorized)
    tangent = float(jax.jvp(deflection, (E,), (1.0,))[1])
    assert abs(tangent - grad) <= 1e-12 * abs(grad)


def test_vmap_is_the_loop_and_a_path_builds_once(coarse):
    """``jax.vmap`` over three moduli equals the loop (1e-12; measured 1.2e-13: each case's hierarchy is that of its
    loop, built in one host callback); a load path of 3 increments builds the hierarchy once (the private counter of
    the callback), and equals the factorization path (1e-8; measured 3.1e-13)."""
    mesh, structure = clamped_beam()
    E = jnp.array([0.8, 1.0, 1.3]) * STEEL["E"]

    def solve(E):
        return dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner="multigrid").displacement

    before = _multigrid._BUILDS[0]
    batched = jax.vmap(solve)(E)
    assert _multigrid._BUILDS[0] == before + 1
    for i in range(3):
        np.testing.assert_allclose(batched[i], solve(E[i]), rtol=0, atol=1e-12 * float(jnp.abs(batched[i]).max()))
    t = jnp.array([0.3, 0.7, 1.0])
    before = _multigrid._BUILDS[0]
    path = dj.analysis.static_analysis(structure, None, {"tip.z": -1000.0 * t}, preconditioner="multigrid")
    assert _multigrid._BUILDS[0] == before + 1
    reference = dj.analysis.static_analysis(structure, None, {"tip.z": -1000.0 * t}, preconditioner="factorization")
    assert relative_error(path.displacement, reference.displacement) < 1e-8


# ------------------------------------------------------------------------------- 7. the contact
@pytest.mark.parametrize("friction", [None, 10.0])
def test_the_contact_equals_the_factorization(coarse, friction):
    """The pressed block in hex8 (`pressed_block`, penalty; with friction 10, BiCGStab with the V-cycle as its
    preconditioner; two levels of 120 and 24 unknowns): the displacements and the contact forces equal those of the
    factorization path (1e-8; measured 6.0e-12 and 4.3e-12 without friction, 5.3e-12 and 2.0e-11 with)."""
    _, structure, _ = pressed_block("hex8", friction)
    by_mg = dj.analysis.static_analysis(structure, preconditioner="multigrid")
    by_lu = dj.analysis.static_analysis(structure, preconditioner="factorization")
    assert relative_error(by_mg.displacement, by_lu.displacement) < 1e-8
    assert relative_error(by_mg.contact.force, by_lu.contact.force) < 1e-8


# ------------------------------------------------------------------------------- 8. the transient
def test_the_implicit_steps_equal_the_factorization(coarse):
    """20 steps of generalized-alpha on `clamped_beam` under its tip load: ``preconditioner="multigrid"`` against
    ``"factorization"`` (1e-8 of the largest displacement; measured 8.1e-12); with a fixed step, one construction
    (the private counter of the callback), also under ``jax.vmap`` over three moduli (each case its hierarchy, one
    host call), whose cases equal their loop (1e-12; measured 8.6e-15)."""
    _, structure = clamped_beam()
    t = {"time": jnp.linspace(0.0, 2e-3, 21)}

    def history(E, preconditioner="multigrid"):
        settings = dj.analysis.transient_settings(preconditioner=preconditioner)
        return dj.analysis.transient_analysis(structure, {"steel.E": E}, t, settings=settings).displacement

    E = jnp.float64(STEEL["E"])
    before = _multigrid._BUILDS[0]
    by_mg = history(E)
    assert _multigrid._BUILDS[0] == before + 1
    assert relative_error(by_mg, history(E, "factorization")) < 1e-8
    moduli = jnp.array([0.8, 1.0, 1.3]) * STEEL["E"]
    before = _multigrid._BUILDS[0]
    batched = jax.vmap(history)(moduli)
    assert _multigrid._BUILDS[0] == before + 1
    for i in range(3):
        np.testing.assert_allclose(batched[i], history(moduli[i]), rtol=0,
                                   atol=1e-12 * float(jnp.abs(batched[i]).max()))


@pytest.mark.slow
def test_the_implicit_steps_with_contact_equal_the_factorization(coarse):
    """10 steps of generalized-alpha on the pressed block in hex8 (`pressed_block`'s with a mass, rho = 1.2e-9: mm, N,
    t, s; penalty, the press ramped): ``"multigrid"`` (the
    V-cycle of the step matrix preconditions the equilibrium of each step) against ``"factorization"`` (1e-7 of the
    largest displacement; measured 1.3e-12). 18 s under a load of 36: slow (the rule of T13.4, over 15 s)."""
    mesh = box(4, 3, 2, 1.0, 0.6, 0.4)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1.2e-9)
    setup.displacement("press", nodes="z1", x=0.0, y=0.0, z=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor")
    structure = setup.build()
    path = {"time": jnp.linspace(0.0, 1e-3, 11), "press.z": -1e-3 * jnp.linspace(0.0, 1.0, 11)}

    def history(preconditioner):
        settings = dj.analysis.transient_settings(preconditioner=preconditioner)
        return dj.analysis.transient_analysis(structure, None, path, settings=settings).displacement

    assert relative_error(history("multigrid"), history("factorization")) < 1e-7


def test_the_explicit_schemes_refuse_the_multigrid():
    with pytest.raises(ValueError, match="scheme='central-difference' solves none"):
        dj.analysis.transient_settings(scheme="central-difference", preconditioner="multigrid")


# ------------------------------------------------------------------------------- 10. the refusals
def test_the_refusals():
    """``backend=`` with ``"multigrid"`` (static and transient), ``"multigrid"`` with a contact of method
    ``"lagrange"``, and a structure that its displacements do not hold (``box(2, 1, 1)`` without support: the
    coarsest matrix, here K itself, is not positive definite), raised at run time."""
    _, structure = clamped_beam()
    with pytest.raises(ValueError, match=r"^static_analysis: backend is the solver of the factorization: it has no "
                                         r"use with preconditioner='multigrid'; give no backend, or "
                                         r"preconditioner='factorization'$"):
        dj.analysis.static_analysis(structure, preconditioner="multigrid", backend="superlu")
    with pytest.raises(ValueError, match="^transient_settings: backend is the solver of the factorization: it has no "
                                         "use with preconditioner='multigrid'$"):
        dj.analysis.transient_settings(preconditioner="multigrid", backend="superlu")
    _, lagrange, _ = pressed_block("hex8", method="lagrange")
    with pytest.raises(ValueError, match="^static_analysis: the contact 'touch' is of method 'lagrange': "
                                         "preconditioner='multigrid' is refused"):
        dj.analysis.static_analysis(lagrange, preconditioner="multigrid")
    setup = dj.model.Setup(box(2, 1, 1))
    setup.material("steel", **STEEL)
    setup.force("pull", nodes="x1", x=1.0)
    unheld = setup.build()
    with pytest.raises(Exception, match="the coarsest matrix of the multigrid is not positive definite: is the "
                                        r"structure held by its displacements\?"):
        np.asarray(dj.analysis.static_analysis(unheld, preconditioner="multigrid").displacement)


def test_an_unheld_structure_raises_with_several_levels(coarse):
    """The same refusal when the coarsest is a coarse level: the free `clamped_beam` (252 dofs, two levels), its six
    rigid modes in the coarse space exactly."""
    mesh = box(6, 2, 3, 0.6, 0.1, 0.15)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    unheld = setup.build()
    assert len(levels_of(unheld, 40).sizes) == 2
    with pytest.raises(Exception, match="the coarsest matrix of the multigrid is not positive definite"):
        np.asarray(dj.analysis.static_analysis(unheld, preconditioner="multigrid").displacement)


def test_a_coarsest_level_too_large_for_its_dense_factorization_is_refused(monkeypatch):
    """A hierarchy that stops coarsening above `COARSEST_MAX` (here `MAX_LEVELS` = 1 on the cantilever of 9720 free
    dofs: its single level is K itself) is refused before any compilation, in both analyses, rather than a dense
    factorization of 9720 x 9720 on the device."""
    monkeypatch.setattr(_multigrid, "MAX_LEVELS", 1)
    _, structure = console(40, 8, 8)
    with pytest.raises(ValueError, match=r"^static_analysis: the multigrid of this model stops coarsening at 9720 "
                                         r"unknowns \(its levels \[9720\]\), more than 6000 for the dense "
                                         r"factorization of its coarsest level; take preconditioner='jacobi' or "
                                         r"'factorization'$"):
        dj.analysis.static_analysis(structure, preconditioner="multigrid")
    settings = dj.analysis.transient_settings(preconditioner="multigrid")
    with pytest.raises(ValueError, match="^transient_analysis: the multigrid of this model stops coarsening"):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1e-3, 3)}, settings=settings)


# ------------------------------------------------------------------------------- 11. plane and axisymmetry
@pytest.mark.parametrize("hypothesis", ["plane_strain", "axisymmetric"])
def test_planar_models_equal_the_factorization(coarse, hypothesis):
    """A cantilever in quad4 under plane strain (20 x 4 cells) and a cylinder in quad8 in axisymmetry (r from 0.2 to
    0.5, 6 x 12 cells, its base held along z, a pressure-like pull on its top): the multigrid (three rigid modes in
    plane, the translation along z in axisymmetry; levels of 200, 42 and 9, and of 493 and 15 unknowns) against the
    factorization (1e-8; measured 9.0e-14 and 2.8e-13)."""
    if hypothesis == "plane_strain":
        mesh = rectangle(20, 4, 1.0, 0.2)
        setup = dj.model.Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("plate", formulation=hypothesis)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
        setup.force("tip", nodes="x1", y=-1000.0, total=True)
    else:
        mesh = rectangle(6, 12, 0.3, 1.2, origin=(0.2, 0.0)).with_degree(2)
        setup = dj.model.Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("plate", formulation=hypothesis)
        setup.displacement("base", nodes="y0", y=0.0)
        setup.force("top", nodes="y1", y=1000.0, total=True)
    structure = setup.build()
    by_mg = dj.analysis.static_analysis(structure, preconditioner="multigrid")
    by_lu = dj.analysis.static_analysis(structure, preconditioner="factorization")
    assert len(levels_of(structure, 40).sizes) >= 2
    assert relative_error(by_mg.displacement, by_lu.displacement) < 1e-8


# ------------------------------------------------------------------------------- 9. the GPU
@pytest.mark.gpu
def test_on_the_gpu_the_multigrid_equals_the_factorization_on_the_cpu():
    """The cantilever 40 x 8 x 8 (9720 free dofs, two levels): `static_analysis` with ``"multigrid"`` on the GPU (its
    result a JAX array on the GPU) against the factorization on the CPU (1e-8; measured 3.8e-13), and the multigrid
    equal on both devices (`gpu_equals_cpu`, 1e-8); 20 steps of 5 ms of generalized-alpha likewise (1e-8; measured
    4.3e-10: the CG of each step at 1e-10).
    Times in the decision (``docs/decisions/2026-11-28-multigrid-preconditioner.md``)."""
    from devices import gpu_equals_cpu, run_on
    _, structure = console(40, 8, 8)

    def static(preconditioner):
        return dj.analysis.static_analysis(structure, preconditioner=preconditioner).displacement

    reference = run_on("cpu", static, "factorization").result
    on_gpu = run_on("gpu", static, "multigrid").result
    assert {d.platform for d in on_gpu.devices()} == {"gpu"}
    assert relative_error(on_gpu, reference) < 1e-8
    gpu_equals_cpu(static, "multigrid", rtol=0, atol=1e-8 * float(jnp.abs(reference).max()))

    path = {"time": jnp.linspace(0.0, 0.1, 21)}                  # 20 steps of 5 ms, about 1000 critical steps

    def transient(preconditioner):
        settings = dj.analysis.transient_settings(preconditioner=preconditioner)
        return dj.analysis.transient_analysis(structure, None, path, settings=settings).displacement

    reference = run_on("cpu", transient, "factorization").result
    on_gpu = run_on("gpu", transient, "multigrid").result
    assert relative_error(on_gpu, reference) < 1e-8
    jax.clear_caches()


def test_the_near_null_space_of_axisymmetry_takes_the_radial_translation():
    """A cylinder in quad8 in axisymmetry (r from 0.2 to 0.5, 10 x 40 cells, 2581 free dofs, its base held along z,
    a pull on its top), the CG of the analyses on its load: with the near-null space of the hierarchy
    (`near_null_space`: the translations along z and r) measured 45 iterations, with the rigid mode alone (the
    translation along z) 123, Jacobi 621 (on 30 x 120 cells, 22 141 free dofs: 47, 345 and 1853). The radial
    translation is no rigid mode: its energy is that of the hoop strain, so `rigid_modes` leaves it out."""
    mesh = rectangle(10, 40, 0.3, 1.2, origin=(0.2, 0.0)).with_degree(2)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("plate", formulation="axisymmetric")
    setup.displacement("base", nodes="y0", y=0.0)
    setup.force("top", nodes="y1", y=1000.0, total=True)
    structure = setup.build()
    dofmap = structure.dofmap
    node, component = dofmap.free // 2, dofmap.free % 2
    points = np.asarray(mesh.nodes)[:, :2]
    near = _multigrid.near_null_space(points, node, component, axisymmetric=True)
    rigid = _multigrid.rigid_modes(points, node, component, axisymmetric=True)
    assert near.shape[1] == 2 and rigid.shape[1] == 1
    K, b = structure.stiffness(), jnp.asarray(structure.load())
    counts = {}
    for name, B in (("near", near), ("rigid", rigid)):
        levels = _multigrid.hierarchy(K.pattern.csc, lambda B=B: (node, B), key=("test", name), platform="cpu")
        values = _multigrid.built(levels, K, "not definite")
        counts[name] = int(_cg(K, levels, values, b)[1])
    counts["jacobi"] = int(_cg(K, levels, values, b, multigrid=False)[1])
    assert counts["near"] <= 60 and 2 * counts["near"] <= counts["rigid"] and 5 * counts["near"] <= counts["jacobi"], \
        counts


# ------------------------------------------------------------------------------- 12. several traces of one structure
def static_multigrid(structure, E, **options):
    """The displacement of `static_analysis` of ``structure`` with the multigrid, its modulus ``E``."""
    return dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner="multigrid", **options).displacement


def counted_builds(monkeypatch) -> list:
    """The constructions of the host part of a hierarchy (`_multigrid._host_hierarchy`), counted in ``[n]``
    (`_multigrid._BUILDS` counts the values, once per analysis)."""
    count, build = [0], _multigrid._host_hierarchy

    def counted(*args):
        count[0] += 1
        return build(*args)

    monkeypatch.setattr(_multigrid, "_host_hierarchy", counted)
    return count


def assert_concrete(levels, platform):
    """The index arrays of ``levels`` (several levels: some) are concrete (no tracer of the trace that made them),
    uncommitted (they follow the inputs) and on ``platform``."""
    leaves = jax.tree_util.tree_leaves(levels)
    assert leaves
    for leaf in leaves:
        assert not isinstance(leaf, jax.core.Tracer)
        assert not leaf.committed
        assert {d.platform for d in leaf.devices()} == {platform}


def test_the_hierarchy_made_under_a_jit_serves_every_later_trace(coarse, monkeypatch):
    """`static_analysis` with ``"multigrid"`` on `clamped_beam` (levels of 216 and 24 unknowns), its hierarchy made
    under a `jax.jit` of the caller, then traced again on the same structure: by a second `jax.jit` with
    ``tol=1e-12`` (1e-10 of the first, the tolerance of the first solve; measured 1.1e-13), without `jax.jit`, and by
    a third `jax.jit` with the first tolerance (1e-12; measured 0.0 for both, to the bit). Before task P10 (main
    ac28200) the second trace raised UnexpectedTracerError: the index arrays of the hierarchy, kept with the
    structure, were tracers of the first trace. The host part and its arrays are made once (`_host_hierarchy` once,
    the same `Levels` at every call); the arrays are concrete and uncommitted. The four calls: 4 s on the CPU."""
    built = counted_builds(monkeypatch)
    _, structure = clamped_beam()                                 # a new pattern: no hierarchy yet
    E = jnp.float64(STEEL["E"])
    first = jax.jit(lambda structure, E: static_multigrid(structure, E))(structure, E)
    levels = levels_of(structure)
    assert levels.sizes == (216, 24)
    again = jax.jit(lambda structure, E: static_multigrid(structure, E, tol=1e-12))(structure, E)
    eager = static_multigrid(structure, E)
    third = jax.jit(lambda structure, E: static_multigrid(structure, E))(structure, E)
    assert relative_error(again, first) < 1e-10                   # a CG at 1e-12 against one at 1e-10
    assert relative_error(eager, first) < 1e-12
    assert relative_error(third, first) < 1e-12
    assert built[0] == 1
    assert levels_of(structure) is levels
    assert_concrete(levels, "cpu")


def test_the_hierarchy_made_without_jit_serves_under_jit(coarse, monkeypatch):
    """The reverse order: the hierarchy of `clamped_beam` made by a call without `jax.jit`, then the same analysis
    under `jax.jit` (1e-12; measured 0.0, to the bit), one construction of the host part (this order passed before
    P10 too)."""
    built = counted_builds(monkeypatch)
    _, structure = clamped_beam()
    E = jnp.float64(STEEL["E"])
    eager = static_multigrid(structure, E)
    jitted = jax.jit(lambda structure, E: static_multigrid(structure, E))(structure, E)
    assert relative_error(jitted, eager) < 1e-12
    assert built[0] == 1
    assert_concrete(levels_of(structure), "cpu")


def test_the_transient_traced_again_on_one_structure(coarse, monkeypatch):
    """5 steps of 0.2 ms of generalized-alpha with ``preconditioner="multigrid"`` on `clamped_beam`, the hierarchy
    made under a `jax.jit`: a second `jax.jit` and a call without equal the first (1e-12; measured 0.0, to the bit);
    before P10 the second trace raised UnexpectedTracerError. One construction of the host part."""
    built = counted_builds(monkeypatch)
    _, structure = clamped_beam()
    E = jnp.float64(STEEL["E"])
    t = {"time": jnp.linspace(0.0, 1e-3, 6)}
    settings = dj.analysis.transient_settings(preconditioner="multigrid")

    def history(structure, E):
        return dj.analysis.transient_analysis(structure, {"steel.E": E}, t, settings=settings).displacement

    first = jax.jit(lambda structure, E: history(structure, E))(structure, E)
    again = jax.jit(lambda structure, E: history(structure, E))(structure, E)
    eager = history(structure, E)
    assert relative_error(again, first) < 1e-12
    assert relative_error(eager, first) < 1e-12
    assert built[0] == 1
    assert_concrete(levels_of(structure), "cpu")


def test_a_design_of_experiments_runs_with_the_multigrid(coarse, monkeypatch):
    """`dj.doe.run` traces its model twice (`jax.eval_shape` for the sizes, then `jax.jit` of its `jax.vmap`): on main
    ac28200 a single run of a model with a multigrid of two levels raised (TypeError, "Computation compiled for 20
    inputs but called with 1"). Three moduli on `clamped_beam`, run twice on the same structure: each point equals
    its static analysis without `jax.jit` (1e-12 of the largest; measured 2.7e-13), the second run the first (0.0);
    one construction of the host part, its arrays concrete and uncommitted."""
    built = counted_builds(monkeypatch)
    _, structure = clamped_beam()

    def model(sample):
        return {"tip": static_multigrid(structure, sample["E"])[..., 2].min()}

    moduli = np.array([0.8, 1.0, 1.3]) * STEEL["E"]
    first = dj.doe.run(model, {"E": moduli}, batch_size=3).outputs["tip"]
    second = dj.doe.run(model, {"E": moduli}, batch_size=3).outputs["tip"]
    loop = np.array([float(static_multigrid(structure, E)[..., 2].min()) for E in moduli])
    assert relative_error(first, loop) < 1e-12
    np.testing.assert_array_equal(second, first)
    assert built[0] == 1
    assert_concrete(levels_of(structure), "cpu")


@pytest.mark.gpu
def test_on_the_gpu_the_hierarchy_made_under_a_jit_serves_every_later_trace(coarse, monkeypatch):
    """The first test of this section on the GPU: the hierarchy of `clamped_beam` made under a `jax.jit`, then a
    second `jax.jit` with ``tol=1e-12`` (1e-10, the tolerance of the first; measured 1.5e-13) and a call without
    `jax.jit` (1e-12; measured 1.1e-13) equal the first, which equals the CPU (1e-8; measured 1.1e-13); one
    construction of the host part; the index arrays concrete, uncommitted, on the GPU. On the V100S 53 s cold (its
    compilations), 6.5 s with the compilation cache of the tests warm."""
    from devices import run_on
    from dyna_jax.analysis.static import _hierarchy
    built = counted_builds(monkeypatch)
    _, structure = clamped_beam()
    E = jnp.float64(STEEL["E"])
    try:
        with jax.default_device(jax.devices("gpu")[0]):
            first = jax.jit(lambda structure, E: static_multigrid(structure, E))(structure, E)
            again = jax.jit(lambda structure, E: static_multigrid(structure, E, tol=1e-12))(structure, E)
            eager = static_multigrid(structure, E)
        assert {d.platform for d in first.devices()} == {"gpu"}
        assert relative_error(again, first) < 1e-10
        assert relative_error(eager, first) < 1e-12
        assert_concrete(_hierarchy(structure, "gpu"), "gpu")
        on_cpu = run_on("cpu", jax.jit(lambda structure, E: static_multigrid(structure, E)), structure, E).result
        assert relative_error(first, on_cpu) < 1e-8
        assert built[0] == 1
    finally:
        jax.clear_caches()                                     # its GPU programs freed, the test passed or not
