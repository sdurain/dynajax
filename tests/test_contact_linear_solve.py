"""The exact linear solves of the equilibrium with contact on the contact dofs (task T01.7, decision
``docs/decisions/2026-11-29-contact-linear-solve.md``): `analysis.static._ContactSolve`, Woodbury's identity on the
contact dofs with the tangent of the contact read on the operator of each solve (the factorization's path), and the
block Jacobi (the GPU path ``"jacobi"``).

The references are independent of the solver: dense NumPy solves of B + E H E^T (H random, not symmetric, singular),
P J = I on the tangents of the library at a point with stuck, sliding and open pairs, the oracle's dense
generalized-alpha (``oracle/transient_contact_2d.py``, its own Woodbury), and the solves of the preconditioner alone
(the path of before the task, which the budgets still take: `static.WOODBURY_DOFS` set to 0), the same trajectories.
The host solves are counted by wrapping ``linalg.factorization._solve_host`` (a new structure and
``jax.clear_caches`` before each trace: the callback is bound at the trace).

The module runs on the CPU, also in the GPU mode of the tests, but for its test marked ``gpu`` (the block Jacobi of the
GPU against Woodbury's on the CPU).
"""
import time
from functools import partial

import diffrax as dfx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import pytest

import dyna_jax as dj
import transient_contact_2d as tc
from devices import run_on
from dyna_jax.analysis import static
from dyna_jax.linalg import factorization
from dyna_jax.model import contact as model_contact
from test_contact_friction import planar_block
from test_transient_contact import STEP, block, lumped, sliding_block

pytestmark = pytest.mark.usefixtures("on_the_cpu")


@pytest.fixture
def counted(monkeypatch):
    """The host solves (right-hand sides) since the last ``calls.clear()``: ``linalg.factorization._solve_host``
    wrapped; the compiled programs released first (a host callback is bound at the trace)."""
    jax.clear_caches()
    calls = []
    solve = factorization._solve_host

    def counting(trans, handles, b):
        calls.append(int(np.prod(np.shape(b)[:-1])))
        return solve(trans, handles, b)

    monkeypatch.setattr(factorization, "_solve_host", counting)
    yield calls
    jax.clear_caches()


# ------------------------------------------------------------------------------------ the solver against NumPy
N, M = 40, 8


def dense_case(seed=0):
    """B [N, N] symmetric positive definite, E [M] contact dofs, b [N]: random (NumPy)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N))
    B = A @ A.T / N + np.eye(N)
    E = np.sort(rng.choice(N, M, replace=False))
    return rng, B, E, rng.normal(size=N)


def dense_solver(B, E, H, *, scale=2.5, block=False, symmetric=False, throw=True, outside=0.0):
    """``(operator, solver)``: the operator scale (B + E H E^T) (plus ``outside`` times a coupling of two dofs out of E:
    a Jacobian that is not B + E H E^T, which the solver cannot invert exactly) and `static._ContactSolve` on it,
    built by `static._exact_solver` with B^-1 (Woodbury) or the inverse diagonal of B (``block``) by a dense solve,
    every contact dof probed alone (no structure: no pairs to colour them)."""
    J = B.copy()
    J[np.ix_(E, E)] += H
    out = np.setdiff1d(np.arange(N), E)[:2]
    J[out[0], out[1]] += outside
    operator = lx.MatrixLinearOperator(jnp.asarray(scale * J), tags=static._SPD if symmetric else ())
    Bj = jnp.asarray(B)
    precondition = (lambda r: r / jnp.diag(Bj)) if block else (lambda r: jnp.linalg.solve(Bj, r))
    columns = None if block else jnp.asarray(np.linalg.solve(B, np.eye(N)[:, E]))
    rows, cols = np.nonzero(np.ones((N, N)))
    pattern, slots = dj.linalg.SparsePattern.from_coordinates(rows, cols, N)
    values = np.zeros(pattern.nnz)
    values[slots] = B[rows, cols]
    absolute = jnp.asarray(np.abs(J))
    make = static._exact_solver(None, dj.linalg.SparseMatrix(jnp.asarray(values), pattern), precondition,
                                static._ContactDofs(E, columns), lambda z: absolute @ z, symmetric, 1e-13)
    return operator, make(scale, 0.0, throw), J


@pytest.mark.parametrize("tangent", ["random", "singular", "symmetric"])
def test_woodbury_against_numpy(tangent):
    """B + E H E^T solved exactly (Woodbury, H read on the operator, B^-1 given): equal to NumPy's dense solve at 1e-12
    relative (measured 3e-15), its transpose (``jax.linear_transpose`` of the solve) equal to the solve of the
    transposed matrix at 1e-12, for H random and not symmetric, H singular (the rows and columns of three dofs zero:
    open pairs) and H symmetric positive (the conjugate gradient's case); a zero right-hand side gives 0, and the two
    lanes of a ``jax.vmap`` (one zero) equal the two solves."""
    rng, B, E, b = dense_case()
    H = rng.normal(size=(M, M)) * 5.0
    if tangent == "singular":
        H[:3] = 0.0
        H[:, :3] = 0.0
    if tangent == "symmetric":
        H = H @ H.T
    operator, solver, J = dense_solver(B, E, H, symmetric=tangent == "symmetric")
    scale = 2.5
    z = np.asarray(lx.linear_solve(operator, jnp.asarray(b), solver).value)
    expected = np.linalg.solve(scale * J, b)
    np.testing.assert_allclose(z, expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    transposed = jax.linear_transpose(lambda v: lx.linear_solve(operator, v, solver).value, jnp.asarray(b))
    zt = np.asarray(transposed(jnp.asarray(b))[0])
    expected_t = np.linalg.solve((scale * J).T, b)
    np.testing.assert_allclose(zt, expected_t, rtol=0, atol=1e-12 * np.abs(expected_t).max())
    np.testing.assert_array_equal(np.asarray(lx.linear_solve(operator, jnp.zeros(N), solver).value), 0.0)
    lanes = jax.vmap(lambda v: lx.linear_solve(operator, v, solver).value)(jnp.stack([jnp.asarray(b), jnp.zeros(N)]))
    np.testing.assert_allclose(np.asarray(lanes[0]), expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_array_equal(np.asarray(lanes[1]), 0.0)


def test_woodbury_refines_where_it_is_not_exact_and_fails_beyond():
    """A Jacobian that is not B + E H E^T (a coupling of two dofs out of E, which the probes on E do not see): a small
    one (1e-3 of B) is refined to the bound of the solve (the dense solve within 1e-10 relative, in a few
    refinements); a large one (30: the spectral radius of I - P J 1.4), which iterative refinement does not resolve,
    ends above `static.RESIDUAL_CHECK` times its bound: ``stagnation`` without ``throw`` (the status "contact solve
    residual" of `static._status`), raised with it; a tangent that makes J singular (C = I + Z_E H singular) raises
    "not finite" (under ``np.asarray``: the error of a host callback surfaces at the read), and returns
    ``nonfinite_input`` without ``throw`` (the status "contact solve not finite", also on the conjugate gradient's
    path, symmetric)."""
    rng, B, E, b = dense_case(1)
    H = rng.normal(size=(M, M))
    operator, solver, J = dense_solver(B, E, H, outside=1e-3)
    solution = lx.linear_solve(operator, jnp.asarray(b), solver)
    expected = np.linalg.solve(2.5 * J, b)
    np.testing.assert_allclose(np.asarray(solution.value), expected, rtol=0, atol=1e-10 * np.abs(expected).max())
    assert 0 < int(solution.stats["num_steps"]) < static.REFINEMENTS
    operator, solver, J = dense_solver(B, E, H, outside=30.0, throw=False)
    solution = lx.linear_solve(operator, jnp.asarray(b), solver, throw=False)
    assert solution.result == lx.RESULTS.stagnation
    assert int(static._status(optx.RESULTS.promote(solution.result), False, exact=True)) == \
        static._FAILURES.index("contact solve residual")
    operator, solver, J = dense_solver(B, E, H, outside=30.0)
    with pytest.raises(Exception, match="after 10 refinements"):
        np.asarray(lx.linear_solve(operator, jnp.asarray(b), solver).value)
    Z = np.linalg.solve(B, np.eye(N)[:, E])
    w = rng.normal(size=M)
    singular = -np.outer(w, w) / (w @ Z[E] @ w)                     # C = I - Z_E w w^T / (w^T Z_E w): C Z_E w = 0
    operator, solver, _ = dense_solver(B, E, singular)
    with pytest.raises(Exception, match="not finite"):
        np.asarray(lx.linear_solve(operator, jnp.asarray(b), solver).value)
    for symmetric in (False, True):
        operator, solver, _ = dense_solver(B, E, singular, throw=False, symmetric=symmetric)
        solution = lx.linear_solve(operator, jnp.asarray(b), solver, throw=False)
        assert solution.result == lx.RESULTS.nonfinite_input
        assert int(static._status(optx.RESULTS.promote(solution.result), symmetric, exact=True)) == \
            static._FAILURES.index("contact solve not finite")


def test_the_block_jacobi_against_its_blocks_by_hand():
    """The block Jacobi (``columns`` None): its P r equals the inverse diagonal of scale B off E and the inverse of the
    block scale J_EE on E, computed by hand (1e-12; transposed: J_EE^-T), and BiCGStab preconditioned by it solves B + E
    H E^T to the dense solve (1e-9 relative), in fewer iterations than with the inverse diagonal of B alone; where J_EE
    is singular (H = -B_EE: J_EE zero), P takes the inverse diagonal of scale B on E too, finite."""
    rng, B, E, b = dense_case(2)
    H = rng.normal(size=(M, M)) * 50.0 + 200.0 * np.eye(M)            # stiff springs, which the diagonal of B misses
    operator, solver, J = dense_solver(B, E, H, block=True)
    scale = 2.5
    state = solver.init(operator, {})
    r = rng.normal(size=N)
    by_hand = r / (scale * np.diag(B))
    by_hand[E] = np.linalg.solve(scale * J[np.ix_(E, E)], r[E])
    np.testing.assert_allclose(np.asarray(solver._apply(state, jnp.asarray(r))), by_hand, rtol=1e-12)
    transposed = solver.transpose(state, {})[0]
    by_hand[E] = np.linalg.solve((scale * J[np.ix_(E, E)]).T, r[E])
    np.testing.assert_allclose(np.asarray(solver._apply(transposed, jnp.asarray(r))), by_hand, rtol=1e-12)
    solution = lx.linear_solve(operator, jnp.asarray(b), solver)
    expected = np.linalg.solve(scale * J, b)
    np.testing.assert_allclose(np.asarray(solution.value), expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    unknowns = jax.ShapeDtypeStruct((N,), jnp.float64)
    diagonal = lx.FunctionLinearOperator(lambda v: v / (scale * jnp.diag(jnp.asarray(B))), unknowns, tags=static._SPD)
    magnitude = lx.FunctionLinearOperator(lambda z: jnp.abs(jnp.asarray(scale * J)) @ z, unknowns)
    alone = lx.linear_solve(operator, jnp.asarray(b), static._PreconditionedBiCGStab(1e-13, 0.0, 10 * N, diagonal,
                                                                                    magnitude))
    assert int(solution.stats["num_steps"]) < int(alone.stats["num_steps"])
    operator, solver, _ = dense_solver(B, E, -B[np.ix_(E, E)], block=True)
    np.testing.assert_allclose(np.asarray(solver._apply(solver.init(operator, {}), jnp.asarray(r))),
                               r / (scale * np.diag(B)), rtol=1e-12)


# ------------------------------------------------------------------------- P J = I on the tangents of the library
def tangents(structure, params, u, state, K):
    """The tangents [n_free, n_free] dense of the residual of `static._residual` at the nodal displacements ``u``: of
    the forces of the hook (the Newton steps) and of its trial (the predictor, the pairs closed at ``u`` stuck), and
    the residual's function of the free displacements."""
    dofmap = structure.dofmap
    hook = model_contact._hook(structure)
    lifted = jnp.zeros_like(u)
    args = (structure, params, K, jnp.zeros(dofmap.n_free), lifted, state)
    u_f = dofmap.restrict(u)
    newton = jax.jacfwd(lambda x: static._residual(x, args, hook))(u_f)
    trial = jax.jacfwd(lambda x: static._residual(x, args, hook, trial=u))(u_f)
    return np.asarray(newton), np.asarray(trial), hook


def identity_through(structure, J, B, solve, Z, scale):
    """The solver of the equilibrium of ``structure`` (`static._exact_solver`: B, r -> B^-1 r, Z = B^-1 E) applied to
    the columns of ``scale J`` on the contact dofs and around them: P (scale J) e_j, which is e_j."""
    E = static._contact_dofs(structure)
    absolute = jnp.abs(jnp.asarray(J))
    make = static._exact_solver(structure, B, solve, static._ContactDofs(E, Z), lambda z: absolute @ z, False, 1e-13)
    operator = lx.MatrixLinearOperator(jnp.asarray(scale * J))
    solver = make(scale, 0.0, True)
    columns = np.unique(np.concatenate([E, np.arange(0, J.shape[0], 7)]))
    units = np.eye(J.shape[0])[:, columns]
    got = jax.vmap(lambda v: lx.linear_solve(operator, v, solver).value, in_axes=1, out_axes=1)(
        jnp.asarray(scale * J @ units))
    return np.asarray(got), units


def test_p_j_is_the_identity_in_the_statics():
    """The planar block of `test_contact_friction.py` dragged so that its pairs stick, slide and open (mu 0.3, drag
    1e-3, the slips of the rest): the solver of its equilibrium (B = K factorized, Z = K^-1 E) applied to J e_j gives
    e_j at 1e-10 (measured 2e-15), J the tangent of the forces (a Newton step) and of the trial (the predictor), in the
    units of the predictor (scale 1) and of a Newton step (scale u_ref / f_ref, here 1e-3)."""
    mesh, structure = planar_block()
    params = {**structure.values, "touch.friction": 0.3, "press.x": 1e-3}
    u = dj.analysis.static_analysis(structure, params).displacement
    state = model_contact._hook(structure).rest(structure, params)
    statuses = set(np.asarray(structure.contact_state(u, params).status).tolist())
    K = structure.stiffness(params)
    newton, trial, _ = tangents(structure, params, u, state, K)
    factors = dj.linalg.factorize(K)
    E = static._contact_dofs(structure)
    Z = factors.solve(jnp.asarray(np.eye(K.n)[:, E]))
    for J in (newton, trial):
        for scale in (1.0, 1e-3):
            got, units = identity_through(structure, J, K, factors.solve, Z, scale)
            np.testing.assert_allclose(got, units, rtol=0, atol=1e-10)
    assert statuses == {0, 1, 2} or {1, 2} <= statuses


def test_p_j_is_the_identity_in_a_step():
    """The oracle's block posed on the incline with friction (mu 0.3), displaced along the ground so that its pairs
    slide: the solver of an implicit step (B = K + A = S / c_u, S = c_a M + c_v C + c_u K factorized, Z = c_u S^-1 E,
    the factors of `_transient_system._StructureSystem._contact_solve`) applied to J e_j gives e_j at 1e-10 (measured
    3e-15), J = B + the tangent of the forces or of the trial."""
    structure = block()
    params = {**structure.values, **tc.tilted(), "touch.friction": 0.3}
    blk = tc.block()
    K_o, m = tc.matrices(blk)
    u = tc.posed(blk, K_o, tc.stiffness(blk), blk.structure.load(tc.tilted())).reshape(-1, 2)
    u = u.at[:, 0].add(1e-3)                                             # the anchors of the rest left behind: sliding
    state = model_contact._hook(structure).rest(structure, params)
    K = structure.stiffness(params)
    M_ = structure.mass(params, lumped=True)
    c_a, c_v, c_u = 2.8e8, 1.7e4, 0.6
    C = K * tc.BETA
    S = M_ * c_a + C * c_v + K * c_u
    B = S * (1.0 / c_u)
    newton, trial, _ = tangents(structure, params, u, state, K)
    A = np.asarray((M_ * (c_a / c_u) + C * (c_v / c_u)).todense())
    factors = dj.linalg.factorize(S)
    E = static._contact_dofs(structure)
    Z = c_u * factors.solve(jnp.asarray(np.eye(K.n)[:, E]))
    for J in (newton + A, trial + A):
        got, units = identity_through(structure, J, B, lambda r: c_u * factors.solve(r), Z, 1.0)
        np.testing.assert_allclose(got, units, rtol=0, atol=1e-10)
    assert np.any(np.asarray(structure.contact_state(u, params).status) == 2)


# --------------------------------------------------------------------------------------------- the transient
def posed():
    """The oracle's block posed on its springs on the incline (the start of `test_transient_contact.py`)."""
    blk = tc.block()
    K, _ = tc.matrices(blk)
    u = tc.posed(blk, K, tc.stiffness(blk), blk.structure.load(tc.tilted()))
    return {"displacement": u.reshape(-1, 2), "velocity": jnp.zeros((blk.n_nodes, 2))}


def run_both(monkeypatch, counted, run, timed=False):
    """``{exact: (result, host solves, seconds)}``: ``run()`` with the exact solves on the contact dofs (True) and with
    the solves of the preconditioner alone (False: `static.WOODBURY_DOFS` 0, the path of before the task), each traced
    anew (``jax.clear_caches``: the budget is read at the trace); the host solves those of its first call (the host
    is called at run time only), and with ``timed`` its seconds those of a second call (None otherwise)."""
    runs = {}
    for exact in (False, True):
        monkeypatch.setattr(static, "WOODBURY_DOFS", 1024 if exact else 0)
        jax.clear_caches()
        counted.clear()
        result = jax.block_until_ready(run())
        solves, seconds = sum(counted), None
        if timed:
            tic = time.perf_counter()
            jax.block_until_ready(run())
            seconds = time.perf_counter() - tic
        runs[exact] = (result, solves, seconds)
    return runs


@pytest.mark.slow
def test_the_incline_at_mu_0_3(monkeypatch, counted):
    """The oracle's block posed on the incline at mu 0.3 (it slides), 40 steps of 135 times the explicit step: with
    Woodbury on its 42 contact dofs, the same trajectory as the BiCGStab of before the task (1e-8 mm, measured 2e-14)
    and as the oracle's generalized-alpha (1e-9 mm, the tolerance of ``test_the_incline_against_the_oracle``, measured
    1.5e-10); at most 10 host solves per step (measured 6.1 with the 42 columns of Z: 5.0 per step, 2 of the trial and 3
    of Newton; 174 before), the same Newton steps (within 0.5 of the mean: 4.03 against 4.03), and each step at least 5
    times faster (measured 16 times, 5.1 against 82 ms on one socket under a load of 10)."""
    n = 40
    t = jnp.linspace(0.0, n * STEP, n + 1)
    values = {**tc.tilted(), "touch.friction": 0.3}
    structure, start = block(), posed()
    runs = run_both(monkeypatch, counted, lambda: dj.analysis.transient_analysis(structure, values, {"time": t}, start,
                                                                                 settings=lumped()), timed=True)
    (exact, solves, fast), (before, solves_before, slow) = runs[True], runs[False]
    for r in (exact, before):
        assert np.all(np.asarray(r.status == dfx.RESULTS.successful))
    assert float(jnp.max(jnp.abs(exact.displacement - before.displacement))) < 1e-8
    blk = tc.block()
    K, m = tc.matrices(blk)
    k = tc.stiffness(blk)
    load = blk.structure.load(tc.tilted())
    s0 = tc.start(blk, K, m, k, start["displacement"].reshape(-1), jnp.zeros(blk.n), load, 0.3, tc.BETA)
    _, (states, _, _, converged) = tc.generalized_alpha(blk, K, m, k, s0, load, 0.3, tc.BETA, STEP, 0.5, n_steps=n,
                                                        interpolated=True)
    assert np.all(np.asarray(converged))
    gap = np.abs(np.asarray(exact.displacement[1:]).reshape(n, -1) - np.asarray(states.u)).max()
    assert gap < 1e-9
    assert solves / n <= 10 and solves_before / n > 100
    newton, newton_before = (float(np.mean(np.asarray(r.iterations[1:]))) for r in (exact, before))
    assert abs(newton - newton_before) <= 0.5
    assert slow / fast >= 5.0


def plate_and_thrown_block():
    """``(structure, start)``: the oracle's block (20 x 10 quad4 of 1 mm, its polymer and damping) 1 mm above a
    deformable plate (40 x 2 mm of 1 mm quad4 from x = -10, E 100 times the block's, held at its bottom), thrown at
    (300, -150) mm/s (`tc.thrown`), the contact "touch" of its bottom on the plate's top, mu 0.3, small sliding."""
    from box import rectangle
    from disc import combine
    plate, body = rectangle(40, 2, 40.0, 2.0, origin=(-10.0, -2.0)), rectangle(20, 10, tc.L, tc.H)
    mesh = combine({"PLATE": plate, "BLOCK": body})
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=tc.E, nu=tc.NU, rho=tc.RHO)
    setup.assign("polymer", cells="BLOCK")
    setup.material("steel", E=100 * tc.E, nu=0.3, rho=7.8e-9)
    setup.assign("steel", cells="PLATE")
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="PLATE.y0", x=0.0, y=0.0)
    setup.gravity("weight", x=0.0, y=-tc.G)
    setup.damping(stiffness=tc.BETA)
    setup.contact("touch", slave="BLOCK.y0", master="PLATE.y1", friction=0.3)
    structure = setup.build()
    u0, v0 = tc.thrown(tc.block())
    nodes = np.asarray(mesh.node_sets["BLOCK"])
    u = jnp.zeros((mesh.n_nodes, 2)).at[nodes].set(u0.reshape(-1, 2))
    v = jnp.zeros((mesh.n_nodes, 2)).at[nodes].set(v0.reshape(-1, 2))
    return structure, {"displacement": u, "velocity": v}


@pytest.mark.slow
def test_the_block_thrown_onto_a_deformable_plate(monkeypatch, counted):
    """The case where Woodbury with friction failed on 27/11 (a preconditioner whose pairs the solve opened): the
    oracle's block thrown onto a deformable plate, 100 steps of 1e-4 s (the flight, the landing at 5.6 ms, the first
    bounce): every step successful, the pairs closed and open in turn, the same trajectory as the BiCGStab of before the
    task (1e-8 mm, measured 1.2e-12), at most 15 host solves per step (measured 3.9, against 11.6 before: the steps of
    the flight solve once)."""
    structure, start = plate_and_thrown_block()
    t = jnp.linspace(0.0, 100 * STEP, 101)
    runs = run_both(monkeypatch, counted, lambda: dj.analysis.transient_analysis(structure, None, {"time": t}, start,
                                                                                 settings=lumped()))
    exact, solves, _ = runs[True]
    assert np.all(np.asarray(exact.status == dfx.RESULTS.successful))
    status = np.asarray(exact.contact.status)
    assert np.any(status > 0) and np.all(status[:50] == 0)
    assert float(jnp.max(jnp.abs(exact.displacement - runs[False][0].displacement))) < 1e-8
    assert solves / 100 <= 15


@pytest.mark.slow
def test_the_frictionless_steps_take_woodbury(counted):
    """Without friction (the conjugate gradient), the block posed and pushed of
    ``test_woodbury_against_the_conjugate_gradient_alone`` (20 steps): at most 6.7 host solves per step (measured 4.3,
    the 42 columns of Z included; 6.7 with the Woodbury at the prediction of before the task)."""
    blk = tc.block()
    K, _ = tc.matrices(blk)
    posed_ = tc.posed(blk, K, tc.stiffness(blk), blk.structure.load({"weight.x": 0.0, "weight.y": -tc.G}))
    start = {"displacement": posed_.reshape(-1, 2), "velocity": jnp.zeros((blk.n_nodes, 2))}
    t = jnp.linspace(0.0, 20 * STEP, 21)
    result = dj.analysis.transient_analysis(block(friction=False), {"weight.x": 0.05 * tc.G}, {"time": t}, start,
                                            settings=lumped())
    jax.block_until_ready(result.displacement)
    assert np.all(np.asarray(result.status == dfx.RESULTS.successful))
    assert sum(counted) / 20 <= 6.7


@pytest.mark.slow
@pytest.mark.parametrize("sliding", ["small", "large"])
def test_the_block_sliding_on_a_plate(monkeypatch, counted, sliding):
    """The polymer block sliding on the stiff plate (friction 0.2, 200 steps of 2e-4 s), in small and large sliding: the
    same trajectory as the BiCGStab of before the task (1e-9 mm, measured 2e-13 and 4e-13), the host solves per step
    divided by more than 5 in small sliding (measured 8.1 against 237) and not more in large sliding (2.9 against 75.8:
    its contact dofs, the slaves and the whole master surface, probed one by one)."""
    t = jnp.linspace(0.0, 0.04, 201)
    _, structure = sliding_block(sliding)
    runs = run_both(monkeypatch, counted, lambda: dj.analysis.transient_analysis(structure, None, {"time": t},
                                                                                 settings=lumped()))
    (exact, solves, _), (before, solves_before, _) = runs[True], runs[False]
    assert np.all(np.asarray(exact.status == dfx.RESULTS.successful))
    assert float(jnp.max(jnp.abs(exact.displacement - before.displacement))) < 1e-9
    assert solves * (5 if sliding == "small" else 1) < solves_before


@pytest.mark.slow
def test_the_hex8_block_sliding_on_a_hex8_plate(monkeypatch, counted):
    """The hex8 block sliding on the hex8 plate in small sliding (friction 0.2, 50 steps of 2e-4 s; its 150 contact
    dofs probed in 39 colours): the same trajectory as the BiCGStab of before the task (1e-9 mm, measured 7e-12), the
    host solves per step divided by more than 5 (measured 16.5 against 2260; the steps 49 against 1220 ms)."""
    t = jnp.linspace(0.0, 0.01, 51)
    _, structure = sliding_block("small", solid=True)
    runs = run_both(monkeypatch, counted, lambda: dj.analysis.transient_analysis(structure, None, {"time": t},
                                                                                 settings=lumped()))
    (exact, solves, _), (before, solves_before, _) = runs[True], runs[False]
    assert np.all(np.asarray(exact.status == dfx.RESULTS.successful))
    assert float(jnp.max(jnp.abs(exact.displacement - before.displacement))) < 1e-9
    assert 5 * solves < solves_before


# ------------------------------------------------------------------------------------------------ derivatives
@pytest.mark.slow
def test_jvp_equals_grad_through_the_incline():
    """The travel of the sliding block after 20 steps differentiated in mu through Woodbury's solves: ``jax.jvp``
    (``derivatives="forward"``) equal to ``jax.grad`` (``"reverse"``, the transposed solves) at 1e-10 relative
    (measured 1e-14), and both to central differences at 1e-6."""
    t = jnp.linspace(0.0, 20 * STEP, 21)
    structure = block()
    start = posed()
    blk = tc.block()
    _, m = tc.matrices(blk)
    weights = jnp.asarray(m[0::2]) / jnp.sum(m[0::2])

    def travel(mu, derivatives):
        values = {**tc.tilted(), "touch.friction": mu}
        r = dj.analysis.transient_analysis(structure, values, {"time": t}, start,
                                           settings=lumped(derivatives=derivatives))
        return jnp.sum((r.displacement[-1, :, 0] - r.displacement[0, :, 0]) * weights)

    gradient = float(jax.grad(partial(travel, derivatives="reverse"))(0.3))
    forward = float(jax.jvp(partial(travel, derivatives="forward"), (0.3,), (1.0,))[1])
    assert abs(forward / gradient - 1.0) < 1e-10
    differences = (float(travel(0.3 + 3e-4, "reverse")) - float(travel(0.3 - 3e-4, "reverse"))) / 6e-4
    assert abs(gradient / differences - 1.0) < 1e-6


def test_second_derivatives_of_the_statics_with_friction():
    """The tangential reaction of the planar block pressed and dragged at once (mu 0.3: pairs stuck and sliding) in mu:
    ``jax.jacfwd(jax.grad(...))`` through Woodbury's solves (the adjoint and its tangent) equal to the central
    differences of ``jax.grad`` at 1e-5 (measured 4e-9), the statuses the same at the three points."""
    mesh, structure = planar_block()
    top = mesh.node_sets["y1"]

    def reaction(mu):
        r = dj.analysis.static_analysis(structure, {"touch.friction": mu, "press.x": 6e-4}, tol=1e-12)
        return jnp.sum(r.reactions[top, 0])

    first = jax.grad(reaction)
    second = float(jax.jacfwd(first)(0.3))
    h = 1e-4
    statuses = [np.asarray(dj.analysis.static_analysis(structure, {"touch.friction": mu, "press.x": 6e-4})
                           .contact.status) for mu in (0.3 - h, 0.3, 0.3 + h)]
    for s in statuses[1:]:
        np.testing.assert_array_equal(s, statuses[0])
    assert {1, 2} <= set(statuses[0].tolist())
    np.testing.assert_allclose(second, (float(first(0.3 + h)) - float(first(0.3 - h))) / (2 * h), rtol=1e-5)


# ----------------------------------------------------------------------------------------- the INFO messages
def test_the_info_messages_name_the_linear_solves(caplog):
    """The settings in full of `static_analysis` (its DEBUG record after its INFO line, task MD7) name the solves of
    the contact: Woodbury on its contact dofs on the factorization, the block Jacobi with ``"jacobi"``, the reason of
    the fallback beyond `static.WOODBURY_DOFS` and `static.WOODBURY_PROBES` (the colours in small sliding, every
    contact dof in large sliding); that of `transient_analysis` as well, for its steps."""
    mesh, structure = planar_block()
    m = static._contact_dofs(structure).size
    assert static._contact_path(structure, "factorization") == (
        "woodbury", f", linear solves: Woodbury on {m} contact dofs (exact)")
    assert static._contact_path(structure, "jacobi")[0] == "block"
    assert static._contact_path(structure, "multigrid") == (None, "")
    with caplog.at_level("DEBUG", logger="dyna_jax.analysis"):
        dj.analysis.static_analysis(structure, {"press.x": 1e-4})
    assert (f"preconditioned by factorization (superlu, default), linear solves: Woodbury on {m} contact dofs "
            "(exact), tol ") in caplog.text
    caplog.clear()
    with caplog.at_level("DEBUG", logger="dyna_jax.analysis"):
        dj.analysis.static_analysis(structure, {"press.x": 1e-4}, preconditioner="jacobi")
    assert f"preconditioned by jacobi, linear solves: BiCGStab preconditioned by block Jacobi ({m} contact dofs)" \
        in caplog.text
    small, probes = static.WOODBURY_DOFS, static.WOODBURY_PROBES
    try:
        static.WOODBURY_DOFS = 4
        assert static._contact_path(structure, "factorization") == (None, (
            f", linear solves: BiCGStab preconditioned by factorization alone ({m} contact dofs > WOODBURY_DOFS = 4)"))
        static.WOODBURY_DOFS, static.WOODBURY_PROBES = small, 1
        assert static._contact_path(structure, "factorization")[1].endswith(
            f"(2 colours of the probes of {m} contact dofs > WOODBURY_PROBES = 1)")
        _, large = sliding_block("large")
        static.WOODBURY_PROBES = 100
        assert static._contact_path(large, "factorization")[1].endswith(
            "(104 contact dofs probed one by one in large sliding > WOODBURY_PROBES = 100)")
    finally:
        static.WOODBURY_DOFS, static.WOODBURY_PROBES = small, probes
    caplog.clear()
    t = jnp.linspace(0.0, 2 * STEP, 3)
    with caplog.at_level("DEBUG", logger="dyna_jax.analysis"):
        dj.analysis.transient_analysis(block(), {**tc.tilted(), "touch.friction": 0.3}, {"time": t}, posed(),
                                       settings=lumped())
    assert "the step by factorization (superlu, default), linear solves: Woodbury on 42 contact dofs (exact), " \
        in caplog.text


# ------------------------------------------------------------------------------------------------------- GPU
@pytest.mark.gpu
def test_the_block_jacobi_of_the_gpu_equals_woodbury_on_the_cpu():
    """The incline at mu 0.3, 20 steps: on the GPU (``"auto"``: Jacobi, here by blocks, the 42 contact dofs inverted
    exactly) equal to the CPU (Woodbury) at 1e-8 relative (the tolerance of the Newton); the times in the decision."""
    t = jnp.linspace(0.0, 20 * STEP, 21)
    values = {**tc.tilted(), "touch.friction": 0.3}
    structure, start = block(), posed()

    def run():
        return dj.analysis.transient_analysis(structure, values, {"time": t}, start, settings=lumped()).displacement

    cpu, gpu = run_on("cpu", run), run_on("gpu", run)
    scale = float(jnp.max(jnp.abs(cpu.result)))
    np.testing.assert_allclose(np.asarray(gpu.result), np.asarray(cpu.result), rtol=0, atol=1e-8 * scale)
