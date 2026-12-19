"""The first-order schemes of `integrators` (private: `_Theta`, `_FirstOrderSystem`, `_MatrixFirstOrderSystem`, task
T09.5) on matrices: C x' + K x = q(t), a chain of N = 6 unknowns (C coupled, K with exchanges at the ends).

The amplification factor of the theta method on one mode, its recurrence written again in NumPy, its order against the
exact solution of the modal equations, the discrete heat balance, held unknowns against Tsit5, grad / jvp / second
derivatives, ``jax.vmap`` over step sizes and the guard t1 > t0, the saves and a restart, the factorizations of the
step matrix (one per step size), sparse = dense, the refusals, a failed step, the GPU against the CPU.
"""
from typing import Any, ClassVar

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from jax.tree_util import Partial

import dyna_jax as dj
from dyna_jax.integrators import TERM, GeneralizedAlpha, PathSteps, SecondOrderState, StepSolution
from dyna_jax.integrators._schemes import _Theta
from dyna_jax.integrators._system import _FirstState, _MatrixFirstOrderSystem
from dyna_jax.linalg.sparse import SparseMatrix, SparsePattern
from helpers import directional_fd

N = 6
SHIFT = np.eye(N, k=1) + np.eye(N, k=-1)
C = (4.0 * np.eye(N) + SHIFT) / 6.0                                       # coupled (consistent)
K0 = 1e2 * (2.0 * np.eye(N) - SHIFT) - 1e2 * np.diag([1.0, 0, 0, 0, 0, 1.0])   # row sums zero
K = 1e2 * (2.0 * np.eye(N) - SHIFT) + np.diag([0.5, 0, 0, 0, 0, 0.5])    # exchanges at the ends
P = np.linspace(1.0, -0.5, N)
R = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -2.0])
X0 = 20.0 + np.random.default_rng(0).normal(size=N)
THETAS = (0.5, 2.0 / 3.0, 1.0)
PATTERN, _ = SparsePattern.from_coordinates(*[x.ravel() for x in np.indices((N, N))], N)


def heat(p, r, t):
    """The load of the tests: p sin(0.3 t) + r cos(0.7 t)."""
    return p * jnp.sin(0.3 * t) + r * jnp.cos(0.7 * t)


def sparse(A):
    return SparseMatrix(jnp.asarray(A)[PATTERN.rows, PATTERN.cols], PATTERN)


def system(K=K, C=C, load=None, as_matrix=jnp.asarray, cls=_MatrixFirstOrderSystem, **kwargs):
    n = np.shape(K)[0]
    K, C = as_matrix(K), as_matrix(C)
    load = Partial(heat, jnp.zeros(n), jnp.zeros(n)) if load is None else load
    return cls(K, C, dj.linalg.factorize(C), load, **kwargs)


def start(S, x0=X0, t0=0.0):
    x0 = jnp.asarray(x0, jnp.float64)
    G = S.forces(t0, x0, None, None)
    return _FirstState(x0, S.inverse_capacity(-G), G, None, jnp.zeros(2))


def run(S, solver, y0, ts, *, dt=None, substeps=1, saveat=None, adjoint=None, max_steps=4096, throw=True):
    ts = jnp.asarray(ts)
    return dfx.diffeqsolve(TERM, solver, t0=ts[0], t1=ts[-1], dt0=None, y0=y0, args=S,
                           saveat=dfx.SaveAt(ts=ts) if saveat is None else saveat,
                           stepsize_controller=PathSteps(ts, dt, substeps),
                           adjoint=dfx.RecursiveCheckpointAdjoint() if adjoint is None else adjoint,
                           max_steps=max_steps, throw=throw)


LAMBDA_MAX = float(scipy.linalg.eigh(K, C, eigvals_only=True).max())
LOAD = Partial(heat, jnp.asarray(P), jnp.asarray(R))


def recurrence(K, C, q, x, h, n, theta):
    """The theta method in NumPy, the fluxes interpolated: (C/h + theta K) x1 = C x0 / h + theta q1 - (1 - theta)
    (K x0 - q0); returns x and the rate (x1 - x0 = h (theta r1 + (1 - theta) r0)), [n + 1, unknowns] each."""
    A = C / h + theta * K
    rate = np.linalg.solve(C, q(0.0) - K @ x)
    xs, rs = [x], [rate]
    for i in range(n):
        x1 = np.linalg.solve(A, C @ x / h + theta * q((i + 1) * h) - (1.0 - theta) * (K @ x - q(i * h)))
        rate = ((x1 - x) / h - (1.0 - theta) * rate) / theta
        x = x1
        xs.append(x)
        rs.append(rate)
    return np.array(xs), np.array(rs)


# ------------------------------------------------------------------------------------------- the scheme
def test_the_amplification_factor_of_a_mode():
    """One step from x = 1 on C = [[1]], K = [[lam]], h = 1, without load: z equals (1 - (1 - theta) h lam) / (1 +
    theta h lam) to 1e-14 for h lam in {0.1, 1, 10, 1e3, 1e6} and theta in {1/2, 2/3, 1} (measured 1.1e-16 at most),
    |z| <= 1; implicit Euler is L-stable (|z| < 1e-5 at 1e6: measured 1.0e-6), Crank-Nicolson goes to -1 (z + 1 <
    1e-5 at 1e6: measured 4.0e-6), its stiff modes oscillate undamped, the scheme itself."""
    for theta in THETAS:
        for hl in (0.1, 1.0, 10.0, 1e3, 1e6):
            S = system(K=[[hl]], C=[[1.0]])
            z = float(run(S, _Theta(theta), start(S, [1.0]), [0.0, 1.0]).ys.x[-1, 0])
            expected = (1.0 - (1.0 - theta) * hl) / (1.0 + theta * hl)
            assert abs(z - expected) < 1e-14 and abs(z) <= 1.0
            if hl == 1e6 and theta == 1.0:
                assert abs(z) < 1e-5
            if hl == 1e6 and theta == 0.5:
                assert z + 1.0 < 1e-5


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("hl", [0.5, 50.0])
def test_theta_is_the_recurrence_written_in_numpy(theta, hl):
    """200 steps of x and of the rate on the chain with its load equal the NumPy recurrence (one ``np.linalg.solve``
    per step, the fluxes interpolated) to 1e-12 of their largest value, at h lam_max = 0.5 and 50 (measured 6.0e-14
    at most)."""
    h = hl / LAMBDA_MAX
    S = system(load=LOAD)
    ys = run(S, _Theta(theta), start(S), jnp.arange(201) * h).ys
    xs, rs = recurrence(K, C, lambda t: np.asarray(heat(P, R, t)), X0, h, 200, theta)
    for actual, reference in ((ys.x, xs), (ys.rate, rs)):
        assert float(np.abs(actual - reference).max() / np.abs(reference).max()) < 1e-12


def test_the_order_against_the_exact_solution():
    """A constant load: x(t) = x_inf + sum phi_i exp(-lam_i t) phi_i^T C (x0 - x_inf), (lam, phi) of
    ``scipy.linalg.eigh(K, C)``. Halving h three times (40 to 320 steps to t = 0.1), log2 of the ratio of the errors
    at the end is within [0.95, 1.05] at theta = 1 and 2/3 and [1.95, 2.05] at theta = 1/2 (measured 0.994 to 0.999 at
    theta = 1, 0.981 to 0.995 at 2/3, 2.0000 to 2.0002 at 1/2)."""
    q = np.asarray(heat(P, R, 0.0)) + 5.0
    lam, phi = scipy.linalg.eigh(K, C)
    x_inf = np.linalg.solve(K, q)

    def exact(t):
        return x_inf + phi @ (np.exp(-lam * t) * (phi.T @ C @ (X0 - x_inf)))

    S = system(load=Partial(lambda v, t: v, jnp.asarray(q)))
    for theta, low, high in ((1.0, 0.95, 1.05), (2.0 / 3.0, 0.95, 1.05), (0.5, 1.95, 2.05)):
        errors = [np.abs(np.asarray(run(S, _Theta(theta), start(S), jnp.linspace(0.0, 0.1, n + 1)).ys.x[-1])
                         - exact(0.1)).max() for n in (40, 80, 160, 320)]
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all((orders > low) & (orders < high)), (theta, orders)


@pytest.mark.parametrize("theta", THETAS)
def test_the_discrete_heat_balance_and_the_rate(theta):
    """K with zero row sums (the chain without the exchanges at the ends): 1^T C (x_N - x_0) equals
    sum h 1^T (theta q_n+1 + (1 - theta) q_n) to 1e-13 of the heat exchanged (measured 2.1e-16 at most), and
    C rate_n = -G_n = q_n - K x_n at every instant to 1e-12 of the largest conduction flux |K x| (measured 9.6e-14
    at theta = 1/2, 1.2e-14 and 8.3e-15 above)."""
    S = system(K=K0, load=LOAD)
    ts = jnp.linspace(0.0, 20.0, 101)
    ys = run(S, _Theta(theta), start(S), ts).ys
    h = 20.0 / 100
    q = np.array([np.asarray(heat(P, R, t)) for t in np.asarray(ts)])
    given = h * np.sum(theta * q[1:].sum(1) + (1.0 - theta) * q[:-1].sum(1))
    stored = np.ones(N) @ C @ (np.asarray(ys.x[-1]) - X0)
    assert abs(stored - given) < 1e-13 * np.abs(q).sum() * h * 100
    residual = np.asarray(ys.x) @ K0.T - q + np.asarray(ys.rate) @ C.T
    assert np.abs(residual).max() < 1e-12 * np.abs(np.asarray(ys.x) @ K0.T).max()


# ------------------------------------------------------------------------------------------- held unknowns
TB, OMEGA = 5.0, 0.5


class Held(_MatrixFirstOrderSystem):
    """The chain whose first unknown is imposed at TB sin(OMEGA t): the step on the free rows, dx put in the held."""

    held: ClassVar[np.ndarray] = np.array([True] + [False] * (N - 1))

    def imposed(self, t):
        return jnp.zeros(N).at[0].set(TB * jnp.sin(OMEGA * t))

    def inverse_capacity(self, r):
        return jnp.zeros(N).at[1:].set(jnp.linalg.solve(self.C[1:, 1:], r[1:]))

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_x, c_g = coefficients
        dx = jnp.where(self.held, self.imposed(t) - predicted, 0.0)
        r = c_x * self.C @ dx + c_g * self.forces(t, predicted + dx, None, None) + b
        S = c_x * self.C + c_g * self.K
        dx = dx.at[1:].add(-jnp.linalg.solve(S[1:, 1:], r[1:]))
        return StepSolution(dx, self.forces(t, predicted + dx, None, None), history, jnp.asarray(1),
                            dfx.RESULTS.successful)


def held_start(S):
    """The start of the system with a held unknown: the held rate is the slope of the imposed value at t0 (the choice
    of the system), the free ones satisfy C rate = -G including the coupling to it."""
    x0 = jnp.asarray(X0).at[0].set(0.0)
    G = S.forces(0.0, x0, None, None)
    slope = jnp.zeros(N).at[0].set(TB * OMEGA)
    rate = slope + S.inverse_capacity(-G - S.C @ slope)
    return _FirstState(x0, rate, G, None, jnp.zeros(2))


def test_held_unknowns_are_imposed_and_the_free_ones_converge_to_tsit5():
    """The first unknown held at TB sin(OMEGA t): its saved values equal imposed(t) bit for bit; the free ones
    converge at the order of the scheme (log2 of the ratio of the errors at t = 0.4 for 128 to 1024 steps within 0.15
    of 1, 1, 2 for theta = 1, 2/3, 1/2: measured 1.04 to 1.14, 1.004 to 1.014, 1.9974 to 1.9998) to Tsit5 at rtol 1e-12
    on their equation, C_ff x' = q_f - K_ff x - K_fb x_b(t) - C_fb x_b'(t)."""
    S = system(load=LOAD, cls=Held)
    ts = jnp.linspace(0.0, 0.4, 5)
    Cff, Kff = jnp.asarray(C[1:, 1:]), jnp.asarray(K[1:, 1:])

    def field(t, x, args):
        xb, vb = TB * jnp.sin(OMEGA * t), TB * OMEGA * jnp.cos(OMEGA * t)
        return jnp.linalg.solve(Cff, heat(P, R, t)[1:] - Kff @ x - K[1:, 0] * xb - C[1:, 0] * vb)

    reference = dfx.diffeqsolve(dfx.ODETerm(field), dfx.Tsit5(), 0.0, 0.4, None, jnp.asarray(X0)[1:] * 1.0,
                                stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-14),
                                saveat=dfx.SaveAt(t1=True), max_steps=100000).ys[0]
    for theta, order in ((1.0, 1.0), (2.0 / 3.0, 1.0), (0.5, 2.0)):
        errors = []
        for n in (128, 256, 512, 1024):
            sol = run(S, _Theta(theta), held_start(S), ts, substeps=n // 4).ys
            np.testing.assert_array_equal(np.asarray(sol.x[:, 0]), np.asarray(jax.vmap(S.imposed)(ts)[:, 0]))
            errors.append(float(np.abs(np.asarray(sol.x[-1, 1:]) - np.asarray(reference)).max()))
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        assert np.all(np.abs(orders - order) < 0.15), (theta, orders)


def test_the_default_vector_field_is_the_free_system_and_a_held_one_must_define_its_own():
    """``vector_field`` = C^-1 (q - K x) on a system without held unknowns (equal to the NumPy solve to 1e-12 of its
    largest entry: measured 0 to 1e-16); on a system with held unknowns it raises ``NotImplementedError`` (the imposed
    unknowns have no rate there)."""
    S = system(load=LOAD)
    x = jnp.asarray(X0)
    expected = np.linalg.solve(C, np.asarray(heat(P, R, 0.3)) - K @ X0)
    np.testing.assert_allclose(S.vector_field(0.3, x), expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    with pytest.raises(NotImplementedError, match="must define vector_field"):
        system(load=LOAD, cls=Held).vector_field(0.3, x)


# ------------------------------------------------------------------------------------------- derivatives
def test_gradients_jvp_and_second_derivatives():
    """A loss of 11 instants in the scales of K, C, q and x0: ``jax.grad`` (RecursiveCheckpointAdjoint) equals the
    centred differences of ``helpers.directional_fd`` to 1e-7 (measured 9.3e-10), ``jax.jvp`` (ForwardMode) equals the
    gradient's directional derivative to 1e-12 (measured 6.5e-16), the gradient of DirectAdjoint equals that of
    RecursiveCheckpointAdjoint to 1e-12 (measured 7.2e-16) and
    ``jax.jacfwd(jax.grad(...))`` (DirectAdjoint) is finite and symmetric to 1e-8 of its largest entry (measured
    1.2e-16)."""
    ts = jnp.linspace(0.0, 0.2, 11)

    def objective(p, adjoint=None):
        S = system(K=p[0] * K, C=p[1] * C, load=Partial(heat, p[2] * jnp.asarray(P), p[2] * jnp.asarray(R)))
        ys = run(S, _Theta(2.0 / 3.0), start(S, p[3] * X0), ts, substeps=2, adjoint=adjoint).ys
        return jnp.sum((ys.x - 20.0) ** 2) * 1e-2

    p = jnp.array([1.0, 1.1, 0.9, 1.05])
    d = jnp.array([0.3, -0.2, 0.5, 0.1])
    g = jax.grad(objective)(p)
    fd = directional_fd(objective, p, d, 1e-6)
    np.testing.assert_allclose(float(g @ d), fd, rtol=1e-7)
    forward = dfx.ForwardMode()
    _, tangent = jax.jvp(lambda p: objective(p, forward), (p,), (d,))
    np.testing.assert_allclose(float(tangent), float(g @ d), rtol=1e-12)
    direct = dfx.DirectAdjoint()
    np.testing.assert_allclose(jax.grad(lambda p: objective(p, direct))(p), g, rtol=1e-12)
    H = np.asarray(jax.jacfwd(jax.grad(lambda p: objective(p, direct)))(p))
    assert np.all(np.isfinite(H)) and np.abs(H - H.T).max() < 1e-8 * np.abs(H).max()


# ----------------------------------------------------------------------------------- vmap, saves, factorizations
def test_vmap_over_step_sizes_and_an_empty_first_step():
    """``PathSteps(ts, dt=...)`` under ``jax.vmap`` over 3 step sizes (each case its number of steps: the guard
    t1 > t0) equals the loop to 1e-13 (measured 6.1e-16); a repeated first instant (a first step of size 0, masked)
    gives the result and the gradient in the scale of K of the path without it to 1e-13
    (measured 0: equal bit for bit)."""
    ts = jnp.linspace(0.0, 0.2, 5)
    load = LOAD

    def final(dt, scale=1.0, ts=ts):
        S = system(K=scale * K, load=load)
        return run(S, _Theta(1.0), start(S), ts, dt=dt, saveat=dfx.SaveAt(t1=True)).ys.x[-1]

    dts = jnp.array([0.05, 0.02, 0.011])
    batched = jax.jit(jax.vmap(final))(dts)
    for i, dt in enumerate(dts):
        alone = jax.jit(final)(dt)
        np.testing.assert_allclose(batched[i], alone, rtol=0, atol=1e-13 * float(jnp.abs(alone).max()))
    repeated = jnp.concatenate([ts[:1], ts])
    np.testing.assert_allclose(final(0.05, 1.0, repeated), final(0.05), rtol=0, atol=1e-13 * 20.0)

    def objective(scale, ts):
        return jnp.sum(final(0.05, scale, ts) ** 2)

    np.testing.assert_allclose(jax.grad(objective)(1.0, repeated), jax.grad(objective)(1.0, ts), rtol=1e-13)


def test_saves_are_the_states_of_the_steps_and_a_restart_is_exact():
    """``SaveAt(ts=path)`` with 3 steps per interval equals ``SaveAt(steps=True)`` every third step bit for bit; two
    windows, the second from the last saved state of the first, equal one run to 1e-14 of the largest value
    (measured 0: the restart is exact to the bit)."""
    S = system(load=LOAD)
    ts = jnp.linspace(0.0, 0.3, 7)
    saved = run(S, _Theta(0.5), start(S), ts, substeps=3).ys
    steps = run(S, _Theta(0.5), start(S), ts, substeps=3, saveat=dfx.SaveAt(steps=True)).ys
    for a, b in zip(jax.tree.leaves(saved), jax.tree.leaves(steps)):
        if a is not None:
            np.testing.assert_array_equal(np.asarray(a[1:]), np.asarray(b[2:18:3]))
    first = run(S, _Theta(0.5), start(S), ts[:4], substeps=3).ys
    second = run(S, _Theta(0.5), jax.tree.map(lambda a: a[-1], first), ts[3:], substeps=3).ys
    np.testing.assert_allclose(np.concatenate([first.x, second.x[1:]]), saved.x, rtol=0,
                               atol=1e-14 * float(jnp.abs(saved.x).max()))


def test_a_sparse_system_equals_the_dense_one_with_one_factorization_per_step_size():
    """K and C on one sparse pattern: the step matrix factorized on the host (SuperLU) gives the dense trajectory to
    1e-12 (measured 1.7e-16) and its gradient in the scale of K to 1e-10 (measured 4.1e-16); one factorization for 20
    equal steps, 3 for steps of 10, 20 then 10 (time units 1e-3)."""
    dense, other = system(load=LOAD), system(load=LOAD, as_matrix=sparse)
    ts = jnp.linspace(0.0, 0.02, 21)
    before = dj.linalg.STORE.created
    x = jax.block_until_ready(run(other, _Theta(1.0), start(other), ts).ys.x)
    assert dj.linalg.STORE.created - before == 1
    np.testing.assert_allclose(x, run(dense, _Theta(1.0), start(dense), ts).ys.x, rtol=0,
                               atol=1e-12 * float(jnp.abs(x).max()))
    before = dj.linalg.STORE.created
    jax.block_until_ready(run(other, _Theta(1.0), start(other), jnp.array([0.0, 0.01, 0.03, 0.04])).ys.x)
    assert dj.linalg.STORE.created - before == 3

    def objective(scale, as_matrix):
        S = system(K=scale * K, load=LOAD, as_matrix=as_matrix)
        return jnp.sum((run(S, _Theta(1.0), start(S), ts).ys.x - 20.0) ** 2)

    np.testing.assert_allclose(jax.grad(objective)(1.0, sparse), jax.grad(objective)(1.0, jnp.asarray), rtol=1e-10)


# ------------------------------------------------------------------------------------------- refusals and failures
def test_the_refusals():
    """theta outside [1/2, 1], BacksolveAdjoint, a `SecondOrderState` given to the theta method and a `_FirstState` to
    generalized-alpha, and the theta method given to ``transient_settings``."""
    for theta in (0.4, 1.2):
        with pytest.raises(ValueError, match=r"theta must be in \[0.5, 1\]"):
            _Theta(theta)
    S = system(load=LOAD)
    with pytest.raises(ValueError, match="BacksolveAdjoint is refused"):
        jax.grad(lambda s: jnp.sum(run(system(K=s * K), _Theta(), start(S), [0.0, 0.1],
                                       adjoint=dfx.BacksolveAdjoint()).ys.x[-1]))(1.0)
    y = SecondOrderState(jnp.ones(N), jnp.ones(N), jnp.ones(N), jnp.ones(N), None, jnp.zeros(2))
    with pytest.raises(ValueError, match="integrates a _FirstState"):
        run(S, _Theta(), y, [0.0, 0.1])
    with pytest.raises(ValueError, match="integrate a SecondOrderState"):
        run(S, GeneralizedAlpha(0.5), start(S), [0.0, 0.1])
    with pytest.raises(ValueError, match="the structural schemes of an analysis are chosen by name"):
        dj.analysis.transient_settings(scheme=_Theta())


class Failing(_MatrixFirstOrderSystem):
    """The chain whose step fails after ``after`` (as a Newton that diverges)."""

    after: Any = 1.0

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        solved = _MatrixFirstOrderSystem.step_solver(self, start, t, coefficients, predicted, b, history, cache)
        return solved._replace(result=dfx.RESULTS.where(t > self.after, dfx.RESULTS.nonlinear_divergence,
                                                        solved.result))


def test_a_failed_step_stops_its_case_with_its_status():
    """Under ``jax.vmap`` with ``throw=False`` the case whose step fails stops there with its status (its states
    saved to the failed step, inf after it) and the other goes to its end, as alone."""
    ts = jnp.linspace(0.0, 0.8, 9)

    def case(after):
        S = Failing(jnp.asarray(K), jnp.asarray(C), dj.linalg.factorize(jnp.asarray(C)), LOAD, after=after)
        solution = run(S, _Theta(1.0), start(S), ts, throw=False)
        return solution.ys.x, solution.result == dfx.RESULTS.successful, solution.stats["num_steps"]

    x, successful, steps = jax.jit(jax.vmap(case))(jnp.array([0.35, 10.0]))
    assert np.asarray(successful).tolist() == [False, True] and np.asarray(steps).tolist() == [4, 8]
    assert np.all(np.isfinite(x[0, :5])) and np.all(np.isinf(x[0, 5:]))


@pytest.mark.gpu
def test_the_recurrence_on_the_gpu_equals_the_cpu():
    """The 200 steps of the recurrence test on dense matrices (the LU of JAX on the device) equal on the GPU and on
    the CPU to 1e-12 (measured 2.6e-16 relative to the largest value, 5.3e-15 at most);
    CPU 1.41 s with its compilation then 10 ms, GPU (V100S)
    3.91 s then 33 ms (T09.5, 11/12: 200 steps of 6 unknowns, the GPU is latency-bound at this size)."""
    from devices import gpu_equals_cpu

    def fn(K, C):
        S = system(K=K, C=C, load=LOAD)
        return run(S, _Theta(0.5), start(S), jnp.arange(201) * (50.0 / LAMBDA_MAX)).ys.x

    gpu_equals_cpu(fn, jnp.asarray(K), jnp.asarray(C), rtol=1e-12, atol=1e-12 * 25.0)
