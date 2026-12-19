"""The structural schemes of `integrators` (public Diffrax solvers since task T09.4, step P of the plan of 26/11) on
matrices.

`GeneralizedAlpha` against Chung and Hulbert's recurrence written again in NumPy in the accelerations (its
amplification matrix, the trajectory of a coupled, damped and loaded chain), its spectral radius at infinity rho_inf,
the trapezoidal rule at rho_inf = 1 (Cayley's map: the period error (omega h)^2 / 12, the energy conserved);
`CentralDifference` stable at 0.99 and divergent at 1.01 of its critical step, with and without damping; both
against Tsit5 at a tight tolerance; grad and jvp (``ForwardMode``) against finite differences; ``jax.vmap`` over step
sizes (each case its number of steps: the guard t1 > t0) against the loop; the saves, a restart, the held dofs, a
failed step, the factorizations of the step matrix (one per step size), sparse = dense; the refusals. Tsit5 is
`helpers.matrix_motion` (``diffrax.diffeqsolve`` on the dense matrices; ``integrators.Diffrax(K, M)`` before task TR1).
"""
from typing import Any, ClassVar

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.tree_util import Partial

import dyna_jax as dj
from dyna_jax.integrators import (TERM, CentralDifference, GeneralizedAlpha, PathSteps, SecondOrderState,
                                  SecondOrderSystem, StepSolution)
from dyna_jax.integrators._system import _MatrixSystem
from dyna_jax.linalg.sparse import SparseMatrix, SparsePattern
from helpers import directional_fd, matrix_motion

N = 6
K = 1e4 * (2.0 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))            # a chain held at both ends
M = (4.0 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)) / 6.0             # coupled (consistent)
C = np.diag([0.3, 0.1, 0.2, 0.05, 0.4, 0.1]) + 2e-5 * K                   # not proportional
W_MAX = float(np.sqrt(np.linalg.eigvals(np.linalg.solve(M, K)).real.max()))   # 322 rad/s (45 the lowest)
P = np.linspace(1.0, -0.5, N)
Q = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -2.0])
U0 = np.random.default_rng(0).normal(size=N) * 1e-3
V0 = np.random.default_rng(1).normal(size=N) * 1e-2
GA, CD = GeneralizedAlpha(0.5), CentralDifference()
PATTERN, _ = SparsePattern.from_coordinates(*[x.ravel() for x in np.indices((N, N))], N)


def wave(p, q, t):
    """The load of the tests: p sin(30 t) + q cos(70 t)."""
    return p * jnp.sin(30.0 * t) + q * jnp.cos(70.0 * t)


def sparse(A):
    """A on the one pattern of K, M and C (the step matrix combines them)."""
    return SparseMatrix(jnp.asarray(A)[PATTERN.rows, PATTERN.cols], PATTERN)


def system(K=K, M=M, C=C, load=None, as_matrix=jnp.asarray):
    n = np.shape(K)[0]
    K, M = as_matrix(K), as_matrix(M)
    C = None if C is None else as_matrix(C)
    load = Partial(wave, jnp.zeros(n), jnp.zeros(n)) if load is None else load
    return _MatrixSystem(K, M, C, dj.linalg.factorize(M), load)


def start(S, u0=U0, v0=V0, t0=0.0):
    u0, v0 = jnp.asarray(u0, jnp.float64), jnp.asarray(v0, jnp.float64)
    F = S.forces(t0, u0, v0, None, None)
    return SecondOrderState(u0, v0, S.inverse_mass(-F), F, None, jnp.zeros(2))


def run(S, solver, y0, ts, *, dt=None, substeps=1, saveat=None, adjoint=None, max_steps=4096, throw=True):
    ts = jnp.asarray(ts)
    return dfx.diffeqsolve(TERM, solver, t0=ts[0], t1=ts[-1], dt0=None, y0=y0, args=S,
                           saveat=dfx.SaveAt(ts=ts) if saveat is None else saveat,
                           stepsize_controller=PathSteps(ts, dt, substeps),
                           adjoint=dfx.RecursiveCheckpointAdjoint() if adjoint is None else adjoint,
                           max_steps=max_steps, throw=throw)


def chung_hulbert(K, M, C, f, u, v, h, n, rho, a=None):
    """Chung and Hulbert's generalized-alpha in NumPy, written in the accelerations (the library solves for du):
    (1 - a_m) M a1 + a_m M a0 + (1 - a_f) (C v1 + K u1 - f1) + a_f (C v0 + K u0 - f0) = 0 with Newmark's relations;
    [u, v, a] each [n + 1, dofs]."""
    a_m, a_f = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
    g, b = 0.5 - a_m + a_f, 0.25 * (1.0 - a_m + a_f) ** 2
    a = np.linalg.solve(M, f(0.0) - C @ v - K @ u) if a is None else a
    A = (1.0 - a_m) * M + (1.0 - a_f) * (g * h * C + b * h**2 * K)
    out = [(u, v, a)]
    for i in range(n):
        u_p, v_p = u + h * v + h**2 * (0.5 - b) * a, v + h * (1.0 - g) * a
        rhs = (-a_m * M @ a - (1.0 - a_f) * (C @ v_p + K @ u_p - f((i + 1) * h))
               - a_f * (C @ v + K @ u - f(i * h)))
        a1 = np.linalg.solve(A, rhs)
        u, v, a = u_p + b * h**2 * a1, v_p + g * h * a1, a1
        out.append((u, v, a))
    return [np.array(x) for x in zip(*out)]


def energy(ys, K=K, M=M):
    u, v = np.asarray(ys.u), np.asarray(ys.v)
    return 0.5 * np.einsum("ti,ij,tj->t", v, M, v) + 0.5 * np.einsum("ti,ij,tj->t", u, K, u)


# ------------------------------------------------------------------------------------------- generalized-alpha
@pytest.mark.parametrize("rho", [1.0, 0.8, 0.5, 0.0])
def test_generalized_alpha_is_chung_and_hulbert_and_damps_to_rho_inf(rho):
    """The amplification matrix of `GeneralizedAlpha` in (u, v, a), one step of the solver from each unit state on
    u'' + omega^2 u = 0, is that of the NumPy recurrence to 1e-12 of each row at omega h from 0.1 to 1e6 (measured
    6.1e-16 at most); its spectral radius tends to rho_inf as (omega h)^(-2/3) (a triple root at infinity): within
    2e-4 of it at omega h = 1e6 (measured 7.8e-5 for 0.5 and 0.8, 1.0e-4 for 0), 1 at rho_inf = 1 at every step
    size. On the chain (coupled mass, damping not proportional, a load) 200 steps of u, v and a equal the recurrence
    to 1e-11 of their largest value (measured 3.6e-12 at rho_inf = 1, 6.0e-13 below), at 0.5 and 20 times the
    critical step of central differences."""
    for wh in (0.1, 10.0, 1e3, 1e6):
        S = system(K=[[wh**2]], M=[[1.0]], C=None)

        def step(e):
            u, v, a = e[0:1], e[1:2], e[2:3]
            y0 = SecondOrderState(u, v, a, S.forces(0.0, u, v, None, None), None, jnp.zeros(2))
            ys = run(S, GeneralizedAlpha(rho), y0, jnp.array([0.0, 1.0])).ys
            return jnp.concatenate([ys.u[-1], ys.v[-1], ys.a[-1]])

        measured = np.asarray(jax.vmap(step, out_axes=1)(jnp.eye(3)))
        expected = np.stack([np.concatenate([x[1] for x in chung_hulbert(
            np.array([[wh**2]]), np.eye(1), np.zeros((1, 1)), lambda t: np.zeros(1), e[0:1], e[1:2], 1.0, 1, rho,
            a=e[2:3])]) for e in np.eye(3)], 1)
        scale = np.abs(expected).max(axis=1, keepdims=True)         # the rows u, v, a: 1, omega, omega^2
        np.testing.assert_allclose(measured / scale, expected / scale, rtol=0, atol=1e-12)
        radius = np.abs(np.linalg.eigvals(measured)).max()
        if rho == 1.0:
            np.testing.assert_allclose(radius, 1.0, atol=1e-12)
    assert abs(radius - rho) < 2e-4
    S = system(load=Partial(wave, jnp.asarray(P), jnp.asarray(Q)))
    for factor in (0.5, 20.0):
        h = factor * 2.0 / W_MAX
        ys = run(S, GeneralizedAlpha(rho), start(S), jnp.arange(201) * h).ys
        expected = chung_hulbert(K, M, C, lambda t: np.asarray(wave(P, Q, t)), U0, V0, h, 200, rho)
        for actual, reference in zip((ys.u, ys.v, ys.a), expected):
            assert float(np.abs(actual - reference).max() / np.abs(reference).max()) < 1e-11


def test_the_trapezoidal_rule_at_rho_one_its_period_error_and_its_energy():
    """At rho_inf = 1 generalized-alpha is the trapezoidal rule: a free oscillator equals Cayley's map in NumPy to
    1e-12 over 2000 steps (measured 1.3e-13), and the period measured on its trajectory (u_n+1 + u_n-1 = 2 cos(theta)
    u_n by least squares) is longer by the trapezoid's 2 arctan(omega h / 2) to 1e-8, that is (omega h)^2 / 12 to
    within (omega h)^2 / 10 of it (measured 0.99983, 0.99933 and 0.99735 times it at omega h = 0.05, 0.1 and 0.2). On
    the chain without damping nor load the energy is conserved to 1e-10 (measured 1e-14 at omega_max h = 0.5,
    1.6e-11 at 50); at rho_inf = 0.5 it is not."""
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    for wh in (0.05, 0.1, 0.2):
        S = system(K=[[1.0]], M=[[1.0]], C=None)
        ys = run(S, GeneralizedAlpha(1.0), start(S, [1.0], [0.0]), jnp.arange(2001) * wh).ys
        step = np.linalg.solve(np.eye(2) - 0.5 * wh * A, np.eye(2) + 0.5 * wh * A)
        cayley = [np.array([1.0, 0.0])]
        for _ in range(2000):
            cayley.append(step @ cayley[-1])
        np.testing.assert_allclose(np.concatenate([ys.u, ys.v], 1), np.array(cayley), rtol=0, atol=1e-12)
        u = np.asarray(ys.u[:, 0])
        theta = np.arccos(np.sum(u[1:-1] * (u[2:] + u[:-2])) / (2.0 * np.sum(u[1:-1] ** 2)))
        error = wh / theta - 1.0
        np.testing.assert_allclose(error, wh / (2.0 * np.arctan(wh / 2.0)) - 1.0, rtol=1e-8)
        assert abs(error / (wh**2 / 12.0) - 1.0) < wh**2 / 10.0
    S = system(C=None)
    for wh in (0.5, 50.0):
        ts = jnp.arange(1001) * wh / W_MAX
        E = energy(run(S, GeneralizedAlpha(1.0), start(S), ts).ys)
        assert np.abs(E / E[0] - 1.0).max() < 1e-10
        E = energy(run(S, GA, start(S), ts).ys)
        assert np.abs(E / E[0] - 1.0).max() > 0.1


# ------------------------------------------------------------------------------------------- central differences
@pytest.mark.parametrize("beta", [0.0, 2e-3])
def test_central_differences_stable_below_their_critical_step_and_divergent_above(beta):
    """The critical step of `CentralDifference` with a damping beta K on v_n+1/2 is 2 / omega_max (sqrt(1 + xi^2) -
    xi), xi = beta omega_max / 2 (0 and 0.32 here): 2000 steps on the chain at 0.99 of it stay bounded (max |u| below
    3 max |u0|; measured 1.3 and 1.0), at 1.01 they diverge (beyond 1e20 max |u0|; measured 8.5e243 and 6.6e51)."""
    S = system(C=beta * K)
    xi = beta * W_MAX / 2.0
    critical = 2.0 / W_MAX * (np.sqrt(1.0 + xi**2) - xi)
    for factor in (0.99, 1.01):
        u = run(S, CD, start(S), jnp.arange(2001) * factor * critical).ys.u
        growth = float(jnp.abs(u).max() / np.abs(U0).max())
        assert growth < 3.0 if factor < 1.0 else growth > 1e20


# ------------------------------------------------------------------------------------------- both schemes
@pytest.mark.slow
def test_second_order_against_tsit5():
    """On the chain with its load over 0.1 s (11 saved instants), against Tsit5 at rtol 1e-12 (`matrix_motion`),
    the error relative to the largest displacement as h is halved from 0.01 / 16 (omega_max h = 0.2) to 0.01 / 64
    (the high modes of the random start have run 5 periods): generalized-alpha (rho_inf 0.5 and 1, with and without
    damping) and central differences without damping converge at order 2 (log2 of the ratio of the errors within
    [1.9, 2.1], measured 1.990 to 2.002), to 1.2e-3 to 3.7e-3 at the finest step; central differences with the
    damping on v_n+1/2 (the decision's form, whose critical step is 2 / omega_max (sqrt(1 + xi^2) - xi)) are of order
    1 in the damping: their orders fall toward 1 (measured 1.74 then 1.58, 2.4e-3 at the finest step)."""
    ts = jnp.linspace(0.0, 0.1, 11)
    load = Partial(wave, jnp.asarray(P), jnp.asarray(Q))
    for damping in (C, None):
        reference = matrix_motion(K, M, ts, load, C=damping, start=(U0, V0), rtol=1e-12, atol=1e-15)
        S = system(C=damping, load=load)
        for solver in (GA, GeneralizedAlpha(1.0), CD):
            errors = np.array([float(jnp.abs(run(S, solver, start(S), ts, dt=0.01 / n).ys.u - reference).max()
                                     / jnp.abs(reference).max()) for n in (16, 32, 64)])   # one compilation
            orders = np.log2(errors[:-1] / errors[1:])
            if solver is CD and damping is not None:
                assert np.all((orders > 0.9) & (orders < 1.9)) and orders[1] < orders[0]
            else:
                assert np.all((orders > 1.9) & (orders < 2.1))


@pytest.mark.parametrize("solver", [GA, CD], ids=["generalized-alpha", "central-differences"])
def test_gradients_and_forward_mode(solver):
    """grad of a loss over 11 saved instants (``RecursiveCheckpointAdjoint``) in the scales of K, C, the load, u0 and
    v0, against central differences along a direction to 1e-7 (measured 5.3e-11 and 4.1e-11); jvp (``ForwardMode``)
    equal to it to 1e-12 (measured 1.2e-16 and 2.6e-16)."""
    ts = jnp.linspace(0.0, 0.05, 11)
    direction = jnp.array([0.3, -0.5, 0.7, 0.2, -0.4])

    def loss(p, adjoint=None):
        S = system(K=p[0] * K, C=p[1] * C, load=Partial(wave, p[2] * P, jnp.asarray(Q)))
        ys = run(S, solver, start(S, p[3] * U0, p[4] * V0), ts, substeps=4, adjoint=adjoint).ys
        return jnp.sum(ys.u**2) * 1e6 + jnp.sum(ys.v**2) * 1e3

    p = jnp.array([1.1, 0.9, 1.2, 1.05, 0.95])
    gradient = jnp.vdot(jax.jit(jax.grad(loss))(p), direction)
    fd = directional_fd(jax.jit(loss), p, direction, 1e-5)
    tangent = jax.jit(lambda p: jax.jvp(lambda q: loss(q, dfx.ForwardMode()), (p,), (direction,))[1])(p)
    np.testing.assert_allclose(gradient, fd, rtol=1e-7)
    np.testing.assert_allclose(tangent, gradient, rtol=1e-12)


@pytest.mark.parametrize("solver", [GA, CD], ids=["generalized-alpha", "central-differences"])
def test_vmap_over_step_sizes(solver):
    """``PathSteps(ts, dt)`` under ``jax.vmap`` over dt = 1e-3, 2.5e-3 and 4e-3 on 5 intervals of 10 ms: 50, 20 and
    15 steps (each case its own number; the cases done step masked with t1 = t0, the guard), counted by Diffrax and in
    the state; the final state and the gradient in the scale of K equal the loop to 1e-13 (measured 1.4e-15 and
    2.9e-15 at most), finite."""
    ts = jnp.linspace(0.0, 0.05, 6)
    load = Partial(wave, jnp.asarray(P), jnp.asarray(Q))

    def final(scale, dt):
        S = system(K=scale * K, load=load)
        solution = run(S, solver, start(S), ts, dt=dt, saveat=dfx.SaveAt(t1=True))
        return solution.ys.u[-1], solution.ys.counts[-1, 1], solution.stats["num_steps"]

    dts = jnp.array([1e-3, 2.5e-3, 4e-3])
    u, counts, steps = jax.jit(jax.vmap(final, in_axes=(None, 0)))(1.0, dts)
    assert np.asarray(counts).tolist() == [50, 20, 15] and np.asarray(steps).tolist() == [50, 20, 15]

    def objective(scale, dt):
        return jnp.sum(final(scale, dt)[0] ** 2) * 1e6

    batched = jax.jit(jax.vmap(jax.grad(objective), in_axes=(None, 0)))(1.0, dts)
    assert np.all(np.isfinite(batched))
    for i, dt in enumerate(dts):
        alone = jax.jit(final)(1.0, dt)[0]
        np.testing.assert_allclose(u[i], alone, rtol=0, atol=1e-13 * float(jnp.abs(alone).max()))
        np.testing.assert_allclose(batched[i], jax.jit(jax.grad(objective))(1.0, dt), rtol=1e-13)


@pytest.mark.parametrize("solver", [GA, CD], ids=["generalized-alpha", "central-differences"])
def test_an_empty_first_step_is_masked(solver):
    """A path whose first instant is repeated makes a first step of size 0: masked (t1 = t0), it is made with a
    finite size and dropped, and the solve and its gradient in the scale of K equal those of the path without the
    repeat (with the size 0 kept, the step matrix of generalized-alpha was not finite and its NaN reached the
    gradient through ``jnp.where``)."""
    ts = jnp.linspace(0.0, 0.04, 5)

    def final(scale, ts):
        S = system(K=scale * K, load=Partial(wave, jnp.asarray(P), jnp.asarray(Q)))
        return run(S, solver, start(S), ts, substeps=2, saveat=dfx.SaveAt(t1=True)).ys

    repeated = jnp.concatenate([ts[:1], ts])
    alone, again = final(1.0, ts), final(1.0, repeated)
    assert np.all(np.isfinite(again.a[-1])) and np.asarray(again.counts[-1, 1]) == 8
    np.testing.assert_allclose(again.u[-1], alone.u[-1], rtol=0, atol=1e-15 * float(jnp.abs(alone.u).max()))

    def objective(scale, ts):
        return jnp.sum(final(scale, ts).u[-1] ** 2) * 1e6

    np.testing.assert_allclose(jax.grad(objective)(1.0, repeated), jax.grad(objective)(1.0, ts), rtol=1e-13)


@pytest.mark.parametrize("solver", [GA, CD], ids=["generalized-alpha", "central-differences"])
def test_saves_are_the_states_of_the_steps_and_a_restart_is_exact(solver):
    """``SaveAt(ts=path)`` with 3 steps per interval equals ``SaveAt(steps=True)`` every third step bit for bit
    (`_StepEnds`: exact at the ends of a step), its first row the start; two windows, the second started from the
    state saved at the end of the first, equal one run to 1e-14 (bit for bit in central differences; in
    generalized-alpha the factorization of the restart is made for its first step, equal to the one of the run to
    round-off: measured 6.9e-16), the counts of the steps going on."""
    S = system(load=Partial(wave, jnp.asarray(P), jnp.asarray(Q)))
    ts = jnp.linspace(0.0, 0.04, 9)
    y0 = start(S)
    on_path = run(S, solver, y0, ts, substeps=3).ys
    steps = run(S, solver, y0, ts, substeps=3, saveat=dfx.SaveAt(steps=True), max_steps=30).ys
    for a, b, c in zip(jax.tree.leaves(on_path), jax.tree.leaves(steps), jax.tree.leaves(y0)):
        assert np.array_equal(a[1:], b[2:24:3]) and np.array_equal(a[0], c)
    first = run(S, solver, y0, ts[:5], substeps=3).ys
    second = run(S, solver, jax.tree.map(lambda x: x[-1], first), ts[4:], substeps=3).ys
    for a, b, c in zip(jax.tree.leaves(on_path), jax.tree.leaves(first), jax.tree.leaves(second)):
        restarted = np.concatenate([b, c[1:]])
        np.testing.assert_allclose(a, restarted, rtol=0, atol=1e-14 * np.abs(a).max())
    assert np.asarray(on_path.counts[-1]).tolist() == [24.0 if solver is GA else 0.0, 24.0]


@pytest.mark.slow
def test_a_sparse_system_equals_the_dense_one_with_one_factorization_per_step_size():
    """K, M and C on one sparse pattern: the step matrix of generalized-alpha factorized on the host (SuperLU, kept in
    the cache of `_MatrixSystem.prepare`) gives the dense trajectory to 1e-12 and its gradient in the scale of K to
    1e-10 (measured 5.9e-16 and 6.7e-16); one factorization per change of the step size: 1 for 20 equal steps (an
    exact comparison of the coefficients made 8: `_system.SAME_STEP`), 3 for steps of 10, 20 then 10 ms."""
    load = Partial(wave, jnp.asarray(P), jnp.asarray(Q))
    dense, other = system(load=load), system(load=load, as_matrix=sparse)
    ts = jnp.linspace(0.0, 0.02, 21)
    before = dj.linalg.STORE.created
    u = jax.block_until_ready(run(other, GA, start(other), ts).ys.u)
    assert dj.linalg.STORE.created - before == 1
    np.testing.assert_allclose(u, run(dense, GA, start(dense), ts).ys.u, rtol=0,
                               atol=1e-12 * float(jnp.abs(u).max()))
    before = dj.linalg.STORE.created
    jax.block_until_ready(run(other, GA, start(other), jnp.array([0.0, 0.01, 0.03, 0.04])).ys.u)
    assert dj.linalg.STORE.created - before == 3

    def objective(scale, as_matrix):
        S = system(K=scale * K, load=load, as_matrix=as_matrix)
        return jnp.sum(run(S, GA, start(S), ts).ys.u ** 2) * 1e6

    np.testing.assert_allclose(jax.grad(objective)(1.0, sparse), jax.grad(objective)(1.0, jnp.asarray), rtol=1e-10)


# ------------------------------------------------------------------------------------------- held dofs
BASE = 40.0                                     # rad/s, the imposed motion of dof 0: A sin(BASE t)
K3 = 1e4 * np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
C_BASED = 1e-4 * K3 + np.diag([0.0, 0.2, 0.1])


class Based(SecondOrderSystem):
    """Two masses on a base whose motion is imposed: dof 0 held at A sin(BASE t), coupled to dof 1 by the stiffness,
    the damping and (consistent M) the mass; the step on the free rows, the held ones put in du."""

    K: Any
    M: Any
    C: Any
    amplitude: Any
    held: ClassVar[np.ndarray] = np.array([True, False, False])

    def imposed(self, t):
        return jnp.zeros(3).at[0].set(self.amplitude * jnp.sin(BASE * t))

    def inertia(self, a):
        return self.M @ a

    def inverse_mass(self, r):
        return jnp.zeros(3).at[1:].set(jnp.linalg.solve(self.M[1:, 1:], r[1:]))

    def forces(self, t, u, v, history, cache):
        return self.K @ u + self.C @ v

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        held = jnp.where(self.held, self.imposed(t) - u_hat, 0.0)
        r = c_a * self.inertia(held) + c_u * self.forces(t, u_hat + held, v_hat + (c_v / c_u) * held, None, None) + b
        S = c_a * self.M + c_v * self.C + c_u * self.K
        du = held.at[1:].add(-jnp.linalg.solve(S[1:, 1:], r[1:]))
        forces = self.forces(t, u_hat + du, v_hat + (c_v / c_u) * du, None, None)
        return StepSolution(du, forces, history, jnp.asarray(1), dfx.RESULTS.successful)


@pytest.mark.parametrize("solver", [GA, CD], ids=["generalized-alpha", "central-differences"])
def test_held_dofs_follow_their_imposed_motion(solver):
    """A base excited at A sin(BASE t) under two masses (the mass consistent in generalized-alpha, lumped in central
    differences): the free dofs converge at order 2 to Tsit5 on their equation with the imposed motion as a load
    (measured 1.97 to 2.01); the held u is the imposed one exactly; in generalized-alpha its v and a, Newmark's
    relations on the imposed u, converge at order 2 to A BASE cos(BASE t) and to the imposed acceleration at t +
    (alpha_m - alpha_f) h (measured 2.0000 to 2.0003), the acceleration of generalized-alpha being of order 1 at t
    itself (measured 0.9999); in central differences (without damping: its damping on v_n+1/2 is of order 1) its v is
    (u_n+1 - u_n) / h and its a zero."""
    M3 = np.array([[2.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 2.0]]) / 6.0
    C3 = C_BASED
    if solver is CD:
        M3, C3 = np.diag(M3.sum(1)), 0.0 * C3
    A = 1e-3
    S = Based(jnp.asarray(K3), jnp.asarray(M3), jnp.asarray(C3), A)
    alpha_m, alpha_f = 0.0, 1.0 / 3.0                       # rho_inf = 0.5
    u0, v0 = jnp.array([0.0, 2e-4, -1e-4]), jnp.array([A * BASE, 0.0, 1e-2])
    F0 = S.forces(0.0, u0, v0, None, None)
    y0 = SecondOrderState(u0, v0, S.inverse_mass(-F0), F0, None, jnp.zeros(2))   # the imposed acceleration: 0 at t 0
    ts = jnp.linspace(0.0, 0.1, 11)

    def base(t):
        return A * jnp.array([jnp.sin(BASE * t), BASE * jnp.cos(BASE * t), -BASE**2 * jnp.sin(BASE * t)])

    def coupling(t):
        u, v, a = base(t)
        return -(M3[1:, 0] * a + C3[1:, 0] * v + K3[1:, 0] * u)

    reference = matrix_motion(K3[1:, 1:], M3[1:, 1:], ts, coupling, C=C3[1:, 1:], start=(u0[1:], v0[1:]),
                              rtol=1e-12, atol=1e-15)
    imposed = jax.vmap(base)(ts)
    errors = []
    for substeps in (16, 32, 64):
        ys = run(S, solver, y0, ts, dt=0.01 / substeps).ys                  # one compilation
        np.testing.assert_allclose(ys.u[:, 0], imposed[:, 0], rtol=0, atol=1e-18)
        errors.append([float(jnp.abs(ys.u[:, 1:] - reference).max() / jnp.abs(reference).max())])
        if solver is GA:
            shifted = -A * BASE**2 * jnp.sin(BASE * (ts + (alpha_m - alpha_f) * 0.01 / substeps))
            errors[-1] += [float(jnp.abs(ys.v[:, 0] - imposed[:, 1]).max() / (A * BASE)),
                           float(jnp.abs(ys.a[1:, 0] - shifted[1:]).max() / (A * BASE**2)),
                           float(jnp.abs(ys.a[1:, 0] - imposed[1:, 2]).max() / (A * BASE**2))]
        else:
            h = 0.01 / substeps
            difference = A * (jnp.sin(BASE * ts[1:]) - jnp.sin(BASE * (ts[1:] - h))) / h
            np.testing.assert_allclose(ys.v[1:, 0], difference, rtol=1e-9)
            assert np.all(np.asarray(ys.a[1:, 0]) == 0.0)
    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all((orders[:, :3] > 1.9) & (orders[:, :3] < 2.1))
    if solver is GA:
        assert np.all((orders[:, 3] > 0.9) & (orders[:, 3] < 1.1))


def test_a_system_with_held_dofs_implements_imposed():
    class Unimposed(_MatrixSystem):
        held: ClassVar[np.ndarray] = np.array([True] + [False] * (N - 1))

    with pytest.raises(TypeError, match="it must implement imposed"):
        Unimposed(jnp.asarray(K), jnp.asarray(M), None, dj.linalg.factorize(jnp.asarray(M)),
                  Partial(wave, jnp.zeros(N), jnp.zeros(N)))


# ------------------------------------------------------------------------------------------- failures and refusals
class Failing(_MatrixSystem):
    """The chain whose step fails after ``after`` (as a Newton that diverges)."""

    after: Any = 1.0

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        solved = _MatrixSystem.step_solver(self, start, t, coefficients, predicted, b, history, cache)
        return solved._replace(result=dfx.RESULTS.where(t > self.after, dfx.RESULTS.nonlinear_divergence,
                                                        solved.result))


def test_a_failed_step_stops_its_case_with_its_status():
    """A step whose `step_solver` fails returns its result: under ``jax.vmap`` with ``throw=False`` Diffrax stops that
    case there (its states saved to the failed step, inf after it, its status) and the other case goes to its end, as
    alone."""
    ts = jnp.linspace(0.0, 0.04, 9)

    def case(after):
        S = Failing(jnp.asarray(K), jnp.asarray(M), jnp.asarray(C), dj.linalg.factorize(jnp.asarray(M)),
                    Partial(wave, jnp.asarray(P), jnp.asarray(Q)), after=after)
        solution = run(S, GA, start(S), ts, throw=False)
        return solution.ys.u, solution.result == dfx.RESULTS.successful, solution.stats["num_steps"]

    u, successful, steps = jax.jit(jax.vmap(case))(jnp.array([0.015, 1.0]))
    assert np.asarray(successful).tolist() == [False, True] and np.asarray(steps).tolist() == [4, 8]
    assert np.all(np.isfinite(u[0, :5])) and np.all(np.isinf(u[0, 5:]))
    S = system(load=Partial(wave, jnp.asarray(P), jnp.asarray(Q)))
    alone = run(S, GA, start(S), ts).ys.u
    np.testing.assert_allclose(u[1], alone, rtol=0, atol=1e-13 * float(jnp.abs(alone).max()))


def test_refusals():
    """BacksolveAdjoint (its backward pass integrates an adjoint state with the solver), rho_inf out of [0, 1],
    substeps not a positive integer."""
    ts = jnp.linspace(0.0, 0.01, 3)

    def final(scale):
        S = system(K=scale * K)
        return jnp.sum(run(S, GA, start(S), ts, adjoint=dfx.BacksolveAdjoint()).ys.u[-1])

    final(1.0)                                  # the forward pass is that of the other adjoints
    with pytest.raises(ValueError, match="BacksolveAdjoint is refused"):
        jax.grad(final)(1.0)
    for wrong in (-0.1, 1.5):
        with pytest.raises(ValueError, match="rho_inf must be in"):
            GeneralizedAlpha(wrong)
    for wrong in (0, 2.0, True):
        with pytest.raises(ValueError, match="substeps must be an integer"):
            PathSteps(ts, substeps=wrong)

