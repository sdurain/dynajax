"""The public protocol of the second-order systems and the schemes of `dyna_jax.integrators` (task T09.4, decision
``docs/decisions/2026-12-16-public-protocol.md``), seen as a user sees them: systems written here, outside the
library, integrated by ``diffrax.diffeqsolve`` with `TERM`, `GeneralizedAlpha` or `CentralDifference` and `PathSteps`.

The references are independent of the schemes: Tsit5 of Diffrax at rtol 1e-12 on the first-order form of the Duffing
oscillator (its vector field written here), Chung and Hulbert's recurrence and the recurrence of central differences
in NumPy (`test_schemes.chung_hulbert`, `leapfrog` here) on the chain of `tests/test_schemes.py`, the analysis of the
same matrices (`analysis.transient_analysis` of a `model.MatrixModel`, the one entry of the time of matrices), central
finite differences for ``jax.grad``, the loop for ``jax.vmap``. The example of the package docstring runs here.
"""
import dataclasses
import re
import textwrap
from typing import Any, ClassVar

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from devices import gpu_equals_cpu
from dyna_jax.integrators import (TERM, CentralDifference, GeneralizedAlpha, PathSteps, SecondOrderState,
                                  SecondOrderSystem, StepSolution)
from test_schemes import C, K, M, P, Q, U0, V0, W_MAX, chung_hulbert, wave

#: The Duffing oscillator of the tests: m a + c v + k u + k3 u^3 = cos(t), from u0 = 0.1 at rest, over 10 s.
DUFFING = dict(m=1.0, c=0.1, k=1.0, k3=0.5)
TS = jnp.linspace(0.0, 10.0, 11)
#: The Newton steps of the step of `Duffing`, from du = 0 (against 12 of them: 1.1e-15 in 2 at the steps of 1/16 s,
#: 3.8e-16 in 3 at the steps of 0.025 s of the example of the package; 0 in 6).
NEWTON = 6


class Duffing(SecondOrderSystem):
    """m a + c v + k u + k3 u^3 = cos(t): a system of the user, written outside the library, its scalar Newton."""

    m: Any
    c: Any
    k: Any
    k3: Any
    held: ClassVar[None] = None

    def inertia(self, a):
        return self.m * a

    def inverse_mass(self, r):
        return r / self.m

    def forces(self, t, u, v, history, cache):
        return self.c * v + self.k * u + self.k3 * u**3 - jnp.cos(t)

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted

        def newton(_, du):
            u, v = u_hat + du, v_hat + (c_v / c_u) * du
            residual = c_a * self.m * du + c_u * self.forces(t, u, v, history, cache) + b
            return du - residual / (c_a * self.m + c_v * self.c + c_u * (self.k + 3.0 * self.k3 * u**2))

        du = jax.lax.fori_loop(0, NEWTON, newton, jnp.zeros_like(u_hat))
        forces = self.forces(t, u_hat + du, v_hat + (c_v / c_u) * du, history, cache)
        return StepSolution(du, forces, history, jnp.asarray(NEWTON), dfx.RESULTS.successful)


class Chain(SecondOrderSystem):
    """M a + C v + K u = p sin(30 t) + q cos(70 t) on dense matrices: the chain of `tests/test_schemes.py` written as a
    system of the user, its step a dense solve of the step matrix c_a M + c_v C + c_u K."""

    K: Any
    M: Any
    C: Any
    p: Any
    q: Any
    held: ClassVar[None] = None

    def inertia(self, a):
        return self.M @ a

    def inverse_mass(self, r):
        return jnp.linalg.solve(self.M, r)

    def forces(self, t, u, v, history, cache):
        return self.K @ u + self.C @ v - wave(self.p, self.q, t)

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        S = c_a * self.M + c_v * self.C + c_u * self.K
        du = jnp.linalg.solve(S, -(c_u * self.forces(t, u_hat, v_hat, history, cache) + b))
        forces = self.forces(t, u_hat + du, v_hat + (c_v / c_u) * du, history, cache)
        return StepSolution(du, forces, history, jnp.asarray(1), dfx.RESULTS.successful)


def chain(scale=1.0) -> Chain:
    """The chain, its K times ``scale``."""
    return Chain(*(jnp.asarray(x, jnp.float64) for x in (scale * K, M, C, P, Q)))


def start(system, u0, v0, t0=0.0) -> SecondOrderState:
    """The start of the docstring of `SecondOrderState`: a0 from the equation."""
    u0, v0 = jnp.asarray(u0, jnp.float64), jnp.asarray(v0, jnp.float64)
    F0 = system.forces(t0, u0, v0, None, None)
    return SecondOrderState(u0, v0, system.inverse_mass(-F0), F0, None, jnp.zeros(2))


def solve(system, scheme, y0, ts, substeps=1, *, dt=None, max_steps=None):
    """The recipe of the package: ``diffeqsolve`` from ts[0] to ts[-1], ``dt0=None``, ``max_steps`` the steps
    (``substeps`` per interval, or steps of at most ``dt``: ``max_steps`` given then)."""
    ts = jnp.asarray(ts, jnp.float64)
    return dfx.diffeqsolve(TERM, scheme, ts[0], ts[-1], None, y0, args=system,
                           stepsize_controller=PathSteps(ts, dt, substeps), saveat=dfx.SaveAt(ts=ts),
                           max_steps=substeps * (ts.shape[0] - 1) if max_steps is None else max_steps)


@jax.jit
def duffing(k3=DUFFING["k3"], dt=1.0 / 16.0):
    """The displacements [11, 1] of the Duffing oscillator by ``GeneralizedAlpha(1.0)``, steps of ``dt`` (traced:
    one compilation for every step size, at most 64 steps per second)."""
    system = Duffing(DUFFING["m"], DUFFING["c"], DUFFING["k"], k3)
    return solve(system, GeneralizedAlpha(1.0), start(system, [0.1], [0.0]), TS, dt=dt, max_steps=640).ys.u


def tsit5_duffing():
    """The reference: Tsit5 at rtol 1e-12 on the first-order form y = (u, v), its vector field written here."""
    m, c, k, k3 = DUFFING.values()

    def field(t, y, args):
        u, v = y
        return v, (jnp.cos(t) - c * v - k * u - k3 * u**3) / m

    y0 = (jnp.array([0.1]), jnp.zeros(1))
    return dfx.diffeqsolve(dfx.ODETerm(field), dfx.Tsit5(), TS[0], TS[-1], 1e-3, y0, saveat=dfx.SaveAt(ts=TS),
                           stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-14),
                           max_steps=100_000).ys[0]


def leapfrog(K, M, C, f, u, v, h, n):
    """Central differences in NumPy, the damping on v_n+1/2: [u, v, a] each [n + 1, dofs]."""
    a = np.linalg.solve(M, f(0.0) - C @ v - K @ u)
    out = [(u, v, a)]
    for i in range(n):
        half = v + 0.5 * h * a
        u = u + h * half
        a = np.linalg.solve(M, f((i + 1) * h) - C @ half - K @ u)
        v = half + 0.5 * h * a
        out.append((u, v, a))
    return [np.array(x) for x in zip(*out)]


def gap(actual, reference) -> float:
    """The largest gap relative to the largest value of the reference."""
    return float(np.abs(np.asarray(actual) - reference).max() / np.abs(reference).max())


# ------------------------------------------------------------------------------------------- a system of the user
def test_a_system_of_the_user_converges_at_order_two_with_its_gradient():
    """The Duffing oscillator written here (`Duffing`, its scalar Newton of 6 steps) by ``GeneralizedAlpha(1.0)``
    over 10 s, 11 saved instants, against Tsit5 at rtol 1e-12 on its first-order form: the error relative to the
    largest displacement as the step is halved from 1/16 to 1/64 s converges at order 2 (log2 of the ratios in [1.9,
    2.1]; measured 2.003 and 2.001, the errors 3.9e-3, 9.8e-4 and 2.5e-4). ``jax.grad`` of the sum of u^2 over the
    saves in k3 equals central differences (step 1e-5) to 1e-7 (measured 1.7e-10)."""
    reference = np.asarray(tsit5_duffing())
    errors = np.array([gap(duffing(dt=1.0 / n), reference) for n in (16, 32, 64)])
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all((orders > 1.9) & (orders < 2.1)), (errors, orders)

    def loss(k3):
        return jnp.sum(duffing(k3) ** 2)

    k3 = jnp.asarray(DUFFING["k3"])
    gradient = float(jax.grad(loss)(k3))
    fd = (float(loss(k3 + 1e-5)) - float(loss(k3 - 1e-5))) / 2e-5
    np.testing.assert_allclose(gradient, fd, rtol=1e-7)


def test_a_solve_passes_jit_vmap_eval_shape_and_repr():
    """The solve of a system of the user under ``jax.jit``, ``jax.vmap`` over k3 (3 cases) equal to the loop to 1e-13
    of the largest displacement (measured 0), ``jax.eval_shape`` (the shapes of `SecondOrderState` without a solve),
    and the reprs of the public names (short, with their values)."""
    k3s = jnp.array([0.0, 0.5, 1.0])
    final = jax.jit(lambda k3: duffing(k3, 0.25))
    batched = jax.vmap(final)(k3s)
    looped = jnp.stack([final(k3) for k3 in k3s])
    assert gap(batched, np.asarray(looped)) <= 1e-13
    system = Duffing(**DUFFING)
    shapes = jax.eval_shape(lambda: solve(system, GeneralizedAlpha(0.5), start(system, [0.1], [0.0]), TS, 4).ys)
    assert isinstance(shapes, SecondOrderState)
    assert shapes.u.shape == (11, 1) and shapes.counts.shape == (11, 2) and shapes.history is None
    assert repr(GeneralizedAlpha(0.5)) == "GeneralizedAlpha(rho_inf=0.5)"
    assert repr(CentralDifference()) == "CentralDifference()"
    assert repr(PathSteps(TS, substeps=4)).startswith("PathSteps(ts=f64[11]")
    assert repr(system).startswith("Duffing(m=1.0")
    assert "u=" in repr(start(system, [0.1], [0.0]))


def test_held_realized_as_a_field_is_the_first_field():
    """`SecondOrderSystem.held` is an ``eqx.AbstractVar``: realized as a field, it is the first field of the subclass
    (the docstring: build such a system by keywords), by position the fields shift by one."""

    class Based(SecondOrderSystem):
        K: Any
        held: tuple = eqx.field(static=True)

        def imposed(self, t):
            return jnp.zeros(2)

        def inertia(self, a):
            return a

        def inverse_mass(self, r):
            return jnp.where(jnp.asarray(self.held), 0.0, r)

        def forces(self, t, u, v, history, cache):
            return self.K @ u

        def step_solver(self, start, t, coefficients, predicted, b, history, cache):
            raise NotImplementedError

    assert [f.name for f in dataclasses.fields(Based)] == ["held", "K"]
    system = Based(K=jnp.eye(2), held=(True, False))
    assert system.held == (True, False) and system.K.shape == (2, 2)


# ------------------------------------------------------------------------------------------- matrices
def test_the_public_schemes_on_matrices_equal_the_recurrences_and_the_matrix_model():
    """The chain of `tests/test_schemes.py` (coupled mass, damping not proportional, a load p sin(30 t) + q cos(70 t))
    written as a system of the user (`Chain`), 200 steps at 0.5 times the critical step of central differences:

    - ``GeneralizedAlpha(0.5)`` equals Chung and Hulbert's recurrence in NumPy to 1e-11 of the largest value of u, v
      and a (measured 4.1e-15), and ``transient_analysis`` of the same matrices as a `model.MatrixModel` (the one
      entry of the time of matrices, its loads the shapes p and q and their scales functions of time) to 1e-12
      (measured 3.3e-14);
    - ``CentralDifference()`` equals its recurrence in NumPy to 1e-11 (measured 1.8e-14);
    - a second solve of other values (K times 1.1, another start) compiles nothing again (the cache of
      ``diffrax.diffeqsolve``);
    - an instance of a scheme is refused by ``transient_settings``, which chooses them by name (the message says
      where the instances go)."""
    h = 0.5 * 2.0 / W_MAX
    ts = jnp.arange(201) * h
    system = chain()
    load = lambda t: np.asarray(wave(P, Q, t))                      # noqa: E731
    ys = solve(system, GeneralizedAlpha(0.5), start(system, U0, V0), ts).ys
    expected = chung_hulbert(K, M, C, load, U0, V0, h, 200, 0.5)
    assert max(gap(x, r) for x, r in zip((ys.u, ys.v, ys.a), expected)) < 1e-11

    model = dj.model.MatrixModel(K, M, C, loads={"p": P, "q": Q})
    path = {"time": ts, "p.scale": lambda t: jnp.sin(30.0 * t), "q.scale": lambda t: jnp.cos(70.0 * t)}
    motion = dj.analysis.transient_analysis(model, None, path, {"displacement": U0, "velocity": V0},
                                            settings=dj.analysis.transient_settings(rho_inf=0.5))
    for actual, reference in zip((ys.u, ys.v, ys.a), (motion.displacement, motion.velocity, motion.acceleration)):
        assert gap(actual, np.asarray(reference)) < 1e-12

    ys = solve(system, CentralDifference(), start(system, U0, V0), ts).ys
    expected = leapfrog(K, M, C, load, U0, V0, h, 200)
    assert max(gap(x, r) for x, r in zip((ys.u, ys.v, ys.a), expected)) < 1e-11

    size = dfx.diffeqsolve._cached._cache_size()
    other = chain(1.1)
    solve(other, CentralDifference(), start(other, 2.0 * U0, V0), ts + 0.1)
    assert dfx.diffeqsolve._cached._cache_size() == size

    with pytest.raises(ValueError, match="the structural schemes of an analysis are chosen by name"):
        dj.analysis.transient_settings(scheme=GeneralizedAlpha(0.5))
    with pytest.raises(ValueError, match=re.escape("integrate a system of your own (integrators.SecondOrderSystem) "
                                                   "through diffrax.diffeqsolve")):
        dj.analysis.transient_settings(scheme=CentralDifference())


@pytest.mark.gpu
def test_the_public_schemes_on_the_gpu_equal_the_cpu():
    """The generalized-alpha of the chain of the test above (dense matrices, 200 steps) on the GPU equals the CPU to
    1e-12 of the largest displacement (measured 1.2e-15 on the V100S, idle; 43 ms a solve against 13 on the CPU:
    6 dofs)."""
    h = 0.5 * 2.0 / W_MAX
    ts = jnp.arange(201) * h

    def displacements(scale):
        system = chain(scale)
        u = solve(system, GeneralizedAlpha(0.5), start(system, U0, V0), ts).ys.u
        return u / jnp.abs(u).max()

    gpu_equals_cpu(displacements, jnp.asarray(1.0), rtol=0.0, atol=1e-12)


# ------------------------------------------------------------------------------------------- the example
def test_the_example_of_the_package_runs():
    """The code of the docstring of `dyna_jax.integrators` (the Duffing oscillator by ``GeneralizedAlpha(0.5)``, 4
    steps per interval of 0.1 s), run as written: its counts are those it says (2400 Newton steps, 400 steps), its
    displacements those of `Duffing` here to 1e-12 of the largest (measured 0). What its comment and the docstring of
    `SecondOrderSystem` say of the compilations: its system of other values (k3 = 0.6), arrays, compiles no new
    program of ``diffrax.diffeqsolve``; given as Python floats, each new value compiles one (measured 0 and 1)."""
    doc = dj.integrators.__doc__
    code = re.search(r"\(run by ``tests/test_public_protocol.py``\)::\n\n(.*?)\n(?=\S)", doc, re.S).group(1)
    names: dict = {}
    exec(compile(textwrap.dedent(code), "dyna_jax.integrators.__doc__", "exec"), names)
    out = names["out"]
    np.testing.assert_array_equal(np.asarray(out.ys.counts[-1]), [6.0 * 400, 400.0])
    system = Duffing(**DUFFING)
    ts = jnp.linspace(0.0, 10.0, 101)
    expected = np.asarray(solve(system, GeneralizedAlpha(0.5), start(system, [0.1], [0.0]), ts, 4).ys.u)
    assert out.ys.u.shape == (101, 1) and gap(out.ys.u, expected) <= 1e-12

    def programs(numbers) -> int:
        """The programs that a solve of the example's system of ``numbers`` adds to the cache of diffeqsolve."""
        size = dfx.diffeqsolve._cached._cache_size()
        system = names["Duffing"](*numbers)
        dfx.diffeqsolve(TERM, GeneralizedAlpha(0.5), ts[0], ts[-1], None, start(system, [0.1], [0.0]), args=system,
                        stepsize_controller=PathSteps(ts, substeps=4), saveat=dfx.SaveAt(ts=ts), max_steps=400)
        return dfx.diffeqsolve._cached._cache_size() - size

    assert programs([jnp.asarray(x) for x in (1.0, 0.1, 1.0, 0.6)]) == 0
    programs([1.0, 0.1, 1.0, 0.6])
    assert programs([1.0, 0.1, 1.0, 0.7]) == 1


# ------------------------------------------------------------------------------------------- the refusals
def test_a_wrong_start_a_backsolve_and_a_rho_inf_out_of_range_are_refused():
    """What a user may get wrong, each refused by a message that says what to do: a ``y0`` that is not a
    `SecondOrderState` (a tuple (u0, v0)), and `TERM` given to a solver of Diffrax on a system of the user (Diffrax
    evaluates the term on y0 before the solver starts: the refusal is the term's); ``diffrax.BacksolveAdjoint``, by a
    message of its own; ``rho_inf`` out of [0, 1] as a number or a concrete array (at the construction) and traced (at
    the start of the solve, ``eqx.error_if``: 1.2 diverged to 9.6e76, 1.5 gave NaN and -0.5 passed, all with a status
    ``successful``, before the check). The gradient in a traced ``rho_inf`` keeps its value: against central
    differences (step 1e-5) to 1e-6 (measured 2.8e-8)."""
    system = Duffing(**DUFFING)
    ts = jnp.linspace(0.0, 10.0, 101)
    pair = (jnp.array([0.1]), jnp.zeros(1))
    wrong = "TERM is the term of the structural schemes (GeneralizedAlpha, CentralDifference), whose y0 is a " \
            "SecondOrderState"
    with pytest.raises(ValueError, match=re.escape(wrong)):
        dfx.diffeqsolve(TERM, GeneralizedAlpha(0.5), ts[0], ts[-1], None, pair, args=system,
                        stepsize_controller=PathSteps(ts, substeps=4), max_steps=400)
    with pytest.raises(ValueError, match=re.escape(wrong)):
        dfx.diffeqsolve(TERM, dfx.Tsit5(), 0.0, 1.0, 0.1, pair, args=system)

    def loss(k3, adjoint=None):
        system = Duffing(DUFFING["m"], DUFFING["c"], DUFFING["k"], k3)
        return jnp.sum(dfx.diffeqsolve(TERM, GeneralizedAlpha(0.5), ts[0], ts[-1], None, start(system, [0.1], [0.0]),
                                       args=system, stepsize_controller=PathSteps(ts, substeps=4),
                                       saveat=dfx.SaveAt(ts=ts), max_steps=400, adjoint=adjoint).ys.u ** 2)

    with pytest.raises(ValueError, match="BacksolveAdjoint is refused") as refused:
        jax.grad(lambda k3: loss(k3, dfx.BacksolveAdjoint()))(0.5)
    assert "got tuple" not in str(refused.value)

    for number in (1.2, -0.5, jnp.asarray(1.5)):
        with pytest.raises(ValueError, match="rho_inf must be in"):
            GeneralizedAlpha(number)
    y0 = start(system, [0.1], [0.0])
    by_rho = jax.jit(lambda r: solve(system, GeneralizedAlpha(r), y0, ts, 4).ys.u)
    assert np.isfinite(np.asarray(by_rho(0.5))).all()
    for rho in (1.2, -0.5, float("nan")):
        with pytest.raises((ValueError, RuntimeError), match="rho_inf must be in"):
            by_rho(rho)

    def squared(r):
        return jnp.sum(by_rho(r) ** 2)

    gradient = float(jax.grad(squared)(jnp.asarray(0.5)))
    fd = (float(squared(0.5 + 1e-5)) - float(squared(0.5 - 1e-5))) / 2e-5
    np.testing.assert_allclose(gradient, fd, rtol=1e-6)
