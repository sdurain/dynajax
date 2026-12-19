"""The structural schemes as Diffrax solvers, their controller and their interpolation: the second-order
`GeneralizedAlpha` and `CentralDifference` and their controller `PathSteps`, public (task T09.4, decision
``docs/decisions/2026-12-16-public-protocol.md``), and the first-order theta method `_Theta`, private (heat; y a
`_FirstState`, the system a `_system._FirstOrderSystem`).

    y0 = SecondOrderState(u0, v0, a0, F0, history0, jnp.zeros(2))
    diffrax.diffeqsolve(TERM, GeneralizedAlpha(rho_inf=0.5), t0=ts[0], t1=ts[-1], dt0=None, y0=y0, args=system,
                        stepsize_controller=PathSteps(ts, substeps=4), saveat=diffrax.SaveAt(ts=ts), ...)
    _Theta(1.0)                 C x' + G = 0, y0 = _FirstState(x0, rate0, G0, history0, zeros(2)); 1: implicit Euler
    CentralDifference()         with PathSteps(ts, dt=stable_step): each interval cut in steps of at most dt
                                with PathSteps(ts, dt=stable_step, substeps=k): at least k of them (task P6)

The rule of the skill (decision ``docs/decisions/2026-11-26-time-integration.md``, "The rule of the skill"): a scheme
is a ``diffrax.AbstractSolver`` that makes one step from ``y0`` at ``t0`` to ``t1``. Diffrax keeps the time loop, the
saves, the adjoints (``RecursiveCheckpointAdjoint``, ``ForwardMode``, ``DirectAdjoint``), the stops and statuses, and
the restart (``y0``); the steps on the instants of a path are a step-size controller (`PathSteps`), the exact saves
an interpolation (`_StepEnds`). No loop over time, no sub-step inside a step, no checkpoint here. The system is the
``args`` (`_system.SecondOrderSystem`; `_system._FirstOrderSystem` for `_Theta`), y a `_system.SecondOrderState` (a
`_system._FirstState` for `_Theta`), the ``solver_state`` (the cache of `prepare`, the size of the
last live step; of `GeneralizedAlpha`, also the largest `_system.StepSolution.reach` of its steps) what a restart
recomputes.

**The guard t1 > t0.** Under ``jax.vmap`` the cases whose time is done still step, masked, with t0 = t1: a scheme then
makes the step of its last live size from its state and keeps its state (a step of size 0 would make the step matrix
singular in a masked lane, whose NaN would reach the derivatives through ``jnp.where``).

**The adjoints.** The schemes refuse ``diffrax.BacksolveAdjoint``: they have no adjoint equation of their own and y
holds the forces of the step and the history (Diffrax would integrate its adjoint state backward with them).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from diffrax._misc import linear_rescale

from dyna_jax.integrators._system import _FirstState, SecondOrderState

if TYPE_CHECKING:
    from dyna_jax.integrators._system import SecondOrderSystem


def _coefficients(rho_inf):
    """(alpha_m, alpha_f, gamma, beta) of generalized-alpha for the spectral radius at infinity rho_inf (Chung and
    Hulbert, 1993): second order, unconditionally stable, the high frequencies damped to rho_inf."""
    alpha_m = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0)
    alpha_f = rho_inf / (rho_inf + 1.0)
    gamma = 0.5 - alpha_m + alpha_f
    return alpha_m, alpha_f, gamma, 0.25 * (1.0 - alpha_m + alpha_f) ** 2


#: Why the structural schemes refuse ``diffrax.BacksolveAdjoint``, and what to take instead.
_BACKSOLVE = ("diffrax.BacksolveAdjoint is refused (no adjoint equation of their own, the forces of the step and the "
             "history in y); take RecursiveCheckpointAdjoint, ForwardMode or DirectAdjoint")


def _backsolved(y0, state) -> bool:
    """Whether ``y0`` is the augmented state of the backward solve of ``diffrax.BacksolveAdjoint``: a tuple (y, the
    adjoints of y, of the args and of the terms) whose first entry is a ``state``."""
    return type(y0) is tuple and len(y0) == 4 and isinstance(y0[0], state)


def _checked(y0):
    if isinstance(y0, SecondOrderState):
        return
    if _backsolved(y0, SecondOrderState):
        raise ValueError(f"the second-order schemes (generalized-alpha, central differences): {_BACKSOLVE}")
    raise ValueError(f"the second-order schemes (generalized-alpha, central differences) integrate a "
                     f"SecondOrderState (u, v, a, forces, history, counts), got {type(y0).__name__}: y0 = "
                     "SecondOrderState(u0, v0, a0, F0, history0, jnp.zeros(2))")


def _checked_first(y0):
    if isinstance(y0, _FirstState):
        return
    if _backsolved(y0, _FirstState):
        raise ValueError(f"the theta method: {_BACKSOLVE.replace('forces', 'fluxes')}")
    raise ValueError(f"the theta method integrates a _FirstState (x, rate, forces, history, counts), got "
                     f"{type(y0).__name__}")


def _in_range(rho_inf):
    """Whether every entry of ``rho_inf`` (NumPy or JAX) is in [0, 1]: a NaN is not."""
    return ((rho_inf >= 0.0) & (rho_inf <= 1.0)).all()


def _first_size(t0, t1):
    """The size of the last live step before any: that of the first step, 1 if it is empty (a masked step must
    have a finite step matrix: its result is dropped)."""
    return jnp.where(t1 > t0, t1 - t0, 1.0).astype(jnp.float64)


def _guarded(live, new, old):
    """The new state of a live step, the old one of a masked step (t1 = t0 under ``jax.vmap``)."""
    return jax.tree.map(lambda a, b: jnp.where(live, a, b), new, old)


class _StepEnds(dfx.AbstractLocalInterpolation):
    """Linear in a step, exact at its two ends: a state saved at an instant of the path, a step end, is the state of
    that step bit for bit (``SaveAt(ts=path)`` equals ``SaveAt(steps=True)`` there)."""

    t0: Any
    t1: Any
    y0: Any
    y1: Any

    def evaluate(self, t0, t1=None, left=True):
        del left
        if t1 is not None:
            return jax.tree.map(lambda a, b: a - b, self.evaluate(t1), self.evaluate(t0))
        s = linear_rescale(self.t0, t0, self.t1)
        return jax.tree.map(
            lambda a, b: jnp.where(t0 == self.t1, b, jnp.where(t0 == self.t0, a, a + s * (b - a))), self.y0, self.y1)


class PathSteps(dfx.AbstractStepSizeController):
    """The step-size controller of the schemes of the library: the steps on the instants ``ts`` [n_t] (increasing,
    in the units of t) of a path. In each interval [ts_k, ts_k+1], n_k uniform steps, ts_k + (ts_k+1 - ts_k) j / n_k,
    and ts_k+1 exactly: n_k = ``substeps`` (an integer >= 1) when ``dt`` is None, or max(``substeps``, ceil((ts_k+1 -
    ts_k) / dt (1 - 1e-12))) with a largest step ``dt`` (the stable step of central differences, which the caller
    computes; traced: under ``jax.vmap`` each case its number of steps; the 1e-12 keeps a length of 1000 steps from
    becoming 1001 by round-off): ``substeps`` a floor, never a step above ``dt`` (task P6: a floor at least the steps
    of the stiffest case of a batch gives every case the same steps, so that none is masked). Every step is accepted
    (no error estimate).

    The solve runs from ``ts[0]`` to ``ts[-1]`` with ``dt0=None``; ``max_steps`` is at least the number of steps, the
    sum of the n_k (``substeps * (len(ts) - 1)`` without ``dt``; ``RecursiveCheckpointAdjoint`` sizes its checkpoints
    by it); ``diffrax.SaveAt(ts=ts)`` saves the states of the ends of the steps exactly (the interpolation of the
    schemes is exact there, linear inside a step)::

        stepsize_controller=PathSteps(ts, substeps=4)           # GeneralizedAlpha: 4 steps per interval
        stepsize_controller=PathSteps(ts, dt=0.9 * critical)    # CentralDifference: steps of at most 0.9 critical
    """

    ts: Any
    dt: Any = None
    substeps: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        if not isinstance(self.substeps, int) or isinstance(self.substeps, bool) or self.substeps < 1:
            raise ValueError(f"substeps must be an integer >= 1, got {self.substeps!r}")

    def wrap(self, direction: int) -> PathSteps:
        """Return the controller made ready for the integration (Diffrax protocol).

        Parameters
        ----------
        direction : {1, -1}
            Forwards or backwards in time.

        Notes
        -----
        See ``docs/guide/numerics.md#pathstepswrap``. """
        return self

    def _count(self, k):
        if self.dt is None:
            return jnp.asarray(self.substeps, jnp.int32)
        length = self.ts[k + 1] - self.ts[k]
        return jnp.maximum(jnp.ceil(length / self.dt * (1.0 - 1e-12)).astype(jnp.int32), self.substeps)

    def _time(self, k, j, n):
        a, b = self.ts[k], self.ts[k + 1]
        return jnp.where(j >= n, b, a + (b - a) * (j.astype(a.dtype) / n.astype(a.dtype)))

    def init(self, terms: object, t0: float, t1: float, y0: SecondOrderState, dt0: None, args: SecondOrderSystem,
             func: Callable, error_order: int | None) -> tuple:
        """Start the controller (Diffrax protocol): the end of the first step and its state.

        Parameters
        ----------
        terms, t0, t1, y0, dt0, args, func, error_order : object
            Unused: the steps are those of the path (``dt0`` is None).
        """
        n = self._count(0)
        first = jnp.asarray(1, jnp.int32)
        return self._time(0, first, n), (jnp.asarray(0, jnp.int32), first, n)

    def adapt_step_size(self, t0: float, t1: float, y0: SecondOrderState, y1_candidate: SecondOrderState,
                        args: SecondOrderSystem, y_error: object, error_order: int | None,
                        controller_state: object) -> tuple:
        """Accept the step and give the next one: the steps of the path (Diffrax protocol).

        Parameters
        ----------
        t0, t1 : float
            The step just made.
        y0, y1_candidate : SecondOrderState
            The states at its start and end.
        args : SecondOrderSystem
            The system.
        y_error : object
            Unused.
        error_order : int or None
            Unused.
        controller_state : object
            The interval, the step and the steps of the interval.

        Returns
        -------
        tuple
            Diffrax's ``(keep_step, next_t0, next_t1, made_jump, controller_state, result)``.

        Notes
        -----
        See ``docs/guide/numerics.md#pathstepsadapt_step_size``. """
        k, j, n = controller_state                      # the step just made: the j-th of the n of interval k
        last = self.ts.shape[0] - 2
        done = j >= n
        k = jnp.where(done, k + 1, k)
        kept = jnp.minimum(k, last)
        n = jnp.where(done, self._count(kept), n)
        j = jnp.where(done, 1, j + 1).astype(jnp.int32)
        following = jnp.where(k > last, t1 + (t1 - t0), self._time(kept, j, n))   # beyond the end: clipped there
        return True, t1, following, False, (k, j, n), dfx.RESULTS.successful


class _Scheme(dfx.AbstractSolver):
    """What the structural schemes share: their term (`_system.TERM`, never called), their interpolation and
    their order (``transient_settings`` refuses an instance of this class: an analysis chooses its structural scheme
    by name, the instances are for ``diffrax.diffeqsolve`` of a system of the user)."""

    term_structure: ClassVar = dfx.AbstractTerm
    interpolation_cls: ClassVar = _StepEnds

    def order(self, terms):
        return 2

    def func(self, terms, t0, y0, args):
        return terms.vf(t0, y0, args)


class GeneralizedAlpha(_Scheme):
    """Chung and Hulbert's generalized-alpha, the forces interpolated (decision of 26/11, "The schemes"), a solver of
    Diffrax for a `SecondOrderSystem`: y a `SecondOrderState`, the term `TERM`, the steps of `PathSteps`::

        diffrax.diffeqsolve(TERM, GeneralizedAlpha(0.5), ts[0], ts[-1], None, y0, args=system,
                            stepsize_controller=PathSteps(ts, substeps=4), saveat=diffrax.SaveAt(ts=ts),
                            max_steps=4 * (len(ts) - 1))

    ``rho_inf`` in [0, 1], a number (static: another value compiles again) or a JAX scalar (traced, differentiable);
    out of [0, 1], a ValueError at the construction (a number, a concrete array), an error at the start of the solve
    when it is traced (``eqx.error_if``). The step:

        (1 - alpha_m) M a_n+1 + alpha_m M a_n + (1 - alpha_f) F(t_n+1, u_n+1, v_n+1; h_n) + alpha_f F_n = 0

    with F_n, the forces of the end of the previous step, in y. The predictor a_n+1 = a_n: u^ = advance(u_n, h v_n +
    h^2/2 a_n), v^ = v_n + h a_n; the system's `step_solver` finds du with c_a = (1 - alpha_m) / (beta h^2), c_v = c_u
    gamma / (beta h), c_u = 1 - alpha_f and b = M a_n + alpha_f F_n (the tangent c_a M + c_v C + c_u K); then Newmark's
    relations on the whole vector, u_n+1 = advance(u^, du), v_n+1 = v^ + gamma du / (beta h), a_n+1 = a_n + du / (beta
    h^2): v and a of the held dofs are those of Newmark on their imposed u; when the imposed motion is exact (the
    system's ``exact_motion``: a function of time), its u and v at t_n+1 and its a at t_n+1 + (alpha_m - alpha_f) h
    instead (`_exact`), the free rows taking their inertia and damping. The forces at the end of the step are
    those of u_n+1 with the history of the start, the force that the update keeps (consistent with the radial return
    of a friction). On a linear system F_n = F(u_n), the scheme of Chung and Hulbert itself: second order in u and v,
    rho_inf (in [0, 1]) the spectral radius at infinity, rho_inf = 1 the trapezoidal rule (energy conserved); its
    a_n is of second order at t_n + (alpha_m - alpha_f) h, of first order at t_n when rho_inf < 1 (measured on matrices,
    ``tests/test_schemes.py``). A Newton that fails returns its result: Diffrax stops that case with the status. The
    cache of the next step is that of the system's `prepare`, or the one that the step returns (`StepSolution.cache`).
    ``diffrax.BacksolveAdjoint`` is refused (ValueError).
    """

    rho_inf: Any = 0.5

    def __check_init__(self):
        if not isinstance(self.rho_inf, jax.core.Tracer) and not bool(_in_range(np.asarray(self.rho_inf))):
            raise ValueError(f"rho_inf must be in [0, 1], got {self.rho_inf!r}")

    def init(self, terms: object, t0: float, t1: float, y0: SecondOrderState, args: SecondOrderSystem) -> tuple:
        """Start the solver (Diffrax protocol): the solver state and the size of the first step.

        Parameters
        ----------
        terms : object
            Unused.
        t0, t1 : float
            The first interval.
        y0 : SecondOrderState
            The initial state (``ValueError`` otherwise).
        args : SecondOrderSystem
            The system. A traced ``rho_inf`` outside [0, 1] stops the solve.
        """
        _checked(y0)
        nan = jnp.full((), jnp.nan)
        first = _first_size(t0, t1)
        if isinstance(self.rho_inf, jax.core.Tracer):
            first = eqx.error_if(first, ~_in_range(self.rho_inf), "GeneralizedAlpha: rho_inf must be in [0, 1] (the "
                                 "spectral radius at infinity; out of it the steps diverge)")
        return args.prepare(t0, (nan, nan, nan), y0.u, y0.history, None), first, jnp.zeros(())

    def step(self, terms: object, t0: float, t1: float, y0: SecondOrderState, args: SecondOrderSystem,
             solver_state: object, made_jump: bool) -> tuple:
        """Make one implicit step over ``[t0, t1]`` (Diffrax protocol).

        Parameters
        ----------
        terms : object
            Unused.
        t0, t1 : float
            The step interval.
        y0 : SecondOrderState
            The state at ``t0``.
        args : SecondOrderSystem
            The system.
        solver_state : object
            The state `init` and the previous step gave.
        made_jump : bool
            Whether the step follows a jump of the controller.

        Returns
        -------
        tuple
            Diffrax's ``(y1, error, dense_info, solver_state, result)``.

        Notes
        -----
        See ``docs/guide/numerics.md#generalizedalphastep``. """
        _checked(y0)
        system, (cache, last, reach) = args, solver_state
        live = t1 > t0
        h = jnp.where(live, t1 - t0, last)              # masked: the last live step again, then dropped
        alpha_m, alpha_f, gamma, beta = _coefficients(self.rho_inf)
        c_u = 1.0 - alpha_f
        c_a = (1.0 - alpha_m) / (beta * h**2)
        c_v = c_u * gamma / (beta * h)
        cache = system.prepare(t1, (c_a, c_v, c_u), y0.u, y0.history, cache)
        u_hat = system.advance(y0.u, h * y0.v + 0.5 * h**2 * y0.a)
        v_hat = y0.v + h * y0.a
        b = system.inertia(y0.a) + alpha_f * y0.forces
        exact = system.exact_motion()           # held dofs, or the slaves of relations with a second member
        if exact:
            u_hat, v_hat, b, jump = self._exact(system, t1, h, y0.a, u_hat, v_hat, b)
        solved = system.step_solver((t0, y0.u, y0.v), t1, (c_a, c_v, c_u), (u_hat, v_hat), b, y0.history, cache)
        du = solved.du
        counts = y0.counts + jnp.stack([jnp.asarray(solved.iterations, y0.counts.dtype), jnp.ones((), y0.counts.dtype)])
        a = y0.a + du / (beta * h**2)
        y1 = SecondOrderState(system.advance(u_hat, du), v_hat + (gamma / (beta * h)) * du, a + jump if exact else a,
                              solved.forces, solved.history, counts)
        y1 = _guarded(live, y1, y0)
        if solved.cache is not None:        # what the step leaves to the next one (`StepSolution.cache`): that of a
            cache = solved.cache            # masked step too, made from its state (a select would copy it)
        if solved.reach is not None:        # the largest bound of the live steps (`_system.StepSolution.reach`)
            reach = jnp.maximum(reach, jnp.where(live, jax.lax.stop_gradient(solved.reach), 0.0))
        result = dfx.RESULTS.where(live, solved.result, dfx.RESULTS.successful)
        return y1, None, dict(y0=y0, y1=y1), (cache, h, reach), result

    def _exact(self, system, t1, h, a, u_hat, v_hat, b) -> tuple:
        """``(u^, v^, b, jump)`` of a step whose imposed motion is exact (`_system.SecondOrderSystem.exact_motion`):
        the constrained part of the prediction put on u and v of the motion at t1, so that the step leaves it there
        (its increment zero), the acceleration a of the motion at t1 + (alpha_m - alpha_f) h, where the accelerations
        of the scheme are of second order (the free ones), its change ``jump`` from that of a_n added to b by its
        inertia (1 - alpha_m) M jump and to a_n+1 by the caller: the free rows see the inertia and the damping of the
        exact motion. At rho_inf = 1 the time is t1 (alpha_m = alpha_f) and the reactions converge at order 2, where
        Newmark's relations on the imposed displacements keep an oscillation of period 2h (decision of TR4)."""
        alpha_m, alpha_f, _, _ = _coefficients(self.rho_inf)
        u, v, accelerated = system.motion(t1)
        shift = alpha_m - alpha_f
        if not (isinstance(shift, float) and shift == 0.0):
            accelerated = system.motion(t1 + shift * h)[2]
        jump = accelerated - system.constrained(a)
        u_hat = u_hat - system.constrained(u_hat) + u
        v_hat = v_hat - system.constrained(v_hat) + v
        return u_hat, v_hat, b + (1.0 - alpha_m) * system.inertia(jump), jump


class CentralDifference(_Scheme):
    """Central differences, half step, step, half step (decision of 26/11, "The schemes"), an explicit solver of
    Diffrax for a `SecondOrderSystem` (y a `SecondOrderState`, the term `TERM`): one `inverse_mass` per step, its
    `step_solver` never called; the steps of `PathSteps` with ``dt`` below the critical step, which the caller
    computes (above it the solve diverges)::

        diffrax.diffeqsolve(TERM, CentralDifference(), ts[0], ts[-1], None, y0, args=system,
                            stepsize_controller=PathSteps(ts, dt=0.9 * critical), saveat=diffrax.SaveAt(ts=ts),
                            max_steps=n)            # n at least the number of steps, sum of ceil(interval / dt)

    The step:

        v_n+1/2 = v_n + h/2 a_n,  u_n+1 = advance(u_n, h v_n+1/2),  F_n+1 = F(t_n+1, u_n+1, v_n+1/2; h_n),
        a_n+1 = M^-1 (-F_n+1),    v_n+1 = v_n+1/2 + h/2 a_n+1,       h_n+1 = update

    The damping takes v_n+1/2 (beta K included): the critical step is 2 / omega_max (sqrt(1 + xi^2) - xi), xi the
    damping ratio of omega_max, and the scheme is of second order without damping, of first order in the damping
    (measured on matrices, ``tests/test_schemes.py``). On the held dofs, u_n+1 = imposed(t_n+1) and v_n+1/2 =
    (u_n+1 - u_n) / h (what the forces see), then v_n+1 = v_n+1/2 and a_n+1 = 0 there (`inverse_mass` is zero on
    them); when the imposed motion is exact (the system's ``exact_motion``: a function of time), v_n+1 and a_n+1 there
    are those of the motion at t_n+1 and the free accelerations take its inertia, a_n+1 = M^-1 (-F_n+1 - M a_h) + a_h
    (a consistent mass couples them to it). A step whose state is not finite returns ``diffrax.RESULTS.nonfinite``:
    Diffrax stops that case there. ``diffrax.BacksolveAdjoint`` is refused (ValueError).
    """

    def init(self, terms: object, t0: float, t1: float, y0: SecondOrderState, args: SecondOrderSystem) -> tuple:
        """Start the solver (Diffrax protocol): the solver state and the size of the first step.

        Parameters
        ----------
        terms : object
            Unused.
        t0, t1 : float
            The first interval.
        y0 : SecondOrderState
            The initial state (``ValueError`` otherwise).
        args : SecondOrderSystem
            The system; its `prepare` gives the cache.
        """
        _checked(y0)
        return args.prepare(t0, None, y0.u, y0.history, None), _first_size(t0, t1)

    def step(self, terms: object, t0: float, t1: float, y0: SecondOrderState, args: SecondOrderSystem,
             solver_state: object, made_jump: bool) -> tuple:
        """Make one explicit step over ``[t0, t1]`` (Diffrax protocol).

        Parameters
        ----------
        terms : object
            Unused.
        t0, t1 : float
            The step interval.
        y0 : SecondOrderState
            The state at ``t0``.
        args : SecondOrderSystem
            The system.
        solver_state : object
            The state `init` and the previous step gave.
        made_jump : bool
            Whether the step follows a jump of the controller.

        Returns
        -------
        tuple
            Diffrax's ``(y1, error, dense_info, solver_state, result)``.

        Notes
        -----
        See ``docs/guide/numerics.md#centraldifferencestep``. """
        return self._advance(t0, t1, y0, args, solver_state)[:5]

    def _advance(self, t0, t1, y0, args, solver_state):
        """`step` and the damping force of the step, C v_n+1/2 (`_system.SecondOrderSystem.forces_and_damping`, None
        when the system does not give it apart): the energy balance of the analysis takes its work from it."""
        _checked(y0)
        system, (cache, last) = args, solver_state
        live = t1 > t0
        h = jnp.where(live, t1 - t0, last)
        cache = system.prepare(t1, None, y0.u, y0.history, cache)
        v_half = y0.v + 0.5 * h * y0.a
        u = system.advance(y0.u, h * v_half)
        # an exact motion of central differences holds dofs: the explicit schemes refuse the second members of the
        # relations along the path (`analysis._explicit._related`), the other exact motions of generalized-alpha
        exact = system.held is not None and system.exact_motion()
        if system.held is not None:
            motion = system.motion(t1) if exact else (system.imposed(t1),)
            u = jnp.where(system.held, motion[0], u)
            v_half = jnp.where(system.held, (u - y0.u) / h, v_half)
        forces, damping = system.forces_and_damping(t1, u, v_half, y0.history, cache)
        if exact:
            accelerated = motion[2]                             # zero on the free unknowns
            a = system.inverse_mass(-forces - system.inertia(accelerated)) + accelerated
            v = jnp.where(system.held, motion[1], v_half + 0.5 * h * a)
        else:
            a = system.inverse_mass(-forces)
            v = v_half + 0.5 * h * a
        history = system.update((t0, y0.u, y0.v), (t1, u, v), y0.history, cache)
        counts = y0.counts + jnp.asarray([0.0, 1.0], y0.counts.dtype)
        finite = _finite(u, v, forces, *jax.tree.leaves(history))
        y1 = _guarded(live, SecondOrderState(u, v, a, forces, history, counts), y0)
        result = dfx.RESULTS.where(live & ~finite, dfx.RESULTS.nonfinite, dfx.RESULTS.successful)
        return y1, None, dict(y0=y0, y1=y1), (cache, h), result, damping


class _Theta(_Scheme):
    """The theta method of the first-order system C x' + G(t, x; h) = 0 (Hughes, *The Finite Element Method*, 8.2), the
    fluxes interpolated, the decision ``docs/decisions/2026-12-11-first-order-schemes.md``:

        C (x_n+1 - x_n) / h + theta G(t_n+1, x_n+1; h_n) + (1 - theta) G_n = 0,    G_n in y

    The predictor x^ = x_n; the system's `step_solver` finds dx with c_x = 1 / h, c_g = theta and b = (1 - theta) G_n;
    x_n+1 = x^ + dx, exactly ``imposed(t_n+1)`` on the held unknowns, rate_n+1 = (dx / h - (1 - theta) rate_n) / theta
    (no solve by C: C rate = -G holds by recurrence from a start that satisfies it). theta in [1/2, 1]: 1 is implicit
    Euler (order 1, L-stable: the amplification factor z = (1 - (1 - theta) h lam) / (1 + theta h lam) of a mode K phi
    = lam C phi tends to 0), 1/2 Crank-Nicolson (order 2, A-stable, z tends to -1: the stiff modes oscillate from step
    to step without damping, the scheme and not a defect), 2/3 Galerkin (order 1); below 1/2 the scheme is only
    conditionally stable (out of scope). The discrete heat balance 1^T C (x_n+1 - x_n) = -h 1^T (theta G_n+1 + (1 -
    theta) G_n) holds to round-off. No error estimate: the steps are those of `PathSteps`.
    """

    theta: float = eqx.field(static=True, default=1.0)

    def __check_init__(self):
        if not 0.5 <= self.theta <= 1.0:
            raise ValueError(f"theta must be in [0.5, 1] (unconditionally stable), got {self.theta!r}")

    def order(self, terms):
        return 2 if self.theta == 0.5 else 1

    def init(self, terms, t0, t1, y0, args):
        _checked_first(y0)
        nan = jnp.full((), jnp.nan)
        return args.prepare(t0, (nan, nan), y0.x, y0.history, None), _first_size(t0, t1)

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        _checked_first(y0)
        system, (cache, last) = args, solver_state
        live = t1 > t0
        h = jnp.where(live, t1 - t0, last)              # masked: the last live step again, then dropped
        theta = self.theta
        cache = system.prepare(t1, (1.0 / h, theta), y0.x, y0.history, cache)
        b = (1.0 - theta) * y0.forces
        solved = system.step_solver((t0, y0.x), t1, (1.0 / h, theta), y0.x, b, y0.history, cache)
        x = system.advance(y0.x, solved.du)
        if system.held is not None:
            x = jnp.where(system.held, system.imposed(t1), x)
        rate = (solved.du / h - (1.0 - theta) * y0.rate) / theta
        one = jnp.ones((), y0.counts.dtype)
        counts = y0.counts + jnp.stack([jnp.asarray(solved.iterations, y0.counts.dtype), one])
        y1 = _guarded(live, _FirstState(x, rate, solved.forces, solved.history, counts), y0)
        if solved.cache is not None:
            cache = solved.cache
        result = dfx.RESULTS.where(live, solved.result, dfx.RESULTS.successful)
        return y1, None, dict(y0=y0, y1=y1), (cache, h), result


def _finite(*arrays) -> jax.Array:
    """Whether every entry of ``arrays`` (floats) is finite, by one reduction: the sum of the arrays times zero (0
    where finite, NaN at an infinity or a NaN, so that no sum overflows), those of the shape of the first summed before
    the reduction; the same rule as one ``all(isfinite)`` per array (task P4: a reduction instead of five on the GPU,
    10 us of a step of 90 on the beam of 1200 dofs)."""
    first = arrays[0].shape
    same = sum(x * 0.0 for x in arrays if x.shape == first)
    total = same.sum() + sum((x * 0.0).sum() for x in arrays if x.shape != first)
    return jnp.isfinite(total)
