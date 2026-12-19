"""The protocol of second-order systems, M a + F(t, u, v; h) = 0, public (`SecondOrderSystem`, its state
`SecondOrderState`, the solution of its implicit step `StepSolution`, the term `TERM`), the private protocol of
first-order systems, and their implementations on matrices (private).

    system = _MatrixSystem(K, M, C, factorize(M), load)       # M a + C v + K u = load(t)
    diffrax.diffeqsolve(TERM, GeneralizedAlpha(0.5), ..., y0=SecondOrderState(...), args=system)

A system is the ``args`` of ``diffrax.diffeqsolve``: an ``eqx.Module`` whose arrays (K, M, the values, a learned
correction) are leaves, so that the gradients reach them and a new instance of the same shapes compiles nothing
again. Its term is `TERM`, one ``diffrax.ODETerm`` of a function of this module that reads the system in ``args``:

- the structural schemes of `_schemes` (`GeneralizedAlpha`, `CentralDifference`) integrate y = `SecondOrderState`
  through the members of the system (`SecondOrderSystem.inertia`, `forces`, `step_solver`...) and never call the
  term (Diffrax checks it on ``y0``: it gives zeros of the shape of the state);
- a solver of Diffrax (``Tsit5``, ``Kvaerno5``...) integrates a first-order form through its ``vector_field``
  (``analysis._explicit._FirstOrder``, the ``args`` then: y = (u, v, the energy integrals, the counts)).

The first-order systems, C x' + G(t, x; h) = 0 (heat: C the capacity, G the fluxes minus the sources), have a
protocol of their own, `_FirstOrderSystem`, its state `_FirstState` and `_MatrixFirstOrderSystem`; the theta method
of `_schemes` integrates them (decision ``docs/decisions/2026-12-11-first-order-schemes.md``). They stay private
until a physics of the first order comes back to the plan (heat, task T10.1, withdrawn on 14/12).

The signature is that of the decision ``docs/decisions/2026-11-26-time-integration.md`` ("The protocol"), public
since task T09.4 for the second order (decision ``docs/decisions/2026-12-16-public-protocol.md``): a user writes a
system of his own and integrates it by the schemes of the library. ``integrators`` does not import ``model``: the
structure is seen through this protocol only (`analysis/_transient_system.py`, step I1).
"""
from __future__ import annotations

import abc
from typing import Any, Callable, ClassVar, NamedTuple

import diffrax as dfx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.linalg.factorization import _factorize


class SecondOrderState(NamedTuple):
    """y of the second-order schemes (`GeneralizedAlpha`, `CentralDifference`): what a restart must keep, floats only.

    ``u``, ``v``, ``a`` and ``forces`` are arrays of one shape, [n] or another (a structure: [n_nodes, d]), on every
    unknown of the system (its free and held dofs), in its units (``forces`` in those of M a). Floats only, the
    history too: Diffrax interpolates y and differentiates it, an integer there would have no tangent (the integers of
    a system, the candidates of a contact search, are its cache: `SecondOrderSystem.prepare`). ``history`` is any
    pytree of floats, or None; ``counts`` float [2], the Newton steps and the steps so far (``jnp.zeros(2)`` at the
    start).

    The start at t0 from u0 and v0 (a0 from the equation; the cache None, or ``system.prepare(t0, None, u0,
    history0, None)`` when the forces read it)::

        F0 = system.forces(t0, u0, v0, history0, None)
        y0 = SecondOrderState(u0, v0, system.inverse_mass(-F0), F0, history0, jnp.zeros(2))

    A state saved at an instant of `PathSteps` (``diffrax.SaveAt(ts=ts)``: the end of a step, exact) is the ``y0`` of
    an exact restart from that instant. The state of an analysis, `analysis.TransientState` (displacement, velocity,
    acceleration, forces, history, counts), holds the same six fields for a structure, a reduced model or a matrix
    model; a `SecondOrderState` is that of a system of one's own.
    """

    u: jax.Array        #: displacements of the unknowns of the system (its free and held dofs)
    v: jax.Array        #: velocities, du/dt
    a: jax.Array        #: accelerations, dv/dt
    forces: jax.Array   #: F_n, the forces of the end of the step (generalized-alpha interpolates them)
    #: floats only (slips, multipliers, contact points, the correction of the start of the next step, the cumulated
    #: energies), any pytree; None without history
    history: Any
    #: float [2]: the Newton steps and the steps so far (their differences between two saved instants are the
    #: iterations and the steps of the interval); ``jnp.zeros(2)`` at the start
    counts: jax.Array


class StepSolution(NamedTuple):
    """What `SecondOrderSystem.step_solver` returns: the solution of an implicit step of `GeneralizedAlpha` at t (the
    private theta method of the first order takes it too, ``du`` then the correction of x).

    ``du``, ``forces`` and ``history`` are the step's (the scheme builds y of the end of the step from them), the other
    fields tell the scheme and Diffrax how it went: ``iterations`` its Newton steps, ``result`` its status (a solution
    that is not finite is the step's to say: `GeneralizedAlpha` does not check it). ``cache`` and ``reach`` may be left
    out (None).
    """

    #: the correction of the predicted u^ (u_n+1 = advance(u^, du)); on the held dofs, imposed(t) - u^
    du: jax.Array
    #: F(t, advance(u^, du), v^ + (c_v / c_u) du; h_n) at the solution: the forces of the end of the step (with the
    #: system's own unknowns, multipliers), y.forces of the next one
    forces: jax.Array
    #: h_n+1, the history at the end of the step (the system's `SecondOrderSystem.update` at the solution: the scheme
    #: does not call it), floats only
    history: Any
    #: an integer: the Newton steps (a linear system: 1, its one solve), counted in `SecondOrderState.counts`
    iterations: jax.Array
    #: ``diffrax.RESULTS.successful``, or the failure of the Newton (``RESULTS.nonlinear_divergence``...): Diffrax
    #: stops that case with that status (``throw=False``: the other cases of a ``jax.vmap`` go on). `GeneralizedAlpha`
    #: does not check that the state stays finite (`CentralDifference` does): the step says it, ``RESULTS.nonfinite``
    #: (as the systems of the library do)
    result: Any
    #: the cache that the step leaves to the next one (a tangent factorized in its Newton, kept while it holds: the
    #: reduced model), of the structure of that of `SecondOrderSystem.prepare`; None: that of ``prepare``, unchanged
    cache: Any = None
    #: float or None: a bound that the scheme carries to the end, the largest of the live steps (the contact forces of
    #: method "augmented" out of the reach of contact_tol: a WARNING after the steps, `analysis.static._out_of_reach`)
    reach: Any = None


class _FirstState(NamedTuple):
    """y of the first-order schemes: what a restart must keep, floats only."""

    x: jax.Array        # [n] the unknowns (temperatures), free and held
    rate: jax.Array     # [n] x' of the scheme at the end of the step
    forces: jax.Array   # [n] G_n, the fluxes of the end of the step (the theta method interpolates them)
    history: Any        # floats only, None without history
    counts: jax.Array   # float [2]: the Newton steps and the steps so far


class _FirstOrderSystem(eqx.Module):
    """C x' + G(t, x; h) = 0: n unknowns, G the fluxes without capacity (conduction, convection, minus the sources),
    h the history (floats) of the start of the step.

    ``held`` is a static bool mask [n] of the unknowns that are imposed (an imposed temperature), or None; a system
    with held unknowns implements `imposed`, its `inverse_capacity` is zero there and its `step_solver` puts
    ``imposed(t) - x^`` in ``dx`` there. A separate protocol from `SecondOrderSystem` (decision of 11/12): at first
    order there is no velocity, no mass to invert and one coefficient pair, not a triple.
    """

    held: eqx.AbstractVar[np.ndarray | None]

    def __check_init__(self):
        if self.held is not None and type(self).imposed is _FirstOrderSystem.imposed:
            raise TypeError(f"{type(self).__name__} holds unknowns (held is not None): it must implement imposed(t)")

    @abc.abstractmethod
    def capacity(self, r) -> jax.Array:
        """C r [n] (coupled to the held unknowns)."""

    @abc.abstractmethod
    def inverse_capacity(self, r) -> jax.Array:
        """C^-1 r [n] on the free unknowns, 0 on the held ones."""

    def imposed(self, t) -> jax.Array:
        """[n] x at t on the held unknowns (the other entries unused). Called only when ``held`` is not None."""
        raise NotImplementedError(f"{type(self).__name__} holds no unknown: imposed(t) has no meaning")

    @abc.abstractmethod
    def forces(self, t, x, history, cache) -> jax.Array:
        """G(t, x; h) [n], given the history of the start of the step."""

    def update(self, start, end, history, cache) -> Any:
        """The history at the acceptance of a step from start = (t, x) to end = (t, x): unchanged by default."""
        return history

    @abc.abstractmethod
    def step_solver(self, start, t, coefficients, predicted, b, history, cache) -> StepSolution:
        """The implicit step at t: c_x C dx + c_g G(t, advance(x^, dx); h) + b = 0 on the free rows, coefficients =
        (c_x, c_g), predicted = x^, from dx = 0; on the held rows dx = imposed(t) - x^; start = (t_n, x_n)."""

    def advance(self, x, dx) -> jax.Array:
        """A retraction, x + dx."""
        return x + dx

    def vector_field(self, t, x) -> jax.Array:
        """x' = C^-1 (-G(t, x)) [n], for the solvers of Diffrax (the history and the cache None). Refused when
        ``held`` is not None: the imposed unknowns have no rate here, a held system defines its own."""
        if self.held is not None:
            raise NotImplementedError(f"{type(self).__name__} holds unknowns: it must define vector_field (the rate of "
                                      "an imposed unknown is that of imposed(t))")
        return self.inverse_capacity(-self.forces(t, x, None, None))

    def prepare(self, t, coefficients, x, history, cache) -> Any:
        """The cache (``solver_state``) of the step ending at t, as `SecondOrderSystem.prepare` with the coefficients
        (c_x, c_g) (NaN at ``solver.init``). None by default."""
        return None


class SecondOrderSystem(eqx.Module):
    """The protocol of a second-order system, M a + F(t, u, v; h) = 0, that `GeneralizedAlpha` and
    `CentralDifference` integrate through ``diffrax.diffeqsolve`` (the system is its ``args``, the term `TERM`):
    n unknowns, M the mass, F the forces without inertia (internal, damping, contact, a correction, minus the loads),
    h the history (floats) of the start of the step. The units are the system's own, consistent (F in those of M a);
    u, v, a and F are arrays of one shape (`SecondOrderState`).

    A subclass is an ``eqx.Module``: its arrays (matrices, parameters, a learned correction) are leaves, so that
    ``jax.grad`` of a solve reaches them and a new instance of the same shapes compiles nothing again. A number given
    as a Python float is static for ``diffrax.diffeqsolve`` (``eqx.filter_jit``): each new value compiles again, so
    give the numbers that change as arrays (``jnp.asarray(0.5)``). Its other attributes are
    ``eqx.field(static=True)``, hashable (a tuple, not a NumPy array). It implements `inertia`, `inverse_mass`,
    `forces` and `step_solver`; the other members have defaults.

    **held.** An ``eqx.AbstractVar``: None, or a bool mask of the shape of u, the dofs whose motion is imposed (moving
    supports); whether it is None is decided when the program is traced. A subclass realizes it as a class variable
    (``held: ClassVar[None] = None``: no held dof), or as a field; a field that realizes an ``eqx.AbstractVar`` of the
    parent is the *first* field of the subclass, so such a system is built by keywords (``System(held=mask, K=K)``: by
    position its fields shift by one). A system with held dofs implements `imposed` (checked at its construction);
    its `inverse_mass` is zero there and its `step_solver` puts imposed(t) - u^ in ``du`` there. A system whose
    imposed motion is a function of time with exact derivatives (task TR4, decision
    ``docs/decisions/2026-12-04-imposed-motion-function.md``) says so by `exact_motion` and gives them by `motion`:
    the schemes then take its velocity and acceleration on the constrained part of the unknowns (`constrained`)
    instead of deriving them from the imposed displacements.

    **Who calls what.** `GeneralizedAlpha`, at each step: `prepare`, `advance`, `inertia`, `step_solver` (which calls
    `forces` and `update` itself), `exact_motion` (then `motion` and `constrained`). `CentralDifference`: `prepare`
    (coefficients None), `advance`, `imposed` or `motion` on the held dofs, `forces_and_damping` (`forces` by
    default), `inverse_mass`, `update`. The start, `SecondOrderState`: `forces` and `inverse_mass`.

    **Floats in y, integers in the solver state.** y, a `SecondOrderState`, holds what a restart keeps, its history
    floats only. What a restart recomputes, the factorization of a step matrix, the candidates of a contact search
    (integers), is the *cache*: made by `prepare`, held by the scheme in its solver state without gradient, passed to
    `forces`, `update` and `step_solver`.

    **The guard t1 > t0.** Under ``jax.vmap`` the cases whose time is done still step, masked, with t0 = t1: the
    schemes then make the step of the last live size from the state and drop it, so the members must stay finite
    there (they do when they are finite at the live steps).

    **The adjoints.** ``diffrax.RecursiveCheckpointAdjoint`` (the default), ``ForwardMode`` and ``DirectAdjoint``;
    ``BacksolveAdjoint`` is refused (the schemes have no adjoint equation of their own, y holds the forces of the step
    and the history). The gradient reaches the leaves through `step_solver`: a Newton of a fixed number of steps
    (``lax.fori_loop``) or differentiated by the implicit function theorem (``lax.custom_root``) is exact; a
    ``lax.while_loop`` has no reverse mode.

    A Duffing oscillator m a + c v + k u + k3 u^3 = cos(t) and its scalar Newton (the example of the package,
    ``dyna_jax.integrators``, run by ``tests/test_public_protocol.py``)::

        class Duffing(SecondOrderSystem):
            m: jax.Array                    # arrays: a new value compiles nothing again
            c: jax.Array
            k: jax.Array
            k3: jax.Array
            held: ClassVar[None] = None

            def inertia(self, a):
                return self.m * a

            def inverse_mass(self, r):
                return r / self.m

            def forces(self, t, u, v, history, cache):
                return self.c * v + self.k * u + self.k3 * u**3 - jnp.cos(t)

            def step_solver(self, start, t, coefficients, predicted, b, history, cache):
                ...         # c_a m du + c_u F(t, u^ + du, v^ + (c_v / c_u) du) + b = 0, by Newton
    """

    held: eqx.AbstractVar[np.ndarray | None]

    def __check_init__(self):
        if self.held is not None and type(self).imposed is SecondOrderSystem.imposed:
            raise TypeError(f"{type(self).__name__} holds dofs (held is not None): it must implement imposed(t)")

    @abc.abstractmethod
    def inertia(self, a: jax.Array) -> jax.Array:
        """Return ``M a``, of the shape of ``a`` (M consistent or lumped).

        Parameters
        ----------
        a : array [n]
            Accelerations.
        """

    @abc.abstractmethod
    def inverse_mass(self, r: jax.Array) -> jax.Array:
        """Return ``M^-1 r`` on the free dofs, 0 on the held ones.

        Parameters
        ----------
        r : array [n]
            A residual. Used for the accelerations of central differences and of the start.
        """

    def imposed(self, t: float) -> jax.Array:
        """Return ``u`` at ``t`` on the held dofs [n] (other entries unused). Called when ``held`` is not None.

        Parameters
        ----------
        t : float
            Time.
        """
        raise NotImplementedError(f"{type(self).__name__} holds no dof: imposed(t) has no meaning")

    def exact_motion(self) -> bool:
        """Return whether the imposed motion is a function of time with exact velocity and acceleration (`motion`).

        A Python bool. False by default: the schemes derive them from the imposed displacements. """
        return False

    def motion(self, t: float) -> tuple:
        """Return ``(u, v, a)`` [n] each: the imposed part of the unknowns at ``t`` and its two time derivatives.

        Zero on the unknowns that the constraints leave free. Called only when `exact_motion`.

        Parameters
        ----------
        t : float
            Time.
        """
        raise NotImplementedError(f"{type(self).__name__} has no exact imposed motion")

    def constrained(self, x: jax.Array) -> jax.Array:
        """Return the part of ``x`` that the constraints impose, zero elsewhere. Called only when `exact_motion`.

        Parameters
        ----------
        x : array [n]
            A vector on the dofs: its held dofs, and those of the slaves of linear relations.
        """
        return jnp.where(self.held, x, 0.0)

    @abc.abstractmethod
    def forces(self, t: float, u: jax.Array, v: jax.Array, history: object, cache: object) -> jax.Array:
        """Return ``F(t, u, v; h)``, of the shape of ``u``: the forces without inertia minus the loads.

        Parameters
        ----------
        t : float
            Time.
        u, v : array [n]
            Displacements and velocities.
        history : object
            The history at the start of the step (None in the first-order form).
        cache : object
            The cache of `prepare`.
        """

    def forces_and_damping(self, t: float, u: jax.Array, v: jax.Array, history: object, cache: object) -> tuple:
        """Return ``(F(t, u, v; h), D)``: `forces`, and ``D = C v`` when the system computes it apart.

        Parameters
        ----------
        t : float
            Time.
        u, v : array [n]
            Displacements and velocities.
        history : object
            The history at the start of the step.
        cache : object
            The cache of `prepare`.

        Returns
        -------
        tuple
            ``D`` is None by default. Central differences give it to the energy balance.
        """
        return self.forces(t, u, v, history, cache), None

    def update(self, start: tuple, end: tuple, history: object, cache: object) -> Any:
        """Return the history at the acceptance of a step (unchanged by default), floats only.

        Parameters
        ----------
        start, end : tuple
            ``(t, u, v)`` at the start and the end of the step.
        history : object
            The history of the start.
        cache : object
            The cache of `prepare`.
        """
        return history

    @abc.abstractmethod
    def step_solver(self, start: tuple, t: float, coefficients: tuple, predicted: tuple, b: jax.Array, history: object,
                    cache: object) -> StepSolution:
        """Solve the implicit step at ``t`` on the free rows, with the tangent ``c_a M + c_v dF/dv + c_u dF/du``.

        Parameters
        ----------
        start : tuple
            ``(t_n, u_n, v_n)``.
        t : float
            End of the step.
        coefficients : tuple
            ``(c_a, c_v, c_u)``, floats (traced).
        predicted : tuple
            ``(u^, v^)``, the prediction from ``du = 0``.
        b : array [n]
            Constant term, of the shape of ``u``.
        history : object
            The history of the start.
        cache : object
            The cache of `prepare` for these coefficients.

        Returns
        -------
        StepSolution
            The forces and the history of the end of the step. On the held rows ``du = imposed(t) - u^``.

        Notes
        -----
        Solves ``c_a M du + c_u F(t, u^ + du, v^ + (c_v / c_u) du; h) + b = 0``. """

    def advance(self, u: jax.Array, du: jax.Array) -> jax.Array:
        """Return the retraction ``u + du`` (rotations of a multibody system would make it another).

        Parameters
        ----------
        u : array [n]
            The unknowns.
        du : array [n]
            The increment.
        """
        return u + du

    def prepare(self, t: float, coefficients: tuple | None, u: jax.Array, history: object, cache: object) -> Any:
        """Return the cache of the step ending at ``t`` (what a restart recomputes), or None (the default).

        Called by the scheme at the start of every step. The cache is a pytree of a fixed structure.

        Parameters
        ----------
        t : float
            End of the step.
        coefficients : tuple or None
            ``(c_a, c_v, c_u)`` of an implicit step; None in explicit. NaN in the first call (``solver.init``).
        u : array [n]
            The unknowns at the start of the step.
        history : object
            The history at the start of the step.
        cache : object
            The previous cache; None for one from scratch.

        Notes
        -----
        A system decides what to recompute by ``lax.cond`` on ``equinox.internal.unvmap_any``. """
        return None


SAME_STEP = 1e-8
"""Two implicit steps whose coefficients (c_a, c_v, c_u), or (c_x, c_g) at first order, agree to this relative
tolerance share the factorization of their step matrix (`_stale`). The steps of a path are equal to round-off only
(`_schemes.PathSteps` and Diffrax's arithmetic: their sizes spread by 7e-15 of them over 40 steps, 4e-14 over 300,
1.1e-11 over 1e5; an exact comparison made 8 factorizations for 20 steps), a step of another size differs by far
more; the factors of a matrix that close to the step's solve it to that accuracy (c_u does not depend on the step,
c_a and c_v do)."""


def _stale(coefficients, cached) -> jax.Array:
    """Whether a cache made for the coefficients ``cached`` [k] (NaN: none yet) must be made again for
    ``coefficients`` [k]: one decision for all the cases of a ``jax.vmap`` (``equinox.internal.unvmap_any``, so that a
    ``lax.cond`` on it stays a branch, not a select of both)."""
    same = jnp.abs(coefficients - cached) <= SAME_STEP * jnp.abs(coefficients)
    return eqxi.unvmap_any(~jnp.all(same))


def _field(t, y, args):
    """The vector field of `TERM`: zeros for the structural schemes (second order, first order), which never call it
    (Diffrax checks the term on ``y0``); that of the first-order form ``args`` of the analyses
    (``analysis._explicit._FirstOrder``, its ``vector_field``). Another ``y0`` with another ``args`` (a tuple
    ``(u0, v0)``, a solver of Diffrax on a system of the user) is refused by a ValueError that says what to give."""
    if isinstance(y, (SecondOrderState, _FirstState)):
        return jax.tree.map(jnp.zeros_like, y)
    if not hasattr(args, "vector_field"):
        raise ValueError(f"TERM is the term of the structural schemes (GeneralizedAlpha, CentralDifference), whose y0 "
                         f"is a SecondOrderState (u, v, a, forces, history, counts): got a {type(y).__name__} with "
                         f"args={type(args).__name__}; build y0 = SecondOrderState(u0, v0, a0, F0, history0, "
                         "jnp.zeros(2)), or give a solver of Diffrax (Tsit5...) a term of your own, a diffrax.ODETerm "
                         "of the first-order form")
    return args.vector_field(t, y)


#: The one term of ``diffrax.diffeqsolve`` with the schemes of the library (`GeneralizedAlpha`, `CentralDifference`),
#: whatever the system: they read the system in ``args`` and never call the term, which Diffrax evaluates on ``y0``
#: at the start (zeros of the shape of a `SecondOrderState`; another ``y0`` is refused, ValueError).
#: ``diffrax.diffeqsolve(TERM, GeneralizedAlpha(0.5), ..., y0=SecondOrderState(...), args=system)``.
TERM = dfx.ODETerm(_field)


def _prepared(build, coefficients, backend, definite, cache):
    """The cache (the coefficients [k], the factorization of ``build(c)`` without gradient) of an implicit step on
    matrices, made again when ``coefficients`` change (`_stale`); a placeholder of the structure of the factorization
    when ``cache`` is None (``solver.init`` passes NaN coefficients); None for an explicit step (no coefficients)."""
    if coefficients is None:
        return None
    c = jnp.stack([jnp.asarray(x, jnp.float64) for x in coefficients])

    def factor(c):
        S = jax.lax.stop_gradient(build(c))
        return c, jax.lax.stop_gradient(_factorize(S, backend, definite=definite))

    if cache is None:
        _, factors = jax.eval_shape(factor, c)
        return jnp.full(c.shape, jnp.nan), jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), factors)
    return jax.lax.cond(_stale(c, cache[0]), factor, lambda c: cache, c)


def _solve_step(cache, matrix, rhs):
    """``matrix`` ^-1 rhs by the factors of ``cache``, the matrix rebuilt from the leaves: the derivatives come from
    the linear equation (the factors only solve)."""
    return eqx.tree_at(lambda f: f.matrix, cache[1], matrix).solve(rhs)


class _FactoredStep:
    """The ``prepare`` that the matrix systems share: the factorization of their ``_step_matrix`` by coefficients
    (`_prepared`); a mixin without fields (the systems hold ``backend`` and ``definite``)."""

    def prepare(self, t, coefficients, state, history, cache):
        return _prepared(self._step_matrix, coefficients, self.backend, self.definite, cache)


class _MatrixSystem(_FactoredStep, SecondOrderSystem):
    """M a + C v + K u = f(t), on matrices (`SparseMatrix` or dense [n, n]): F = K u + C v - f(t), no history.

    ``mass`` is the factorization of M (`linalg.factorize`), ``load`` a pytree callable t -> [n] (an ``eqx.Module``,
    its bound method, a ``jax.tree_util.Partial``: its arrays are leaves), ``backend`` the solver of the sparse
    factorizations of the step matrix c_a M + c_v C + c_u K (its pattern that of M, K and C: a sparse system needs the
    three on one pattern), ``definite`` the hint of `linalg.factorization._factorize` for the step matrix (True when
    the caller knows it symmetric positive definite: a structure's K, M and C, `analysis.transient_analysis`; False by
    default, for matrices of unknown symmetry). The cache of an
    implicit step is (the coefficients [3], the factorization of the step matrix without gradient), made again when
    the coefficients change (`_stale`); the step solves the step matrix built again from the leaves, so that its
    derivatives come from the linear equation (the factors only solve).
    """

    K: Any
    M: Any
    C: Any
    mass: Any
    load: Callable
    backend: str | None = eqx.field(static=True, default=None)
    definite: bool = eqx.field(static=True, default=False)
    held: ClassVar[None] = None

    def inertia(self, a):
        return self.M @ a

    def inverse_mass(self, r):
        return self.mass.solve(r)

    def forces(self, t, u, v, history, cache):
        F = self.K @ u - self.load(t)
        return F if self.C is None else F + self.C @ v

    def _step_matrix(self, coefficients):
        c_a, c_v, c_u = coefficients
        S = c_a * self.M + c_u * self.K
        return S if self.C is None else S + c_v * self.C

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        S = self._step_matrix(coefficients)
        du = _solve_step(cache, S, -(c_u * self.forces(t, u_hat, v_hat, history, cache) + b))
        forces = self.forces(t, self.advance(u_hat, du), v_hat + (c_v / c_u) * du, history, cache)
        return StepSolution(du, forces, history, jnp.asarray(1), dfx.RESULTS.successful)


class _MatrixFirstOrderSystem(_FactoredStep, _FirstOrderSystem):
    """C x' + K x = q(t), on matrices (`SparseMatrix` on one pattern, or dense [n, n]): G = K x - q(t), no history.

    ``capacity_factors`` is the factorization of C (`linalg.factorize`), ``load`` a pytree callable t -> [n],
    ``backend`` and ``definite`` as in `_MatrixSystem` for the step matrix c_x C + c_g K (``definite``: K and C
    symmetric positive definite, the usual heat case). The cache is that of `_MatrixSystem`:
    the coefficients [2] and the factorization.
    """

    K: Any
    C: Any
    capacity_factors: Any
    load: Callable
    backend: str | None = eqx.field(static=True, default=None)
    definite: bool = eqx.field(static=True, default=False)
    held: ClassVar[None] = None

    def capacity(self, r):
        return self.C @ r

    def inverse_capacity(self, r):
        return self.capacity_factors.solve(r)

    def forces(self, t, x, history, cache):
        return self.K @ x - self.load(t)

    def _step_matrix(self, coefficients):
        c_x, c_g = coefficients
        return c_x * self.C + c_g * self.K

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_g = coefficients[1]
        dx = _solve_step(cache, self._step_matrix(coefficients), -(c_g * self.forces(t, predicted, None, cache) + b))
        forces = self.forces(t, self.advance(predicted, dx), None, cache)
        return StepSolution(dx, forces, history, jnp.asarray(1), dfx.RESULTS.successful)
