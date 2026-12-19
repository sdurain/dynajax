"""The analyses of a `model.MatrixModel`, matrices given without a mesh (task TR3, decision
``docs/decisions/2026-12-04-matrix-model.md``): its second-order system for ``transient_analysis``
(`_MatrixModelSystem`) and its linear statics (`_static`).

    model = dj.model.MatrixModel(K, M, C, loads={"shaker": f})
    transient_analysis(model, None, {"time": t, "shaker.scale": lambda t: jnp.sin(w * t)})
    static_analysis(model, {"shaker.scale": 2.0})                   # K u = 2 f

**The system** M a + F(t, u, v; h) = 0, F = K u + C v - f(t) - c(h), f(t) = F s(t) with F [n, k] the shapes of the
loads and s the values ``"<name>.scale"`` at t (those of the path interpolated, or its functions of time), c the
correction of the history (``correction(t, u, v) -> [n]``, evaluated at the start of each step and held through it, as
on a structure: `_transient_system`). Its matrices are those of `integrators._system._MatrixSystem` (``free``): the step
matrix c_a M + c_v C + c_u K of generalized-alpha factorized once per step size (sparse: `linalg.factorize`, on the host
on the CPU, by cuDSS on the GPU when it is installed; dense: LU in JAX), each step one solve whose derivatives come from
its linear equation; the symmetric mode of SuperLU only when the build verified K, M and C symmetric and M definite
(`model.matrices._Facts`). M is factorized once per analysis: the start a0 = M^-1 (-F0) and the first-order form of
the solvers of Diffrax (`analysis._explicit._FirstOrder`, that of a structure and of a reduced model, task TR2), whose
inverse of the mass is M's factorization when sparse, its explicit inverse when dense (a product per stage: the trap
``boucle-dense-cpu``). No held dof (``held`` None: the user takes the fixed dofs out), no contact, no reaction; the
energy balance of `_transient_system._Mechanical` with the strain energy u^T K u / 2 (no energy when K is not
symmetric: a follower force works, and the balance's rest holds that work).
"""
from __future__ import annotations

import logging
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.tree_util import Partial

from dyna_jax.analysis._reduced import _inverse
from dyna_jax.analysis._transient_system import _Mechanical, _no_load, _path
from dyna_jax.analysis.static import StaticResult
from dyna_jax.integrators._system import _MatrixSystem, SecondOrderState, _solve_step
from dyna_jax.linalg import _devices
from dyna_jax.linalg.backends import _default, _label
from dyna_jax.linalg.factorization import _factorize
from dyna_jax.model.matrices import MatrixModel

_log = logging.getLogger("dyna_jax.analysis.static")


class _DenseInverse(eqx.Module):
    """M^-1 r by the explicit inverse of a dense M (symmetrized: M is symmetric), one product per solve."""

    inverse: Any

    def solve(self, r):
        return self.inverse @ r


class _MatrixModelSystem(_Mechanical):
    """M a + F(t, u, v; h) = 0 of a `model.MatrixModel` (see the module), its unknowns u [n].

    ``model`` the model (its matrices and shapes of loads, leaves), ``params`` the merged values that stay the same in
    time, ``path`` the `_transient_system._Path` of the values of the path (None without), ``free`` its matrices and
    the solver of M (`integrators._system._MatrixSystem`: the step matrix and the cache of its factorization),
    ``correction`` a pytree callable (t, u, v) -> [n] or None, ``damped`` whether it has a C, ``loads`` f [n] when no
    value is on the path (computed once: an invariant of the steps, a leaf), None otherwise.

    **A structure on its modes** (task T02.7, `analysis._modal_basis`) is this system too: ``model`` its
    `_modal_basis._Loads` (the n modal coordinates, Phi^T f at the values of an instant), ``free`` diag(Lambda), the
    identity and C_r, and ``nodal`` its `_modal_basis._Nodal` (None for a matrix model): the state saved at an instant
    is then the nodal one (`saved`), and its reactions those of the nodal fields (`reactions`)."""

    model: Any
    params: dict
    path: Any
    free: _MatrixSystem
    correction: Any
    damped: bool = eqx.field(static=True)
    loads: Any = None
    nodal: Any = None
    held: ClassVar[None] = None
    hook: ClassVar[None] = None

    @property
    def m(self) -> int:
        """The number of unknowns: the error of an adaptive solver of Diffrax is measured on all of them
        (`analysis._explicit._FreeNorm`)."""
        return self.model.n_dofs

    # -- the parts of the forces ---------------------------------------------------------------------------------
    def _at(self, t) -> dict:
        return self.params if self.path is None else {**self.params, **self.path.evaluate(t)}

    def _external(self, t):
        """f(t) = F s(t) [n] (``loads`` when no value is on the path)."""
        return self.loads if self.loads is not None else self.model._load(self._at(t))

    def _damping(self, v):
        return self.free.C @ v if self.damped else jnp.zeros_like(v)

    def _evaluated(self, t, u, v):
        """The correction c(t, u, v), checked to be a force [n]."""
        c = jnp.asarray(self.correction(t, u, v))
        if c.shape != u.shape or not jnp.issubdtype(c.dtype, jnp.floating):
            raise ValueError(f"transient_analysis: the correction of a MatrixModel returns a force [n] = "
                             f"{list(u.shape)}, got {c.dtype} of shape {list(c.shape)}")
        return c.astype(u.dtype)

    def _forces(self, t, u, v, history, damping=None):
        """F(t, u, v; h) = K u + C v - f(t) - c: the correction of the history, at (t, u, v) without one (the
        first-order form); ``damping`` C v when it is already computed."""
        F = self.free.K @ u + (self._damping(v) if damping is None else damping) - self._external(t)
        if self.correction is not None:
            F = F - (self._evaluated(t, u, v) if history is None else history["correction"])
        return F

    def _applied(self, t, u, a, forces, history):
        """The forces applied at the end of a step at t: the loads and the correction of the step."""
        P = self._external(t)
        return P if self.correction is None else P + history["correction"]

    def _strain(self, u):
        """u^T K u / 2 (an energy when K is symmetric)."""
        return 0.5 * jnp.vdot(u, self.free.K @ u)

    def _supports(self) -> tuple:
        return ()

    def _driven(self) -> bool:
        return False

    def contact_state(self, t, y):
        return None

    def reactions(self, y):
        """None (a matrix model holds no dof); a structure on its modes: those of its nodal state (`saved`)."""
        return None if self.nodal is None else self.nodal.reactions(y)

    def saved(self, t, y):
        """y (a matrix model); a structure on its modes: its nodal state at t (`_modal_basis._Nodal`)."""
        return y if self.nodal is None else self.nodal.state(t, y, self)

    # -- the protocol --------------------------------------------------------------------------------------------
    def inertia(self, a):
        return self.free.M @ a

    def inverse_mass(self, r):
        return self.free.mass.solve(r)

    def forces(self, t, u, v, history, cache):
        return self._forces(t, u, v, history)

    def forces_and_damping(self, t, u, v, history, cache):
        damping = self._damping(v) if self.damped else None
        return self._forces(t, u, v, history, damping), damping

    def update(self, start, end, history, cache):
        if self.correction is None:
            return history
        return {**history, "correction": self._evaluated(*end)}

    def prepare(self, t, coefficients, u, history, cache):
        return self.free.prepare(t, coefficients, u, history, cache)

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        """The linear step: (c_a M + c_v C + c_u K) du = -(c_u F(t, u^, v^; h) + b), one solve on the factors of the
        cache with the step matrix built again from the leaves (its derivatives those of the linear equation); its end
        that of a structure (`_transient_system._Mechanical._linear_end`)."""
        u_hat, v_hat = predicted
        rhs = -(coefficients[2] * self.forces(t, u_hat, v_hat, history, cache) + b)
        finite = jnp.all(jnp.isfinite(rhs))
        rhs = jnp.where(finite, rhs, 0.0)                   # a step that is not finite fails, it solves nothing
        du = _solve_step(cache, self.free._step_matrix(coefficients), rhs)
        return self._linear_end(start, t, coefficients, predicted, jnp.where(finite, du, jnp.nan), finite, history,
                                cache)


def _system(model: MatrixModel, params, steps, time, correction, settings, functions=None) -> _MatrixModelSystem:
    """The `_MatrixModelSystem` of an analysis of ``model`` at the values ``params``, the values of the path ``steps``
    on the instants ``time`` (``functions``: those given as functions of time) and the ``settings`` (its backend, and
    with generalized-alpha the factorization of M; a solver of Diffrax on a dense model the explicit inverse of M)."""
    K, M, C = model.stiffness(), model.mass(), model.damping()
    facts = model._facts
    if not model.sparse and settings.scheme != "generalized-alpha":
        mass = _DenseInverse(_inverse(M))
    else:
        mass = _factorize(M, settings.backend, definite=facts.mass)
    free = _MatrixSystem(K=K, M=M, C=C, mass=mass, load=Partial(_no_load, model.n_dofs), backend=settings.backend,
                         definite=facts.symmetric)
    loaded = any(key in steps for key in params)
    return _MatrixModelSystem(model=model, params=params, path=_path(time, steps, functions), free=free,
                              correction=correction, damped=C is not None,
                              loads=None if loaded else model._load(params))


def _backend(model: MatrixModel, backend, platform: str) -> str | None:
    """The sparse solver of the factorizations of an analysis of ``model``, chosen out of the trace on its concrete
    arrays (``platform``: `linalg._devices.platform`; under the trace only the default device is known), as a
    structure's is: ``backend``, else the default of the platform for its size (`linalg.backends._default`: PARDISO or
    SuperLU on the CPU, cuDSS on the GPU, its WARNING here when cuDSS does not load); None for a dense model (LU in
    JAX)."""
    if not model.sparse:
        return None
    return backend if backend is not None else _default(platform, model.n_dofs).name


def _initial(system: _MatrixModelSystem, time, form: str, payload) -> SecondOrderState:
    """The state of the start (`analysis.transient._initial`'s rules on the unknowns of the model): a `TransientState`
    as it is (its correction evaluated at the start when it has none and the analysis has one, dropped when the
    analysis has none: then its forces and applied forces computed again); else u and v given (the rest: zero; a
    static of the model: its displacement at rest), the correction at (t0, u0, v0), F0, a0 = M^-1 (-F0), the applied
    forces and the energy of the start."""
    t0 = time[0]
    if form == "state":
        u, v, a, F = payload.displacement, payload.velocity, payload.acceleration, payload.forces
        history = dict(payload.history)
        had = "correction" in history
        if system.correction is None:
            history.pop("correction", None)
        elif not had:
            history["correction"] = system._evaluated(t0, u, v)
        if had != (system.correction is not None):           # added or dropped: the forces of the start again
            F = system.forces(t0, u, v, history, None)
            history["applied"] = system._applied(t0, u, a, F, history)
        return SecondOrderState(u, v, a, F, history, payload.counts)
    n = system.m
    u = jnp.zeros(n) if form == "rest" else payload[0]
    v = payload[1] if form == "data" else jnp.zeros(n)
    history = {} if system.correction is None else {"correction": system._evaluated(t0, u, v)}
    F = system.forces(t0, u, v, history, None)
    a = system.inverse_mass(-F)
    history["applied"] = system._applied(t0, u, a, F, history)
    start = 0.5 * jnp.vdot(v, system.inertia(v)) + system._strain(u)
    zero = jnp.zeros_like(start)
    history["energy"] = jnp.stack([start, zero, zero])
    return SecondOrderState(u, v, a, F, history, jnp.zeros(2))


# ------------------------------------------------------------------------------------------------- the statics
def _static(model: MatrixModel, values, path, *, preconditioner: str, backend) -> StaticResult:
    """`analysis.static_analysis` of a `model.MatrixModel`: K u = f, one factorization of K (sparse: by ``backend``,
    on the host on the CPU; dense: LU in JAX), every increment of a path one solve of it (one multi-column solve);
    ``displacement`` [n] ([n_increments, n] on a path), ``reactions``, ``contact`` and ``state`` None, ``iterations``
    1 per increment. Its settings checked by `static_analysis`; ``preconditioner`` ``"jacobi"`` and ``"multigrid"``
    refused (the matrices are factorized: K need not be positive definite, and the multigrid needs a mesh), ``backend``
    refused on a dense model."""
    if preconditioner in ("jacobi", "multigrid"):
        raise ValueError(f"static_analysis: a MatrixModel is solved by the factorization of K: preconditioner="
                         f"{preconditioner!r} has no use (its conjugate gradient needs K symmetric positive definite, "
                         "and the multigrid the mesh of a structure); give 'auto' or 'factorization'")
    if backend is not None and not model.sparse:
        raise ValueError("static_analysis: a dense MatrixModel is factorized in JAX (LU): backend is the sparse solver "
                         "of a sparse one (give backend=None)")
    model = model._rechecked()
    params, given = model._merged(values, "static_analysis")
    steps = model._path(path, given, "static_analysis") if path is not None else {}
    platform = _devices.platform((model, params, steps))
    used = _backend(model, backend, platform)
    if _log.isEnabledFor(logging.INFO):
        kind = f"sparse, factorization ({_label(used, backend)})" if model.sparse else "dense, LU in JAX"
        increments = f", a path of {next(iter(steps.values())).shape[0]} increments" if steps else ""
        _log.info("static analysis of a MatrixModel: %d dofs, %s, K u = f (linear)%s%s", model.n_dofs, kind,
                  increments, _devices.suffix(platform))
    result = _solved(model, params, steps, used)
    return result._replace(values=given, path=steps)


@eqx.filter_jit
def _solved(model: MatrixModel, params, steps, backend) -> StaticResult:
    """K u = f at ``params``, or at each increment of ``steps``, compiled once per model, keys and shapes."""
    factors = _factorize(model.stiffness(), backend, definite=model._facts.symmetric)
    if steps:
        loads = jax.vmap(lambda step: model._load({**params, **step}))(steps)          # [n_increments, n]
        u = factors.solve(loads.T).T
        iterations = jnp.ones(loads.shape[0], jnp.int32)
    else:
        u = factors.solve(model._load(params))
        iterations = jnp.ones((), jnp.int32)
    u = eqx.error_if(u, ~jnp.all(jnp.isfinite(u)), "static_analysis: the displacement of the MatrixModel is not "
                     "finite: K singular (a motion that nothing holds), or loads that are not finite")
    return StaticResult(u, None, None, iterations, {}, {}, None)
