"""The second-order system of a `Structure` (`_StructureSystem`) and the energy balance of its steps (`_Balanced`): what
`analysis.transient_analysis` integrates through Diffrax (steps I1 and I2 of the plan
``docs/plans/2026-11-26-time-integration.md``, decisions ``docs/decisions/2026-11-26-time-integration.md``,
``2026-11-26-transient-analysis.md`` and ``2026-11-27-transient-contact.md``).

    system = _StructureSystem(structure, params, path, free, correction, held, ..., hook=hook)
    diffrax.diffeqsolve(TERM, _Balanced(GeneralizedAlpha(0.5)), ..., y0=SecondOrderState(...), args=system)

**The unknowns** are the nodal fields [n_nodes, d] of every dof: the free ones, and the held ones (`held`: the
prescribed dofs, whose motion the displacements impose, and those of the nodes of no cell, held at zero). The protocol
of `integrators._system` sees nothing else of the structure: ``integrators`` does not import ``model``.

**The forces** F(t, u, v; h) = K u + C v - f(t) - c(h) - f_c(t, u; h) on every dof, without a matrix (cell by cell): K u
the gradient of the strain energy (`Structure._internal_force`: K_e u_e of the cell matrices of a linear law, computed
once before the solve, else the gradient of `Structure._energy`; the prescribed dofs included, so that the coupling of
the free dofs to an imposed motion and the internal forces of the reactions are in it), C v = sum over the cells of
(alpha_c M_c + beta_c K_c) v (Rayleigh's damping of ``Setup.damping`` by region, M_c the mass of the analysis:
`Structure._damping_force`), f(t) the loads of the declarations at the values of the
path at t (`Structure._external`: forces, pressures, gravities), c the correction of the history, f_c the contact
forces of the hook of `model.contact` (`model.contact._hook`, the one of the static analysis), given the contact state
of the history at the values of t (a rigid master moved by the path). The inertia M a likewise (`Structure._inertia`,
consistent or lumped).

**The implicit step without contact** (`step_solver`) is linear: the held entries of du are their imposed values at t
minus their prediction, the free ones solve (c_a M + c_v C + c_u K)_ff du_f = -(c_a M du_h + c_u F(t, u^ + du_h, v^ +
(c_v / c_u) du_h; h) + b)_f, one solve per step: a factorization of the step matrix (on the host; on the GPU by
cuDSS when it is installed and the factorization asked, decision ``2026-11-29-gpu-direct-solver.md``), made once per
step size (the cache of `integrators._system._MatrixSystem`, on the free dofs), or the conjugate gradient of the
statics preconditioned by its diagonal in pure JAX (``"jacobi"``, the default of the GPU), or by the V-cycle of the
multigrid of the step matrix (``"multigrid"``, `linalg._multigrid`: its values built by a host callback once per step
size, its cycles in JAX). The derivatives come from the linear equation (the factors only solve).

**An imposed motion given as functions of time** (task TR4, decision
``docs/decisions/2026-12-04-imposed-motion-function.md``): when the values of the moving supports are functions of
time in the path (`_Path.functions`), `exact_motion` says so and `motion` gives the imposed part of the unknowns at t
with its velocity and acceleration (`_derivatives`: ``jax.jvp`` of `imposed` and the ``jax.jvp`` of that ``jax.jvp``,
the same code for a reduced model); the start, the schemes (`integrators._schemes`) and the first-order form
(`analysis._explicit._FirstOrder`) take them on the held dofs and the inertia of the held masses on the free rows.

**The implicit step with contact** is the equilibrium of an increment of the statics (`analysis.static._balanced`,
extracted at step E for this): the step equation divided by c_u is K u + A (u - u^) + C v^ - f - c - f_c(u) + b / c_u =
0 on the free rows, A = (c_a M + c_v C) / c_u its affine term (`static._Affine`), so that every method of contact
(penalty, augmented Lagrangian, Lagrange multipliers), Coulomb's friction and large sliding take the Newton, the
predictor, the scales, the outer fixed point of the multipliers, the bordered system and the implicit derivatives of
the statics, from the prediction u^ (with friction in small sliding, its predictor the trial of the hook from there:
the pairs closed at u^ taken stuck, robust where pairs stick and slide again; in large sliding the tangent at u^, with
which a block sliding on a plate went through where the trial's BiCGStab reached its limit). Its linear solves are
the exact solves of the statics on the contact dofs (`static._ContactSolve`, decision
``docs/decisions/2026-11-29-contact-linear-solve.md``; task T01.7): on the factorization, **Woodbury's exact solve**
of J = K + A + E H E^T = S / c_u + E H E^T, H read on the operator of each solve (the trial's, the Newton step's, the
derivative's), Z = (S / c_u)^-1 E = c_u S^-1 E kept with the factorization of the step matrix S = c_a M + c_v C + c_u K
in the cache (`_contact_solve`; made once per step size), one host solve per linear solve, for every hook but the
Lagrange multipliers (with and without friction, small and large sliding: measured on the oracle's block sliding at mu
0.3, 5 host solves and 5 ms per step instead of 174 and 82); with ``"jacobi"`` the block Jacobi (the inverse diagonal of
S / c_u off E, the block J_EE inverted on E); with ``"multigrid"`` or beyond the budgets of `static._contact_path`,
the conjugate gradient or BiCGStab preconditioned by S alone (`_preconditioned`: its factorization, its diagonal, its
multigrid). A failure
of the equilibrium (`static._FAILURES`) raises its message with ``throw=True`` (`_step_messages`), else is the status of
the case (`_RESULTS`).

**The history** (floats, in y) is a dict: ``"correction"`` (with a correction), the force c(t, u, v) evaluated at the
end of each step (`update`), which every force of the next step uses (decision, "The correction is history");
``"applied"``, the forces applied at the end of the last step (loads, correction, supports: `_applied`); ``"energy"``
[3] ([4] with contact, [5] with a drive), the mechanical energy of the start, the work of the applied forces, the
energy dissipated by the damping and, with contact, the energy dissipated by the friction since the start, with a
drive the work of the matter of the masters (`balanced`); with contact, ``"contact"``, the state of the hook at the end
of the step (the start of the next one: the plastic slips, the multipliers, in large sliding the contact points,
`_Held`, their facet an exact float) and ``"contact_step"``, the state of the equilibrium of the step (its start with
the multipliers of its solution: the `model.ContactState` of the saved instants and the friction dissipation are
computed from it, as `static_analysis` computes its ``contact``); with a drive (``Setup.contact(..., drive=)``),
``"contact_time"``, the instant of ``"contact"``: each step moves the anchors of the slips of its start by the matter
of the masters from there to its end, h (V_n + V_n+1) / 2 (`model.contact._driven`), in both schemes (central
differences evaluate their forces at t_n+1 from the history of t_n alone); with a rigid that turns under friction
(``Setup.rigid(..., angle=)``), ``"contact_turn"``, its rotation at the end of the step (`_turned`: no force reads it,
it tells a restart whose path begins at another angle).

**The cache** (``solver_state``, what a restart recomputes, `_Cache`): with contact, the cache of the step matrix, the
columns Z of Woodbury, and in large sliding the candidate master facets of each slave node or point (integers) and the
displacements where they were searched: `prepare` searches again at the start of an implicit step whenever the
displacements changed since the last search (every step; the first step after the start reuses the search of
``solver.init``), and a restart from a `TransientState` searches anew. A slave that slides farther in an implicit step
than the facets found around it raises (`_STRANDED`): take more substeps. **The margin search of central differences**
(step X2): `prepare` searches again only when a slave node or point has moved relative to the master, at its contact
point, by more than `MARGIN` times the margin of the search (`model.contact._margin`, the slide that its candidates
cover; with twice the spread of the motion of the master nodes, so that it bounds the motion relative to every
master node), a ``lax.cond`` on ``equinox.internal.unvmap_any`` (one decision for the cases of a ``jax.vmap``):
measured, 11 calls to the host's search in 1476 steps of a block sliding by 0.9 of a master facet (7 of them those of
the start and of the saved instants), against 1483 with a search at every step, the same motion. The stable step took
the pairing of the build: each step checks the springs of the current pairing against the room that the step leaves
them (`_within_room`), and raises beyond it. Central
differences take the energy dissipated by the damping as the work of their damping force of the step, Delta u . C
v_n+1/2 (`balanced` with ``half``), so that their balance is that of their own forces (the oracle's of step 0).
"""
from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Callable, ClassVar, NamedTuple

import diffrax as dfx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.tree_util import Partial

from dyna_jax.analysis.static import (_FAILURES, _MULTIPLIERS, _SPD, _STEP_MULTIPLIERS, CONTACT_TOL, _Affine,
                                      _balanced, _contact_dofs, _contact_path, _ContactDofs, _messages,
                                      _PreconditionedBiCGStab, _PreconditionedCG)
from dyna_jax.analysis import _monitor
from dyna_jax.integrators._schemes import CentralDifference, _coefficients, GeneralizedAlpha, _guarded, _StepEnds
from dyna_jax.integrators._system import _MatrixSystem, SecondOrderSystem, StepSolution, _solve_step, _stale
from dyna_jax.linalg import _multigrid
from dyna_jax.linalg.sparse import SparseMatrix
from dyna_jax.model import contact as _contact

#: The message of a conjugate gradient of a step or of the mass that did not converge (``preconditioner="jacobi"`` or
#: ``"multigrid"``, and the consistent mass of the start on every device).
_CG_LIMIT = ("transient_analysis: a conjugate gradient {} did not converge within 10 iterations per free dof: a "
             "free dof without mass (rho = 0 in all its cells), values that are not finite, or a tol below the "
             "round-off of the model (raise tol)")
#: The message of a BiCGStab of a step that failed (``preconditioner="jacobi"`` with a spin, task T06.1), its reason in
#: the braces (`static._PreconditionedBiCGStab`).
_BICGSTAB_LIMIT = ("transient_analysis: a BiCGStab solve of a time step (preconditioner='jacobi', the step matrix of a "
                   "spin not symmetric) {}: values that are not finite, a tol below the round-off of the model (raise "
                   "tol), or a step matrix too ill-conditioned for it (take preconditioner='factorization')")
#: In explicit, the candidates of large sliding are searched again when a slave node or point has moved relative to
#: the master, at its contact point, by more than this fraction of the margin of the search R since the last search
#: (`model.contact._margin`, the slide that its candidates cover: the other half for the deformation of the master).
MARGIN = 0.5
#: The status of Diffrax of each failure of an equilibrium (`static._FAILURES`), with ``throw=False``.
_RESULTS = {"not finite": "nonfinite", "conjugate gradient": "max_steps_reached", "BiCGStab limit": "max_steps_reached",
            "BiCGStab breakdown": "breakdown", "BiCGStab not finite": "nonfinite", "BiCGStab residual": "stagnation",
            "Newton": "nonlinear_max_steps_reached", "multipliers": "nonlinear_max_steps_reached",
            "exact steps": "nonlinear_max_steps_reached", "exact not finite": "nonfinite", "held": "internal_error",
            "contact solve not finite": "nonfinite", "contact solve residual": "stagnation",
            "factorization residual": "stagnation",
            "solver": "internal_error", "max_steps_reached": "max_steps_reached", "singular": "singular",
            "breakdown": "breakdown", "stagnation": "stagnation", "conlim": "conlim",
            "nonfinite_input": "nonfinite", "nonlinear_max_steps_reached": "nonlinear_max_steps_reached",
            "nonlinear_divergence": "nonlinear_divergence", "nonfinite": "nonfinite"}
#: The coarsest matrix of the multigrid of a step matrix that is not positive definite (values not finite: the mass
#: makes the step matrix definite otherwise).
_MULTIGRID_NOT_DEFINITE = ("transient_analysis: the coarsest matrix of the multigrid of the step matrix is not "
                           "positive definite: check the values (finite, E > 0 and rho > 0 in every cell)")
#: A slave of a contact in large sliding stranded on an edge of its master facet at the end of a step.
_STRANDED = ("transient_analysis: in the contact {!r} (sliding='large'), a pair in contact or near it lies at the end "
             "of a time step on an edge of its master facet that none of its candidate facets shares: in that step the "
             "slave slid farther than the facets that the search found around it at the start of the step; take more "
             "substeps (transient_settings(substeps=...)) or a finer path")
#: In central differences, the slaves of the contacts in large sliding slid onto master nodes of smaller masses than
#: those of their pairing at the build, with which the stable step was bounded.
_SLID = ("transient_analysis: in the contacts {} (sliding='large'), the slaves slid onto master nodes whose contact "
         "springs raise the bound of omega_max beyond what the step of central differences tolerates (the step was "
         "bounded with the pairing of the build, onto heavier master nodes): give instants closer than the stable step "
         "(smaller steps), or make the slave surface the finer one")


def _step_messages(max_steps: int, contact_tol: float, paired: bool) -> tuple:
    """The messages of the failures of the equilibrium of a time step (`static._FAILURES`, those of
    `static._messages` said of a time step: more substeps where the statics says more increments; ``paired``: friction
    or large sliding, whose damped Newton the messages say more of)."""
    out = []
    for message in _messages(max_steps, contact_tol, paired):
        if message == _MULTIPLIERS.format(contact_tol, max_steps):          # another test in a step: `static`
            message = _STEP_MULTIPLIERS.format("static_analysis", contact_tol, max_steps)
        message = message.replace("static_analysis:", "transient_analysis (the equilibrium of a time step):", 1)
        message = message.replace("smaller increments (a load path)", "smaller time steps (substeps)")
        for held in (", or the model not held by its displacements (K singular)",
                     ", or not held by its displacements (K singular)"):    # the mass holds a free body here
            message = message.replace(held, "")
        out.append(message)
    return tuple(out)


def _rested(alive, tree):
    """``tree`` with zeros in place of every array (floats and integers) where ``alive`` is False: what a function of
    the state of a case that failed takes in its place, the first ``jnp.where`` of the "double where" (trap
    ``where-branche-nan``). With ``throw=False`` that state is NaN from the failed step on, and under ``jax.vmap`` its
    lane is still evaluated (the steps that Diffrax drops, the saves, the energy balance): a NaN in a nonlinear
    operation gives a NaN derivative, whose product by the zero cotangent of the lane is NaN, and the adjoint solve of
    a step (``throw=True``) raised for the whole batch (task T09.7). The second ``jnp.where``: `_lost`."""
    return jax.tree.map(lambda x: jnp.where(alive, x, jnp.zeros_like(x)), tree)


def _lost(alive, tree):
    """``tree`` with NaN in place of its floats where ``alive`` is False (a function of the state of a case that
    failed, taken at rest by `_rested`: the result of a failed case stays NaN); its integers as they are."""
    return jax.tree.map(lambda x: jnp.where(alive, x, jnp.nan) if jnp.issubdtype(x.dtype, jnp.inexact) else x, tree)


def _stranded_in_a_step(structure, params, u, state):
    """The ``check`` of the hook of a contact in large sliding inside the updates of the multipliers of a time step
    (method ``"augmented"``): `model.contact._check` with the message of a time step (`_STRANDED`: more substeps),
    not that of the statics (more increments; task T09.7)."""
    return _contact._check(structure, params, u, state, message=_STRANDED)


def _diagonal(inverse, r):
    """The preconditioner of Jacobi, r -> inverse * r (`_conjugate_gradient`, as a ``jax.tree_util.Partial``)."""
    return inverse * r


def _conjugate_gradient(matrix: SparseMatrix, precondition: Partial, b, tol: float, what: str,
                        symmetric: bool = True):
    """``matrix^-1 b`` by lineax's conjugate gradient (the wrapper of the statics, `static._PreconditionedCG`: its
    test in the max norm relative to b, its round-off floor) preconditioned by ``precondition``, a
    ``jax.tree_util.Partial`` r -> P r (P symmetric positive definite: ``Partial(_diagonal, 1 / diag)``, or the V-cycle
    of the multigrid ``Partial(_multigrid.cycle, levels, values, matrix)``), its arguments taken without gradient;
    ``matrix`` symmetric positive definite. Differentiable in ``matrix`` and ``b`` (lineax solves the linear equation
    again); the preconditioner and the magnitude of the floor without gradient. A ``b`` that is not finite (a case
    that failed, with ``throw=False``) gives NaN and solves nothing: lineax raises on it, in its derivatives too.

    ``symmetric=False``: a ``matrix`` that is not symmetric, the step matrix c_a M + c_v (C + G) + c_u (K - K_s) of a
    spin (task T06.1), solved by the BiCGStab of the statics instead (`static._PreconditionedBiCGStab`: the same test
    and floor, its start, its check of the true residual and its restarts; lineax solves the transposed equation for
    the derivative) with the diagonal ``precondition`` (that of the symmetric part: G has a zero diagonal), its
    failures raised by `_BICGSTAB_LIMIT`."""
    finite = jnp.all(jnp.isfinite(b))
    b = jnp.where(finite, b, 0.0)
    n = b.shape[0]
    shape = jax.ShapeDtypeStruct((n,), b.dtype)
    fixed = jax.lax.stop_gradient(matrix)
    absolute = fixed.with_values(jnp.abs(fixed.values))
    precondition = jax.lax.stop_gradient(precondition)
    P = lx.FunctionLinearOperator(lambda r: precondition(r), shape, tags=_SPD)
    magnitude = lx.FunctionLinearOperator(lambda z: absolute @ z, shape)
    if symmetric:
        A = lx.FunctionLinearOperator(lambda x: matrix @ x, shape, tags=_SPD)
        solver = _PreconditionedCG(tol, 0.0, 10 * n, P, magnitude, limit=_CG_LIMIT.format(what))
    else:
        A = lx.FunctionLinearOperator(lambda x: matrix @ x, shape)
        solver = _PreconditionedBiCGStab(tol, 0.0, 10 * n, P, magnitude, message=_BICGSTAB_LIMIT)
    return jnp.where(finite, lx.linear_solve(A, b, solver).value, jnp.nan)


class _LumpedInverse(eqx.Module):
    """M^-1 r of a lumped (diagonal) mass on the free dofs."""

    inverse: Any

    def solve(self, r):
        return self.inverse * r


class _ConsistentInverse(eqx.Module):
    """M^-1 r of the consistent mass on the free dofs, by the conjugate gradient preconditioned by its diagonal (M
    is well conditioned: no factorization), on every device."""

    M: SparseMatrix
    tol: float = eqx.field(static=True)

    def solve(self, r):
        return _conjugate_gradient(self.M, Partial(_diagonal, 1.0 / self.M.diagonal()), r, self.tol,
                                   "of the mass (the acceleration of the start)")


def _mass_inverse(M: SparseMatrix, lumped: bool, tol: float):
    """The solver of M on the free dofs: the inverse of the lumped masses (each positive: raises at run time
    otherwise), or the conjugate gradient of the consistent mass."""
    if not lumped:
        return _ConsistentInverse(M, tol)
    diagonal = M.diagonal()
    diagonal = eqx.error_if(diagonal, ~jnp.all(diagonal > 0.0),
                            "transient_analysis: a free dof has no lumped mass (rho = 0 in all its cells, a rotation "
                            "without inertia (inertia_x=, inertia_y=, inertia_z= of a point mass), or values that "
                            "are not finite): every free dof of a transient analysis needs a mass; hold the dofs "
                            "that turn without inertia with Setup.displacement")
    return _LumpedInverse(1.0 / diagonal)


class _Hoisted(eqx.Module):
    """A function closure-converted: its function static, its arrays and the traced values of its closure
    leaves of the system (Diffrax's custom adjoints must see them)."""

    function: Callable = eqx.field(static=True)
    arguments: list

    def __call__(self, *args):
        return self.function(*args, *self.arguments)


def _hoisted(function: Callable, *examples, keep: bool = False):
    """``function`` as a pytree of a system, given ``examples`` of its arguments (only their shapes and dtypes
    matter): the correction ``correction(t, u, v)`` and the values of the path given as functions of time
    (`transient_analysis`). A function that holds arrays (an ``eqx.Module``, its bound method, a
    ``jax.tree_util.Partial``) and captures no traced value is kept as it is: its arrays are leaves, its function
    static (as a ``Partial``'s), and a second call compiles nothing again. A function that captures traced values (the
    closure of a function under ``jax.grad`` or ``jax.jit``) is converted by ``jax.closure_convert``: the traced
    values hoisted into the system as leaves. A plain function (a ``lambda``) that captures none: with ``keep`` kept
    static as a `_Program` (the same function computing the same program compiles once; a global it reads, changed
    between two calls, is seen: the program changed, it compiles again), else converted again at each call (the
    correction: the concrete values of its closure read at this call, and the solve compiles again; with ``keep``
    too, a function that closes over a value batched by ``jax.vmap``, which ``jax.closure_convert`` leaves in it)."""
    dynamic, static = eqx.partition(function, eqx.is_array)
    converted, constants = jax.closure_convert(lambda *a: eqx.combine(a[-1], static)(*a[:-1]), *examples, dynamic)
    if not constants and jax.tree.leaves(dynamic):
        return function
    program = _program(function, *examples) if not constants and keep else None
    if program is not None:
        return _Hoisted(program, [])
    return _Hoisted(converted, [dynamic, *constants])


class _Program:
    """A plain function kept static by `_hoisted` (``keep``: a value of the path given as a function of time), equal
    to another for the same function computing the same program at this call (`_program`): its jaxpr (the operations,
    the shapes, the Python numbers it reads as literals) and the hash of the arrays it reads (its constants). A second
    call compiles nothing again; a global it reads, changed between two calls, makes another program, which compiles
    again: the values applied are always those of the call, as its samples at the instants (``result.path``)."""

    def __init__(self, function: Callable, program: tuple):
        self.function, self.program = function, program

    def __call__(self, *args):
        return self.function(*args)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Program) and other.function is self.function and other.program == self.program

    def __hash__(self) -> int:
        return hash((id(self.function), self.program))


def _program(function: Callable, *examples) -> _Program | None:
    """The `_Program` of ``function`` at this call, traced on ``examples`` through a new function (``jax.make_jaxpr``
    keeps the trace of a function it saw: the global of the first call); None when it reads a traced value (a value
    batched by ``jax.vmap`` that it closes over: no value to hash)."""
    closed = jax.make_jaxpr(lambda *a: function(*a))(*examples)
    if any(isinstance(c, jax.core.Tracer) for c in closed.consts):
        return None
    arrays = [np.ascontiguousarray(np.asarray(c)) for c in closed.consts]
    constants = tuple((a.shape, str(a.dtype), hashlib.sha256(a.tobytes()).hexdigest()) for a in arrays)
    return _Program(function, (str(closed.jaxpr), constants))


class _Path(eqx.Module):
    """The values of the path at t (``path`` of `_StructureSystem` and of `_reduced._ReducedSystem`): those given per
    instant interpolated linearly in time by Diffrax (``interpolation``, a ``diffrax.LinearInterpolation`` of the
    instants: ``ys`` its values per instant), those given as functions of time (``functions``, by key: the loads and
    the imposed displacements, `_hoisted` with ``keep``) evaluated at t in their place (their samples at the instants
    are in ``ys`` too)."""

    interpolation: dfx.LinearInterpolation
    functions: dict

    @property
    def ys(self) -> dict:
        return self.interpolation.ys

    def evaluate(self, t) -> dict:
        values = self.interpolation.evaluate(t)
        if not self.functions:
            return values
        return {**values, **{key: jnp.asarray(f(t), jnp.float64) for key, f in self.functions.items()}}


def _path(time, steps: dict, functions: dict | None = None):
    """The `_Path` of the instants ``time`` and of the values of the path ``steps`` (``{key: [n_t, ...]}``, the
    samples of the functions included), ``functions`` those given as functions of time; None without value."""
    return _Path(dfx.LinearInterpolation(time, steps), dict(functions or {})) if steps else None


def _derivatives(function: Callable, t) -> tuple:
    """``(f(t), f'(t), f''(t))`` of a function of time ``f`` (an imposed motion: `_Mechanical.motion`), by ``jax.jvp``
    in t and the ``jax.jvp`` of that ``jax.jvp``: exact for a function of time given in the path (twice differentiable
    by JAX: at a kink, a ``jnp.where`` or an ``abs``, JAX takes one side, and the impulse of the acceleration there is
    lost), one side at an instant of a value interpolated linearly (the slope of its interval, a zero
    acceleration)."""
    t = jnp.asarray(t, jnp.float64)

    def first(s):
        return jax.jvp(function, (s,), (jnp.ones_like(s),))

    (value, rate), (_, curvature) = jax.jvp(first, (t,), (jnp.ones_like(t),))
    return value, rate, curvature


def _no_load(n: int, t):
    return jnp.zeros(n)


# ----------------------------------------------------------------------------------------- the contact in y
class _Held(NamedTuple):
    """The history of a contact in large sliding (floats, in y): the `model.contact._Slide` without its candidates
    (integers, in the cache): per slave node or point the master facet of its contact point [P] (an exact float of the
    integer) and the parent coordinates there [P, dim]; per pair the elastic slip there [p, d] and the plastic slip
    [p, d]."""

    facet: jax.Array
    xi: jax.Array
    elastic: jax.Array
    slip: jax.Array


def _pairs_mapped(structure, state, large):
    """The state of a hook (``()``, per contact the slips or a `_Slide`, or a `model.contact._Lagrange` of them and
    the multipliers) with ``large(i, piece)`` in place of the piece of each contact i in large sliding."""
    pairs, multipliers = _contact._split(state)
    if not pairs:
        return state
    pairs = tuple(large(i, s) if p.sliding == "large" else s
                  for i, (p, s) in enumerate(zip(structure.topology.contacts, pairs)))
    return pairs if multipliers is None else _contact._Lagrange(pairs, multipliers)


def _floats(structure, state):
    """The state of a hook as floats (the history in y): each `_Slide` a `_Held`, and no state (``()``: the
    frictionless penalty in small sliding, the pairs of `model.contact._AUGMENTED`) None (Diffrax's buffers of the
    saved states refuse an empty tuple)."""
    state = _pairs_mapped(structure, state, lambda i, s: _Held(s.facet.astype(jnp.float64), s.xi, s.elastic, s.slip))
    if isinstance(state, _contact._Lagrange) and state.pairs == ():
        return state._replace(pairs=None)
    return None if state == () else state


def _hooked(structure, held, candidates):
    """The state of the hook from its floats ``held`` (the history, `_floats`) and the ``candidates`` of the cache
    (per contact [P, k] int32 in large sliding, None otherwise)."""
    if held is None:
        return ()
    if isinstance(held, _contact._Lagrange) and held.pairs is None:
        held = held._replace(pairs=())

    def slide(i, h):
        return _contact._Slide(candidates[i], jnp.round(h.facet).astype(jnp.int32), h.xi, h.elastic, h.slip)
    return _pairs_mapped(structure, held, slide)


def _matched(given, own, what: str) -> None:
    """Raises ValueError where ``given``, ``what`` a start gives of its contact, has not the shapes of ``own``, that of
    the structure analysed (its rest)."""
    given, own = (jax.tree.map(jnp.shape, x) for x in (given, own))
    if jax.tree.structure(given) != jax.tree.structure(own) or given != own:
        raise ValueError(f"{what} is not one of this structure (the contacts, their pairs and their methods, the "
                         "materials and the cells must be those of the analysis that gave it)")


def _searched(structure, u) -> tuple:
    """The candidates of every contact in large sliding at the nodal displacements ``u`` (`model.contact._searched`,
    on the host, without gradient), None for the others; displacements that are not finite (the state of a case that
    failed, with ``throw=False``) searched at rest instead (the host's search refuses them; that case is over)."""
    u = jnp.where(jnp.isfinite(u), u, 0.0)
    return tuple(_contact._searched(p, g, u) if p.sliding == "large" else None
                 for p, g in zip(structure.topology.contacts, structure.contact_geometry))


def _turned(structure, params) -> dict:
    """``{"contact_turn": [n, d, d]}``, the rotations at ``params`` of the rigids that turn under a contact with
    friction (`model.contact._orientations`), in the history of a step and of a start beside its contact: the
    orientation at which a restart goes on (`transient._turning`); empty without one."""
    turns = _contact._orientations(structure, params)
    return {} if turns is None else {"contact_turn": turns}


def _plastic(structure, params, held) -> list:
    """The plastic slips [p, d] of the contacts with friction in the floats ``held`` of a hook state (None for the
    contacts without friction); against a rigid that turns, the places of their anchors along it at the values
    ``params``, their slips and the motion of its matter since they were anchored (`model.contact._anchored`)."""
    def placed(p, g, s):
        slip, turned = _contact._anchored(p, params, s)
        return slip if turned is None else _contact._along(p, g, params, slip + _contact._carried(p, g, turned))

    pairs = held.pairs if isinstance(held, _contact._Lagrange) else held          # None: no state of the pairs
    out = []
    for p, g, s in zip(structure.topology.contacts, structure.contact_geometry,
                       pairs or (None,) * len(structure.topology.contacts)):
        out.append(None if p.friction is None or s is None else s.slip if isinstance(s, _Held) else placed(p, g, s))
    return out


def _rubbing(laws, before, after, dragged) -> tuple:
    """``(friction, drive)``: the sums over the pairs of |t . (s_n+1 - s_n - D)| and of t . D, per contact its
    ``laws`` at the end of a step (`model.contact._laws`: t the tangential forces), its plastic slips ``before`` and
    ``after`` the step (None without friction) and the motion of the matter of its master over the step ``dragged``
    (None without a drive): the energy dissipated by the friction against the matter, and the work of the drives."""
    total = work = jnp.zeros(())
    for (_, _, tangential, _, _), s0, s1, D in zip(laws, before, after, dragged):
        if s1 is not None:
            moved = s0 if D is None else s0 + D
            total = total + jnp.sum(jnp.abs(jnp.sum(tangential * (s1 - moved), -1)))
            if D is not None:
                work = work + jnp.sum(tangential * D)
    return total, work


class _Cache(NamedTuple):
    """The cache of a step with contact (``solver_state``): ``step`` that of the step matrix without contact (the
    coefficients and the factorization, the inverse diagonal with ``"jacobi"``, the values of the multigrid with
    ``"multigrid"``; None in explicit), ``woodbury``
    Z = S^-1 E [n_free, m] (`_woodbury`; None without), ``candidates`` per contact in large sliding its candidate
    facets [P, k] int32 (None for the others), ``searched`` the nodal displacements of their search (None without
    large sliding)."""

    step: Any
    woodbury: Any
    candidates: tuple
    searched: Any


class _Mechanical(SecondOrderSystem):
    """What the second-order systems of the analyses share (`_StructureSystem`, and that of a reduced model,
    `analysis._reduced._ReducedSystem`): the energy balance of a step (`balanced`) and the energies of a state
    (`energies`), from their own parts: ``damped`` and ``hook`` (whether they have a damping and a contact), the
    forces applied at the end of a step (`_applied`), the damping force (`_damping`), the friction dissipated and the
    work of the drives in a step (`_rubbed`), whether a contact has a drive (`_driven`), the contact state of a state
    (`contact_state`) and the strain energy (`_strain`); and the imposed motion given as functions of time
    (`exact_motion`, `motion`: task TR4), from the keys of its supports (`_supports`) and its ``path``; the fields of
    its results (`fields`, ``FIELDS_APART``), what `analysis.transient._integrated` reads of every system (task TR3:
    an attribute, not a test of its type), the system of a `model.MatrixModel` (`analysis._matrices`) the third."""

    #: Whether the fields of a result (u, v, a) are no part of the state y (a reduced model: at its kept nodes, from its
    #: coordinates), saved apart then; False: they are the state itself (a structure, a matrix model), saved once.
    FIELDS_APART: ClassVar[bool] = False

    def fields(self, y) -> tuple:
        """The displacements, velocities and accelerations of the result at the state y: those of the state."""
        return y.u, y.v, y.a

    def saved(self, t, y):
        """The state of the result at t of the state y, whose energies and contact are read before: y itself; a
        structure on its modes saves its nodal state, from its modal coordinates (task T02.7,
        `analysis._modal_basis._Nodal`), so that its fields and reactions are those of every dof."""
        return y

    def _linear_end(self, start, t, coefficients, predicted, du, finite, history, cache) -> StepSolution:
        """The end of a linear implicit step (`_StructureSystem.step_solver` without contact, that of a matrix model):
        u = advance(u^, du), v = v^ + (c_v / c_u) du, the forces and the history at the end (the correction there);
        ``finite`` False (a right-hand side that was not finite) or forces or a correction that are not finite fail
        the step, its increment and forces NaN (``nonfinite``)."""
        _, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        u, v = self.advance(u_hat, du), v_hat + (c_v / c_u) * du
        forces = self.forces(t, u, v, history, cache)
        history = self.update(start, (t, u, v), history, cache)
        ok = finite & jnp.all(jnp.isfinite(forces))
        if self.correction is not None:
            ok = ok & jnp.all(jnp.isfinite(history["correction"]))
        du, forces = (jnp.where(ok, x, jnp.nan) for x in (du, forces))      # a failed step: its state NaN
        return StepSolution(du, forces, history, jnp.asarray(1), dfx.RESULTS.where(ok, dfx.RESULTS.successful,
                                                                                   dfx.RESULTS.nonfinite))

    def _strain(self, u):
        """The strain energy of the displacements ``u`` (the unknowns of the system)."""
        raise NotImplementedError

    # -- the lines of dj.log(every=) (task MD4) ------------------------------------------------------------------
    def _unbalanced(self, r):
        """The residual ``r`` of a step on every unknown, on its free unknowns (zero on the held ones)."""
        return r if self.held is None else jnp.where(self.held, 0.0, r)

    def _says_failures(self) -> bool:
        """Whether the steps of the system write the line of their own failure (a Newton, whose last iterate the
        state of a failed step does not keep: `_failure`); False: the scheme writes it (`_Balanced._told`)."""
        return False

    def _failure(self, t, status, iterations, r, contact, du, token=False):
        """``du`` after the line of a step to ``t`` whose equilibrium failed (``status`` not 0: `_monitor.told`, at
        WARNING, before the failure is raised or the state made NaN; bit for bit ``du``), with the residuals of its
        last Newton iterate: its Newton steps ``iterations``, the residual of its equation on every unknown (``r()``)
        and its contact (``contact()``, a `model.ContactState`, or None), both computed in the branch of a failure
        only. Written once per case in the run ``self.run`` (`_Balanced.step`): a case stopped by its failure under
        ``jax.vmap``, whose step the batch makes again, and the steps that the adjoint of Diffrax makes again are
        silent. Called with a ``monitor`` alone (none: its arguments would be operations of the program). ``token``:
        also the token of the line (int32, 0), for a message of the host that must come after it.

        With the journal (task MD7, ``self.row`` from `_Balanced.step`), also the row of the step when it is due, in
        the same call (and so in the cond of the failure, `_reported`: a step pays one cond as without the journal,
        not two, 0.02 to 0.04 ms each on the GPU): t, dt, its Newton steps and its span, the residual and the contact
        of its last iterate for the WARNING of a failure (not shown in the rows: computed at the ~100 rows due too,
        cheaper than a second cond on the GPU). Its alarm near ``max_steps`` reads the Newton steps of the step
        (`_newton_limit`)."""
        monitor = self.monitor
        if self.row is not None:
            due, number, t0, start, end = self.row

            def rows():
                out = [("t", t), ("dt", t - t0), ("newton", iterations), ("start", start), ("end", end),
                       ("residual", _monitor.residual(self._unbalanced(r())))]
                state = contact()
                return out + ([] if state is None else _monitor.contact_columns(state))

            told = _monitor.told(monitor, "transient analysis", number, rows, total=self.row_total,
                                 failed=status != 0, live=t > t0, run=self.run, due=due, limit=self._newton_limit())
            du = jnp.where(told == 0, du, jnp.nan)
            return (du, told) if token else du

        def columns():
            out = [("t", t)]
            if "iterations" in monitor.show:
                out.append(("newton", iterations))
            if "residual" in monitor.show:
                out.append(("residual", _monitor.residual(self._unbalanced(r()))))
            state = contact() if "contact" in monitor.show else None
            return out + ([] if state is None else _monitor.contact_columns(state))

        told = _monitor.told(monitor, "transient analysis", None, columns, failed=status != 0, run=self.run)
        du = jnp.where(told == 0, du, jnp.nan)
        return (du, told) if token else du

    def _newton_limit(self):
        """The ``max_steps`` of the Newton of a step, that the alarm of the journal compares with its iterations
        (`_monitor._alarms`; task MD7); None where they also count the updates of the multipliers of a contact of
        method ``"augmented"`` (the outer fixed point of the statics: each update has its own Newton), or without a
        Newton."""
        limit = getattr(self, "max_steps", None)
        structure = getattr(self, "structure", None)
        return None if structure is None or _contact._augmented(structure) else limit

    def _reported(self, du, status, line, raised):
        """``du`` after the line of a step that failed (``line(du)``: `_failure`) and, with ``throw``, after its error
        (``raised(du)``: ``eqx.branched_error_if``): with ``throw`` both in one ``lax.cond`` on the failure (its
        predicate one for a batch), so that a step that does not fail pays one cond as without lines (that of the error
        of equinox), not two (the second review of MD4: each cond 0.02 ms of a step on the GPU). Called with a
        ``monitor`` alone; without one the error is raised as before."""
        if not self.throw:
            return line(du)
        ask = status != 0 if self.row is None else (status != 0) | self.row[0]      # the journal: its row too (MD7)
        return jax.lax.cond(eqxi.unvmap_any(ask), lambda d: raised(line(d)), lambda d: d, du)

    def _supports(self) -> tuple:
        """The keys of the values that impose a motion (the imposed displacements and the second members of the linear
        relations)."""
        raise NotImplementedError

    # -- an imposed motion given as functions of time (task TR4) --------------------------------------------------
    def exact_motion(self) -> bool:
        """Whether the moving supports are given as functions of time (`_Path.functions`; `transient_analysis` refuses
        a mix of functions and samples among them): their velocity and acceleration are then those of the functions
        (`motion`)."""
        return self.path is not None and any(key in self.path.functions for key in self._supports())

    def motion(self, t) -> tuple:
        """``(u, v, a)`` of the imposed part of the unknowns at t: `imposed` and its first and second derivatives in t
        (`_derivatives`, the same code for a structure and a reduced model)."""
        return _derivatives(self.imposed, t)

    # -- the energy ----------------------------------------------------------------------------------------------
    def balanced(self, t0, t1, y0, y1, cache=None, half=False, damping=None, *, alive) -> dict:
        """The history of the end of the step from (t0, y0) to (t1, y1) with its energy: the work of the applied
        forces Delta u . (P_n + P_n+1) / 2 (`_applied`) and the energy dissipated by the damping Delta u . C (v_n +
        v_n+1) / 2 added to those of the start of the step, the applied forces of its end kept for the next one (the
        trapezoidal rule: on a linear system at rho_inf = 1 the balance is exact, Delta (kinetic + strain) = work -
        dissipated); with ``half`` (central differences, whose damping takes v_n+1/2) the work of the damping force of
        their step, Delta u . C v_n+1/2, ``damping`` that force as the step computed it (`forces_and_damping`; Delta u
        . C Delta u / h before task P4, the same to round-off); with contact, the energy dissipated by the friction in
        the step (`_rubbed`; ``cache`` that of the step, its candidates in large sliding), and with a drive the work
        that the matter of the masters gives. ``alive`` False (a step that failed, or made from the state of a case
        that failed: their states NaN): the balance is taken at rest and is NaN (`_rested`, `_lost`; task T09.7)."""
        history = y1.history
        y0, y1, damping = _rested(alive, (y0, y1, damping))
        applied = self._applied(t1, y1.u, y1.a, y1.forces, y0.history)
        du = y1.u - y0.u
        work = jnp.vdot(du, 0.5 * (y0.history["applied"] + applied))
        if not self.damped:                 # zero, NaN in a step that is not finite (as the work)
            dissipated = 0.0 * work
        elif half:                          # a masked step (t1 = t0 under jax.vmap) is dropped by `_Balanced`
            dissipated = jnp.vdot(du, damping)
        else:
            dissipated = jnp.vdot(self._damping(du), 0.5 * (y0.v + y1.v))
        parts = [jnp.zeros_like(work), work, dissipated]
        if self.hook is not None:
            rubbed, driven = self._rubbed(t1, y0, y1, cache)
            parts += [rubbed, driven] if self._driven() else [rubbed]
        energy = y0.history["energy"] + jnp.stack(parts)
        return {**history, **_lost(alive, {"applied": applied, "energy": energy})}

    def energies(self, t, y, contact=None) -> dict:
        """The energies of the state y at t (scalars): kinetic v . M v / 2, strain W(u), with contact the elastic
        energy of its springs (``contact``, the `model.ContactState` of y, computed when None), the work of the applied
        forces, the energy dissipated by the damping and with contact by the friction since the start, with a drive
        the work of the matter of the masters since the start, and the rest, the mechanical energy of the start plus
        the works minus the dissipated and the energy of the state: the numerical dissipation of the scheme (with
        contact, also the work of a rigid master moved or turned by the path, and the energy of the springs of the pairs
        that open or close within a step)."""
        kinetic = 0.5 * jnp.vdot(y.v, self.inertia(y.v))
        strain = self._strain(y.u)
        start, work, dissipated = y.history["energy"][:3]
        out = {"kinetic": kinetic, "strain": strain}
        rest = start + work - dissipated - kinetic - strain
        if self.hook is not None:
            springs = (self.contact_state(t, y) if contact is None else contact).energy
            friction = y.history["energy"][3]
            out["contact"] = springs
            rest = rest - springs - friction
        out.update(external=work, damping=dissipated)
        if self.hook is not None:
            out["friction"] = friction
        if self._driven():
            out["drive"] = y.history["energy"][4]
            rest = rest + out["drive"]
        out["numerical"] = rest
        return out


class _StructureSystem(_Mechanical):
    """M a + F(t, u, v; h) = 0 of a `Structure` (see the module): every field [n_nodes, d].

    ``structure`` and ``params`` (the merged values that stay the same in time) are leaves; ``path`` is the `_Path`
    of the values of the path in time (None without: `_path`); ``free`` the matrices K, M, C on
    the free dofs and the solver of M (`integrators._system._MatrixSystem`: its step matrix and the cache of its
    factorization); ``correction`` a pytree callable (t, u, v) -> [n_nodes, d] or None; ``held`` the bool mask
    [n_nodes, d] of the held dofs (None: none). ``lumped`` the mass, ``damped`` whether the structure has a damping,
    ``preconditioner`` ``"factorization"``, ``"jacobi"`` or ``"multigrid"`` (``levels`` then the patterns of the
    multigrid of the step matrix, `static._hierarchy`; None otherwise), ``tol`` that of the conjugate gradients and of
    the Newton
    of a step with contact. ``hook`` the contact (`model.contact._hook`, None without contact), ``max_steps`` and
    ``contact_tol`` those of its equilibrium (`static._balanced`), ``woodbury`` whether the steps with contact take the
    exact solves on the contact dofs (`_contact_solve`: Woodbury's on the factorization, the block Jacobi with
    ``"jacobi"``), ``throw`` whether a failed equilibrium raises its message. ``room`` (central differences with a
    contact in large sliding, set by `analysis._explicit._stepping`; None otherwise) the largest Weyl's term of the
    contact springs that their step tolerates (`analysis._explicit._room`), against which the springs of the current
    pairing are checked at each step.

    **The invariants of the steps** (task P4, decision ``docs/decisions/2026-11-29-explicit-overhead.md``), computed
    once from ``params`` before the time loop by `analysis.transient._transient`: leaves of the system (the ``args`` of
    Diffrax: differentiable, never constants folded into the program, never in y nor in the solver state), None when
    they are computed at each step. ``masses`` the lumped masses [n_nodes] (`model.Structure._lumped`; None with the
    consistent mass), for `inertia`; ``damping_masses`` those of the mass term of the damping (`model.Structure.
    _damping_force`; None without damping or with the consistent mass); ``loads`` the loads f [n_nodes, d] when no
    value of the forces, pressures and gravities is on the path, and ``lifted`` the imposed displacements [n_nodes,
    d] when none of theirs is (`imposed`). XLA hoists them out of the loop on the CPU, not on the GPU (measured: 5
    scatters of the body of the loop there). `inverse_mass` keeps restrict and expand: as a masked product on every
    dof, the matrix-free Newton of Kvaerno5 (Diffrax reuses its linearized operator from a stage to the next) did not
    converge on a damped beam (``test_kvaerno_on_a_small_model_and_its_dense_limit``), its values and derivatives
    equal bit for bit (decision, "What was not kept").

    ``cells`` the cell matrices of the analysis (`model.Structure._cell_matrices`, one entry per block: K_e, the pair
    of the unit K_e and E of each cell of an isotropic block (`model.structure._Scaled`, task P12: E_c (K_e(1) u_e)),
    or None; None: the gradient of the energy everywhere), leaves computed once before the solve: the internal and
    the damping forces of every step are K_e u_e there (`model.Structure._internal_force`).
    """

    structure: Any
    params: dict
    path: Any
    free: _MatrixSystem
    correction: Any
    held: Any
    lumped: bool = eqx.field(static=True)
    damped: bool = eqx.field(static=True)
    preconditioner: str = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    hook: Any = eqx.field(static=True, default=None)
    max_steps: int = eqx.field(static=True, default=50)
    contact_tol: float = eqx.field(static=True, default=CONTACT_TOL)
    woodbury: bool = eqx.field(static=True, default=True)
    throw: bool = eqx.field(static=True, default=True)
    room: Any = None
    masses: Any = None
    damping_masses: Any = None
    loads: Any = None
    lifted: Any = None
    levels: Any = None
    cells: Any = None
    monitor: Any = eqx.field(static=True, default=None)
    run: Any = None                                   # the run of the lines (`_Balanced.step`, with a monitor only)
    # the journal (task MD7): the row of the step, (due, number, t0, start, end), and the number of steps, written in
    # the cond of the failure of the step (`_Mechanical._failure`, `_Balanced.step`)
    row: Any = None
    row_total: Any = eqx.field(static=True, default=None)

    # -- the parts of the forces ---------------------------------------------------------------------------------
    def _at(self, t) -> dict:
        """The values at t: those fixed in time with those of the path interpolated in place."""
        return self.params if self.path is None else {**self.params, **self.path.evaluate(t)}

    def _internal(self, u):
        """K u on every dof: K_e u_e of the cell matrices, or the gradient of the strain energy
        (`model.Structure._internal_force`)."""
        return self.structure._internal_force(self.params, u, self.cells)

    def _damping(self, v):
        """C v on every dof, C = sum over the cells of (alpha_c M_c + beta_c K_c), M_c the mass of the analysis
        (`model.Structure._damping_force`; zero without a damping)."""
        if not self.damped:
            return jnp.zeros_like(v)
        return self.structure._damping_force(self.params, v, lumped=self.lumped, masses=self.damping_masses,
                                             cells=self.cells, plain=self.masses)

    def _external(self, t):
        """f(t) on every dof: the forces, pressures and gravities at the values of t (``loads`` when none is on the
        path)."""
        if self.loads is not None:
            return self.loads
        return self.structure._external(self._at(t))

    def _evaluated(self, t, u, v):
        """The correction c(t, u, v), checked to be a force on every dof [n_nodes, d]."""
        c = jnp.asarray(self.correction(t, u, v))
        if c.shape != u.shape or not jnp.issubdtype(c.dtype, jnp.floating):
            raise ValueError(f"transient_analysis: the correction returns a force on every dof [n_nodes, d] = "
                             f"{list(u.shape)}, got {c.dtype} of shape {list(c.shape)}")
        return c.astype(u.dtype)

    def _applied(self, t, u, a, forces, history):
        """The forces applied at the end of a step at t: the loads f(t), the correction of the step (that of the
        history of its start) and on the held dofs the supports, M a + F there (the reactions); with linear relations,
        M a + F on the dofs of their equations too (`assembly.DofMap._related`): the forces of the relations, whose
        work is that of their second members (zero for homogeneous relations: T^T (M a + F) = 0)."""
        P = self._external(t)
        if self.correction is not None:
            P = P + history["correction"]
        held = self.held
        dofmap = self.structure.dofmap
        if dofmap._relations is not None:    # and on the dofs of the relations their forces, M a + F there
            related = dofmap._related.reshape(dofmap.n_nodes, dofmap.dofs_per_node)
            held = related if held is None else held | related
        if held is not None:
            P = P + jnp.where(held, self.inertia(a) + forces, 0.0)
        return P

    def _forces(self, t, u, v, history, state, damping=None):
        """F(t, u, v; h) given the contact ``state`` (that of the hook, None without contact); ``damping`` C v when it
        is already computed (`forces_and_damping`)."""
        F = self._internal(u) + (self._damping(v) if damping is None else damping) - self._external(t)
        if self.structure._spins:            # the Coriolis forces G v of a spin (task T06.1): no work, no damping
            F = F + self.structure._gyroscopic_force(self.params, v)
        if self.correction is not None:
            F = F - (self._evaluated(t, u, v) if history is None else history["correction"])
        if self.hook is not None:
            F = F - self.hook.forces(self.structure, self._at(t), u, state)
        return F

    # -- the contact ---------------------------------------------------------------------------------------------
    def _large(self) -> bool:
        return self.hook is not None and any(p.sliding == "large" for p in self.structure.topology.contacts)

    def _driven(self) -> bool:
        """Whether a contact has a drive (``Setup.contact(..., drive=)``): the history holds ``"contact_time"``."""
        return self.hook is not None and _contact._driving(self.structure)

    def _dragged(self, history, t) -> tuple:
        """Per contact the motion of the matter of its master [p, d] from the instant of the contact of the
        ``history`` (``"contact_time"``, the start of the step) to t, h (V_n + V(t)) / 2 (`model.contact._dragged`:
        exact on the path, linear in each of its intervals); None for a contact without a drive."""
        start = history["contact_time"]
        return _contact._dragged(self.structure, self._at(start), self._at(t), t - start)

    def _contact_of(self, history, cache, u, t=None):
        """The state of the hook at the start of a step: the floats ``history["contact"]`` with the candidates of the
        ``cache`` (searched at ``u`` when there is none: the forces of the start, a saved instant); ``()`` in the
        first-order form (``history`` None: the frictionless penalty in small sliding, which has no state). With
        ``t``, the end of the step, and a drive: its anchors moved by the matter of the masters over the step
        (`model.contact._driven`), the state of the equilibrium of the step at t."""
        if history is None:
            return ()
        candidates = cache.candidates if isinstance(cache, _Cache) and cache.searched is not None else \
            (_searched(self.structure, u) if self._large() else ())
        state = _hooked(self.structure, history["contact"], candidates)
        if t is None or not self._driven():
            return state
        return _contact._driven(self.structure, self._at(t), state, self._dragged(history, t))

    def _contact_history(self, t, u, state) -> dict:
        """The contact of the history at the end of a step at t whose equilibrium is the hook ``state`` at ``u``:
        ``"contact"`` its update (the start of the next step), ``"contact_step"`` the state itself (floats); with a
        drive, ``"contact_time"`` t (where the next step starts)."""
        end = self.hook.update(self.structure, self._at(t), u, state)
        out = {"contact": _floats(self.structure, end), "contact_step": _floats(self.structure, state)}
        if self._driven():
            out["contact_time"] = jnp.asarray(t, jnp.float64)
        return {**out, **_turned(self.structure, self._at(t))}

    def contact_start(self, t, u, start) -> dict:
        """The contact of the history of a start at t from the displacements ``u`` (`transient_analysis`): ``start``
        None (the rest of the setup: no slip, zero multipliers, in large sliding the closest points at rest), a hook
        state (that of a `StaticResult`, its last increment: its slips and multipliers), or ``"data"`` (the rest at
        ``u``: no slip, the anchors of the friction at the declared positions of the slave nodes, in large sliding the
        contact points found at u, zero multipliers)."""
        params = self._at(t)
        rest = self.hook.rest(self.structure, params)
        if start is None:
            state = rest
        elif isinstance(start, str):
            state = self._anchored(params, u, rest)
        else:
            _matched(start, rest, "transient_analysis: the contact state of the StaticResult start")
            state = start
        held = _floats(self.structure, state)
        out = {"contact": held, "contact_step": held}
        if self._driven():                  # the anchors of the start are where the matter is at t
            out["contact_time"] = jnp.asarray(t, jnp.float64)
        return {**out, **_turned(self.structure, params)}

    def _anchored(self, params, u, rest):
        """The rest of the hook at the displacements ``u``: no slip (in small sliding the anchors of the friction at
        the declared positions, as at rest), in large sliding the contact points of u (the closest points among the
        candidates searched there); zero multipliers."""
        pairs, multipliers = _contact._split(rest)
        if not any(p.sliding == "large" for p in self.structure.topology.contacts):
            return rest
        out = []
        for i, (p, g, s) in enumerate(zip(self.structure.topology.contacts, self.structure.contact_geometry, pairs)):
            if p.sliding == "large":
                candidates = _searched(self.structure, u)[i]          # not finite: searched at rest
                facet, xi, *_ = _contact._reach(p, g, u, candidates)
                s = _contact._Slide(candidates, facet, xi, s.elastic, s.slip)
            out.append(s)
        return tuple(out) if multipliers is None else _contact._Lagrange(tuple(out), multipliers)

    def contact_state(self, t, y):
        """The `model.ContactState` of the state y at t (None without contact): of its displacements and the state of
        the equilibrium of its step (``"contact_step"``; in large sliding the candidates searched at its
        displacements), as ``StaticResult.contact``."""
        if self.hook is None:
            return None
        state = self._contact_of({"contact": y.history["contact_step"]}, None, y.u)
        return _contact._state(self.structure, self._at(t), y.u, state)

    def _rubbed(self, t, y0, y1, cache):
        """The energy dissipated by the friction in the step from y0 to y1 at t, and the work of the drives: the sums
        over the pairs of |t . (s_n+1 - s_n - D)| and of t . D, t their tangential forces at the end of the step (the
        law of the equilibrium of the step), s their plastic slips (the radial return moves them along the trial
        force, against t) and D the motion of the matter of their master over the step (`_dragged`; zero without a
        drive): the slip against the matter, and what the matter gives (zero without a drive)."""
        params = self._at(t)                        # both on the matter of the masters at t: the slip of the step
        before, after = (_plastic(self.structure, params, y.history["contact"]) for y in (y0, y1))
        if all(s is None for s in after):
            return jnp.zeros(()), jnp.zeros(())
        dragged = self._dragged(y0.history, t) if self._driven() else (None,) * len(after)
        state = self._contact_of({"contact": y1.history["contact_step"]}, cache, y1.u)
        pairs, multipliers = _contact._split(state)
        motion, (shares, _) = _contact._kinematics(self.structure, params, y1.u, pairs, multipliers=multipliers)
        return _rubbing(_contact._laws(self.structure, params, motion, shares, multipliers), before, after, dragged)

    def _check(self, params, u, state, ok):
        """``u``, raising at run time where a pair of a contact in large sliding is stranded on an edge of its master
        facet (`model.contact._stranded`) after a step that succeeded on the state of its case (``ok``: its loads and
        state finite and its equilibrium found). A step whose loads or state are not finite (a case that failed, with
        ``throw=False``, in a lane of ``jax.vmap``) solves the rest on a zeroed state, every candidate the facet 0,
        where a slave near it would be stranded on its edge: it is not checked (task T09.6)."""
        pairs = _contact._split(state)[0]
        _, (_, slid) = _contact._kinematics(self.structure, params, u, pairs)
        for p, s, moved in zip(self.structure.topology.contacts, pairs, slid):
            if moved is not None:
                u = eqx.error_if(u, ok & jnp.any(_contact._stranded(p, s.candidates, moved)),
                                 _STRANDED.format(p.contact))
        return u

    def _woodbury(self) -> bool:
        """Whether the steps keep Woodbury's columns Z = S^-1 E in the cache (`static._contact_path`: every hook but the
        Lagrange multipliers, on the factorization, E within `static.WOODBURY_DOFS` and Z within
        `static.WOODBURY_BYTES`), for the exact solves of their equilibria (`_contact_solve`)."""
        return self.hook is not None and self.woodbury and \
            _contact_path(self.structure, self.preconditioner)[0] == "woodbury"

    def _preconditioned(self, coefficients, cache):
        """r -> P r for the equilibrium of a step with contact (`static._balanced`), P close to (K + A)^-1 = c_u S^-1
        (S the step matrix): c_u S^-1 by its factorization, c_u times its inverse diagonal with ``"jacobi"``, c_u times
        the V-cycle of its multigrid with ``"multigrid"``; None for the Lagrange multipliers (their bordered system is
        factorized). Without gradient: the cache is in the carry of Diffrax's loop, where its tangents are not symbolic
        zeros (optimistix's implicit derivative refuses a linear solver with a tangent)."""
        if self.hook.bordered is not None:
            return None
        c_u, cache = jax.lax.stop_gradient((coefficients[2], cache))
        if self.preconditioner == "jacobi":
            inverse = cache.step[1]
            return lambda r: c_u * (inverse * r)
        if self.preconditioner == "multigrid":
            S = jax.lax.stop_gradient(self.free._step_matrix(coefficients))
            values = cache.step[1]
            return lambda r: c_u * _multigrid.cycle(self.levels, values, S, r)
        factors = cache.step[1]
        return lambda r: c_u * factors.solve(r)

    def _contact_solve(self, coefficients, cache) -> _ContactDofs | None:
        """The exact solves on the contact dofs of the equilibrium of a step (`static._ContactSolve`): Woodbury's with
        the columns Z = (S / c_u)^-1 E = c_u S^-1 E of the cache (`_woodbury`: B = K + A = S / c_u), the block Jacobi
        with ``"jacobi"`` (`static._contact_path`), None otherwise (the solves of `_preconditioned` alone). Measured on
        the oracle's block sliding at mu 0.3 (135 times the explicit step; decision
        ``docs/decisions/2026-11-29-contact-linear-solve.md``): the host solves per step from 185 to about 6."""
        if self.hook.bordered is not None or not self.woodbury:
            return None
        path = _contact_path(self.structure, self.preconditioner)[0]
        if path == "block":
            return _ContactDofs(_contact_dofs(self.structure))
        if path != "woodbury" or cache.woodbury is None:
            return None
        c_u, Z = jax.lax.stop_gradient((coefficients[2], cache.woodbury))
        return _ContactDofs(_contact_dofs(self.structure), c_u * Z)

    # -- the protocol --------------------------------------------------------------------------------------------
    def inertia(self, a):
        return self.structure._inertia(self.params, a, lumped=self.lumped, masses=self.masses)

    def inverse_mass(self, r):
        dofmap = self.structure.dofmap
        return dofmap.expand(self.free.inverse_mass(dofmap._project(r)))          # T M_q^-1 T^T r

    def imposed(self, t):
        if self.lifted is not None:
            return self.lifted
        return self.structure._lifting(self._at(t))

    def _supports(self) -> tuple:
        topology = self.structure.topology
        return tuple(key for key, _ in topology.lifting) + \
            tuple(key for key, _ in topology.relation_values if key is not None)

    def constrained(self, x):
        """The part of ``x`` that the displacements and the relations impose: x - T x_q (``x`` on the held dofs, x_S -
        T_S x_f on the slaves of the relations, zero on the free dofs)."""
        dofmap = self.structure.dofmap
        if dofmap._relations is None:
            return jnp.where(self.held, x, 0.0)
        return x - dofmap.expand(dofmap.restrict(x))

    def forces(self, t, u, v, history, cache):
        state = None if self.hook is None else self._contact_of(history, cache, u, t)
        return self._forces(t, u, v, history, state)

    def forces_and_damping(self, t, u, v, history, cache):
        """The forces and their damping C v (None without a damping): the work of the damping of central
        differences in `balanced`."""
        state = None if self.hook is None else self._contact_of(history, cache, u, t)
        damping = self._damping(v) if self.damped else None
        return self._forces(t, u, v, history, state, damping), damping

    def update(self, start, end, history, cache):
        out = history
        if self.hook is not None:
            t, u, _ = end
            out = {**out, **self._contact_history(t, u, self._contact_of(history, cache, u, t))}
        if self.correction is None:
            return out
        return {**out, "correction": self._evaluated(*end)}

    def _step_cache(self, t, coefficients, u, history, cache):
        """The cache of the step matrix without contact (I1): the factorization, the inverse diagonal, or the values
        of the multigrid (`linalg._multigrid.built`: a host callback, made again when the step changes, `_stale`: one
        decision for the cases of a ``jax.vmap``, so that the callback runs once per step size, not at every step)."""
        if self.preconditioner == "factorization":
            return self.free.prepare(t, coefficients, u, history, cache)
        c = jnp.stack([jnp.asarray(x, jnp.float64) for x in coefficients])

        def diagonal(c):
            return c, jax.lax.stop_gradient(1.0 / self.free._step_matrix(c).diagonal())

        def multigrid(c):
            S = jax.lax.stop_gradient(self.free._step_matrix(c))
            return c, _multigrid.built(self.levels, S, _MULTIGRID_NOT_DEFINITE)

        if cache is None:
            empty = _multigrid.placeholder(self.levels) if self.preconditioner == "multigrid" else \
                jnp.zeros(self.structure.dofmap.n_free)
            return jnp.full(3, jnp.nan), empty
        made = multigrid if self.preconditioner == "multigrid" else diagonal
        return jax.lax.cond(_stale(c, cache[0]), made, lambda c: cache, c)

    def prepare(self, t, coefficients, u, history, cache):
        if self.hook is None:
            return None if coefficients is None else self._step_cache(t, coefficients, u, history, cache)
        old = cache if isinstance(cache, _Cache) else None
        step = woodbury = None
        if coefficients is not None:
            step = self._step_cache(t, coefficients, u, history, None if old is None else old.step)
            if self._woodbury():
                E = _contact_dofs(self.structure)
                shape = (self.structure.dofmap.n_free, E.size)

                def columns(_):                     # the unit columns E built where they are solved only
                    units = jnp.zeros(shape).at[E, jnp.arange(E.size)].set(1.0)
                    return jax.lax.stop_gradient(step[1].solve(units))

                if old is None:                     # a placeholder: the first step factorizes
                    woodbury = jnp.zeros(shape)
                else:
                    c = jnp.stack([jnp.asarray(x, jnp.float64) for x in coefficients])
                    woodbury = jax.lax.cond(_stale(c, old.step[0]), columns, lambda _: old.woodbury, None)
        candidates, searched = (), None
        if self._large():
            u = jax.lax.stop_gradient(u)
            if old is None:
                candidates, searched = _searched(self.structure, u), u
            else:                           # implicit: every step whose u changed; explicit: the margin
                moved = jnp.any(u != old.searched) if coefficients is not None else \
                    self._drifted(u, history, old.searched)
                if coefficients is None and self.room is not None:
                    u = self._within_room(t, u, history)
                candidates, searched = jax.lax.cond(eqxi.unvmap_any(moved),
                                                    lambda u: (_searched(self.structure, u), u),
                                                    lambda u: (old.candidates, old.searched), u)
        return _Cache(step, woodbury, candidates, searched)

    def _drifted(self, u, history, searched):
        """Whether a slave node or point of a contact in large sliding may have moved relative to a node of the master
        since the search at the displacements ``searched`` by more than `MARGIN` times the margin of that search: its
        motion relative to the master at its contact point of the ``history`` (the start of the step) plus twice the
        spread of the motion of the master nodes (`model.contact._drift`, `model.contact._margin`): the margin search
        of the explicit (central differences), one search every few hundred steps where the steps are small (a step
        moves a node by less than the size of a cell; a case that failed, its u NaN, searches no more)."""
        change = u - searched
        pairs = _contact._split(history["contact"])[0]
        far = jnp.zeros((), bool)
        for p, g, held in zip(self.structure.topology.contacts, self.structure.contact_geometry, pairs):
            if p.sliding == "large":
                facet = jnp.round(held.facet).astype(jnp.int32)
                reach = MARGIN * _contact._margin(p, g, searched)
                far = far | jnp.any(_contact._drift(p, g, change, facet, held.xi) > reach)
        return far

    def _within_room(self, t, u, history):
        """``u``, raising at run time where the springs of the contacts at their current pairing (in large sliding the
        master facets of the contact points of the ``history``) exceed the ``room`` that the step of central
        differences leaves them (`analysis._explicit._room`): the stable step took the pairing of the build, and a
        slave that slides onto master nodes of smaller masses stiffens its springs over the masses (whatever
        ``throw``, a limit of the step). A case that failed (``throw=False``: its displacements not finite) is not
        checked: in its lane of ``jax.vmap`` the history that its last step left is no pairing of the case (its
        contact points at the centres of their facets; in the slider of the tests a term of 2.5e12 against a room of
        1.9e12), which raised for the whole batch (task T09.6)."""
        live = jnp.all(jnp.isfinite(u))
        pairs = _contact._split(history["contact"])[0]
        pairing = []
        for p, held in zip(self.structure.topology.contacts, pairs):
            if p.sliding != "large":
                pairing.append(None)
                continue
            facet = jnp.round(held.facet).astype(jnp.int32)
            pairing.append((jnp.asarray(p.surface)[facet], p.surface_ref.shape_functions(held.xi)))
        term = _contact._springs_term(self.structure, self._at(t), tuple(pairing))
        names = [p.contact for p in self.structure.topology.contacts if p.sliding == "large"]
        return eqx.error_if(u, live & (term > self.room), _SLID.format(names))

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        if self.hook is not None:
            return self._contact_step(start, t, coefficients, predicted, b, history, cache)
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        dofmap = self.structure.dofmap
        if dofmap._relations is not None:    # the imposed part of the step: on the slaves, the defect of the relations
            du = dofmap.expand(dofmap.restrict(u_hat)) + self.imposed(t) - u_hat
        elif self.held is None:
            du = jnp.zeros_like(u_hat)
        else:
            du = jnp.where(self.held, self.imposed(t) - u_hat, 0.0)
        r = c_a * self.inertia(du) + c_u * self.forces(t, u_hat + du, v_hat + (c_v / c_u) * du, history, cache) + b
        rhs = -dofmap._project(r)
        finite = jnp.all(jnp.isfinite(rhs))
        rhs = jnp.where(finite, rhs, 0.0)                   # a step that is not finite fails, it solves nothing
        S = self.free._step_matrix(coefficients)
        if self.preconditioner == "factorization":
            du_f = _solve_step(cache, S, rhs)
        elif self.preconditioner == "multigrid":
            du_f = _conjugate_gradient(S, Partial(_multigrid.cycle, self.levels, cache[1], S), rhs, self.tol,
                                       "of a time step (preconditioner='multigrid')")
        else:                                # with a spin, S is not symmetric (C + G): BiCGStab (task T06.1)
            du_f = _conjugate_gradient(S, Partial(_diagonal, cache[1]), rhs, self.tol,
                                       "of a time step (preconditioner='jacobi')", symmetric=not self.structure._spins)
        du = du + dofmap.expand(jnp.where(finite, du_f, jnp.nan))
        return self._linear_end(start, t, coefficients, predicted, du, finite, history, cache)

    def _contact_step(self, start, t, coefficients, predicted, b, history, cache):
        """The implicit step with contact: the equilibrium of the statics (`static._balanced`) with the affine term
        A = (c_a M + c_v C) / c_u (see the module), from the prediction u^, then the forces of its end with the state
        of its equilibrium and the history of its end."""
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        structure, dofmap = self.structure, self.structure.dofmap
        params = self._at(t)
        lifted = self.imposed(t) if self.held is not None or dofmap._relations is not None else jnp.zeros_like(u_hat)

        def affine(x):                                       # (c_a M + c_v C) x / c_u on every dof
            return (c_a * self.inertia(x) + c_v * self._damping(x)) / c_u

        loads = self._external(t)
        if self.correction is not None:
            loads = loads + history["correction"]
        b_f = dofmap._project(self._internal(lifted) + affine(lifted - u_hat) + self._damping(v_hat) - loads +
                              b / c_u)
        M, C = self.free.M, self.free.C
        values = c_a * M.values if C is None else c_a * M.values + c_v * C.values
        A = M.with_values(values / c_u)
        state = self._contact_of(history, cache, u_hat, t)
        # a step that is not finite (a case that failed, with throw=False; a load NaN) fails, and its equilibrium is
        # that of the rest: lineax raises on a NaN, in the derivatives of jax.jacfwd too (doe.run); its zeroed state
        # (in large sliding every candidate the facet 0) is not one of the case: the checks of the edges of large
        # sliding do not look at it (``live``, `_check`; task T09.6); the predicted velocity zeroed too, which a
        # correction c(t, u, v) of the end of the step takes: no NaN derivative in jax.grad (task T09.7)
        finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(x))
                                    for x in jax.tree.leaves((b_f, u_hat, v_hat, lifted, state))]))
        b_f, u_hat, v_hat, lifted, state = _rested(finite, (b_f, u_hat, v_hat, lifted, state))
        previous = jax.lax.stop_gradient(dofmap.restrict(u_hat))       # a start: the root does not depend on it
        # the trial of the stuck pairs from the prediction (friction), but in large sliding the tangent there; in
        # large sliding the check of the edges inside the updates of the multipliers ("augmented") says the message of
        # a time step (task T09.7)
        hook = self.hook._replace(trial=None) if self._large() else self.hook
        if self._large() and hook.check is not None:
            hook = hook._replace(check=_stranded_in_a_step)
        live = finite if self._large() else None        # small sliding: no check of the edges (task T09.7)
        K = self.free.K
        K_sg = jax.lax.stop_gradient(K)
        precondition = self._preconditioned(coefficients, cache)
        u_f, solved = _balanced(structure, params, K, b_f, lifted, (previous, state, jnp.zeros(())),
                                precondition=precondition, absolute=K_sg.with_values(jnp.abs(K_sg.values)),
                                hook=hook, tol=self.tol, max_steps=self.max_steps, contact_tol=self.contact_tol,
                                backend=self.free.backend, affine=_Affine(A, jnp.zeros(dofmap.n_free)),
                                contact_dofs=self._contact_solve(coefficients, cache), cells=self.cells, live=live)
        status = solved.status
        u = dofmap.expand(u_f) + lifted
        equilibrium = solved.state
        if self._large():                   # the case of a step that succeeded on its own state, not on the rest
            u = self._check(params, u, equilibrium, finite & (status == 0))
        du = u - u_hat
        v = v_hat + (c_v / c_u) * du
        forces = self._forces(t, u, v, history, equilibrium)
        end = {**history, **self._contact_history(t, u, equilibrium)}
        if self.correction is not None:
            end["correction"] = self._evaluated(t, u, v)
        ok = finite & (status == 0) & jnp.all(jnp.isfinite(forces))
        if self.correction is not None:
            ok = ok & jnp.all(jnp.isfinite(end["correction"]))
        status = jnp.where((status == 0) & ~ok, _FAILURES.index("not finite"), status)
        messages = _step_messages(self.max_steps, self.contact_tol, self.hook.energy is None)
        if self.monitor is not None:            # the line of a failed step, then its error (task MD4)
            du = self._reported(du, status, lambda d: self._failure(
                t, status, solved.iterations, lambda: c_a * self.inertia(du) + c_u * forces + b,
                lambda: _contact._state(structure, params, u, equilibrium), d),
                lambda d: eqx.branched_error_if(d, status != 0, status, messages))
        elif self.throw:
            du = eqx.branched_error_if(du, status != 0, status, messages)
        result = dfx.RESULTS.successful
        for index, name in enumerate(_FAILURES[1:], 1):
            result = dfx.RESULTS.where(status == index, getattr(dfx.RESULTS, _RESULTS[name]), result)
        du, forces = (jnp.where(ok, x, jnp.nan) for x in (du, forces))      # a failed step: its state NaN
        return StepSolution(du, forces, end, solved.iterations, result, reach=solved.reach)

    def contact_energy(self, t, u, history):
        """The elastic energy of the contact springs at t (`model.ContactState.energy`) of the displacements ``u`` and
        the state of the equilibrium of the history; 0 without contact."""
        if self.hook is None:
            return jnp.zeros(())
        state = self._contact_of({"contact": history["contact_step"]}, None, u)
        return _contact._state(self.structure, self._at(t), u, state).energy

    def _strain(self, u):
        return self.structure._energy(self.params, u)

    def _unbalanced(self, r):
        return self.structure.dofmap._project(r)              # the slaves of the relations give theirs to their masters

    def _says_failures(self) -> bool:
        return self.hook is not None

    def reactions(self, y):
        """The forces of the supports on the prescribed dofs [n_nodes, d], M a + F there plus, with linear relations,
        the forces that their slaves bring them (`model.Structure._reactions`, the supports in a frame included); zero
        elsewhere."""
        return self.structure._reactions(self.inertia(y.a) + y.forces)


#: The rows of the journal over a transient analysis (task MD7): one where the time crosses each 1 / ROWS of its span,
#: and the first step.
ROWS = 100


class _Balanced(dfx.AbstractSolver):
    """A structural scheme of `integrators._schemes` (``scheme``) whose steps also carry the energy balance of the
    structure (`_StructureSystem.balanced`, in the history of y), from the states at both ends of each step: the
    scheme makes the step, this solver adds its work and its dissipated energy (central differences: the work of
    the damping force of their step, on v_n+1/2). A masked step (t1 = t0 under ``jax.vmap``) keeps the history of its
    start, as the scheme keeps its state.

    ``monitor`` (task MD4): the lines of ``dj.log(every=)`` (`analysis._monitor`), None: none, the steps of before.
    With it the solver state of the scheme gains, at its end, the number of the run (`_monitor.opened`, once per
    execution, in `init`) and the steps of the start (``y0.counts``: a restart numbers its steps from 1), and each
    step asks for its line (`_told`). With the journal (task MD7), ``span`` the first and the last instants of the
    analysis and ``total`` its number of steps (None when its solver chooses them): a row where the time crosses a
    hundredth of the span."""

    scheme: dfx.AbstractSolver
    monitor: Any = eqx.field(static=True, default=None)
    span: Any = None
    total: Any = eqx.field(static=True, default=None)
    term_structure: ClassVar = dfx.AbstractTerm
    interpolation_cls: ClassVar = _StepEnds

    def order(self, terms):
        return self.scheme.order(terms)

    def init(self, terms, t0, t1, y0, args):
        state = self.scheme.init(terms, t0, t1, y0, args)
        if self.monitor is None:
            return state
        return (*state, _monitor.opened(), jax.lax.stop_gradient(y0.counts[1]))

    def func(self, terms, t0, y0, args):
        return self.scheme.func(terms, t0, y0, args)

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        if self.monitor is None:
            return self._made(terms, t0, t1, y0, args, solver_state, made_jump)
        (*solver_state, run, before) = solver_state
        if hasattr(args, "run"):                # the failures that its steps write: once per case in the run
            args = dataclasses.replace(args, run=run)
        # an implicit step whose Newton writes its failure (central differences solve nothing: their row here)
        merged = _monitor.journal(self.monitor) and isinstance(self.scheme, GeneralizedAlpha) and \
            args._says_failures()
        if merged:      # the journal: the row written by the step, in the cond of its failure (`_failure`, MD7)
            number = jnp.round(y0.counts[1] - before).astype(jnp.int32) + 1
            args = dataclasses.replace(args, row=(self._due(t0, t1, number), number, t0, *self.span),
                                       row_total=self.total)
        y1, error, dense, solver_state, result = self._made(terms, t0, t1, y0, args, tuple(solver_state), made_jump)
        if not merged:
            y1 = self._told(t0, t1, y0, y1, args, result, run, before)
        return y1, error, dict(y0=y0, y1=y1), (*solver_state, run, before), result

    def _due(self, t0, t1, number):
        """Whether the step ``number`` from t0 to t1 has its row in the journal (task MD7): the first one, and one where
        the time crosses a hundredth (`ROWS`) of the span."""
        start, end = self.span
        width = jnp.where(end > start, end - start, 1.0)
        return (number == 1) | (jnp.floor(ROWS * (t1 - start) / width) > jnp.floor(ROWS * (t0 - start) / width))

    def _told(self, t0, t1, y0, y1, system, result, run, before):
        """y1 after the line of the step from (t0, y0) to (t1, y1) (`_monitor.told`; its counts bit for bit, the
        token folded in): its number (from 1 in the analysis), t1, its Newton steps and the residual of its equation
        on the free unknowns (generalized-alpha: (1 - alpha_m) M a_n+1 + alpha_m M a_n + (1 - alpha_f) F_n+1 +
        alpha_f F_n, `_Mechanical._unbalanced`; central differences solve nothing, neither), the `model.ContactState`
        of its state (`contact_state`, that of the result) and its energies (`energies`, those of the result). A failed
        step is written here unless its system says it itself, with the residuals of its last Newton iterate
        (`_Mechanical._says_failures`): then its line is not written here (its state is NaN)."""
        monitor, show = self.monitor, self.monitor.show
        live = t1 > t0
        implicit = isinstance(self.scheme, GeneralizedAlpha)
        if system._says_failures():         # written by the step, with its last iterate: not again here, NaN
            failed, live = None, live & (result == dfx.RESULTS.successful)
        else:
            failed = live & (result != dfx.RESULTS.successful)

        def columns():
            out = [("t", t1)]
            if "iterations" in show and implicit:
                out.append(("newton", y1.counts[0] - y0.counts[0]))
            if "residual" in show and implicit:
                alpha_m, alpha_f, _, _ = _coefficients(self.scheme.rho_inf)      # one product by M (a dense M_r)
                r = system.inertia((1.0 - alpha_m) * y1.a + alpha_m * y0.a) + (1.0 - alpha_f) * y1.forces + \
                    alpha_f * y0.forces
                out.append(("residual", _monitor.residual(system._unbalanced(r))))
            contact = None
            if system.hook is not None and ("contact" in show or "energy" in show):
                contact = system.contact_state(t1, y1)
            if "contact" in show and contact is not None:
                out += _monitor.contact_columns(contact)
            if "energy" in show:
                energy = system.energies(t1, y1, contact)
                out += [(name, energy[key]) for name, key in (("kinetic", "kinetic"), ("strain", "strain"),
                                                              ("springs", "contact"), ("numerical", "numerical"))
                        if key in energy]
            return out

        number = jnp.round(y1.counts[1] - before).astype(jnp.int32)
        if _monitor.journal(monitor):       # a row where the time crosses a hundredth of the span (task MD7)
            start, end = self.span
            due = self._due(t0, t1, number)

            # no column of iterations: a step written here solves once (a linear system: a structure, a reduced or
            # a matrix model without contact; the steps of a Newton write their rows in `_failure`) or nothing
            def rows():
                return [("t", t1), ("dt", t1 - t0), ("start", start), ("end", end)]

            token = _monitor.told(monitor, "transient analysis", number, rows, total=self.total, failed=failed,
                                  live=live, run=run, due=due, limit=system._newton_limit())
        else:
            token = _monitor.told(monitor, "transient analysis", number, columns, failed=failed, live=live, run=run)
        return y1._replace(counts=jnp.where(token == 0, y1.counts, jnp.nan))

    def _made(self, terms, t0, t1, y0, args, solver_state, made_jump):
        """The step of the scheme and its energy balance (`step` without its line)."""
        half = isinstance(self.scheme, CentralDifference)
        if half:                            # with the damping force of the step, for its work
            y1, error, _, solver_state, result, damping = self.scheme._advance(t0, t1, y0, args, solver_state)
        else:
            y1, error, _, solver_state, result = self.scheme.step(terms, t0, t1, y0, args, solver_state, made_jump)
            damping = None
        alive = result == dfx.RESULTS.successful          # a failed step, or one from a failed state: NaN (T09.7)
        history = _guarded(t1 > t0, args.balanced(t0, t1, y0, y1, solver_state[0], half, damping, alive=alive),
                           y0.history)
        y1 = y1._replace(history=history)
        return y1, error, dict(y0=y0, y1=y1), solver_state, result
