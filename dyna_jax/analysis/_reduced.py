"""The analyses of a `reduction.ReducedModel` (`reduction.reduce(basis, structure)`): dense, in JAX alone, on the
reduced coordinates q.

**The equilibrium** (`_newton`, `_implicit`). The static (step R1 of the plan ``docs/plans/2026-11-27-pin-disc.md``)
and every implicit step of the transient (step R2) solve one equation on the coordinates x [m],

    R(x) = S (x - x_0) + g - c W^T F(W x + r_0) = 0

W = G B [n_pairs d, m] the rows of the pairs on the coordinates (``ReducedModel._rows``), F the law of the pairs
(`model.contact._pair_law`: the penalty, Coulomb's friction, the steady sliding of a drive, the multipliers of the
augmented Lagrangian; the live values of the contacts) at their relative motions r = W x + r_0, r_0 the motion of the
pairs by the imposed displacements (G L v). In statics S = K_r (I for a basis orthonormal in K), x_0 = 0, g = -B^T
f(v) (the loads of the live load values, B^T K L of the imposed displacements in them, `ReducedModel._load`), c = 1; in
a step of generalized-alpha S = c_a M_r + c_v C_r + c_u K_r, x_0 the prediction of the
scheme, g the rest of its step equation and c = c_u (`_ReducedSystem.step_solver`). Its Jacobian is J = S - c W^T
blockdiag(D) W, D [n_pairs, d, d] the tangent of the law of each pair (`model.contact._pair_tangent`).

**The Newton steps are those of the equation on the rows of the pairs** (`_newton`): with x_lin = x_0 - S^-1 g, r_lin =
W x_lin + r_0, Z = S^-1 W^T and Y = W Z, the root is x = x_lin + c Z F(r), r [n_pairs d] the root of Phi(r) = r - r_lin
- c Y F(r), whose Jacobian is I - c Y D: Woodbury on the rows of the pairs, each step two products of the size of the
rows whatever m, the residual of the equation on x checked exactly (R = c W^T (F(r) - F(r - Phi))). S^-1, Z and Y are
made once per analysis (`_Linear`: S is the same at every step, of one size, `_UNEVEN`; once per increment in statics,
nothing for S = I), the tangent inverted once per factorization (`_Tangent`; by Woodbury on the pairs whose tangent is
not zero, an open pair has none: `_inverted`, decision ``docs/decisions/2026-12-03-reduced-step.md``): **explicit
inverses**, so that a solve is a product (on the CPU one triangular solve of a vector by JAX's LAPACK costs about ten
products; measured on the pin-disc, 5 to 14 ms against 0.6 ms at n = 1323), as fast on the GPU, pure JAX without a host
callback; the derivative takes J^-1 by Woodbury and the push-through identity, S^-1 y + c Z D (I - c Y D)^-1 Z^T y, its
transpose with the same inverse.

The Newton (``lax.while_loop``) starts in statics from the trial of the full analysis (the pairs closed or touching
taken stuck, or steadily sliding with a drive: `TRIAL_PASSES` exact solves), in a time step from the prediction of the
scheme or from the equilibrium of the previous step, the one where 1/2 |Phi|^2 is the smaller (`_newton`, decision
``docs/decisions/2026-12-02-reduced-transient-start.md``): the prediction where omega h is small (its error is of the
order of (omega h)^2: one or two steps; the squeal of the pin-disc, omega h = 0.017), the previous equilibrium where
the motion is quasi-static (omega h large: the prediction extrapolates the velocity of the step before, the slips of
the pairs with it, where the previous equilibrium keeps them stuck); its first `WHOLE_STEPS` steps are whole, then
halved until 1/2 |Phi|^2 decreases (Armijo, `SLOPE`), until |R| <= tol times the largest of |g|, |c x| and |c W^T F|
at the start (max norms). **The tangent kept** (the transient, `REUSE`): the inverse of the tangent of a step is carried
to the next one (`StepSolution.cache`), and its Newton steps first take it as it is (chord steps, read without a copy)
while the statuses of the pairs (open, stuck, sliding) are those it was made with and each step divides the residual by
at least 1 / `CHORD`; where the statuses of at most `CHANGED` pairs change, it is updated by a low-rank correction
(`_updated`: Woodbury again, on the columns of those pairs), else inverted again (and after `REFRESH` updates, and
when a chord step does not contract): the same root, to the same tolerance. The root is differentiated by the
implicit function theorem (`_implicit`, a ``jax.custom_jvp``): its tangent solves J dx = -dR with the inverse of the
exact tangent at the root (``jax.lax.custom_linear_solve``, the transposed solve in reverse mode), to any order, under
``jax.vmap``. With a contact of method ``"augmented"``, each equilibrium is the inner equation of the fixed point of its
multipliers (`analysis.static._multiplied`, the outer loop of the full analysis), their image the multipliers of the
law at its root.

**K_r not the identity** (`reduction.reduce`: a basis orthonormal in M, not orthonormalized, or holding the
constraint modes of a support driven by a force, rigid motions of no stiffness: decision
``docs/decisions/2026-12-03-reduction-basis.md``): the static solves the same equation with the shift S + c W^T P W
and the law F + P (r - anchor) (`_shifted`, P the stiffnesses of the pairs): the same Newton steps, S invertible as long
as one pair is closed or touching at its start where K_r is singular; the transient takes S = c_a M_r + c_v C_r + c_u
K_r, definite with the mass.

``static_analysis(reduced, values, path)``: the result is a `StaticResult` whose fields are at the kept nodes
(``reduced.nodes``), its ``values`` those of the build (``reduced.values``) with those given in place:
``displacement`` [n_kept, d] (B q on their free dofs, the imposed values on their prescribed ones), ``reactions`` None
(the rows of K at the supports are not kept), ``contact`` the `model.ContactState` of the pairs, its ``force``
[n_kept, d] the nodal forces G^T F at the kept nodes (they hold the support of the contacts), ``state`` a
`_ReducedState`: the reduced coordinates q and the state of the contact at the end of the increment (the start of the
next one, and of a transient analysis).

**The transient** (`_ReducedSystem`, the protocol `integrators.SecondOrderSystem`): its unknowns are
the coordinates q [m] and the values of the imposed displacements v [n_lifts] (held: their motion is the path's), u =
sum_j v_j L_j + B q, so that every matrix is that of the reduced model with the blocks of the liftings,

    M_e = [[M_r, B^T M L], [L^T M B, L^T M L]],   K_e = [[I, B^T K L], [L^T K B, L^T K L]],   C_e likewise,

the forces F = K_e u + C_e v - [B^T f(t); 0] - [W^T; (G L)^T] F_c (the loads on the prescribed dofs left out of the
rows of the supports: they cancel in their reactions, whose work the energy balance counts), and the inertia M_e a.
Generalized-alpha and central differences take it as they take a structure (`integrators._schemes`), Diffrax keeping
the time loop, the saves and the adjoints; what does not change in time is computed once per analysis (`_operators`:
the blocks, the motions of the pairs by unit liftings, the stiffnesses of the pairs, the Cholesky factor of M_r).

**The solvers of Diffrax** (``"Tsit5"``, ``"Kvaerno5"``...: task TR2, decision
``docs/decisions/2026-12-04-reduced-adaptive.md``) take its first-order form, that of a structure
(`analysis._explicit._FirstOrder`, `_FreeNorm`, `_Counted`, `_stepping`): y = (u, v, the energy, the counts) on its
unknowns, a_q = M_r^-1 (-F_q - B^T M L a_l) with a support moving as a function of time (`inertia`, `inverse_mass`),
the error of the steps on q and q' (rms, in their units). What it reads of this system: ``correction`` None, the
contact without a state (`_contact_of` of None: the frictionless penalty in small sliding, the only contact that it
takes), and its coordinates ``m`` for the norm.
"""
from __future__ import annotations

import logging
import math
from functools import partial
from typing import Any, ClassVar, NamedTuple

import diffrax as dfx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from dyna_jax import _messages as _say
from dyna_jax.analysis import _monitor, static as _static_module
from dyna_jax.analysis._transient_system import _floats, _hooked, _Mechanical, _path, _plastic, _rubbing, _turned
from dyna_jax.analysis.static import SLOPE, TRIAL_PASSES, WHOLE_STEPS, StaticResult
from dyna_jax.integrators._schemes import _coefficients
from dyna_jax.integrators._system import SAME_STEP, StepSolution
from dyna_jax.linalg import _devices
from dyna_jax.model import contact as _contact
from dyna_jax.model.structure import Structure

_log = logging.getLogger("dyna_jax.analysis.static")

#: The halvings of a step of the backtracking before it is taken as it is (its merit not decreased).
HALVINGS = 30
#: A Newton step on a kept tangent (a chord step, `REUSE`) is taken when it divides the residual by at least 1 /
#: CHORD (its merit by 1 / CHORD^2); otherwise the tangent is factorized again at that point (an exact step).
CHORD = 0.5
#: Whether the Newton steps of the transient keep the inverse of the tangent of a step for the next ones while the
#: statuses of the pairs do not change and the chord steps contract (`CHORD`), updating it by a low-rank correction
#: where a few statuses change (`CHANGED`, `_updated`): the same root to the same tolerance, an inversion or an update
#: when the statuses change instead of an inversion per Newton step (measured on the pin-disc: decision, step R2).
REUSE = True
#: The most pairs whose status changes that a low-rank update of the kept tangent takes (`_updated`); beyond, the
#: tangent is inverted again.
CHANGED = 16
#: The low-rank updates of a kept tangent before it is inverted again (their round-off bounded).
REFRESH = 50
#: The capacities of the inversion of a tangent on the pairs whose tangent is not zero (`_inverted`), as shares of
#: the pairs: the smallest that holds them is taken, the whole tangent inverted beyond the largest.
SHARES = (0.125, 0.25, 0.5)
#: In a time step, the resistance of the pairs of a contact of method ``"augmented"`` to a change of their gaps, over
#: that of each pair alone: they push together on the body between them (`_step_penalty`; on the pressed block of the
#: tests the largest eigenvalue of (W S^-1 W^T)^-1 is 1.6 to 2.9 times it, from 10 ns to 0.1 ms).
COUPLED = 3.0
#: The statuses of the equilibrium of a reduced model (`_newton`, `_multiplied_equilibrium`): 0 when it succeeded,
#: else its failure.
_FAILURES = ("successful", "Newton", "not finite", "search", "multipliers", "solver")
#: The status of Diffrax of each failure of the equilibrium of a time step, with ``throw=False``.
_RESULTS = {"Newton": "nonlinear_max_steps_reached", "not finite": "nonfinite", "search": "nonlinear_divergence",
            "multipliers": "nonlinear_max_steps_reached", "solver": "internal_error"}


class _ReducedState(NamedTuple):
    """The state at the end of an increment of the static analysis of a reduced model (``StaticResult.state``): the
    reduced coordinates ``coordinates`` [m] (u_f = B q) and the state of the contact ``contact`` (per contact the
    plastic slips of its pairs [p, d], with the multipliers of the method ``"augmented"`` a `model.contact._Lagrange`;
    the start of the next increment and of a transient analysis; None without contact)."""

    coordinates: jax.Array
    contact: Any


# ------------------------------------------------------------------------------------------- the equilibrium
class _Config(NamedTuple):
    """The static part of an equilibrium (hashable): the topology of the structure (the law of the pairs), the
    tolerance and the most Newton steps, ``steady`` (the static with a drive), ``reuse`` (the tangent kept, `REUSE`)
    and ``trial`` (the predictor of the statics, `TRIAL_PASSES`)."""

    topology: Any
    tol: float
    max_steps: int
    steady: bool
    reuse: bool = False
    trial: bool = True


class _Equation(NamedTuple):
    """R(x) = S (x - x0) + g - c W^T F(W x + r0) (the module): ``W`` [n_pairs d, m], ``S`` [m, m] (None: I), ``x0``
    and ``g`` [m], ``c`` (), ``r0`` [n_pairs, d], the values ``params``, the state of the contact at the start
    ``state``, the contact ``geometry`` of the structure and the stiffnesses of the pairs ``k`` (per contact [p],
    `model.contact._stiffnesses`): every field differentiable (the root, `_implicit`). ``shift`` (P [n_pairs d],
    anchor [n_pairs d]) or None: S is then S + c W^T P W and the law of the pairs F + P (r - anchor), anchor = W x0 +
    r0, the same equation (`_shifted`)."""

    W: Any
    S: Any
    x0: Any
    g: Any
    c: Any
    r0: Any
    params: Any
    state: Any
    geometry: Any
    k: Any
    shift: Any = None


class _Linear(NamedTuple):
    """What the solves take of S, made once per analysis (static: once per increment), without gradient: S^-1 [m, m]
    (None: S = I), Z^T = W S^-1 [n_pairs d, m] (Z = S^-1 W^T) and Y = W Z [n_pairs d, n_pairs d] (None when the rows
    outnumber the coordinates: Y F is then W (Z F), and the tangent is inverted on the coordinates). Explicit inverses:
    a solve is then a product, where one triangular solve of a vector by JAX's LAPACK on the CPU costs as much as ten
    (measured on the pin-disc: 5 to 14 ms against 0.6 ms at n = 1323), and as fast on the GPU; the products by a
    transposed matrix are written y @ A (no copy of A: W^T y as y @ W measured 3 times faster in a loop)."""

    inverse: Any
    Zt: Any
    Y: Any


class _Tangent(NamedTuple):
    """One factorized tangent: (I - c Y D)^-1 [n_pairs d, n_pairs d] (the Jacobian of the equation in the space of the
    pairs, `_newton`), or where the rows outnumber the coordinates A^-1 [m, m], A = I - c Z D W = S^-1 J (`_factored`),
    the tangent of the pairs D [n_pairs, d, d] it was made with, their statuses [n_pairs] int32
    (`model.contact._statuses`; -1: none yet), and the low-rank updates made on it since its inversion (int32,
    `_updated`)."""

    inverse: Any
    D: Any
    status: Any
    updates: Any


def _stiff(K, q):
    """K_r q [m] (``K`` the stiffness of the reduced model, ``ReducedModel._stiffness``: q itself for None, K_r = I)."""
    return q if K is None else K @ q


def _stiffness_matrix(K, m: int):
    """K_r [m, m] (``K`` the stiffness of the reduced model, ``ReducedModel._stiffness``: I for None)."""
    return jnp.eye(m) if K is None else K


def _light(topology, geometry) -> Structure:
    """A structure with ``topology`` and the contact geometry ``geometry`` alone: what the law of the pairs reads
    (`model.contact._pair_law`: the pairs, the named values and the geometry of the contacts)."""
    return Structure((), None, None, topology, geometry)


def _motion(W, x, r0):
    """r = W x + r_0 [n_pairs, d]: the relative motions of the pairs."""
    return (W @ x).reshape(r0.shape) + r0


def _law(config: _Config, x, eq: _Equation, at=None):
    """The law of the pairs (`model.contact._pair_law`) at the coordinates ``x`` (with ``at``, its trial)."""
    return _contact._pair_law(_light(config.topology, eq.geometry), eq.params, _motion(eq.W, x, eq.r0), eq.state,
                              config.steady, at, eq.k)


def _linear_term(eq: _Equation, y):
    """S y (y itself for S = I)."""
    return y if eq.S is None else eq.S @ y


def _evaluate(config: _Config, x, eq: _Equation) -> jax.Array:
    """R(x) [m] (the module)."""
    force = jnp.reshape(_law(config, x, eq).force, (-1,))
    if eq.shift is not None:
        P, anchor = eq.shift
        force = force + P * (jnp.reshape(_motion(eq.W, x, eq.r0), (-1,)) - anchor)
    return _linear_term(eq, x - eq.x0) + eq.g - eq.c * (force @ eq.W)


def _forces(config: _Config, r, eq: _Equation, at=None) -> tuple:
    """``(F [n_pairs d], statuses [n_pairs])``: the forces of the law of the pairs at their motions ``r`` [n_pairs d]
    (with ``at`` [n_pairs, d], its trial) and their statuses."""
    found = _contact._pair_law(_light(config.topology, eq.geometry), eq.params, r.reshape(eq.r0.shape), eq.state,
                               config.steady, at, eq.k)
    force = jnp.reshape(found.force, (-1,))
    if eq.shift is not None:
        P, anchor = eq.shift
        force = force + P * (r - anchor)
    return force, _contact._statuses(found.laws)


def _tangent(config: _Config, r, eq: _Equation, at=None) -> tuple:
    """``(D [n_pairs, d, d], statuses [n_pairs])``: the tangent of the law of each pair at its motion in ``r``
    [n_pairs, d] (with ``at``, of its trial) and the statuses there."""
    D, status = _contact._pair_tangent(_light(config.topology, eq.geometry), eq.params, r.reshape(eq.r0.shape),
                                       eq.state, config.steady, at, eq.k, statuses=True)
    if eq.shift is not None:
        n, d = D.shape[:2]
        D = D + eq.shift[0].reshape(n, d)[:, :, None] * jnp.eye(d, dtype=D.dtype)
    return D, status


def _shifted(eq: _Equation, P) -> _Equation:
    """``eq`` with the shift P [n_pairs d] (`_Equation`): S + c W^T P W and the law F + P (r - anchor), anchor = W x0 +
    r0, the same equation R(x) = S (x - x0) + g - c W^T F(W x + r0), whose S may then be singular: the static of a
    reduced model whose K_r is not I (`reduction.reduce`), singular where its basis holds rigid motions (the constraint
    modes of a support driven by a force, `reduction.static_basis`), the contact closing it. The shift changes no Newton
    step (the same Jacobian), only the linear algebra (S + c W^T P W invertible where the rows move every direction of
    no stiffness); P constant (without gradient)."""
    P = jax.lax.stop_gradient(P)
    S = jnp.eye(eq.W.shape[1]) if eq.S is None else eq.S
    anchor = eq.W @ eq.x0 + jnp.reshape(eq.r0, (-1,))
    return eq._replace(S=S + eq.c * (eq.W.T @ (P[:, None] * eq.W)), shift=(P, anchor))


def _raw(F, r, eq: _Equation):
    """The forces of the law of the pairs without the shift of ``eq`` (`_shifted`), from those with it."""
    if eq.shift is None:
        return F
    P, anchor = eq.shift
    return F - P * (r - anchor)


def _linear(W, S) -> _Linear:
    """The `_Linear` of the step matrix ``S`` [m, m] (None: I) and the rows ``W`` [n_pairs d, m]."""
    p, m = W.shape
    if S is None:
        return _Linear(None, W, W @ W.T if p <= m else None)
    inverse = _inverse(S)
    Zt = W @ inverse
    return _Linear(inverse, Zt, Zt @ W.T if p <= m else None)


def _applied_y(linear: _Linear, W, F):
    """Y F [n_pairs d]: by Y, or as W (Z F) where the rows outnumber the coordinates (Y not formed)."""
    return linear.Y @ F if linear.Y is not None else W @ (F @ linear.Zt)


def _blocks(D, v):
    """blockdiag(D) v: D [n_pairs, d, d], v [n_pairs d]."""
    n, d = D.shape[:2]
    return jnp.einsum("nij,nj->ni", D, v.reshape(n, d)).reshape(-1)


def _factored(eq: _Equation, linear: _Linear, D, status) -> _Tangent:
    """The inverse of the tangent D [n_pairs, d, d]: (I - c Y D)^-1 [n_pairs d] (blockdiag(D) on the right of Y); where
    the rows outnumber the coordinates (Y None), A^-1 [m], A = I - c Z D W, so that
    (I - c Y D)^-1 v = v + c W A^-1 Z D v (Woodbury on the coordinates, `_on_pairs`)."""
    n, d = D.shape[:2]
    if linear.Y is None:
        p, m = eq.W.shape
        DW = jnp.einsum("nij,njk->nik", D, eq.W.reshape(n, d, m)).reshape(p, m)
        inverse = jnp.linalg.inv(jnp.eye(m, dtype=D.dtype) - eq.c * (linear.Zt.T @ DW))
        return _Tangent(inverse, D, status, jnp.zeros((), jnp.int32))
    return _Tangent(_inverted(linear.Y, eq.c, D), D, status, jnp.zeros((), jnp.int32))


def _inverted(Y, c, D):
    """(I - c Y D)^-1 [n d, n d] (`_factored`), D [n, d, d] the tangent of the pairs, Y [n d, n d]: by Woodbury on the
    pairs whose tangent is not zero (the closed ones: an open pair has none), E their columns, U = c Y E D_E and
    (I - U E^T)^-1 = I + U (I - E^T U)^-1 E^T, an inversion of the size of their rows (`SHARES`: the smallest capacity
    that holds them, one decision for the cases of a ``jax.vmap``; the whole matrix inverted beyond the largest). The
    same inverse, at the cost of the closed pairs: 1.5 ms instead of 8.1 for 92 closed pairs of the 441 of the
    pin-disc on the V100S (1323 rows; decision ``docs/decisions/2026-12-03-reduced-step.md``). The slots of a capacity
    beyond the pairs (index 0 repeated, D_E zero there) have no column in U and identity rows in the small matrix:
    their entries of its inverse are exact zeros whatever its pivots, and add nothing to the result. The derivative is
    that of the whole inverse: an open pair's tangent is zero around it (the laws are ``where`` on its gap), so that it
    has none to drop."""
    n, d = D.shape[:2]
    p = n * d
    live = jnp.any(D != 0.0, axis=(1, 2))
    capacities = sorted({math.ceil(share * n) for share in SHARES if math.ceil(share * n) < n})

    def whole(D):
        YD = jnp.einsum("pnj,njk->pnk", Y.reshape(p, n, d), D).reshape(p, p)
        return jnp.linalg.inv(jnp.eye(p, dtype=D.dtype) - c * YD)

    def closed(capacity):
        def inverse(D):
            index = jnp.nonzero(live, size=capacity, fill_value=0)[0]
            valid = jnp.arange(capacity) < jnp.sum(live)
            D_E = jnp.where(valid[:, None, None], D[index], 0.0)                              # [capacity, d, d]
            columns = (index[:, None] * d + jnp.arange(d)).reshape(-1)                      # [capacity d]
            U = c * jnp.einsum("pkj,kji->pki", Y[:, columns].reshape(p, capacity, d), D_E).reshape(p, -1)
            eye = jnp.eye(capacity * d, dtype=D.dtype)
            small = jnp.where(jnp.repeat(valid, d)[:, None], eye - U[columns], eye)
            return jnp.eye(p, dtype=D.dtype).at[:, columns].add(U @ jnp.linalg.inv(small))
        return inverse

    if not capacities:
        return whole(D)
    choice = jnp.searchsorted(jnp.asarray(capacities), eqxi.unvmap_max(jnp.sum(live)))
    return jax.lax.switch(choice, [closed(k) for k in capacities] + [whole], D)


def _on_pairs(eq: _Equation, linear: _Linear, tangent: _Tangent, v):
    """(I - c Y D)^-1 v [n_pairs d], the Newton step on the rows of the pairs (`_newton`)."""
    if linear.Y is not None:
        return tangent.inverse @ v
    return v + eq.c * (eq.W @ (tangent.inverse @ (_blocks(tangent.D, v) @ linear.Zt)))


def _updated(eq: _Equation, linear: _Linear, tangent: _Tangent, D, status) -> _Tangent:
    """``tangent`` updated to the tangent D of the pairs whose status differs from its own (at most `CHANGED` of them;
    the others keep the tangent it was made with, chord steps): with E the columns of their blocks and dD the change of
    their tangent, I - c Y D' = A - U E^T, A = I - c Y D, U = c Y E dD, whose inverse is Woodbury's A^-1 + A^-1 U (I -
    E^T A^-1 U)^-1 E^T A^-1: two products of [n_pairs d] by [n_pairs d, CHANGED d] instead of an inversion (2 CHANGED d
    n^2 operations against 2 n^3; the pairs that open or close at the limit cycle of a squeal, a few per step)."""
    n, d = D.shape[:2]
    changed = status != tangent.status
    index = jnp.nonzero(changed, size=CHANGED, fill_value=0)[0]
    valid = jnp.arange(CHANGED) < jnp.sum(changed)
    dD = jnp.where(valid[:, None, None], D[index] - tangent.D[index], 0.0)                   # [CHANGED, d, d]
    columns = (index[:, None] * d + jnp.arange(d)).reshape(-1)                              # [CHANGED d]
    U = eq.c * jnp.einsum("pkj,kji->pki", linear.Y[:, columns].reshape(-1, CHANGED, d), dD).reshape(-1, CHANGED * d)
    AU = tangent.inverse @ U
    small = jnp.eye(CHANGED * d, dtype=D.dtype) - AU[columns]
    inverse = tangent.inverse + AU @ jnp.linalg.solve(small, tangent.inverse[columns])
    D = jnp.where(changed[:, None, None], D, tangent.D)
    some = jnp.any(changed)             # under jax.vmap a case without a change: its tangent as it is (dD = 0)
    return _Tangent(inverse, D, jnp.where(changed, status, tangent.status), tangent.updates + some.astype(jnp.int32))


def _solved(eq: _Equation, linear: _Linear, tangent: _Tangent, y, transpose: bool = False):
    """J^-1 y (J^-T y with ``transpose``), J = S - c W^T D W: by Woodbury and the push-through identity, S^-1 y + c Z
    D (I - c Y D)^-1 Z^T y (transposed: S^-1 y + c Z (I - c Y D)^-T D^T Z^T y); where the rows outnumber the
    coordinates, A^-1 S^-1 y (transposed: S^-1 A^-T y)."""
    s = y if linear.inverse is None else linear.inverse @ y
    if linear.Y is None:
        if not transpose:
            return tangent.inverse @ s
        w = y @ tangent.inverse
        return w if linear.inverse is None else linear.inverse @ w
    z = linear.Zt @ y                                               # W S^-1 y
    n, d = tangent.D.shape[:2]
    if not transpose:
        w = (tangent.inverse @ z).reshape(n, d)
        return s + eq.c * (jnp.einsum("nij,nj->ni", tangent.D, w).reshape(-1) @ linear.Zt)
    w = jnp.einsum("nji,nj->ni", tangent.D, z.reshape(n, d)).reshape(-1)
    return s + eq.c * ((w @ tangent.inverse) @ linear.Zt)


def _placeholder(eq: _Equation, linear: _Linear) -> _Tangent:
    """A `_Tangent` of the shapes of those of ``eq``, statuses -1 (none: the first Newton step factorizes)."""
    n, d = eq.r0.shape
    size = n * d if linear.Y is not None else linear.Zt.shape[1]
    return _Tangent(jnp.zeros((size, size)), jnp.zeros((n, d, d)), jnp.full(n, -1, jnp.int32),
                    jnp.zeros((), jnp.int32))


def _newton(config: _Config, eq: _Equation, linear: _Linear, start, kept: _Tangent | None = None,
            previous=None) -> tuple:
    """``(x, iterations, factorizations, status, tangent)``: the root of the equation ``eq`` from ``start``, without
    derivative (its inputs without gradient), its Newton steps (the trials of the backtracking counted, the predictor
    of the statics one), the tangents factorized, its status (an index of `_FAILURES`, int32) and the last tangent
    factorized; ``kept`` the tangent of the previous step (``config.reuse``), None: none. With ``kept``, the chord steps
    on it come first, then the steps that factorize the tangent where the statuses change or the chord steps do not
    contract (`CHORD`). ``previous`` (a time step; None in statics): the coordinates of the equilibrium of the previous
    step, the start in place of ``start`` (the prediction) where 1/2 |Phi|^2 is the smaller there, or where it is not
    finite at the prediction (each case of a ``jax.vmap`` its own; the scale of the stop that of the start taken): a
    quasi-static step, where the prediction carries the slips of the step before and the previous equilibrium keeps
    the pairs stuck (decision ``docs/decisions/2026-12-02-reduced-transient-start.md``).

    **In the space of the pairs.** With x_lin = x0 - S^-1 g and r_lin = W x_lin + r0, the root is x = x_lin + c Z F(r)
    where r [n_pairs d] solves Phi(r) = r - r_lin - c Y F(r) = 0, whose Jacobian is I - c Y D: each Newton step is two
    products of the size of the rows (Y F and the inverse of the tangent), whatever m. At x(r) = x_lin + c Z F(r) the
    residual of the equation is exactly R = c W^T (F(r) - F(r - Phi(r))) (its motion is r - Phi(r)): the stop is |R|
    <= tol times the largest of |g|, |c x| and |c W^T F| at the start (max norms; x that of the trial in statics, the
    prediction or the previous equilibrium in a time step), as on the coordinates; the backtracking takes 1/2
    |Phi|^2."""
    tol, max_steps = config.tol, config.max_steps
    shape = eq.r0.shape
    x_lin = eq.x0 - (eq.g if linear.inverse is None else linear.inverse @ eq.g)
    r_lin = eq.W @ x_lin + jnp.reshape(eq.r0, (-1,))

    def phi(r, F):
        return r - r_lin - eq.c * _applied_y(linear, eq.W, F)

    r = eq.W @ start + jnp.reshape(eq.r0, (-1,))
    made = jnp.zeros(2, jnp.int32)
    if config.trial:                        # the root of the trial forces: affine, one exact solve each
        for _ in range(TRIAL_PASSES):
            at = r.reshape(shape)
            F_at, _ = _forces(config, r, eq, at)
            r = r - _on_pairs(eq, linear, _factored(eq, linear, *_tangent(config, r, eq, at)), phi(r, F_at))
        made = made + jnp.array([TRIAL_PASSES, 0], jnp.int32)
    F, status = _forces(config, r, eq)
    Phi = phi(r, F)
    x_start = x_lin + eq.c * (F @ linear.Zt) if config.trial else eq.x0      # a time step: its prediction
    if previous is not None:                # the previous equilibrium where it is nearer the root than the prediction
        r_back = eq.W @ previous + jnp.reshape(eq.r0, (-1,))
        F_back, status_back = _forces(config, r_back, eq)
        Phi_back = phi(r_back, F_back)
        here, there = jnp.sum(Phi * Phi), jnp.sum(Phi_back * Phi_back)
        back = jnp.isfinite(there) & ~(here <= there)                   # also where the prediction is not finite
        r, F, status, Phi, x_start = (jnp.where(back, b, a) for a, b in (
            (r, r_back), (F, F_back), (status, status_back), (Phi, Phi_back), (x_start, previous)))
    contact = eq.c * (_raw(F, r, eq) @ eq.W)                     # the scale: the forces of the pairs, not shifted
    scale = jnp.maximum(jnp.max(jnp.abs(jnp.concatenate([eq.g, eq.c * x_start, contact]))),
                        jnp.finfo(jnp.float64).tiny)

    def residual(r, F, Phi):
        """|R(x(r))| (max norm)."""
        return jnp.max(jnp.abs(eq.c * ((F - _forces(config, r - Phi, eq)[0]) @ eq.W)))

    def merit(Phi):
        return 0.5 * jnp.sum(Phi * Phi)

    def outer(carry):
        _, _, Phi, _, R, k, _, done, lost, _, _ = carry
        return (~done) & (~lost) & (k < max_steps) & jnp.isfinite(R)

    def made_again(tangent, slow, r):
        """The tangent at r: inverted, or updated where the statuses of at most `CHANGED` pairs changed (`_updated`,
        not after a chord step that did not contract, nor beyond `REFRESH` updates, nor where the rows outnumber the
        coordinates); one decision for the cases of a ``jax.vmap``. ``(tangent, [inversions, updates])``."""
        D, status = _tangent(config, r, eq)
        if linear.Y is None:
            return _factored(eq, linear, D, status), jnp.array([1, 0], jnp.int32)
        changed = jnp.sum(status != tangent.status)
        whole = eqxi.unvmap_any(slow | (changed > CHANGED) | (tangent.updates >= REFRESH) | (tangent.status[0] < 0))
        return jax.lax.cond(whole, lambda t: (_factored(eq, linear, D, status), jnp.array([1, 0], jnp.int32)),
                            lambda t: (_updated(eq, linear, t, D, status),
                                       jnp.stack([0, (changed > 0).astype(jnp.int32)])), tangent)

    def step(carry):
        r, F, Phi, status, R, k, made, _, _, slow, tangent = carry
        if config.reuse:                    # one decision for the cases of a jax.vmap
            fresh = eqxi.unvmap_any(slow | jnp.any(status != tangent.status))
            tangent, count = jax.lax.cond(fresh, lambda t: made_again(t, slow, r),
                                          lambda t: (t, jnp.zeros(2, jnp.int32)), tangent)
        else:
            tangent = _factored(eq, linear, *_tangent(config, r, eq))
            count = jnp.array([1, 0], jnp.int32)
        fresh = count[0] > 0                # an exact step (the tangent inverted at r); else a chord step (kept or
        made = made + count                 # updated: the other pairs keep the tangent of its inversion)
        direction = -_on_pairs(eq, linear, tangent, Phi)
        whole = made[0] <= WHOLE_STEPS + (TRIAL_PASSES if config.trial else 0)
        start_merit = merit(Phi)

        def trial(c):
            t, _, _, _, _, trials, _, _ = c
            r1 = r + t * direction
            F1, status1 = _forces(config, r1, eq)
            Phi1 = phi(r1, F1)
            finite = jnp.all(jnp.isfinite(Phi1))
            exact = finite & (whole | (merit(Phi1) <= (1.0 - 2.0 * SLOPE * t) * start_merit))
            chord = finite & (merit(Phi1) <= CHORD**2 * start_merit)
            accepted = jnp.where(fresh, exact | (t < 2.0 ** -HALVINGS), True)     # a chord step is tried once
            return 0.5 * t, r1, F1, Phi1, status1, trials + 1, accepted, chord

        first = (jnp.ones(()), r, F, Phi, status, jnp.zeros((), jnp.int32), jnp.zeros((), bool), jnp.ones((), bool))
        _, r1, F1, Phi1, status1, trials, _, chord = jax.lax.while_loop(lambda c: ~c[6], trial, first)
        rejected = ~fresh & ~chord          # a chord step that does not contract: the tangent there, factorized
        lost = fresh & ~jnp.all(jnp.isfinite(Phi1))         # the halvings ran out on trials that are not finite
        stay = rejected | lost
        r1, F1, Phi1, status1 = (jnp.where(stay, a, b) for a, b in ((r, r1), (F, F1), (Phi, Phi1), (status, status1)))
        R1 = jnp.where(stay, R, residual(r1, F1, Phi1))
        return r1, F1, Phi1, status1, R1, k + trials, made, (R1 <= tol * scale) & ~stay, lost, rejected, tangent

    zero = jnp.zeros((), bool)
    R = residual(r, F, Phi)
    k, done, slow = jnp.zeros((), jnp.int32), R <= tol * scale, zero
    if kept is None:
        kept = _placeholder(eq, linear)
    elif config.reuse:
        # first the chord steps on the kept tangent, read where it is (a lax.cond on it would copy it at each step),
        # while the statuses of the pairs are those it was made with and each step contracts by CHORD
        def chording(carry):
            _, _, _, status, R, k, done, slow = carry
            return (~done) & (~slow) & (k < max_steps) & jnp.isfinite(R) & jnp.all(status == kept.status)

        def chord(carry):
            r, F, Phi, status, R, k, _, _ = carry
            r1 = r - _on_pairs(eq, linear, kept, Phi)
            F1, status1 = _forces(config, r1, eq)
            Phi1 = phi(r1, F1)
            ok = jnp.all(jnp.isfinite(Phi1)) & (merit(Phi1) <= CHORD**2 * merit(Phi))
            R1 = residual(r1, F1, Phi1)
            r, F, Phi, status, R = (jnp.where(ok, a, b) for a, b in ((r1, r), (F1, F), (Phi1, Phi), (status1, status),
                                                                      (R1, R)))
            return r, F, Phi, status, R, k + 1, ok & (R1 <= tol * scale), ~ok

        r, F, Phi, status, R, k, done, slow = jax.lax.while_loop(chording, chord, (r, F, Phi, status, R, k, done, slow))
    r, F, Phi, _, R, k, made, done, lost, _, tangent = jax.lax.while_loop(
        outer, step, (r, F, Phi, status, R, k, made, done, zero, slow, kept))
    x = x_lin + eq.c * (F @ linear.Zt)
    finite = jnp.isfinite(R) & jnp.all(jnp.isfinite(x))
    code = jnp.where(~finite, 2, jnp.where(lost, 3, jnp.where(done, 0, 1))).astype(jnp.int32)
    return x, k + (1 if config.trial else 0), made, code, tangent


#: The steps of `_refined`: Newton steps on x, R evaluated on the coordinates, each dividing its error by about the
#: condition number of the shifted S times the round-off.
REFINEMENTS = 2


def _refined(config: _Config, eq: _Equation, linear: _Linear, x):
    """The root ``x`` of `_newton` refined by `REFINEMENTS` Newton steps on the coordinates, x - J^-1 R(x), R evaluated
    on x (`_evaluate`) and J^-1 by the same Woodbury (`_solved`). `_newton` checks R through the rows of the pairs, x =
    x_lin + c Z F(r), exact only when S^-1 is: S = I in statics for a basis orthonormal in K, but the shift of any other
    K_r (`_shifted`) makes S + c W^T P W, inverted explicitly, and the error of that inverse is in x unseen. Measured on
    the pin-disc pressed by its force (its constraint mode the rigid descent of the blade, 85 at the root): the force of
    the contact 6.1e-7 from that of the support without the steps (at any tol, 1e-10 to 1e-14: the same bits), 7.4e-11
    with them."""
    x = jax.lax.stop_gradient(x)
    for _ in range(REFINEMENTS):
        D, status = _tangent(config, jnp.reshape(_motion(eq.W, x, eq.r0), (-1,)), eq)
        x = x - _solved(eq, linear, _factored(eq, linear, D, status), _evaluate(config, x, eq))
    return x


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _implicit(config: _Config, eq: _Equation, linear: _Linear, x):
    """The root ``x`` of the equation ``eq`` (found by `_newton`, given without gradient), with its derivative by the
    implicit function theorem: J dx = -dR (`_implicit_jvp`)."""
    return x


@_implicit.defjvp
def _implicit_jvp(config, primals, tangents):
    """The tangent of the root: dx = -J^-1 (dR/d eq . d eq) at the root, J solved by the factors of the exact tangent
    there (``jax.lax.custom_linear_solve``, J^T by the transposed solve on the same LU); the root itself through
    `_implicit` again, so that the tangent is differentiated with it (higher orders)."""
    eq, linear, x = primals
    deq = tangents[0]
    x = _implicit(config, eq, linear, x)
    _, dR = jax.jvp(lambda e: _evaluate(config, x, e), (eq,), (deq,))
    D, status = _tangent(config, jnp.reshape(_motion(eq.W, x, eq.r0), (-1,)), eq)
    tangent = _factored(eq, linear, D, status)
    n, d = D.shape[:2]

    def matvec(y):
        return _linear_term(eq, y) - eq.c * (jnp.einsum("nij,nj->ni", D, (eq.W @ y).reshape(n, d)).reshape(-1) @ eq.W)

    dx = jax.lax.custom_linear_solve(matvec, -dR, solve=lambda _, y: _solved(eq, linear, tangent, y),
                                     transpose_solve=lambda _, y: _solved(eq, linear, tangent, y, True))
    return x, dx


def _step_penalty(config: _Config, eq: _Equation, linear: _Linear) -> tuple:
    """``(eq, shares, ratios)``: the equation ``eq`` of a time step with the penalty of its contacts of method
    ``"augmented"`` raised to the stiffness of the step, their shares and ratios (`model.contact._stiffened`, as the
    full analysis: `analysis.static._balanced`): the compliances of the pairs along the axes are the diagonal of c W
    S^-1 W^T, that of each pair alone, over `COUPLED`."""
    contacts, n, d = config.topology.contacts, *eq.r0.shape
    diagonal = jnp.diagonal(linear.Y) if linear.Y is not None else jnp.einsum("pm,pm->p", linear.Zt, eq.W)
    compliance = jnp.maximum(jax.lax.stop_gradient(eq.c * diagonal), 0.0).reshape(n, d) / COUPLED
    pieces = jnp.split(compliance, np.cumsum([p.slave.size for p in contacts])[:-1])
    params = jax.lax.stop_gradient(eq.params)
    resistances = tuple(None if p.method != "augmented" else _contact._resistance(p, g, params, piece)
                        for p, g, piece in zip(contacts, eq.geometry, pieces))
    params, shares, ratios = _contact._stiffened(_light(config.topology, eq.geometry), eq.params, resistances, eq.k)
    k = tuple(k if share is None else k / share for k, share in zip(eq.k, shares))
    return eq._replace(params=params, k=k), shares, ratios


def _equilibrium(config: _Config, eq: _Equation, linear: _Linear, start, kept=None, contact_tol: float = 0.0,
                 symmetric: bool = True, previous=None) -> tuple:
    """``(x, state, iterations, factorizations, status, tangent, reach)``: the root of ``eq`` (`_newton`, then
    `_implicit`: differentiable) from ``start`` (without gradient), and the state of the contact of that equilibrium:
    that of ``eq``, or with a contact of method ``"augmented"`` its multipliers at the fixed point of their update (the
    outer loop of the full analysis, `analysis.static._multiplied`: the multipliers of the law at the root of the
    equilibrium at the given ones, to ``contact_tol``; ``symmetric`` without friction), each equilibrium of an update
    from ``start`` with the tangent ``kept``; ``tangent`` the last one factorized (that of the equilibrium at the
    multipliers found). ``previous`` (a time step): the previous equilibrium, the start where it is nearer the root
    (`_newton`); the multipliers then settle with the penalty raised to the stiffness of the step (`_step_penalty`) and
    to ``contact_tol`` in force too, as those of the full analysis, and ``reach`` is the bound of
    `analysis.static._reach` of their step (None elsewhere)."""
    def solved(state):
        inner = eq._replace(state=state)
        x, iterations, made, status, tangent = _newton(config, jax.lax.stop_gradient(inner), linear,
                                                       jax.lax.stop_gradient(start), kept,
                                                       None if previous is None else jax.lax.stop_gradient(previous))
        if inner.shift is not None:         # S + c W^T P W is not I: its explicit inverse is not exact (`_refined`)
            x = _refined(config, jax.lax.stop_gradient(inner), linear, x)
        return _implicit(config, inner, linear, jax.lax.stop_gradient(x)), iterations, made, status, tangent

    state = eq.state
    outer = jnp.zeros((), jnp.int32)
    failure = jnp.zeros((), jnp.int32)
    step = shares = reach = None
    if isinstance(state, _contact._Lagrange):
        structure = _light(config.topology, eq.geometry)
        if previous is not None:
            eq, shares, ratios = _step_penalty(config, eq, linear)
            step = _contact._extents(structure, eq.params, motions=_motion(jnp.abs(eq.W), jnp.abs(start),
                                                                           jnp.abs(eq.r0))), ratios

        def image(inner):
            x, iterations, _, status, _ = solved(inner)
            return _law(config, x, eq._replace(state=inner)).state.multipliers, iterations, status

        state, outer, failure, reach, _ = _static_module._multiplied(
            structure, eq.params, state, image, scales=_contact._scales, symmetric=symmetric, tol=config.tol,
            max_steps=config.max_steps, contact_tol=contact_tol, step=step)
        multipliers = _static_module._FAILURES.index("multipliers")
        failure = jnp.where((failure > 0) & (failure < 4), failure,
                            jnp.where(failure == 0, 0, jnp.where(failure == multipliers, 4, 5))).astype(jnp.int32)
    x, iterations, made, status, tangent = solved(state)
    status = jnp.where(failure != 0, failure, status).astype(jnp.int32)
    if shares is not None:                  # the multipliers of the declared penalty, the same forces
        forces = _law(config, x, eq._replace(state=state)).state.multipliers
        state = state._replace(multipliers=_contact._lowered(state.multipliers, forces, shares))
    return x, state, iterations + outer, made, status, tangent, reach


# ------------------------------------------------------------------------------------------------- the static
def _static(reduced, values, path, start=None, *, tol: float, max_steps: int, preconditioner: str, backend,
            contact_tol: float, monitor=None) -> StaticResult:
    """`analysis.static_analysis` of a `ReducedModel` (see the module), its settings checked by it; ``start``: a static
    of the same reduced model, or the state of an instant of its transient (`analysis._static_start`); ``monitor``
    the lines of ``dj.log(every=)`` (task MD4: `_told`)."""
    if preconditioner != "auto" or backend is not None:
        raise ValueError("static_analysis: a reduced model is solved densely in JAX: preconditioner and backend have "
                         "no use (give neither)")
    structure = reduced.structure
    params, given = reduced._merged(values, "static_analysis", path=path)
    steps = reduced._path(path, given, "static_analysis") if path is not None else {}
    contacts = structure.topology.contacts
    steady = bool(contacts) and _contact._driving(structure)
    carried, told = None, ""
    if start is not None:                           # (its module imports this one, by the transient)
        from dyna_jax.analysis import _static_start
        carried, told = _static_start._reduced_carried(reduced, start)
    if _log.isEnabledFor(logging.INFO):
        platform = _devices.platform((reduced, params, steps, carried))
        pairs = int(reduced._rows.shape[0]) // structure.dofmap.dofs_per_node
        increments = f", a path of {next(iter(steps.values())).shape[0]} increments" if steps else ""
        solve = "Woodbury on the rows of the pairs" if reduced._rows.shape[0] <= reduced.n_dofs else \
            "Woodbury on the coordinates (more rows of pairs than coordinates)"
        if _contact._augmented(structure):
            solve += f" inside the augmented Lagrangian (contact_tol {contact_tol:g})"
        n_inc = next(iter(steps.values())).shape[0] if steps else 1
        _log.info("static analysis of a reduced model: %s%s, %s, %s, tol %g, at most %s, %s %s",
                  _say.counted(n_inc, "increment"), told, "damped Newton" if contacts else "linear",
                  _say.counted(reduced.n_dofs, "dof"), tol, _say.counted(max_steps, "iteration"),
                  "Woodbury" if contacts else "dense", _devices.suffix(platform)[2:])           # task MD7
        _log.debug("static analysis of a reduced model: %d dofs, %d contact pairs, damped Newton by %s, tol %g, at "
                   "most %d steps%s%s", reduced.n_dofs, pairs, solve if contacts else "none (linear)", tol, max_steps,
                   increments + told, _devices.suffix(platform))
    if start is not None:
        _static_start._told(structure, params, steps, given, start, reduced)
    elif contacts:
        coarse = _contact._coarse_turn(structure, params, steps)
        if coarse:
            _log.warning("static_analysis: %s", coarse)
    result = _increments(reduced, params, steps, carried, tol=float(tol), max_steps=int(max_steps), steady=steady,
                         contact_tol=float(contact_tol), monitor=monitor)
    lagging = _contact._lagging(structure, params, steps, result.state.contact) if contacts else None
    if lagging:
        _log.warning("static_analysis: %s", lagging)
    return result._replace(values={**reduced.values, **given}, path=steps)


@partial(jax.jit, static_argnames=("tol", "max_steps", "steady", "contact_tol", "monitor"))
def _increments(reduced, params, steps, carried, *, tol: float, max_steps: int, steady: bool, contact_tol: float,
                monitor=None) -> StaticResult:
    """`_static` once its inputs are checked, without the values and the path given (``values`` and ``path`` {}:
    `_static` puts them in): one increment (``steps`` {}), or a ``lax.scan`` of `_increment` over the slices of the
    path, from ``carried`` (`_increment`'s carry; None: the rest at the values of the first increment).

    **Compiled once** (task RB2, decision ``docs/decisions/2026-12-15-reduced-static-jit.md``): the reduced model, the
    values, the path and the start are arguments (the host part of the model, `reduction.reduced._Host`, static by
    identity), the settings static. Called outside ``jax.jit``, the ``scan`` of the path (its body a ``jax.checkpoint``
    of a new ``partial`` at each call) and the ``while_loop`` and ``cond`` of the Newton steps (new local functions at
    each call) were dispatched one by one, and each compiled again: the cache of a primitive holds its jaxpr, new at
    each trace (the trap ``statique-reduite-recompile`` of the skill ``dyna-jax-traps``). Under a ``jax.jit`` of the
    caller this is inlined: the same program as before."""
    structure = reduced.structure
    if carried is None:
        first = {key: value[0] for key, value in steps.items()}
        state = _contact._rest_states(structure, {**params, **first}) if structure.topology.contacts else None
        carried = (jnp.zeros(reduced.n_dofs), state)
    n = next(iter(steps.values())).shape[0] if steps else 1
    run = _monitor.opened() if _monitor.journal(monitor) else None         # the time of the journal (task MD7)
    increment = partial(_increment, reduced, params, tol=tol, max_steps=max_steps, steady=steady,
                        contact_tol=contact_tol, monitor=monitor, total=n, run=run)
    if not steps:
        return increment(carried, {})[1]
    if monitor is not None:                                  # numbered, the tokens of the lines saved
        numbered = jax.checkpoint(lambda carry, x: increment(carry, x[0], number=x[1]), prevent_cse=False,
                                  policy=_monitor.policy(monitor))
        return jax.lax.scan(numbered, carried, (steps, _monitor.numbered(n)))[1]
    # rematerialized, as the increments of the full analysis: the carry kept, the increment run again
    return jax.lax.scan(jax.checkpoint(increment, prevent_cse=False), carried, steps)[1]


def _increment(reduced, params, carry, step, *, tol: float, max_steps: int, steady: bool, contact_tol: float,
               monitor=None, total: int = 1, number=1, run=None) -> tuple:
    """One increment: ``(carry, StaticResult)`` at the values ``params`` with the slice ``step`` of the path in place,
    from ``carry`` = (the reduced coordinates of the previous equilibrium [m], without gradient: a start; the state of
    the contact at the start), to the same two at its end; with ``monitor``, the line of the increment ``number`` of
    ``total`` (`_told`), before its failure is raised."""
    structure = reduced.structure
    params = {**params, **step}
    previous, state = carry
    b = reduced._load(params)
    lifted = structure._lifting(params)
    K = reduced._stiffness
    if not structure.topology.contacts:                     # linear: K_r q = b (q = b for K_r = I)
        q = b if K is None else jnp.linalg.solve(K, b)
        token = None
        if monitor is not None:
            token = _told(monitor, structure, None, None, q, None, b, K, jnp.ones((), jnp.int32),
                          jnp.zeros((), jnp.int32), number, total, steady, run)
            q = jnp.where(token == 0, q, jnp.nan)
        result = StaticResult(reduced._field(q, lifted), None, None, jnp.ones((), jnp.int32) if token is None else
                              jnp.where(token == 0, jnp.ones((), jnp.int32), -1), {}, {}, _ReducedState(q, None))
        return (jax.lax.stop_gradient(q), None), result
    W = reduced._rows
    k = _contact._stiffnesses(structure, params)
    eq = _Equation(W, None, jnp.zeros_like(b), -b, jnp.ones((), b.dtype), _contact._moved(structure, lifted), params,
                   state, structure.contact_geometry, k)
    if K is not None:                       # K_r not I, maybe singular where the contact holds: shifted (`_shifted`)
        eq = _shifted(eq._replace(S=K), jnp.repeat(jnp.concatenate(k), structure.dofmap.dofs_per_node))
    config = _Config(structure.topology, tol, max_steps, steady)
    symmetric = all(p.friction is None for p in structure.topology.contacts)
    q, state, iterations, _, status, _, _ = _equilibrium(config, eq, jax.lax.stop_gradient(_linear(W, eq.S)), previous,
                                                      contact_tol=contact_tol, symmetric=symmetric)
    if monitor is not None:                         # its line, then its check: a failed increment is written
        token = _told(monitor, structure, config, eq._replace(state=state), q, params, b, K, iterations, status, number,
                      total, steady, run)
        q = jnp.where(token == 0, q, jnp.nan)                        # q bit for bit, after the line
        iterations = jnp.where(token == 0, iterations, -1)              # read alone, it keeps the line too
    q = eqx.branched_error_if(q, status != 0, status, _messages(max_steps, contact_tol))
    eq = eq._replace(state=state)
    r = _motion(W, q, eq.r0)
    contact = _contact._pair_state(structure, params, r, state, steady, eq.k)
    contact = contact._replace(force=_nodal(structure, contact.force, reduced.nodes))
    end = _law(config, q, eq).state
    result = StaticResult(reduced._field(q, lifted), None, contact, iterations, {}, {}, _ReducedState(q, end))
    return (jax.lax.stop_gradient(q), end), result


def _told(monitor, structure: Structure, config, eq, q, params, b, K, iterations, status, number, total: int,
          steady: bool, run=None) -> jax.Array:
    """The token of the line of an increment of `_increment` (`_monitor.told`; task MD4), from its coordinates ``q``
    before the check of its ``status``: its Newton steps, the residual of its equation on the coordinates (`_evaluate`
    with the state of its end, ``eq``; K_r q - b without contact), its `model.ContactState` (that of the result) and the
    energies ``q . K_r q / 2`` (of the coordinates, the lifting apart) and of the contact springs. ``config`` and ``eq``
    None without contact; ``run`` that of the journal (`_monitor.opened`, task MD7), for its times."""
    show = monitor.show

    def columns():
        # the journal (task MD7): no column of iterations without contact (one solve per increment)
        out = [("newton", iterations)] if "iterations" in show and not (config is None and
                                                                          _monitor.journal(monitor)) else []
        if "residual" in show:
            out.append(("residual", _monitor.residual(_stiff(K, q) - b if eq is None else _evaluate(config, q, eq))))
        contact = None
        if eq is not None and ("contact" in show or "energy" in show):
            contact = _contact._pair_state(structure, params, _motion(eq.W, q, eq.r0), eq.state, steady, eq.k)
        if "contact" in show and contact is not None:
            out += _monitor.contact_columns(contact)
        if "energy" in show:
            out.append(("strain", 0.5 * jnp.vdot(q, _stiff(K, q))))
            if contact is not None:
                out.append(("springs", contact.energy))
        return out

    limit = None if config is None or _contact._augmented(structure) else config.max_steps     # Newton alone
    return _monitor.told(monitor, "static analysis", number, columns, total=total, failed=status != 0, run=run,
                         limit=limit)


def _messages(max_steps: int, contact_tol: float, what: str = "static_analysis (a reduced model)",
              smaller: str = "smaller increments (a load path)") -> tuple:
    """The messages of `_FAILURES`, of ``what`` (the static, or a time step: ``smaller`` its advice)."""
    return ("", f"{what}: no equilibrium within max_steps={max_steps} Newton steps (the trials of the backtracking "
                f"counted); raise max_steps, or take {smaller}",
            f"{what}: the residual of the equilibrium is not finite: check the values (finite), the loads and the "
            "imposed displacements",
            f"{what}: the backtracking of a Newton step found no finite residual within {HALVINGS} halvings; take "
            f"{smaller}, or check the values (a penalty too stiff)",
            f"{what}: the multipliers of the contacts of method 'augmented' did not bring the penetration below "
            f"contact_tol={contact_tol:g} times h within max_steps={max_steps} updates; each update divides the "
            "penetration by about 1 + penalty: raise the penalty (10 or more), contact_tol or max_steps",
            f"{what}: the fixed point of the multipliers of the augmented Lagrangian failed (a status of optimistix "
            "that dyna_jax does not know)")


def _nodal(structure: Structure, force, nodes):
    """G^T F at the ``nodes`` [n, d] (sorted, holding the support of the contacts): the nodal forces of the forces of
    the pairs ``force`` [n_pairs, d] (the pullback of `model.contact._moved`), summed on the nodes of the rows of the
    pairs (`model.contact._Pairs.rows`) alone."""
    d = force.shape[-1]
    out = jnp.zeros((nodes.size, d), force.dtype)
    first = 0
    for p in structure.topology.contacts:
        at, weights = p.rows
        mine = force[first:first + p.slave.size]
        out = out.at[np.searchsorted(nodes, at)].add(weights[..., None] * mine[:, None, :])
        first += p.slave.size
    return out


# ------------------------------------------------------------------------------------------------ the transient
class _Operators(NamedTuple):
    """What the transient of a reduced model takes of it, computed once per analysis (`_operators`; leaves of the
    system): M_r and C_r [m, m] (C_r None without damping), the rows W [n_pairs d, m], the loads [m, n_loads] (one
    column per load value, B^T K L in those of the imposed displacements: `ReducedModel._loads`), with imposed
    displacements the coupling B^T M L, B^T C L, B^T K L [m, n_lifts] and the blocks L^T K L, L^T M L, L^T C L [n_lifts,
    n_lifts] (C None without damping), the motions of the pairs by the unit liftings G L [n_pairs, d, n_lifts] and the
    unit liftings at the kept nodes [n_kept d, n_lifts], the projections of the initial velocities B^T M V [m,
    n_velocities], M_r^-1 (explicit: `_Linear`), the projections of the starts of the supports in a frame B^T M S [m,
    n_lifts] (`reduction._structure.starts`); None where there is none."""

    mass: Any
    damping: Any
    rows: Any
    loads: Any
    inertia: Any
    damped: Any
    stiff: Any
    lifted: Any
    moved: Any
    kept: Any
    momenta: Any
    inverse_mass: Any
    stiffness: Any = None
    starts: Any = None


def _operators(reduced) -> _Operators:
    """The `_Operators` of ``reduced``."""
    structure, host = reduced.structure, reduced._host
    lifts, velocities = host.lifts, host.velocities
    inertia = damped = stiff = lifted = moved = kept = None
    if lifts:
        columns = [host.loads.index(key) for key in lifts]
        inertia, damped = reduced._inertia, reduced._damped
        stiff = -reduced._loads[:, columns]                                 # B^T K L
        lifted = reduced._lifted
        params = {**structure.values, **reduced.values}
        at = jnp.stack([jnp.asarray(params[key], jnp.float64) for key in lifts])

        def lifting(v):
            return structure._lifting({**params, **dict(zip(lifts, v))})

        unit = jnp.moveaxis(jax.jacfwd(lifting)(at), -1, 0)                  # [n_lifts, n_nodes, d]
        if structure.topology.contacts:
            moved = jnp.moveaxis(jax.vmap(lambda L: _contact._moved(structure, L))(unit), 0, -1)
        kept = jnp.moveaxis(unit[:, host.nodes], 0, -1).reshape(-1, len(lifts))
    return _Operators(reduced._mass, reduced._damping, reduced._rows, reduced._loads, inertia, damped, stiff, lifted,
                      moved, kept, reduced._momenta if velocities else None, _inverse(reduced._mass),
                      reduced._stiffness, reduced._starts)


def _apart(x):
    """``x``, a sum over the coordinates into the few imposed values (W^T y or B^T M L columns: [n_lifts]), computed
    in a kernel of its own: fused into the elementwise kernel that concatenates it to the coordinates, XLA sums it on
    a single GPU thread per value, serially (114.7 us per product of 1379 rows on the V100S, 26.9 us apart; the CPU
    the same either way; decision ``docs/decisions/2026-12-03-reduced-step.md``). An optimization barrier: the
    identity for the values, the derivatives and ``jax.vmap``."""
    return jax.lax.optimization_barrier(x)


def _inverse(A):
    """A^-1 of a symmetric positive definite matrix, symmetrized."""
    inverse = jnp.linalg.inv(A)
    return 0.5 * (inverse + inverse.T)


#: The steps of generalized-alpha on a reduced model are of one size: those of another one raise this.
_UNEVEN = ("transient_analysis: the steps of a reduced model are of one size (its step matrix S and the products of "
           "Woodbury are made once per analysis, outside the time loop): give a path of evenly spaced instants (the "
           "same substeps in each interval), or one analysis per spacing, each started from the state of the previous "
           "(start=result.state at its last instant)")


class _ReducedSystem(_Mechanical):
    """M_e a + F(t, u, v; h) = 0 of a reduced model (see the module): its unknowns the coordinates q [m] and the
    values of its imposed displacements [n_lifts] (``held``: those), u = sum_j v_j L_j + B q.

    ``reduced`` the `ReducedModel` (its structure: the law of the pairs), ``params`` the merged values that stay the
    same in time, ``path`` the `_transient_system._Path` of the values of the path (None without), ``operators``
    the `_Operators`, ``stiffnesses`` per contact those of its pairs when no value of theirs is on the path (computed
    at each law otherwise: None); ``linear`` the `_Linear` of the step matrix of generalized-alpha and its
    ``step`` size, made once per analysis (the steps are of one size, to `integrators._system.SAME_STEP` and the
    round-off of the instants: `_UNEVEN`; None in explicit); ``hook`` the contact of the structure
    (`model.contact._hook`; None without), ``damped`` whether it has a damping, ``tol``, ``max_steps``, ``contact_tol``
    and ``throw`` those of the analysis, ``reuse`` whether the Newton steps keep the tangent (`REUSE`)."""

    reduced: Any
    params: dict
    path: Any
    operators: _Operators
    stiffnesses: Any
    held: Any
    linear: Any = None
    step: Any = None
    hook: Any = eqx.field(static=True, default=None)
    damped: bool = eqx.field(static=True, default=False)
    tol: float = eqx.field(static=True, default=1e-10)
    max_steps: int = eqx.field(static=True, default=50)
    contact_tol: float = eqx.field(static=True, default=1e-4)
    throw: bool = eqx.field(static=True, default=True)
    reuse: bool = eqx.field(static=True, default=False)
    monitor: Any = eqx.field(static=True, default=None)
    run: Any = None                                   # the run of the lines (`_Balanced.step`, with a monitor only)
    # the journal (task MD7): the row of the step, (due, number, t0, start, end), and the number of steps, written in
    # the cond of the failure of the step (`_Mechanical._failure`, `_Balanced.step`)
    row: Any = None
    row_total: Any = eqx.field(static=True, default=None)
    #: No correction (`analysis.transient._reduced_analysis` refuses one): what the first-order form of the solvers of
    #: Diffrax reads of a system (`analysis._explicit._FirstOrder`), a class attribute, no field.
    correction = None
    #: The fields of its results are those of its kept nodes (`fields`), saved apart from the state (`_Mechanical`).
    FIELDS_APART: ClassVar[bool] = True

    # -- the parts ------------------------------------------------------------------------------------------------
    @property
    def structure(self):
        return self.reduced.structure

    @property
    def m(self) -> int:
        return int(self.operators.mass.shape[0])

    def _at(self, t) -> dict:
        return self.params if self.path is None else {**self.params, **self.path.evaluate(t)}

    def _lifts(self, params):
        """The values of the imposed displacements [n_lifts]."""
        lifts = self.reduced._host.lifts
        return jnp.stack([jnp.asarray(params[key], jnp.float64) for key in lifts]) if lifts else jnp.zeros(0)

    def _split(self, x) -> tuple:
        return x[:self.m], x[self.m:]

    def _blocked(self, x, block, coupling, lifted):
        """[block q + coupling l; coupling^T q + lifted l] of x = [q; l] (``block`` None: q itself)."""
        q, l = self._split(x)
        top = q if block is None else block @ q
        if coupling is None:
            return top
        return jnp.concatenate([top + coupling @ l, _apart(q @ coupling) + lifted @ l])

    def _internal(self, u):
        """K_e u (K_r None: I)."""
        o = self.operators
        return self._blocked(u, o.stiffness, o.stiff, None if o.lifted is None else o.lifted[0])

    def _damping(self, v):
        """C_e v (zero without a damping)."""
        o = self.operators
        if not self.damped:
            return jnp.zeros_like(v)
        return self._blocked(v, o.damping, o.damped, None if o.lifted is None else o.lifted[2])

    def _external(self, t):
        """[B^T f(t); 0]: the loads of the forces, pressures and gravities (not those of the imposed displacements,
        whose coupling is in K_e)."""
        params = self._at(t)
        host = self.reduced._host
        forcing = [i for i, key in enumerate(host.loads) if key not in host.lifts]
        f = jnp.zeros(self.m) if not forcing else \
            self.operators.loads[:, forcing] @ jnp.stack([jnp.asarray(params[host.loads[i]], jnp.float64)
                                                          for i in forcing])
        return jnp.concatenate([f, jnp.zeros(len(host.lifts))])

    def _k(self, params):
        """Per contact the stiffnesses of its pairs: those computed once (`stiffnesses`), else at ``params``."""
        return self.stiffnesses if self.stiffnesses is not None else _contact._stiffnesses(self.structure, params)

    def _pairs(self, u):
        """The relative motions of the pairs [n_pairs, d] of u = [q; l]."""
        q, l = self._split(u)
        r = (self.operators.rows @ q).reshape(-1, self.structure.dofmap.dofs_per_node)
        return r if self.operators.moved is None else r + self.operators.moved @ l

    def _contact_forces(self, force):
        """The forces of the pairs ``force`` [n_pairs, d] on the unknowns: [W^T force; (G L)^T force]."""
        flat = jnp.reshape(force, (-1,))
        top = flat @ self.operators.rows
        if self.operators.moved is None:
            return top
        return jnp.concatenate([top, _apart(jnp.einsum("pdj,pd->j", self.operators.moved, force))])

    def _forces(self, t, u, v, state, damping=None):
        """F(t, u, v) given the contact ``state`` (that of the hook, None without contact); ``damping`` C_e v when it
        is already computed."""
        return self._ended(t, u, v, state, None, damping)[0]

    def _ended(self, t, u, v, state, history, damping=None) -> tuple:
        """``(F(t, u, v), the contact of the history at t)``: the forces given the contact ``state``, and with the
        ``history`` of the start of the step (None: none) its contact at the end, ``"contact"`` the update of the law
        (the start of the next step), ``"contact_step"`` ``state`` itself, ``"rubbed"`` the energy dissipated by the
        friction in the step and the work of the drives (`_transient_system._rubbing`), with a drive
        ``"contact_time"``: the law of the pairs evaluated once at the motion of u."""
        F = self._internal(u) + (self._damping(v) if damping is None else damping) - self._external(t)
        if self.hook is None:
            return F, {}
        params = self._at(t)
        found = _contact._pair_law(self.structure, params, self._pairs(u), state, False, None, self._k(params))
        F = F - self._contact_forces(found.force)
        if history is None:
            return F, {}
        out = {"contact": _floats(self.structure, found.state), "contact_step": _floats(self.structure, state)}
        before, after = (_plastic(self.structure, params, x) for x in (history["contact"], out["contact"]))
        if all(x is None for x in after):
            out["rubbed"] = jnp.zeros(2)
        else:
            dragged = self._dragged(history, t) if self._driven() else (None,) * len(after)
            out["rubbed"] = jnp.stack(_rubbing(found.laws, before, after, dragged))
        if self._driven():
            out["contact_time"] = jnp.asarray(t, jnp.float64)
        return F, {**out, **_turned(self.structure, params)}

    def _applied(self, t, u, a, forces, history):
        """The forces applied at the end of a step at t: the loads, and on the held unknowns the supports, M_e a + F
        there (their rows of M_e a alone)."""
        P = self._external(t)
        if self.held is not None:
            o = self.operators
            q, l = self._split(a)
            P = P + jnp.where(self.held, jnp.concatenate([jnp.zeros(self.m), _apart(q @ o.inertia) + o.lifted[1] @ l]) +
                              forces,
                              0.0)
        return P

    def _strain(self, u):
        return 0.5 * jnp.vdot(u, self._internal(u))

    # -- the contact ----------------------------------------------------------------------------------------------
    def _driven(self) -> bool:
        return self.hook is not None and _contact._driving(self.structure)

    def _dragged(self, history, t) -> tuple:
        start = history["contact_time"]
        return _contact._dragged(self.structure, self._at(start), self._at(t), t - start)

    def _contact_of(self, history, t=None):
        """The state of the contact at the start of a step: the floats ``history["contact"]``; with ``t`` (the end of
        the step) and a drive, its anchors moved by the matter of the masters over the step. ``history`` None: ``()``,
        the first-order form of a solver of Diffrax (`analysis._explicit._FirstOrder`, task TR2), whose contact is the
        frictionless penalty in small sliding, without a state (its anchors at rest)."""
        if history is None:
            return ()
        state = _hooked(self.structure, history["contact"], ())
        if t is None or not self._driven():
            return state
        return _contact._driven(self.structure, self._at(t), state, self._dragged(history, t))

    def contact_start(self, t, start) -> dict:
        """The contact of the history of a start at t: ``start`` None (the rest: no slip, zero multipliers) or the
        state of a static of the reduced model (`_ReducedState.contact`)."""
        params = self._at(t)
        state = _contact._rest_states(self.structure, params) if start is None else start
        held = _floats(self.structure, state)
        out = {"contact": held, "contact_step": held}
        if self._driven():
            out["contact_time"] = jnp.asarray(t, jnp.float64)
        return {**out, **_turned(self.structure, params)}

    def _says_failures(self) -> bool:
        return self.hook is not None                          # its Newton (`step_solver`), the linear steps not

    def contact_state(self, t, y):
        """The `model.ContactState` of y at t (None without contact), its ``force`` at the kept nodes."""
        if self.hook is None:
            return None
        params = self._at(t)
        state = self._contact_of({"contact": y.history["contact_step"]})
        found = _contact._pair_state(self.structure, params, self._pairs(y.u), state, False, self._k(params))
        return found._replace(force=_nodal(self.structure, found.force, self.reduced.nodes))

    def contact_energy(self, t, u, history):
        if self.hook is None:
            return jnp.zeros(())
        params = self._at(t)
        state = self._contact_of({"contact": history["contact_step"]})
        return _contact._pair_state(self.structure, params, self._pairs(u), state, False, self._k(params)).energy

    def _rubbed(self, t, y0, y1, cache):
        """The friction dissipated and the work of the drives in the step to y1, computed by the step (`_ended`)."""
        return y1.history["rubbed"][0], y1.history["rubbed"][1]

    # -- the outputs ----------------------------------------------------------------------------------------------
    def fields(self, y) -> tuple:
        """The displacements, velocities and accelerations of the kept nodes [n_kept, d] of the state y."""
        reduced = self.reduced
        host, d = reduced._host, self.structure.dofmap.dofs_per_node
        shape = (host.nodes.size, d)

        def field(x):
            q, l = self._split(x)
            flat = jnp.zeros(shape[0] * d) if self.operators.kept is None else self.operators.kept @ l
            if self.structure.dofmap._relations is not None:     # a slave: its lifting plus T_S B q
                return flat.at[host.kept_slots].add(reduced._kept @ q).reshape(shape)
            return flat.at[host.kept_slots].set(reduced._kept @ q).reshape(shape)

        return field(y.u), field(y.v), field(y.a)

    def reactions(self, y):
        return None

    # -- the protocol ---------------------------------------------------------------------------------------------
    def inertia(self, a):
        o = self.operators
        return self._blocked(a, o.mass, o.inertia, None if o.lifted is None else o.lifted[1])

    def inverse_mass(self, r):
        q = self.operators.inverse_mass @ r[:self.m]
        return jnp.concatenate([q, jnp.zeros(r.shape[0] - self.m, r.dtype)])

    def imposed(self, t):
        return jnp.concatenate([jnp.zeros(self.m), self._lifts(self._at(t))])

    def _supports(self) -> tuple:
        return self.reduced._host.lifts

    def forces(self, t, u, v, history, cache):
        state = None if self.hook is None else self._contact_of(history, t)
        return self._forces(t, u, v, state)

    def forces_and_damping(self, t, u, v, history, cache):
        state = None if self.hook is None else self._contact_of(history, t)
        damping = self._damping(v) if self.damped else None
        return self._forces(t, u, v, state, damping), damping

    def update(self, start, end, history, cache):
        if self.hook is None:
            return history
        t, u, v = end
        return {**history, **self._ended(t, u, v, self._contact_of(history, t), history)[1]}

    def _step_matrix(self, coefficients):
        """S = c_a M_r + c_v C_r + c_u K_r [m, m]."""
        c_a, c_v, c_u = coefficients
        S = c_a * self.operators.mass + c_u * _stiffness_matrix(self.operators.stiffness, self.m)
        return S if self.operators.damping is None else S + c_v * self.operators.damping

    def prepare(self, t, coefficients, u, history, cache):
        """The tangent kept from a step to the next (`REUSE`, with contact; None otherwise): a placeholder from
        scratch (its statuses -1: the first step factorizes), then the one that each step leaves
        (`StepSolution.cache`)."""
        if coefficients is None or self.hook is None or not self.reuse:
            return None
        if cache is None:
            n, d = self.operators.rows.shape[0] // self.structure.dofmap.dofs_per_node, \
                self.structure.dofmap.dofs_per_node
            return _placeholder(_Equation(*(None,) * 5, jnp.zeros((n, d)), *(None,) * 4), self.linear)
        return cache

    def step_solver(self, start, t, coefficients, predicted, b, history, cache):
        c_a, c_v, c_u = coefficients
        u_hat, v_hat = predicted
        m = self.m
        o = self.operators
        params = self._at(t)
        lifts = self._lifts(params)
        q_hat = u_hat[:m]
        du_l = lifts - u_hat[m:]
        v_l = v_hat[m:] + (c_v / c_u) * du_l
        # the step equation on the coordinates, R(q) = S (q - q^) + g - c_u W^T F(W q + G L v) (the module)
        g = c_u * (_stiff(o.stiffness, q_hat) - self.reduced._load(params)) + b[:m]
        if o.damping is not None:
            g = g + c_u * (o.damping @ v_hat[:m])
        if o.inertia is not None:
            g = g + c_a * (o.inertia @ du_l)
            if o.damped is not None:
                g = g + c_u * (o.damped @ v_l)
        h = t - start[0]                    # that of a masked step (t = t0 under jax.vmap) is not checked
        rounding = 8.0 * jnp.finfo(jnp.float64).eps * jnp.maximum(jnp.abs(t), jnp.abs(start[0]))
        uneven = (h > 0.0) & (jnp.abs(h - self.step) > SAME_STEP * self.step + rounding)
        g = eqx.error_if(g, uneven, _UNEVEN)
        S = self._step_matrix(coefficients)
        r0 = jnp.zeros((o.rows.shape[0] // self.structure.dofmap.dofs_per_node, self.structure.dofmap.dofs_per_node))
        if o.moved is not None:
            r0 = o.moved @ lifts
        u_l = jnp.concatenate([jnp.zeros(m), lifts])
        if self.hook is None:                                 # linear: one solve of S
            dq = -(self.linear.inverse @ g)
            du = jnp.concatenate([dq, du_l])
            u, v = u_hat + du, v_hat + (c_v / c_u) * du
            forces = self._forces(t, u, v, None)
            ok = jnp.all(jnp.isfinite(forces)) & jnp.all(jnp.isfinite(du))
            du, forces = (jnp.where(ok, x, jnp.nan) for x in (du, forces))
            return StepSolution(du, forces, history, jnp.asarray(1),
                                dfx.RESULTS.where(ok, dfx.RESULTS.successful, dfx.RESULTS.nonfinite))
        state = self._contact_of(history, t)
        eq = _Equation(o.rows, S, q_hat, g, jnp.asarray(c_u, jnp.float64), r0, params, state,
                       self.structure.contact_geometry, self._k(params))
        # a step that is not finite (a case that failed, with throw=False) fails, and solves that of the rest
        finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves((g, q_hat, r0, state))]))
        g, q_hat, r0, state = jax.tree.map(lambda x: jnp.where(finite, x, jnp.zeros_like(x)), (g, q_hat, r0, state))
        eq = eq._replace(g=g, x0=q_hat, r0=r0, state=state)
        config = _Config(self.structure.topology, self.tol, self.max_steps, False, self.reuse, False)
        symmetric = all(p.friction is None for p in self.structure.topology.contacts)
        linear = self.linear
        kept = None if cache is None else jax.lax.stop_gradient(cache)
        q, equilibrium, iterations, made, status, tangent, reach = _equilibrium(   # from the prediction or the
            config, eq, linear, q_hat, kept, contact_tol=self.contact_tol, symmetric=symmetric,  # previous equilibrium
            previous=start[1][:m])
        u = u_l + jnp.concatenate([q, jnp.zeros_like(lifts)])
        du = u - u_hat
        v = v_hat + (c_v / c_u) * du
        forces, contact = self._ended(t, u, v, equilibrium, history)
        end = {**history, **contact, "factorizations": history["factorizations"] + made.astype(jnp.float64)}
        ok = finite & (status == 0) & jnp.all(jnp.isfinite(forces))
        status = jnp.where((status == 0) & ~ok, _FAILURES.index("not finite"), status)
        messages = _step_messages(self.max_steps, self.contact_tol)
        if self.monitor is not None:            # the line of a failed step, then its error (task MD4)
            du = self._reported(du, status, lambda d: self._failure(
                t, status, iterations, lambda: c_a * self.inertia(du) + c_u * forces + b,
                lambda: _contact._pair_state(self.structure, params, self._pairs(u), equilibrium, False,
                                             self._k(params)), d),
                lambda d: eqx.branched_error_if(d, status != 0, status, messages))
        elif self.throw:
            du = eqx.branched_error_if(du, status != 0, status, messages)
        result = dfx.RESULTS.successful
        for index, name in enumerate(_FAILURES[1:], 1):
            result = dfx.RESULTS.where(status == index, getattr(dfx.RESULTS, _RESULTS[name]), result)
        du, forces = (jnp.where(ok, x, jnp.nan) for x in (du, forces))      # a failed step: its state NaN
        return StepSolution(du, forces, end, iterations, result, jax.lax.stop_gradient(tangent) if self.reuse else None,
                            reach)

    # -- central differences ----------------------------------------------------------------------------------------
    def stable_step(self, safety: float):
        """The stable step of central differences, ``safety`` times 2 / (xi + sqrt(1 + xi^2)) / omega bounded: omega^2
        the largest eigenvalue of (K_r + W^T k W, M_r), every pair closed and stuck at its largest stiffness over the
        path (Weyl's term of the springs of the pairs, exact here: no cell bound), and 2 xi omega that of (C_r, M_r):
        a bound of the step that keeps M_r - h C_r / 2 - h^2 (K_r + W^T k W) / 4 positive definite. Without
        gradient."""
        o = jax.lax.stop_gradient(self.operators)
        L = jnp.linalg.cholesky(o.mass)

        def scaled(A):                                       # L^-1 A L^-T
            X = solve_triangular(L, A, lower=True)
            return solve_triangular(L, X.T, lower=True).T

        K = jax.lax.stop_gradient(_stiffness_matrix(self.operators.stiffness, self.m))
        if self.hook is not None:
            k = jnp.concatenate(self._k(self.params))
            if self.path is not None and self.stiffnesses is None:        # a penalty on the path: its largest
                k = jnp.maximum(k, jax.vmap(lambda ys: jnp.concatenate(_contact._stiffnesses(
                    self.structure, {**self.params, **ys})))(self.path.ys).max(axis=0))
            per_row = jnp.repeat(k, self.structure.dofmap.dofs_per_node)
            K = K + o.rows.T @ (per_row[:, None] * o.rows)
        omega2 = jnp.linalg.eigvalsh(scaled(0.5 * (K + K.T)))[-1]
        c = jnp.zeros(()) if o.damping is None else jnp.maximum(jnp.linalg.eigvalsh(scaled(o.damping))[-1], 0.0)
        return jax.lax.stop_gradient(safety * 4.0 / (c + jnp.sqrt(c * c + 4.0 * omega2)))


def _step_messages(max_steps: int, contact_tol: float) -> tuple:
    """The messages of `_FAILURES` of the equilibrium of a time step."""
    what = "transient_analysis (a reduced model, the equilibrium of a time step)"
    messages = list(_messages(max_steps, contact_tol, what, "smaller time steps (substeps)"))
    messages[_FAILURES.index("multipliers")] = _static_module._STEP_MULTIPLIERS.format(what, contact_tol, max_steps)
    return tuple(messages)


def _system(reduced, params, steps, time, settings, reuse: bool, functions=None) -> _ReducedSystem:
    """The `_ReducedSystem` of an analysis of ``reduced`` at the values ``params``, the values of the path ``steps``
    on the instants ``time`` (``functions``: those given as functions of time, `_transient_system._path`) and the
    ``settings``."""
    structure = reduced.structure
    contacts = structure.topology.contacts
    live = {p.penalty for p in contacts} | {f"{m}.{name}" for m in structure.topology.materials
                                            for name in ("E", "Ex", "Ey", "Ez")}
    stiffnesses = None
    if contacts and not any(key in steps for key in live):
        stiffnesses = _contact._stiffnesses(structure, params)
    m, n_lifts = reduced.n_dofs, len(reduced._host.lifts)
    held = np.concatenate([np.zeros(m, bool), np.ones(n_lifts, bool)]) if n_lifts else None
    operators = _operators(reduced)
    linear = h = None
    if settings.scheme == "generalized-alpha":           # the step matrix of the steps, once (`_UNEVEN`)
        alpha_m, alpha_f, gamma, beta = _coefficients(settings.rho_inf)
        h = (time[1] - time[0]) / settings.substeps
        c_u = 1.0 - alpha_f
        coefficients = jax.lax.stop_gradient(jnp.stack([(1.0 - alpha_m) / (beta * h**2), c_u * gamma / (beta * h),
                                                        jnp.asarray(c_u, jnp.float64)]))
        S = coefficients[0] * operators.mass + coefficients[2] * _stiffness_matrix(operators.stiffness, m)
        if operators.damping is not None:
            S = S + coefficients[1] * operators.damping
        S = jax.lax.stop_gradient(S)
        linear = jax.lax.stop_gradient(_linear(operators.rows, S) if contacts else _Linear(_inverse(S), None, None))
    return _ReducedSystem(reduced=reduced, params=params, path=_path(time, steps, functions),
                          operators=operators, stiffnesses=stiffnesses, held=held, linear=linear,
                          step=None if h is None else jax.lax.stop_gradient(h),
                          hook=_contact._hook(structure), damped=reduced._damping is not None, tol=settings.tol,
                          max_steps=settings.max_steps, contact_tol=settings.contact_tol, throw=settings.throw,
                          reuse=bool(reuse and contacts))


def _initial(system: _ReducedSystem, time, form: str, payload):
    """The state of the start of a transient of a reduced model (`analysis.transient._initial`'s rules): a
    `TransientState` of its unknowns as it is; else the coordinates of the rest (zero) or of a static of the reduced
    model, the initial velocities projected on the basis (M_r q' = B^T M V: the closest in the energy of M), the
    imposed displacements on their motion (the path at t0, the slope of its first interval; given as functions of time,
    their values and first derivatives at t0, `_ReducedSystem.motion`), the contact of the rest or of the static, F0,
    a0 = M_r^-1 (-F0) on the coordinates (with functions, a0 = M_r^-1 (-F0 - B^T M L a_l) and a_l their second
    derivatives at t0), the applied forces and the energy of the start. The nodes held in a frame (``Setup.frame``)
    start moved along the directions that hold them, at the rate of these (`model.Structure._free`), projected on the
    basis in the same way."""
    from dyna_jax.integrators._system import SecondOrderState
    t0 = time[0]
    if form == "state":
        history = dict(payload.history)
        if system._driven():
            history["contact_time"] = jnp.asarray(t0, jnp.float64)
        history.update(_turned(system.structure, system._at(t0)))
        return SecondOrderState(payload.displacement, payload.velocity, payload.acceleration, payload.forces, history,
                                payload.counts)
    m, o = system.m, system.operators
    q = jnp.zeros(m) if form == "rest" else payload.coordinates
    rate = jnp.zeros(m)
    keys = system.reduced._host.velocities
    if keys:
        values = jnp.stack([jnp.asarray(system.params[key], jnp.float64) for key in keys])
        rate = o.inverse_mass @ (o.momenta @ values)
    exact = system.exact_motion()
    if exact:                               # the functions of time: their values and derivatives at t0
        lifted, moving, accelerated = system.motion(t0)
        lifts, slope = lifted[m:], moving[m:]
    else:
        lifts = system._lifts(system._at(t0))
        slope = (system._lifts(system._at(time[1])) - lifts) / (time[1] - t0)
    if o.starts is not None:
        q = q + o.inverse_mass @ (o.starts @ lifts) if form == "rest" else q
        rate = rate + o.inverse_mass @ (o.starts @ slope)
    if exact:
        u, v = lifted.at[:m].set(q), moving.at[:m].set(rate)
    else:
        u, v = jnp.concatenate([q, lifts]), jnp.concatenate([rate, slope])
    history = {}
    if system.hook is not None:
        history.update(system.contact_start(t0, None if form == "rest" else payload.contact))
    F = system.forces(t0, u, v, history, None)
    a = system.inverse_mass(-F - system.inertia(accelerated)) + accelerated if exact else system.inverse_mass(-F)
    history["applied"] = system._applied(t0, u, a, F, history)
    start = 0.5 * jnp.vdot(v, system.inertia(v)) + system._strain(u) + system.contact_energy(t0, u, history)
    zero = jnp.zeros_like(start)
    history["energy"] = jnp.stack([start, zero, zero] + ([zero] if system.hook is not None else []) +
                                  ([zero] if system._driven() else []))
    if system.hook is not None:
        history.update(factorizations=jnp.zeros(2), rubbed=jnp.zeros(2))
    return SecondOrderState(u, v, a, F, history, jnp.zeros(2))
