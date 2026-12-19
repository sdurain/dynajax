"""The equations of motion of a `Structure` linearized about a static equilibrium, contact included: the prestressed
tangent and its modes.

    static = static_analysis(structure, {"press.z": -1e-4})
    system = linearize(structure, static)          # LinearizedSystem: stiffness K_T, mass, damping, on n_free
    if system.symmetric:                           # no driven sliding: the real modes
        modes = modal_analysis(system.stiffness, system.mass, 10)
        shapes = structure.dofmap.expand(system.free_dofs(modes.modes).T)
    else:                                          # a pair slides under a drive: the complex modes
        modes = modal_analysis(system.stiffness, system.mass, 10, C=system.damping,
                               settings=modal_settings(symmetric=False))

About the equilibrium u0 of ``start`` (a `StaticResult`), the motion u = u0 + du of the free dofs obeys

    M_T ddu + C_T du' + K_T du = 0

on a fixed set of unknowns, the n_free free dofs of the structure (decision ``docs/decisions/2026-12-03-linearized-
system.md``, task T02.4):

* **Without contact**, K_T = K, M_T = M, C_T = C (the elasticity is linear in small strains: no geometric stiffness).
* **The penalty** (and the contacts of method ``"penalty"`` beside a contact of method ``"lagrange"``): K_T = K - G^T
  blockdiag(D) G, G the rows of the relative motions of the pairs (`model.contact._relative_rows`, small sliding on
  linear facets) and D_i = d force_i / d r_i the tangent of the law of pair i at the equilibrium, read from the law
  itself (`model.contact._pair_tangent`, the trial of the predictor of the static: no formula of a tangent written
  here). Its stiffness -D_i is: zero for an open pair; k n n^T for a closed one without friction; k n n^T + k (I - n
  n^T) = k I for a stuck one; k n n^T + mu k s n^T for a pair that slides steadily under a drive (s = PV / |PV|, its
  sliding direction: not symmetric). A pair that slides at the end of a quasi-static increment without a drive (on
  Coulomb's limit) is linearized **stuck**: small vibrations about a static equilibrium do not slide; only a drive
  keeps a pair sliding. So is a pair that slides under the angle of a rigid (``Setup.rigid(..., angle=)``): the modes
  of a rigid that stops there, said by a WARNING; those of a steady rotation want ``drive="rotation"``.
* **The Lagrange multipliers and the augmented Lagrangian**: the closed pairs are **bonded** (the exact condition of
  contact, as in the complex eigenvalue analysis of the pin-disc thesis): along their normal (without friction, or in
  steady sliding, whose tangential force mu lambda_n s follows the normal multiplier), in every direction (stuck). The
  bonded rows c (the constraint, C u = 0) and b (the direction of the force of the bond, B^T lambda) of a pair are
  read from the same tangent of its law: -D / k = b c^T (b = n + mu s in steady sliding, n without friction; I
  stuck): the bonded contact is the limit of the penalty as k grows (tested). The augmented Lagrangian is linearized as
  Lagrange: its equilibrium converged its multipliers (the condition of contact to ``contact_tol``), which its small
  vibrations see. They are eliminated by projectors of a fixed size, P_T on the right (u = P_T q satisfies C u = 0 for
  every q) and P_W on the left (P_W^T B^T = 0),

      K_T = P_W^T (K + K_pen) P_T + s m0 E_W E_T^T,   M_T = P_W^T M P_T + m0 E_W E_T^T,   C_T = P_W^T C P_T

  with E_T and E_W the unit columns of the dofs eliminated by each bonded row: per closed pair, its slave dof where
  |c_j| is the largest on the right and |b_j| on the left (one dof without friction or in steady sliding, every free
  dof of the slave node stuck; chosen at run time, the pattern fixed: |c_j| >= 1 / sqrt(d)). P_T replaces the
  eliminated dofs of q by the values that satisfy the bonds, so that the rows of K_T, M_T and C_T of the left pivots
  and their columns of the right pivots are zero, exactly: the pencil is block diagonal, the problem projected by
  Petrov-Galerkin on the kernels of C (right) and B (left) and, apart, **spurious modes** of eigenvalue s =
  `SPURIOUS` times the largest diag K / diag M of the structure (at least 30 times its highest frequency), their
  vectors the eliminated dofs, of mass m0 (the largest diagonal entry of M) and no damping. Both "largest" are the
  `NORM`-norms over the dofs, smooth (a max is not differentiable where two dofs tie, as on a regular mesh): at least
  the largest, at most n^(1/16) times it (2.2 on the 337 074 free dofs of the pin-disc). The physical eigenvalues are
  those of the bonded problem, exactly; its physical motion is ``free_dofs(q) = P_T q`` (q's eliminated dofs are zero
  in a physical mode; a spurious mode maps to zero). Without a drive B = C and P_W = P_T: K_T and M_T are symmetric, M_T
  positive definite. With steady sliding they are not symmetric (K_T **and** M_T, the projected mass of the thesis),
  for the complex modes of `analysis.modal_analysis` with ``symmetric=False``.

``values`` are those that do not change the equilibrium: the densities (``"<material>.rho"``, refused with a gravity)
and the dampings (``"<damping>.mass"``, ``"<damping>.stiffness"``); the others are those of ``start``. The patterns and
the elimination are prepared on the host once per structure (cached on the pattern of K), the values computed in JAX
on the device of the arrays, without host callback: differentiable in every value and in the coordinates, under
``jax.jit`` and ``jax.vmap``. At fixed statuses, K_T does not depend on u in small sliding: its derivative through
the equilibrium goes through the values (the statuses are data, read from ``start.contact.status``).

**The complex eigenvalue analysis (CEA) of a sliding contact** (task T02.5, decision ``docs/decisions/2026-12-03-
complex-eigenvalue-analysis.md``) is this chain, with no entry of its own:

    static = static_analysis(structure, {"rub.friction": 0.4})    # the sliding equilibrium: friction and a drive
    system = linearize(structure, static)                          # K_T, M_T, C_T: not symmetric
    cea = modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                         settings=modal_settings(symmetric=False))
    sigma = cea.eigenvalues.real                    # > 0: the mode grows (mode coupling by the friction: squeal)
    frequency = cea.eigenvalues.imag / (2 * jnp.pi)
    shapes = structure.dofmap.expand(system.free_dofs(cea.modes).T)   # complex: the amplitude and the phase

lambda = sigma + i omega, the motion e^(lambda t): a mode grows when sigma > 0, at the rate sigma (1/s) of its
envelope. The friction force on a slave node is t = +mu N s, s = PV / |PV| with V the ``drive`` (the velocity of the
matter of the master under it, `model.Setup.contact`): the slave is dragged along. The bonded rows of
``method="lagrange"`` are those of the thesis of the pin-disc, whose formula T^T (I + mu H / 2) (M u'' + C u' + K u) =
0 gives the same eigenvalues (the proof in the decision; tested node to node, and on its case 48 within 1.3e-10).
Every step is differentiable and maps under ``jax.vmap``: sigma(mu) over many mu, d sigma / d mu by ``jax.grad``, at
the statuses of ``static`` (a pair that opens or starts to stick is a jump of the tangent). Two methods give the
complex modes: Arnoldi on the host (the default on the CPU: a few modes near its shift) and the dense one (every
mode, in JAX: the default on the GPU, and for dense matrices). A reduced model (`reduction.ReducedModel`, the
penalty) is linearized the same way, ``linearize(reduced, static_analysis(reduced, values))``, on its m coordinates:
dense matrices for the dense method. The sliding is steady, of fixed direction s, as in the thesis: a transient
follows the direction of the slip P(V - r') (r' the velocity of the pair relative to its master), and the friction
damps the motion across the sliding by mu N / |PV| per pair, a damping that the CEA of the thesis omits and that falls
as the speed grows (a transient grows 1.4 % slower than that sigma on case 736 at 200 rpm, 0.05 % slower with the disc
100 times faster: the decision of T02.5). The modal coordinate of a mode, psi^T ((lambda M + C) u + M u') with psi its
left mode (``left_modes``), compares a transient to it.

**The damping of the slip** (``linearize(..., slip_damping=True)``, task T02.10, decision ``docs/decisions/2026-12-04-
slip-damping.md``; False by default: the CEA of the thesis). The friction of a transient on a sliding pair, t = mu N
P(V - r') / |P(V - r')|, turns with the motion across the sliding; its derivative in r' at r' = 0 is -C_i, per closed
pair that slides under a drive on its relative motion r,

    C_i = mu N_i / |P V_i| (P_i - s_i s_i^T),      C_T = C + G^T blockdiag(C_i) G      (then projected as C)

a force per velocity (N s / m in SI), symmetric, of rank d - 2: P - s s^T and not I - s s^T (a normal velocity does
not turn the sliding), zero in plane (not added). It is read from the law of the pairs as D, d force_i / d V_i at r
fixed (`model.contact._pair_damping`); none for an open or a stuck pair (|PV| at most `model.contact.STILL` |V|),
nor without a drive. Above that rule it grows as 1 / |PV|, finite with its derivatives. The transient is a Maxwell
element, the tangential penalty k in series with this dashpot, of time tau = mu N / (k |PV|): the dashpot alone holds
for omega tau << 1, omega the pulsation of the mode (at most 1e-3 on the small brake at 10 rev/s, 3.3e-5
on case 736 at 200 rpm). With it the CEA is that of the transient: sigma within 0.32 % of the modal coordinate of the
fastest mode of the small brake at 10 rev/s (7.7 % without), within 0.2 % on case 736 at 200 rpm (4.4 %
without).

**Without the friction** (``linearize(..., friction=False)``, task T02.11, decision ``docs/decisions/2026-12-16-
homotopy-cea.md``): the contacts with friction and a drive linearized with mu = 0 at the same equilibrium and statuses
(the penalty k n n^T of a sliding pair, the bonds along n alone; the stuck pairs of the bonds stay stuck): K_T, M_T and
C_T symmetric, the nominal problem of the CEA by homotopy perturbation, whose perturbation is the friction:

    system = linearize(structure, static)
    bonded = linearize(structure, static, friction=False)
    cea = modal_analysis(system.stiffness, system.mass, 20, C=system.damping, nominal=(bonded.stiffness, bonded.mass),
                         settings=modal_settings(method="homotopy", symmetric=False))

**On a basis** (``linearize(..., basis=V)``, task T02.12, decision ``docs/decisions/2026-12-17-reduced-cea.md``): the
tangent of the whole structure projected on a basis V [n_free, m] of motions of its free dofs, built once (the real
modes of a nominal, ``free_dofs(modal.modes)``, or the basis of the homotopy, ``free_dofs(reduction.homotopy_basis(
...))``): Q = keep * V, zero on the dofs that the bonds eliminate **at this equilibrium** (its statuses), then

    K_r = Q^T K_T Q,      M_r = Q^T M_T Q,      C_r = Q^T C_T Q          (dense [m, m])

the Galerkin projection of the unknowns of K_T (Petrov-Galerkin on the motion: P_T Q on the right, P_W Q on the left,
as the thesis). E_T^T Q = 0 removes the spurious modes of the bonds; ``free_dofs(y)`` = P_T Q y. The static and the
tangent stay those of the whole model: only the eigenproblem is reduced, ``modal_analysis(..., settings=
modal_settings(symmetric=False, method="dense"))`` on the [m, m] matrices, under ``jit`` and ``vmap`` with V shared.

    system = linearize(structure, reference)                       # the friction of reference
    bonded = linearize(structure, reference, friction=False)
    T = reduction.homotopy_basis(system.stiffness, system.mass, 20, C=system.damping,
                                 nominal=(bonded.stiffness, bonded.mass))
    V = system.free_dofs(T)                                        # once
    small = linearize(structure, static_analysis(structure, {"rub.friction": 0.3}), basis=V)

`linearize` writes what it built at INFO level to the logger ``dyna_jax.analysis.linearized`` (once per trace under
``jit``), the device last.
"""
from __future__ import annotations

import logging
from functools import partial
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csc_matrix

from dyna_jax.analysis._reduced import _light, _motion, _ReducedState, _stiffness_matrix
from dyna_jax.reduction.reduced import FROZEN, ReducedModel
from dyna_jax.analysis.static import StaticResult
from dyna_jax.linalg import _devices
from dyna_jax.linalg.sparse import SparseMatrix, SparsePattern
from dyna_jax.model import contact as _contact
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.structure import Structure

_log = logging.getLogger(__name__)

#: The eigenvalue s of the spurious modes of the bonded directions (method ``"lagrange"`` or ``"augmented"``), as a
#: multiple of the largest diag K / diag M of the structure (the ``spectrum_scale`` of its modes, here its `NORM`-norm
#: over the dofs): at least sqrt(1e3) = 32 times its highest frequency, never near the default shift of
#: `modal_analysis`.
SPURIOUS = 1e3
#: The norm (sum x_i^NORM)^(1/NORM) that takes the largest diag K / diag M and the largest diag M of the scale of the
#: spurious modes: smooth, so that K_T and M_T are differentiable in the coordinates where two dofs tie (a max is not:
#: its derivative there depends on the direction); between 1 and n^(1/NORM) times the largest entry.
NORM = 16
#: The pivot of a bonded row of one direction is refused below this times the size of the row (only possible where
#: the slave node has prescribed dofs: |c_j| >= 1 / sqrt(d) on a free node).
PIVOT = 0.1
#: The methods of contact whose closed pairs are bonded (the others take the tangent of their law).
BONDED = ("lagrange", "augmented")


class _Bonded(NamedTuple):
    """The host data of the bonded pairs (`BONDED`), p_b of them (the pairs of the bonded contacts, in their order),
    each with K support nodes (its slave node first, then the nodes of its master facet of a nonzero weight in G; -1
    for none): ``pairs`` [p_b] their index among all the pairs; ``contact`` [p_b] the index of their contact;
    ``friction`` [p_b] whether their contact has friction; ``weights`` [p_b, K] the weights of G (1, then -N_a);
    ``support`` [p_b, K, d] the free dof of each component of each support node (-1: prescribed, or no node); ``slave``
    [p_b, d] those of the slave node (``support[:, 0]``). The products of `_projected`, per entry of A on the slave dofs
    of a pair: ``left`` (b [E2], x [E2], slots of (x, slave dof j) [E2, d], slots of (x, support dof) [E2, K, d]) for A
    F_T, ``right`` (b, x, slots of (slave dof j, x) [E2, d], slots of (support dof, x) [E2, K, d]) for F_W^T A, ``both``
    (b, b' [E4], slots of (slave dof j of b, slave dof j' of b') [E4, d, d], slots of (support dof of b, support dof of
    b') [E4, K, d, K, d]) for F_W^T A F_T; ``block`` [p_b, d, d] the slots of the slave node block (the spurious
    entries). Every slot an index in the values of the pattern, its size nnz for none (gathered as zero, dropped when
    scattered)."""

    pairs: np.ndarray
    contact: np.ndarray
    friction: np.ndarray
    weights: np.ndarray
    support: np.ndarray
    slave: np.ndarray
    left: tuple
    right: tuple
    both: tuple
    block: np.ndarray


class _Arrays(NamedTuple):
    """The index arrays of a `_Plan`: ``stiffness`` [nnz_K] the slots of the entries of K in the pattern of the tangent;
    ``penalty`` the entries of G^T D G of the pairs of the contacts that are not bonded, (pair, component of the row,
    component of the column, weight product, slot) [E1] each, None without; ``couplings`` those of the pairs of the
    bonded contacts, the same five [E0], None without (the damping of the slip, ``slip_damping=True``, is on the
    couplings of every pair: ``penalty`` and these); ``bonded`` a `_Bonded`, None without a bonded contact."""

    stiffness: Any
    penalty: Any
    couplings: Any
    bonded: Any


class _Plan:
    """The plan of the tangent of a structure (`_plan`, compared by identity): ``pattern`` the `SparsePattern` of
    K_T, M_T and C_T on the free dofs (that of K, the couplings of every pair, the fill of the elimination);
    ``arrays`` its `_Arrays` as JAX arrays (arguments of the compiled function: never constants of its program, a
    pattern of tens of millions of entries on a large model); ``bonded`` the `_Bonded` of the host (NumPy, for
    `LinearizedSystem.free_dofs`), None without a bonded contact."""

    def __init__(self, pattern: SparsePattern, arrays: _Arrays, bonded: _Bonded | None):
        self.pattern, self.arrays, self.bonded = pattern, arrays, bonded


class _ReducedPlan:
    """The host data of the linearized system of a reduced model: ``nodes`` its number of kept nodes, ``d`` the dofs
    per node and ``slots`` the positions of its kept free dofs in the flat [nodes * d] field
    (`LinearizedSystem.free_dofs`). Compared by value: two systems of one reduced model have the same tree structure
    (``jax.tree.map`` over both, a ``jax.jit`` that takes them compiles once), as those of a structure (whose `_Plan`
    is cached on its pattern)."""

    def __init__(self, nodes: int, d: int, slots: np.ndarray):
        self.nodes, self.d, self.slots = nodes, d, np.asarray(slots)
        self._key = (nodes, d, self.slots.dtype.str, self.slots.tobytes())

    def __eq__(self, other):
        return isinstance(other, _ReducedPlan) and self._key == other._key

    def __hash__(self):
        return hash(self._key)


class _ProjectedPlan:
    """The host data of the linearized system of a structure projected on a basis (``linearize(..., basis=)``):
    ``plan`` the `_Plan` of its tangent (its bonded pairs, for `LinearizedSystem.free_dofs`), None without contact.
    Compared by the identity of that plan (cached on the pattern of K): two projected systems of one structure have
    the same tree structure (a ``jax.jit`` that takes them compiles once)."""

    def __init__(self, plan: _Plan | None):
        self.plan = plan

    def __eq__(self, other):
        return isinstance(other, _ProjectedPlan) and self.plan is other.plan

    def __hash__(self):
        return hash(("projected", id(self.plan)))


class LinearizedSystem(eqx.Module):
    """The linearized equations of motion of a structure about a static equilibrium (`linearize`): M_T ddu + C_T du' +
    K_T du = 0 on the n_free free dofs.

    stiffness : `linalg.SparseMatrix` [n_free, n_free], K_T: the stiffness of the structure and that of its closed
        contact pairs at the equilibrium (stuck, or sliding steadily under a drive: not symmetric), projected on the
        bonds of the contacts of methods ``"lagrange"`` and ``"augmented"`` (their spurious modes at `SPURIOUS` times
        the largest diag K / diag M, its `NORM`-norm, on the eliminated dofs; see the module)
    mass : `linalg.SparseMatrix`, M_T, on the pattern of K_T: M (consistent, or lumped), projected as K_T
    damping : `linalg.SparseMatrix` on the pattern of K_T, C_T (the dampings of ``Setup.damping`` and, with
        ``slip_damping=True``, that of the slip of the pairs, mu N / |PV| (P - s s^T) on their relative motions; then
        projected), None without a damping declared nor the damping of the slip
    values : the named values of the computation: those of the static result (its values, and the last increment of
        its path) and the ``values`` given to `linearize`
    symmetric : False when a contact declares friction and a drive (its steady sliding makes K_T, and M_T with bonds,
        not symmetric; from the declarations, not the statuses: the matrices may still be symmetric, every pair open
        or still): the complex modes, ``modal_analysis(..., settings=modal_settings(symmetric=False))``; True
        otherwise (K_T, M_T and C_T symmetric, M_T positive definite)

    ``free_dofs(q)`` maps unknowns q [n_free, ...] (the modes of these matrices) to the free dofs of the structure, the
    eliminated dofs set by the bonds; the identity without a bonded contact. A JAX pytree (under ``jax.vmap`` of
    `linearize`, every array with the leading axis of the cases: map ``free_dofs`` too).

    **Of a reduced model** (`reduction.ReducedModel`, task T02.5): the unknowns are its m reduced coordinates q (u = B
    q), the three matrices dense JAX arrays [m, m] (K_T = K_r - W^T blockdiag(D) W, W the rows of the pairs on q; M_r;
    C_r, None without damping), for the dense methods of `modal_analysis`; ``free_dofs(q)`` [n_kept, d, ...] is the
    motion of its kept nodes (``reduced.nodes``, the rows of a region ``reduced.rows(region)``), as the fields of its
    analyses, zero on their prescribed dofs.

    **On a basis** (``linearize(..., basis=V)``, task T02.12): the unknowns are the m coordinates y of q = Q y (Q = V
    without the dofs eliminated at this equilibrium), the three matrices dense JAX arrays [m, m] (Q^T K_T Q, Q^T M_T
    Q, Q^T C_T Q), for the dense methods of `modal_analysis`; ``free_dofs(y)`` [n_free, ...] is P_T Q y, the motion of
    the free dofs as for the whole tangent.
    """

    stiffness: SparseMatrix
    mass: SparseMatrix
    damping: SparseMatrix | None
    values: dict
    symmetric: bool = eqx.field(static=True)
    _keep: Any = None
    _eliminated: Any = None
    _plan: Any = eqx.field(static=True, default=None)
    _kept: Any = None

    def free_dofs(self, q: jax.Array) -> jax.Array:
        """Return the unknowns ``q`` of the linearized system as the free dofs of the structure.

        Parameters
        ----------
        q : array [n_free, ...]
            A mode, or several in columns (real or complex). Of a reduced model, or on a basis: coordinates [m, ...].

        Returns
        -------
        jax.Array
            The free dofs [n_free, ...], the dofs eliminated by the contact bonds replaced by the values that satisfy
            them (on a basis too). Of a reduced model, the motion of its kept nodes.

        Examples
        --------
        >>> shapes = structure.dofmap.expand(system.free_dofs(modes.modes).T)
        """
        q = jnp.asarray(q)
        dense = isinstance(self._plan, (_ReducedPlan, _ProjectedPlan))
        n = self.stiffness.shape[0] if dense else self.stiffness.n
        if q.ndim < 1 or q.shape[0] != n:
            what = "m" if dense else "n_free"
            raise ValueError(f"free_dofs: q is [{what}, ...] = [{n}, ...], got shape {list(q.shape)}")
        plan = self._plan
        if dense:                                    # the kept rows of the reduced basis, or Q: q = Q y
            q = jnp.tensordot(self._kept.astype(jnp.result_type(self._kept, q)), q, axes=1)
        if isinstance(plan, _ReducedPlan):
            flat = jnp.zeros((plan.nodes * plan.d,) + q.shape[1:], q.dtype).at[plan.slots].set(q)
            return flat.reshape((plan.nodes, plan.d) + q.shape[1:])
        if isinstance(plan, _ProjectedPlan):
            plan, n = plan.plan, q.shape[0]
        if plan is None or plan.bonded is None:
            return q
        bonded = plan.bonded
        trailing = (1,) * (q.ndim - 1)
        padded = jnp.concatenate([q, jnp.zeros((1,) + q.shape[1:], q.dtype)])
        support = np.where(bonded.support >= 0, bonded.support, n)
        replaced = jnp.einsum("bjkl,bkl...->bj...", self._eliminated, padded[support])       # F_T q at the slave dofs
        slave = np.where(bonded.slave >= 0, bonded.slave, n)
        return (self._keep.reshape((n,) + trailing) * q).at[slave].add(-replaced, mode="drop")


def linearize(structure: Structure, start: StaticResult, values: dict | None = None, *, lumped: bool = False,
              slip_damping: bool = False, friction: bool = True, basis: jax.Array | None = None) -> LinearizedSystem:
    """Linearize the equations of motion of ``structure`` about the equilibrium ``start``, contact included.

    Parameters
    ----------
    structure : Structure
        The model of ``start``.
    start : StaticResult
        A static result of **one** configuration (on a path, its last increment). Its displacement, contact state and
        pair statuses set the tangent.
    values : dict, optional
        Only those that do not change the equilibrium: ``"<material>.rho"`` and the dampings. Others go to
        `static_analysis`.
    lumped : bool, default False
        Lumped mass (and mass damping).
    slip_damping : bool, default False
        Add the damping of the friction across the sliding (a drive and friction needed), which a transient sees.
    friction : bool, default True
        False: the contacts with a drive taken without their friction (mu = 0, same statuses): symmetric, the
        ``nominal=`` of ``modal_settings(method="homotopy")``.
    basis : array [n_free, m], optional
        Motions of the free dofs (``free_dofs`` of modes, or of `reduction.homotopy_basis`), built once: the tangent
        projected on them, dense [m, m]. Default None: the whole tangent.

    Returns
    -------
    LinearizedSystem
        ``stiffness`` K_T, ``mass`` and ``damping`` on the free dofs (on ``basis``: [m, m]), for `modal_analysis`.
        Differentiable in the values, the coordinates and the basis.

    Notes
    -----
    Contacts in small sliding on linear facets only. For the complex eigenvalue analysis use
    ``modal_settings(symmetric=False)``. See ``docs/guide/spectral-analyses.md#linearize``.

    Examples
    --------
    >>> system = dj.analysis.linearize(structure, static)
    >>> cea = dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping)
    """
    whole = structure.structure if isinstance(structure, ReducedModel) else structure
    if isinstance(whole, Structure):
        whole._unspun("linearize", "its tangent would lack the Coriolis forces G (a damping matrix that is not "
                      "symmetric): take structure.stiffness(values), structure.mass(values) and structure.damping("
                      "values) + structure.gyroscopic(values) for the complex modes of a structure without contact")
    if isinstance(structure, ReducedModel):
        if basis is not None:
            raise ValueError("linearize: basis= projects the tangent of a structure on motions of its free dofs; a "
                             "reduced model is projected already (its m coordinates): give no basis, or linearize the "
                             "structure with basis=")
        return _reduced_system(structure, start, values, lumped, slip_damping, friction)
    if isinstance(structure, MatrixModel):
        raise TypeError("linearize: a model.MatrixModel is already linear: its K, M and C are model.stiffness(), "
                        "model.mass() and model.damping() (its modes: dj.analysis.modal_analysis(model.stiffness(), "
                        "model.mass(), n, C=model.damping()))")
    if not isinstance(structure, Structure):
        raise TypeError(f"linearize: structure is a model.Structure (Setup.build), got {type(structure).__name__}")
    _check_flags(lumped, slip_damping, friction)
    basis = _checked_basis(structure, basis)
    u, state, status, given = _started(structure, start)
    params, given = _values(structure, given, values)
    contacts = structure.topology.contacts
    platform = _devices.platform((structure, params, u))
    if not contacts:
        if _log.isEnabledFor(logging.INFO):
            _log.info("linearize: %d free dofs, no contact: K, M and C of the structure%s%s%s", structure.dofmap.n_free,
                      _slipping(slip_damping, False, 0), _projecting(basis), _devices.suffix(platform))
        matrices = _matrices(structure, params, bool(lumped))
        if basis is not None:
            Kr, Mr, Cr, Q = _on_basis(*matrices, None, basis)
            return LinearizedSystem(Kr, Mr, Cr, given, True, None, None, _ProjectedPlan(None), Q)
        return LinearizedSystem(*matrices, given, True)
    _check_contacts(structure)
    _slid(structure, params, start, status)
    params = params if friction else _frictionless(contacts, params)
    symmetric = not any(p.friction is not None and p.drive is not None for p in contacts) or not friction
    d = structure.dofmap.dofs_per_node
    slip = bool(slip_damping) and not symmetric and d == 3                # zero in plane: not added
    with jax.ensure_compile_time_eval():                 # host data only, never a tracer in the cache (P10)
        plan = _plan(structure, slip)
    if _log.isEnabledFor(logging.INFO):
        _log.info("linearize: %s%s%s%s%s", _described(structure, plan, symmetric),
                  _slipping(slip_damping, not symmetric, d), _without(contacts, friction), _projecting(basis),
                  _devices.suffix(platform))
    K, M, C, keep, eliminated = _linearized(structure, params, u, state, status, plan.pattern, plan.arrays,
                                            lumped=bool(lumped), slip=slip)
    K, M, C = (None if v is None else SparseMatrix(v, plan.pattern) for v in (K, M, C))   # the pattern of the plan
    if basis is not None:
        Kr, Mr, Cr, Q = _on_basis(K, M, C, keep, basis)
        return LinearizedSystem(Kr, Mr, Cr, given, symmetric, keep, eliminated, _ProjectedPlan(plan), Q)
    return LinearizedSystem(K, M, C, given, symmetric, keep, eliminated, plan)


# ------------------------------------------------------------------------------------------------ the arguments
def _check_flags(lumped, slip_damping, friction=True) -> None:
    """Refuse ``lumped``, ``slip_damping`` and ``friction`` of `linearize` that are not Python booleans (static under
    ``jax.jit``), and the damping of the slip without the friction."""
    for name, flag in (("lumped", lumped), ("slip_damping", slip_damping), ("friction", friction)):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(f"linearize: {name} is True or False, got {flag!r}")
    if slip_damping and not friction:
        raise ValueError("linearize: slip_damping=True is the damping of the friction across the sliding, mu N / |PV|: "
                         "friction=False removes it; give one of them")


def _checked_basis(structure: Structure, basis):
    """``basis`` of `linearize` as a JAX array [n_free, m] (None: none), refused when it is not a real array of that
    shape (static shapes: under ``jit`` and ``vmap`` too)."""
    if basis is None:
        return None
    n = structure.dofmap.n_free
    shape = tuple(np.shape(basis))
    dtype = jnp.result_type(basis)
    if len(shape) != 2 or shape[0] != n or shape[1] < 1 or not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError(f"linearize: basis is a real array [n_free, m] = [{n}, m], m >= 1, of motions of the free "
                         f"dofs (system.free_dofs(modes) of a linearized system of this structure, built once); got "
                         f"{dtype} {list(shape)}")
    return jnp.asarray(basis)


def _projecting(basis) -> str:
    """The INFO text of ``basis=`` (empty without)."""
    if basis is None:
        return ""
    m = basis.shape[1]
    return (f", projected on a basis of {m} vectors (dense [{m}, {m}]; the dofs eliminated by the bonds at this "
            "equilibrium removed)")


def _on_basis(K, M, C, keep, basis) -> tuple:
    """``(K_r, M_r, C_r, Q)``: the matrices of the tangent (sparse, on its unknowns) projected on Q = keep * basis,
    dense [m, m] (C_r None without C); ``keep`` [n_free] 0 on the dofs eliminated on the right (None: every dof)."""
    Q = basis if keep is None else basis * keep[:, None].astype(basis.dtype)
    return tuple(None if A is None else Q.T @ (A @ Q) for A in (K, M, C)) + (Q,)


def _frictionless(contacts, params) -> dict:
    """The values with the friction coefficient of every contact with friction and a drive made zero (``friction=False``
    of `linearize`): the tangent of a sliding pair without its friction, symmetric."""
    driven = {p.friction for p in contacts if p.friction is not None and p.drive is not None}
    return {key: jnp.zeros_like(jnp.asarray(value)) if key in driven else value for key, value in params.items()}


def _without(contacts, friction) -> str:
    """The INFO text of ``friction=False``: the contacts taken without their friction (empty with it, or without any
    such contact)."""
    driven = sorted({p.contact for p in contacts if p.friction is not None and p.drive is not None})
    if friction or not driven:
        return ""
    return f", without the friction of {', '.join(repr(c) for c in driven)} (friction=False: symmetric)"


def _slid(structure: Structure, params, start: StaticResult, status) -> None:
    """The WARNING of the pairs that slide at ``start`` under the angle of a rigid, without a drive: linearized stuck
    (`model.contact._slid_by_turning`)."""
    text = _contact._slid_by_turning(structure, params, dict(start.values or {}), dict(start.path or {}), status)
    if text:
        _log.warning("linearize: %s", text)


def _slipping(slip_damping, taken: bool, d: int) -> str:
    """The INFO text of the damping of the slip (`linearize`, ``slip_damping=True``): whether it is in C_T (``taken``,
    a contact with friction and a drive, in 3D: zero in plane, ``d`` 2, not added); empty without the option."""
    if not slip_damping:
        return ""
    if not taken:
        return ", slip_damping=True: no contact with friction and a drive, no damping of the slip"
    if d == 2:
        return ", slip_damping=True: in plane the damping of the slip is zero (P - s s^T = 0), C_T is C"
    return ", the damping of the slip in C_T (slip_damping=True: mu N / |PV| across the sliding of each pair)"


def _started(structure: Structure, start) -> tuple:
    """``(u [n_nodes, d], the state of the contact, the statuses [n_pairs] or None, the values)`` of a static result
    of ``structure``: its last increment on a load path, its values with those of that increment in place."""
    if not isinstance(start, StaticResult):
        raise TypeError(f"linearize: start is a StaticResult of static_analysis(structure, ...), got "
                        f"{type(start).__name__}")
    if isinstance(start.state, _ReducedState):
        raise ValueError("linearize: this StaticResult is that of a reduced model (its fields at the kept nodes): "
                         "linearize the static result of the structure")
    shape = (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
    u = jnp.asarray(start.displacement)
    path = dict(start.path or {})
    state, contact = start.state, start.contact
    if u.ndim == len(shape) + 1 and path:                              # a load path: its last increment
        u = u[-1]
        state, contact = jax.tree.map(lambda a: a[-1], (state, contact))
        path = {key: jnp.asarray(value)[-1] for key, value in path.items()}
    elif u.ndim == len(shape) + 1 or (u.ndim > len(shape) + 1):
        raise ValueError("linearize: this StaticResult holds cases of a jax.vmap: map the linearization over them, "
                         "jax.vmap(linearize, in_axes=(None, 0))(structure, statics)")
    if u.shape != shape:
        raise ValueError(f"linearize: start is not a static result of this structure: its displacement is "
                         f"{list(u.shape)}, the nodal fields of the structure {list(shape)}")
    contacts = structure.topology.contacts
    status = None
    if contacts:
        n_pairs = int(sum(p.slave.size for p in contacts))
        if contact is None or state is None:
            raise ValueError("linearize: the StaticResult start has no contact state, but the structure has "
                             "contacts: linearize a static analysis of this structure")
        status = jnp.asarray(contact.status)
        if status.shape != (n_pairs,):
            raise ValueError(f"linearize: start is not a static result of this structure: its contact statuses are "
                             f"{list(status.shape)}, the structure has {n_pairs} contact pairs")
    elif contact is not None:
        raise ValueError("linearize: start is not a static result of this structure: it has contact pairs, the "
                         "structure none")
    return u, state, status, {**(start.values or {}), **path}


def _values(structure: Structure, given: dict, values) -> tuple:
    """``(params, given)``: the values of the computation (the declared ones, those of the start ``given`` and
    ``values`` in place) and the given ones, checked; ``values`` holds the densities and the dampings alone."""
    t = structure.topology
    allowed = set()
    if not t.gravities:
        allowed |= {f"{name}.rho" for name in t.materials if f"{name}.rho" in t.places}
    allowed |= {f"{name}.{keyword}" for name in (t.damping or ()) for keyword in t.declarations[name].values
                if keyword != "ratio"}
    # the modal damping ratio of the damping without cells (task T02.7): zero taken, another refused by `_unmodal`
    allowed |= {f"{name}.ratio" for name in (t.damping or ()) if f"{name}.ratio" in t.places}
    if values is not None and not isinstance(values, dict):
        raise TypeError(f"linearize: values is a dict {{'<declaration>.<keyword>': value}}, got "
                        f"{type(values).__name__}")
    for key in values or {}:
        if key in t.places and key not in allowed:
            what = "it loads the gravity" if key.endswith(".rho") else "it changes the equilibrium"
            raise ValueError(f"linearize: the value {key!r}: {what}: give it to static_analysis, then linearize its "
                             f"result (linearize takes the densities and the dampings, {sorted(allowed)})")
    params, given = structure._merged({**given, **(values or {})}, "linearize")
    return structure._unmodal(params, "linearize", "take a Rayleigh damping (mass=, stiffness=)"), given


def _check_contacts(structure: Structure) -> None:
    """Refuse the contacts whose pairs are not constant rows of the free dofs: large sliding, quadratic facets
    (`model.contact._Pairs.rows`), a node of a pair (its slave node, a node of its master facet) with a dof that a
    linear relation determines (`model.Setup.constraint`, a support driven by a force: its row would be G T, spread
    over the masters of the relation)."""
    dofmap = structure.dofmap
    if dofmap.dofs_per_node == 6:
        raise ValueError("linearize: this structure has rotational dofs, whose kinematics the linearization about a "
                         "contact equilibrium does not read (the contact itself is refused with rotations); take "
                         "analysis.modal_analysis(structure.stiffness(), structure.mass(), n)")
    dependent = dofmap._dependent.reshape(dofmap.n_nodes, dofmap.dofs_per_node).any(axis=1)
    for p in structure.topology.contacts:
        if p.sliding == "large":
            raise ValueError(f"linearize: the contact {p.contact!r} is in large sliding: the linearization of large "
                             "sliding is not in dyna_jax: take sliding='small'")
        if p.rows is None:
            raise ValueError(f"linearize: the contact {p.contact!r} pairs facets {p.segment.name} against "
                             f"{p.master_type or 'a rigid'}: the linearization takes the pairs of linear facets "
                             f"{list(_contact._LINEAR)} in small sliding (their relative motions r = G u)")
        nodes, weights = p.rows
        related = np.asarray(nodes)[(np.asarray(weights) != 0.0) & dependent[np.asarray(nodes)]]
        if related.size:
            raise ValueError(f"linearize: the node {int(related[0])} of a pair of the contact {p.contact!r} has a dof "
                             "that a linear relation determines (Setup.constraint, Setup.connection, Setup.bond, a "
                             "support driven by a force or a displacement in a frame): "
                             "the linearization takes the contacts whose nodes the relations leave free")


def _matrices(structure: Structure, params, lumped: bool) -> tuple:
    """``(K, M, C)`` of the structure on the free dofs with the values ``params`` (C None without a damping)."""
    stiffness = structure._element_stiffness(params)
    K = structure.assembler.assemble(stiffness)
    M = structure._lumped_mass(params) if lumped else structure.assembler.assemble(structure._element_mass(params))
    return K, M, structure._damping(params, lumped=lumped, stiffness=stiffness)


# -------------------------------------------------------------------------------------------- the plan (host)
def _plan(structure: Structure, slip: bool = False) -> _Plan:
    """The `_Plan` of ``structure`` (host), cached on the pattern of its K (one per dof numbering and contact pairs).
    With ``slip`` (the damping of the slip of `linearize`) and a bonded contact, a second plan, cached beside it, on
    the same pattern: its elimination reads the couplings of the bonded pairs too (`_built`)."""
    csc = structure.assembler.pattern.csc
    key = ("linearize", structure.dofmap, structure.topology.contacts)
    plan = csc.derived(key, lambda csc: _built(csc, structure))
    if not slip or plan.bonded is None:
        return plan
    return csc.derived(key + ("slip",), lambda csc: _built(csc, structure, plan.pattern))


def _supports(structure: Structure) -> tuple:
    """Per pair of every contact (in their order): its support nodes [n_pairs, K] (the slave node, then the nodes of
    its master facet whose weight in G is not zero; -1 for none) and their weights [n_pairs, K] (1, then -N_a; 0)."""
    contacts = structure.topology.contacts
    K = max(p.rows[0].shape[1] for p in contacts)
    nodes, weights = [], []
    for p in contacts:
        n, w = p.rows
        n = np.where(w != 0.0, n, -1)
        nodes.append(np.pad(n, ((0, 0), (0, K - n.shape[1])), constant_values=-1))
        weights.append(np.pad(np.where(n >= 0, w, 0.0), ((0, 0), (0, K - w.shape[1]))))
    return np.concatenate(nodes), np.concatenate(weights)


def _built(csc, structure: Structure, pattern: SparsePattern | None = None) -> _Plan:
    """`_plan` once: the coordinates of K, of the couplings G^T G of every pair, and of the fill of the elimination of
    the bonded pairs (the products A F_T, F_W^T A and F_W^T A F_T on the entries of A = K + the couplings of the pairs
    of the law at the slave dofs of the bonded pairs), their pattern and their slots; each coupling is checked in the
    pattern (those of a bonded pair are in the fill: A couples its slave dofs with themselves, F_W^T A F_T spans its
    support). Given the ``pattern`` of that plan, the plan of the damping of the slip (``slip_damping=True``): A holds
    the couplings of the bonded pairs too (the projection reads the damping of their slip), on the same pattern (each
    coordinate of its fill checked in it); without it the default reads exactly the entries of main."""
    dofmap, contacts = structure.dofmap, structure.topology.contacts
    n, d = dofmap.n_free, dofmap.dofs_per_node
    nodes, weights = _supports(structure)                                    # [n_pairs, K]
    dofs = np.where(nodes[..., None] >= 0, dofmap.index[d * np.maximum(nodes, 0)[..., None] + np.arange(d)], -1)
    sizes = [p.slave.size for p in contacts]
    contact = np.repeat(np.arange(len(contacts)), sizes)
    bonded = np.isin(contact, [c for c, p in enumerate(contacts) if p.method in BONDED])
    k_rows, k_columns = csc.indices, csc.column_of_entries()
    rows, columns = [k_rows], [k_columns]
    # the couplings of every pair: the stiffness of those that take the tangent of their law (every pair of a contact
    # that is not bonded), the damping of the slip of all; in A those of the law, of every pair for the slip
    sliding = pattern is not None
    K = nodes.shape[1]
    every = np.arange(nodes.shape[0])
    pair, k, lx, k2, lc = np.meshgrid(every, np.arange(K), np.arange(d), np.arange(K), np.arange(d), indexing="ij")
    x, c = dofs[pair, k, lx], dofs[pair, k2, lc]
    real = (x >= 0) & (c >= 0)
    pair, lx, lc, x, c = pair[real], lx[real], lc[real], x[real], c[real]
    weight = weights[pair, k[real]] * weights[pair, k2[real]]
    in_a = np.ones(pair.size, bool) if sliding else ~bonded[pair]
    rows.append(x[in_a])
    columns.append(c[in_a])
    held = None
    if bonded.any():
        held = _bonded_coordinates(structure, csc, nodes, weights, dofs, contact, bonded,
                                   np.concatenate(rows), np.concatenate(columns))
        rows += held["rows"]
        columns += held["columns"]
    if not sliding:
        with jax.ensure_compile_time_eval():
            pattern, _ = SparsePattern.from_coordinates(np.concatenate(rows), np.concatenate(columns), n)
    keys = pattern.csc.column_of_entries() * n + pattern.csc.indices             # sorted: the CSC order

    def slot(r, c):
        r, c = np.asarray(r), np.asarray(c)
        query = np.where((r >= 0) & (c >= 0), c * n + r, 0)
        at = np.minimum(np.searchsorted(keys, query), keys.size - 1)
        return np.where((r >= 0) & (c >= 0) & (keys[at] == query), at, pattern.nnz)

    entries = (pair, lx, lc, weight, slot(x, c))
    absent = (entries[-1] == pattern.nnz).any()               # a slot absent would be dropped without a word
    if sliding:
        absent = absent or (slot(np.concatenate(rows), np.concatenate(columns)) == pattern.nnz).any()
    if absent:
        raise RuntimeError("linearize: a coupling G^T G of a contact pair, or the fill of its elimination, is not in "
                           "the pattern of the tangent (an error of dyna_jax: report it)")
    penalties = None if bonded.all() else tuple(a[~bonded[pair]] for a in entries)
    couplings = tuple(a[bonded[pair]] for a in entries) if bonded.any() else None
    found = None
    if held is not None:
        b, x2 = held["left"]
        slave, support = held["slave"], held["support"]
        left = (b, x2, slot(x2[:, None], slave[b]), slot(x2[:, None, None], support[b]))
        right = (b, x2, slot(slave[b], x2[:, None]), slot(support[b], x2[:, None, None]))
        b1, b2 = held["both"]
        both = (b1, b2, slot(slave[b1][:, :, None], slave[b2][:, None, :]),
                slot(support[b1][:, :, :, None, None], support[b2][:, None, None, :, :]))
        found = _Bonded(held["pairs"], contact[held["pairs"]], held["friction"], held["weights"], support, slave,
                        left, right, both, slot(slave[:, :, None], slave[:, None, :]))
    host = _Arrays(slot(k_rows, k_columns), penalties, couplings, found)
    with jax.ensure_compile_time_eval():
        arrays = jax.tree.map(lambda a: jnp.asarray(a, jnp.int32) if a.dtype.kind in "iu" else jnp.asarray(a), host)
    return _Plan(pattern, arrays, found)


def _bonded_coordinates(structure: Structure, csc, nodes, weights, dofs, contact, bonded, a_rows, a_columns) -> dict:
    """The host checks and the coordinates of the bonded pairs (`_built`): their support, the entries (b, x) of A on
    their slave dofs (A the pattern of ``a_rows``, ``a_columns``: K and the couplings of the pairs of the law, of every
    pair for the damping of the slip) and the
    pairs (b, b') of bonded pairs whose slave nodes A couples; the coordinates of the fill of the products."""
    contacts = structure.topology.contacts
    n = structure.dofmap.n_free
    pairs = np.flatnonzero(bonded)
    support, w = dofs[pairs], weights[pairs]                                 # [p_b, K, d], [p_b, K]
    slave_nodes = nodes[pairs, 0]
    friction = np.array([contacts[c].friction is not None for c in contact[pairs]])
    names = [contacts[c].contact for c in contact[pairs]]
    # a slave node of one bonded pair only, and no node of the master facet of a bonded pair
    unique, first, counts = np.unique(slave_nodes, return_index=True, return_counts=True)
    if (counts > 1).any():
        node = int(unique[counts > 1][0])
        raise ValueError(f"linearize: the node {node} is the slave of two bonded pairs (contacts of method 'lagrange' "
                         "or 'augmented'): the elimination of the bonds takes each slave node once; take "
                         "method='penalty' for one of the contacts")
    masters = nodes[pairs, 1:]
    clash = np.isin(masters, slave_nodes) & (masters >= 0)
    if clash.any():
        i, j = np.argwhere(clash)[0]
        raise ValueError(f"linearize: the node {int(masters[i, j])} is the slave of a bonded pair and a node of the "
                         f"master facet of a pair of the contact {names[i]!r} (methods 'lagrange' or 'augmented'): "
                         "the elimination of the bonds takes slave nodes that no other bond moves; take "
                         "method='penalty'")
    # with friction a stuck pair bonds every direction: a prescribed slave dof only where its pair does not move it
    prescribed = support[:, 0, :] < 0                                         # [p_b, d]
    moved = ((support[:, 1:, :] >= 0) & (w[:, 1:, None] != 0.0)).any(axis=1)     # a master dof of that direction
    wrong = friction[:, None] & prescribed & moved
    if wrong.any():
        i, j = np.argwhere(wrong)[0]
        raise ValueError(f"linearize: the slave node {int(slave_nodes[i])} of the contact {names[i]!r} (with "
                         f"friction, method 'lagrange' or 'augmented') has its dof {'xyz'[j]} prescribed while its "
                         "master facet moves in that direction: a stuck pair, bonded in every direction, cannot be "
                         "eliminated on its slave node; take method='penalty'")
    if (prescribed.all(axis=1)).any():
        i = int(np.flatnonzero(prescribed.all(axis=1))[0])
        raise ValueError(f"linearize: the slave node {int(slave_nodes[i])} of the contact {names[i]!r} (method "
                         "'lagrange' or 'augmented') has every dof prescribed: its bond cannot be eliminated on it; "
                         "take method='penalty'")
    slave = support[:, 0, :]
    # the entries (b, x) of A on the slave dofs of each bonded pair
    a = csc_matrix((np.ones(a_rows.size), (a_rows, a_columns)), shape=(n, n))
    a.sum_duplicates()
    b, j = np.nonzero(slave >= 0)
    column = slave[b, j]
    lengths = np.diff(a.indptr)[column]
    starts = np.repeat(a.indptr[column] - np.cumsum(np.concatenate([[0], lengths[:-1]])), lengths)
    x = a.indices[starts + np.arange(lengths.sum())]
    key = np.unique(np.repeat(b, lengths) * n + x)
    b2, x2 = key // n, key % n
    # the pairs of bonded pairs whose slave dofs A couples
    owner = np.full(n, -1, dtype=np.int64)
    owner[slave[slave >= 0]] = np.nonzero(slave >= 0)[0]
    coupled = owner[x2] >= 0
    both = np.unique(b2[coupled] * pairs.size + owner[x2[coupled]])
    c1, c2 = both // pairs.size, both % pairs.size
    rows, columns = [], []
    # A F_T: (x, support of b); F_W^T A: (support of b, x); F_W^T A F_T: (support of b, support of b')
    target = np.broadcast_to(x2[:, None, None], support[b2].shape)
    for r, c in ((target, support[b2]), (support[b2], target),
                 (np.broadcast_to(support[c1][:, :, :, None, None], (c1.size,) + support.shape[1:] * 2),
                  np.broadcast_to(support[c2][:, None, None], (c1.size,) + support.shape[1:] * 2))):
        real = (r >= 0) & (c >= 0)
        rows.append(r[real])
        columns.append(c[real])
    return {"pairs": pairs, "friction": friction, "weights": w, "support": support, "slave": slave,
            "left": (b2, x2), "both": (c1, c2), "rows": rows, "columns": columns}


def _described(structure: Structure, plan: _Plan, symmetric: bool) -> str:
    """The INFO text of `linearize`: the free dofs, the pairs and the bonded ones, the pattern, the spurious modes."""
    n_pairs = int(structure.contact_nodes.size)
    text = (f"{structure.dofmap.n_free} free dofs, {n_pairs} contact pairs, the tangent on {plan.pattern.nnz} entries "
            f"(K {structure.assembler.pattern.nnz})")
    if plan.bonded is not None:
        text += (f", {plan.bonded.pairs.size} pairs bonded (methods 'lagrange', 'augmented'), their spurious modes at "
                 f"at least {np.sqrt(SPURIOUS):.3g} times the frequency of the largest diag K / diag M")
    return text + ("" if symmetric else ", not symmetric (steady sliding under a drive: the complex modes, "
                   "modal_settings(symmetric=False))")


# -------------------------------------------------------------------------------------------- the values (JAX)
@partial(jax.jit, static_argnames=("lumped", "slip"))
def _linearized(structure: Structure, params, u, state, status, pattern: SparsePattern, arrays: _Arrays, *,
                lumped: bool, slip: bool = False) -> tuple:
    """``(K_T, M_T, C_T, keep, eliminated)`` (`linearize`): the values of the matrices on ``pattern`` (`_Plan`, its
    ``arrays`` arguments; C_T None without a damping, nor ``slip``); ``keep`` [n_free] 1 but on the dofs eliminated on
    the right, and ``eliminated`` [p_b, d, K, d] the entries of F_T (`LinearizedSystem.free_dofs`); None without a
    bonded contact. ``slip``: C_T = C + G^T blockdiag(S) G before the projection, S the damping of the slip of the
    closed pairs (`model.contact._pair_damping` at the trial, as D)."""
    K, M, C = _matrices(structure, params, lumped)
    r = _contact._moved(structure, u)
    stiffnesses = _contact._stiffnesses(structure, params)                 # once, for D and the damping of the slip
    D = _contact._pair_tangent(structure, params, r, state, steady=True, at=r, stiffnesses=stiffnesses)   # the trial
    closed = status != _contact.OPEN
    k = jnp.concatenate(stiffnesses)
    opened = jnp.any(closed & (k > 0.0) & jnp.all(D == 0.0, axis=(1, 2)))    # closed, but open for its law
    D = jnp.where(closed[:, None, None], D, 0.0)
    on = partial(_placed, pattern.nnz, arrays.stiffness)
    stiffness = on(K.values)
    if arrays.penalty is not None:
        pair, lx, lc, weight, slot = arrays.penalty
        stiffness = stiffness.at[slot].add(-D[pair, lx, lc] * weight, mode="drop")
    mass = on(M.values)
    damping = None if C is None else on(C.values)
    if slip:                                        # + G^T blockdiag(S) G, every pair (bonded ones too)
        S = _contact._pair_damping(structure, params, r, state, at=r, stiffnesses=stiffnesses)
        S = jnp.where(closed[:, None, None], S, 0.0)
        damping = jnp.zeros(pattern.nnz, stiffness.dtype) if damping is None else damping
        for entries in (arrays.penalty, arrays.couplings):
            if entries is not None:
                pair, lx, lc, weight, slot = entries
                damping = damping.at[slot].add(S[pair, lx, lc] * weight, mode="drop")
    if arrays.bonded is not None:
        bonds = _bonds(structure, params, arrays.bonded, D, closed)
        diagonal, m = K.diagonal(), M.diagonal()
        scale, unit = _largest(jnp.where(m > 0.0, diagonal / jnp.where(m > 0.0, m, 1.0), 0.0)), _largest(m)
        scale = jnp.where(unit > 0.0, scale, _largest(diagonal))           # no mass (rho 0): of a unit mass
        unit = jnp.where(unit > 0.0, unit, 1.0)
        spurious = jnp.zeros(pattern.nnz, stiffness.dtype).at[arrays.bonded.block].add(bonds.spurious, mode="drop")
        project = partial(_projected, pattern, arrays.bonded, bonds)
        stiffness = project(stiffness) + SPURIOUS * scale * unit * spurious
        mass = project(mass) + unit * spurious
        damping = None if damping is None else project(damping)
        stiffness, mass, eliminated = eqx.error_if((stiffness, mass, bonds.right), bonds.small, _SMALL_PIVOT)
    stiffness = eqx.error_if(stiffness, opened, _OPENED)
    matrices = (stiffness, mass, damping)
    if arrays.bonded is None:
        return matrices + (None, None)
    return matrices + (bonds.keep_right, eliminated)


def _largest(x):
    """The `NORM`-norm of ``x`` >= 0, (sum x_i^NORM)^(1/NORM): at least max x, at most n^(1/NORM) max x, smooth where
    entries tie; computed over max x (a constant of the derivative, of which the norm does not depend: no overflow);
    0 for x = 0, of derivative 0 there (not the infinite one of 0^(1/NORM))."""
    top = jax.lax.stop_gradient(jnp.max(x))
    top = jnp.where(top > 0.0, top, 1.0)
    total = jnp.sum((x / top) ** NORM)
    return jnp.where(total > 0.0, top * jnp.where(total > 0.0, total, 1.0) ** (1.0 / NORM), 0.0)


#: The message of a pair closed in the statuses of the start that its law at the start finds open (`_linearized`).
_OPENED = ("linearize: a pair closed in start.contact.status is open for its law at the displacement and the state "
           "of start: start is not a static result of this structure at these values")


def _placed(nnz: int, slots, values):
    """The values [nnz_K] of a matrix on the pattern of K as values on the pattern of the tangent [nnz], ``slots`` the
    places of the entries of K there (zero on the other entries)."""
    return jnp.zeros(values.shape[:-1] + (nnz,), values.dtype).at[..., slots].set(values)


class _Bonds(NamedTuple):
    """The elimination of the bonded pairs (`_bonds`), JAX: ``right`` and ``left`` [p_b, d, K, d] the entries of F_T
    and F_W (P_T = diag(keep_right) - F_T, P_W = diag(keep_left) - F_W), ``keep_right`` and ``keep_left`` [n_free] 1 but
    on the eliminated dofs, ``spurious`` [p_b, d, d] the block E_W E_T^T of each slave node (a one on the left pivot
    row and right pivot column of each bonded row), ``small`` whether a pivot is below `PIVOT` times its row."""

    right: jax.Array
    left: jax.Array
    keep_right: jax.Array
    keep_left: jax.Array
    spurious: jax.Array
    small: jax.Array


#: The message of a pivot below `PIVOT` times its row (`_bonds`).
_SMALL_PIVOT = ("linearize: a bonded pair (method 'lagrange' or 'augmented') has a pivot below 0.1 times its row: its "
                "slave node has prescribed dofs along its normal (or along the force of its steady sliding); take "
                "method='penalty' for its contact")


def _bonds(structure: Structure, params, bonded: _Bonded, D, closed) -> _Bonds:
    """The `_Bonds` of the closed bonded pairs (``bonded`` the `_Bonded` of JAX arrays), from the tangent of their law
    ``D`` [n_pairs, d, d] (the trial, masked by ``closed``): -D / k = b c^T, c = n the normal and b = -D n / k along it
    (without friction or in steady sliding: one row, its pivots the free dof of the slave node of the largest |c_j| on
    the right and |b_j| on the left), or -D / k = I (stuck: every free dof of the slave node, its own pivot); a pair of
    no stiffness or an open one has none; ``small`` where a pivot is below `PIVOT` times its row (a prescribed slave
    dof along it: `_SMALL_PIVOT`, raised by `_linearized`)."""
    contacts = structure.topology.contacts
    n, d = structure.dofmap.n_free, structure.dofmap.dofs_per_node
    geometry = structure.contact_geometry
    normal = jnp.concatenate([_contact._normal(p, g, params) for p, g in zip(contacts, geometry)])[bonded.pairs]
    moving = jnp.concatenate([_contact._moving(p, g, params)[1] if p.drive is not None else
                              jnp.zeros(p.slave.size, bool) for p, g in zip(contacts, geometry)])[bonded.pairs]
    k = jnp.concatenate(_contact._stiffnesses(structure, params))[bonded.pairs]
    D = D[bonded.pairs]
    free = bonded.slave >= 0
    closed = closed[bonded.pairs] & (k > 0.0) & jnp.any(D != 0.0, axis=(1, 2))
    stuck = bonded.friction & ~moving
    single = closed & ~stuck                                                 # one bonded row: the normal
    force = -jnp.einsum("bij,bj->bi", D, normal) / jnp.where(k > 0.0, k, 1.0)[:, None]     # b = n + mu s, or n
    eye = jnp.eye(d) * free[:, :, None]
    masks, rows, small = [], [], jnp.zeros((), bool)
    for row in (normal, force):                     # the right rows c = n, the left ones b
        pivot = jax.nn.one_hot(jnp.argmax(jnp.where(free, jnp.abs(row), -1.0), axis=1), d, dtype=row.dtype)
        value = jnp.sum(pivot * row, axis=1)
        tiny = single & (jnp.abs(value) < PIVOT * jnp.linalg.norm(row, axis=1))
        small = small | jnp.any(tiny)
        scaled = row / jnp.where(single & ~tiny, value, 1.0)[:, None]
        T = jnp.where(stuck[:, None, None], eye, pivot[:, :, None] * scaled[:, None, :]) * closed[:, None, None]
        masks.append(jnp.where(stuck[:, None], free, pivot) * closed[:, None])
        rows.append(T)
    eliminated = []
    for T, mask in zip(rows, masks):
        F = T[:, :, None, :] * bonded.weights[:, None, :, None]                # [p_b, d, K, d]
        eliminated.append(F.at[:, :, 0, :].multiply(1.0 - mask[:, None, :]))  # the pivot columns of its own node
    slave = jnp.where(free, bonded.slave, n)
    keeps = [jnp.ones(n).at[slave].add(-mask, mode="drop") for mask in masks]
    spurious = jnp.where(stuck[:, None, None], eye * closed[:, None, None], masks[1][:, :, None] * masks[0][:, None, :])
    return _Bonds(eliminated[0], eliminated[1], keeps[0], keeps[1], spurious, small)


def _projected(pattern: SparsePattern, bonded: _Bonded, bonds: _Bonds, values):
    """P_W^T A P_T [nnz] of the matrix A of ``values`` [nnz] on ``pattern`` (`_Bonds`): diag(keep_left) A
    diag(keep_right) - diag(keep_left) A F_T - F_W^T A diag(keep_right) + F_W^T A F_T, the entries of A read where the
    plan found them (``bonded.left``, ``right``, ``both``); the rows of the left pivots and the columns of the right
    ones exactly zero."""
    padded = jnp.concatenate([values, jnp.zeros(values.shape[:-1] + (1,), values.dtype)])
    out = values * bonds.keep_left[pattern.rows] * bonds.keep_right[pattern.cols]
    b, x, a, target = bonded.left                                       # -diag(keep_left) A F_T
    terms = -bonds.keep_left[x][:, None, None] * jnp.einsum("ej,ejkl->ekl", padded[a], bonds.right[b])
    out = out.at[target].add(terms, mode="drop")
    b, x, a, target = bonded.right                                      # -F_W^T A diag(keep_right)
    terms = -bonds.keep_right[x][:, None, None] * jnp.einsum("ejkl,ej->ekl", bonds.left[b], padded[a])
    out = out.at[target].add(terms, mode="drop")
    b1, b2, a, target = bonded.both                                     # F_W^T A F_T
    terms = jnp.einsum("ejkl,ejm,emno->eklno", bonds.left[b1], padded[a], bonds.right[b2])
    return out.at[target].add(terms, mode="drop")


# ---------------------------------------------------------------------------------------------- a reduced model
def _reduced_system(reduced: ReducedModel, start, values, lumped, slip_damping, friction=True) -> LinearizedSystem:
    """`linearize` of a `ReducedModel` (task T02.5): K_T = K_r - W^T blockdiag(D) W, M_r and C_r, dense [m, m], on its
    reduced coordinates; the penalty only (the reduced model refuses ``"lagrange"``; the bonds of ``"augmented"``, which
    `linearize` eliminates on the slave dofs of a structure, would need an elimination in the reduced coordinates).
    ``slip_damping`` (task T02.10): C_r + W^T blockdiag(S) W, S the damping of the slip of the pairs. ``friction=False``
    (task T02.11): the contacts with a drive without their friction."""
    _check_flags(lumped, slip_damping, friction)
    if values is not None and not isinstance(values, dict):
        raise TypeError(f"linearize: values is a dict of named values or None, got {type(values).__name__} (a "
                        "reduced model takes none)")
    if lumped:
        raise ValueError("linearize: a reduced model keeps the consistent mass of its build (M_r = B^T M B): "
                         "lumped=True is not taken; linearize the structure for a lumped mass")
    if values:
        raise ValueError("linearize: a reduced model takes no values: its densities and dampings are frozen in it "
                         "(reduce again at those values, dj.reduction.reduce(basis, structure, values)), and its live "
                         "values change the equilibrium (give them to static_analysis(reduced, values), then linearize "
                         "its result)")
    structure = reduced.structure
    contacts = structure.topology.contacts
    for p in contacts:
        if p.method in BONDED:
            raise ValueError(f"linearize: the contact {p.contact!r} of the reduced model is of method {p.method!r}, "
                             "whose closed pairs are bonded: their elimination is on the slave dofs of a structure, "
                             "which a reduced model does not have; take method='penalty' for the reduced model, or "
                             "linearize the structure")
    q, state, status, given = _reduced_started(reduced, start)
    frozen = {f"{d.name}.{keyword}" for d in (structure.topology.declarations or {}).values() if d.kind in FROZEN
              for keyword in d.values}
    params, _ = reduced._merged({key: value for key, value in given.items() if key not in frozen}, "linearize")
    if contacts:
        _slid(structure, params, start, status)
    params = params if friction else _frictionless(contacts, params)
    symmetric = not any(p.friction is not None and p.drive is not None for p in contacts) or not friction
    d = structure.dofmap.dofs_per_node
    if _log.isEnabledFor(logging.INFO):
        platform = _devices.platform((reduced, params, q))
        pairs = int(reduced._rows.shape[0]) // d
        _log.info("linearize: a reduced model of %d dofs, %d contact pairs, dense matrices%s%s%s%s", reduced.n_dofs,
                  pairs, "" if symmetric else ", not symmetric (steady sliding under a drive: the complex modes, "
                  "modal_settings(symmetric=False))", _slipping(slip_damping, not symmetric, d),
                  _without(contacts, friction), _devices.suffix(platform))
    K, M, C = _reduced_matrices(reduced, params, q, state, status,
                                slip=bool(slip_damping) and not symmetric and d == 3)       # zero in plane
    host = reduced._host
    plan = _ReducedPlan(int(host.nodes.size), structure.dofmap.dofs_per_node, np.asarray(host.kept_slots))
    return LinearizedSystem(K, M, C, given, symmetric, None, None, plan, reduced._kept)


def _reduced_started(reduced: ReducedModel, start) -> tuple:
    """``(q [m], the state of the contact, the statuses [n_pairs] or None, the values)`` of a static result of the
    reduced model ``reduced``: its last increment on a load path, its values with those of that increment in place."""
    if not isinstance(start, StaticResult):
        raise TypeError(f"linearize: start is a StaticResult of static_analysis(reduced, ...), got "
                        f"{type(start).__name__}")
    if not isinstance(start.state, _ReducedState):
        raise ValueError("linearize: start is not a static result of a reduced model: linearize the reduced model at "
                         "static_analysis(reduced, values)")
    q, state, contact = start.state.coordinates, start.state.contact, start.contact
    path = dict(start.path or {})
    q = jnp.asarray(q)
    if q.ndim == 2 and path:                                            # a load path: its last increment
        q = q[-1]
        state, contact = jax.tree.map(lambda a: a[-1], (state, contact))
        path = {key: jnp.asarray(value)[-1] for key, value in path.items()}
    elif q.ndim >= 2:
        raise ValueError("linearize: this StaticResult holds cases of a jax.vmap: map the linearization over them, "
                         "jax.vmap(linearize, in_axes=(None, 0))(reduced, statics)")
    if q.shape != (reduced.n_dofs,):
        raise ValueError(f"linearize: start is not a static result of this reduced model: its coordinates are "
                         f"{list(q.shape)}, the model has {reduced.n_dofs}")
    status = None
    if reduced.structure.topology.contacts:
        n_pairs = int(reduced._rows.shape[0]) // reduced.structure.dofmap.dofs_per_node
        if contact is None or state is None:
            raise ValueError("linearize: the StaticResult start has no contact state, but the reduced model has "
                             "contacts: linearize a static analysis of this reduced model")
        status = jnp.asarray(contact.status)
        if status.shape != (n_pairs,):
            raise ValueError(f"linearize: start is not a static result of this reduced model: its contact statuses "
                             f"are {list(status.shape)}, the model has {n_pairs} contact pairs")
    elif contact is not None:
        raise ValueError("linearize: start is not a static result of this reduced model: it has contact pairs, the "
                         "model none")
    return q, state, status, {**(start.values or {}), **path}


@partial(jax.jit, static_argnames=("slip",))
def _reduced_matrices(reduced: ReducedModel, params, q, state, status, slip: bool = False) -> tuple:
    """``(K_T, M_r, C_r)`` dense [m, m] of a reduced model at its coordinates ``q`` (`_reduced_system`): K_T = K_r -
    W^T blockdiag(D) W, D the tangent of the law of each closed pair at the trial (stuck, or steady under a drive), as
    `_linearized` for a structure; the pairs open in ``status`` none. ``slip``: C_r + W^T blockdiag(S) W, S the
    damping of the slip of the closed pairs (`model.contact._pair_damping`; W^T blockdiag(S) W without C_r)."""
    structure = reduced.structure
    m = reduced.n_dofs
    K = _stiffness_matrix(reduced._stiffness, m)
    if not structure.topology.contacts:
        return K, reduced._mass, reduced._damping
    k = _contact._stiffnesses(structure, params)
    W = reduced._rows
    r = _motion(W, q, _contact._moved(structure, structure._lifting(params)))
    light = _light(structure.topology, structure.contact_geometry)
    D = _contact._pair_tangent(light, params, r, state, steady=True, at=r, stiffnesses=k)
    closed = status != _contact.OPEN
    opened = jnp.any(closed & (jnp.concatenate(k) > 0.0) & jnp.all(D == 0.0, axis=(1, 2)))
    D = jnp.where(closed[:, None, None], D, 0.0)
    rows = W.reshape(D.shape[0], D.shape[1], m)
    K = K - jnp.einsum("pim,pin->mn", rows, jnp.einsum("pij,pjn->pin", D, rows))
    C = reduced._damping
    if slip:
        S = _contact._pair_damping(light, params, r, state, at=r, stiffnesses=k)
        S = jnp.where(closed[:, None, None], S, 0.0)
        across = jnp.einsum("pim,pin->mn", rows, jnp.einsum("pij,pjn->pin", S, rows))
        C = across if C is None else C + across
    return eqx.error_if(K, opened, _OPENED), reduced._mass, C
