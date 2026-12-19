"""The explicit transient analysis of a `Structure` (steps X1 and X2 of the plan
``docs/plans/2026-11-26-time-integration.md``, decisions ``docs/decisions/2026-11-26-time-integration.md``,
``2026-11-27-explicit-transient.md`` and ``2026-11-27-explicit-contact.md``): central differences with their stable
step, also with contact, and the solvers of Diffrax on the first-order form, of a structure and of a reduced model
(task TR2, decision ``2026-12-04-reduced-adaptive.md``: the same `_FirstOrder`, `_FreeNorm`, `_Counted` and
`_stepping` on `analysis._reduced._ReducedSystem`).

    transient_settings(scheme="central-difference")   # lumped mass, steps of 0.9 times Irons' bound, no solve
    transient_settings(scheme="Tsit5")                # Diffrax's Tsit5 on y = (u, v), its adaptive steps
    transient_settings(scheme=diffrax.Kvaerno5(root_finder=optimistix.Newton(..., linear_solver=lineax.GMRES(...))))

**Central differences** (`integrators._schemes.CentralDifference`, wrapped in the energy balance
`_transient_system._Balanced`) take the lumped mass by default and need no linear solve. Their step is automatic
(`_stable_step`): in each interval of the path, the fewest uniform steps of at most 0.9 times the bound of the critical
step 2 / omega_max (sqrt(1 + xi^2) - xi), omega_max bounded by Irons' theorem (the largest eigenvalue of the cells,
each with its own mass: the frequencies of an assembly are below those of its cells; (E_c / rho_c) lambda(K_e(1),
M_e(1)) for a cell of the isotropic law, its eigenvalue at E = rho = 1 computed once for a batch over E and rho, task
P12), xi the damping ratio of Rayleigh's damping at that bound (the largest of the dampings of the cells); without
gradient (``jax.lax.stop_gradient``), traced: under ``jax.vmap`` over the values each case has its own number of
steps. ``substeps=k`` is a floor (task P6,
decision ``docs/decisions/2026-11-30-batch-transient.md``): at least k uniform steps per interval, more where the
stable step of a case needs it (n = max(k, ceil(L / h_stable)), never a step above the stable one); a k at least the
steps of the stiffest case of a batch gives every case of a ``jax.vmap`` the same steps (no masked step, the saves at
the same turn), and the steps of a case still depend on its values alone. They take the linear cells only (hex8,
tet4, quad4, tri3, whose lumped mass is the row sums of the consistent one): the quadratic cells and the reduced
integration are refused (deferred by the decision of 26/11).

**Central differences with contact** (step X2) take the penalty, with and without Coulomb's friction, in small and
large sliding, on the lumped mass: the hook of `model.contact` through `_transient_system._StructureSystem` (the forces
of the pairs at the displacements of the step from the slips of its start, the radial return at its end, the history
and the energy of step I2); in large sliding the margin search of `_StructureSystem.prepare`. Their stable step adds
to Irons' bound Weyl's term of the contact springs (`_springs_bound`: the springs of every pair closed and stuck,
normal and tangential, Gershgorin's row sums of M^-1/2 K_c M^-1/2, at the largest penalty of the path), and a contact
without damping of the stiffness logs a WARNING (`_undamped`). The augmented Lagrangian and the Lagrange multipliers
(their multipliers iterate within a step) and the consistent mass (the bound of the springs is on the lumped masses)
are refused there.

**The solvers of Diffrax** (``"Tsit5"``, ``"Dopri5"``, ``"Heun"``, ``"Kvaerno5"``..., by name or instance) integrate the
first-order form of the structure (`_FirstOrder`): y = (u, v, the energy integrals [3] ([4] with contact), the counts
[2]), the held dofs on their imposed motion, the correction evaluated at each stage, through the common term of the
protocol (`integrators._system.TERM`); `_Counted` wraps the solver of the user to count the steps and save the states
of the ends of the steps (`integrators._schemes._StepEnds`). An adaptive solver takes ``diffrax.PIDController(rtol,
atol)`` (its norm on the free dofs of u and v) clipped to the instants of the path (``diffrax.ClipStepSizeController``:
``step_ts``, or ``jump_ts`` with a support moving along samples, whose velocity jumps there); a solver of fixed steps
(``"Euler"``) takes ``substeps`` uniform steps per interval (`integrators._schemes.PathSteps`). They need a system
without history: with contact the frictionless penalty in small sliding (`model.contact._PENALTY`, an energy; friction,
the augmented Lagrangian, Lagrange multipliers and large sliding are refused for them, with the advice of a structural
scheme), y then holding the energy integrals [4]. Their limits: a support moving along samples takes the lumped mass
(the consistent one couples the free dofs to the accelerations of the support, which the first-order form does not see
on samples; given as functions of time, their accelerations are exact and every mass takes them, task TR4), and an
implicit solver of Diffrax (Kvaerno) with its dense Newton is refused above `DENSE_LIMIT` unknowns of the first-order
form (u and v on every dof), allowed with an iterative root finder (``optimistix.Newton`` with a Krylov solver of
lineax) and a WARNING.

**On a reduced model** (task TR2) the unknowns of y are the coordinates q and the imposed values [m + n_lifts] (the
held ones: those), u' = v, the coordinates' a = M_r^-1 (-F_q - B^T M L a_l) with a support moving as a function of
time (the inertia of the held masses, `_ReducedSystem.inertia`), the error of the steps measured on q and q' (rms, in
their units: those of the basis, not of a displacement, `_FreeNorm`), and the dense Newton of an implicit solver
counted on its unknowns, 2 (m + n_lifts) with the energy and the counts. The refusals that a structure and a reduced
model share: the contacts with a history (`_without_history`, one message) and the dense Newton (`_dense`); a reduced
model refuses besides a support moving along samples (its mass couples their accelerations to the coordinates,
`analysis.transient._reduced_analysis`).
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import partial
from typing import Any, ClassVar

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
from diffrax._root_finder import use_stepsize_tol

from dyna_jax.analysis._transient_system import _Balanced, _StructureSystem
from dyna_jax.integrators._schemes import CentralDifference, PathSteps, _Scheme, _StepEnds
from dyna_jax.integrators._system import TERM, SecondOrderState
from dyna_jax.model import contact as _contact
from dyna_jax.model.structure import _COMPONENTS, Structure, _plus, _Scaled

_log = logging.getLogger("dyna_jax.analysis.transient")

#: The structural schemes of `analysis.transient_settings` (Diffrax solvers of this library, chosen by name).
STRUCTURAL = ("generalized-alpha", "central-difference")
#: The cell types of central differences: the linear ones, whose lumped mass is the row sums of the consistent one.
LINEAR = ("hex8", "tet4", "quad4", "tri3")
#: The automatic step of central differences, as a fraction of the bound of their critical step.
SAFETY = 0.9
#: The dense Newton of an implicit solver of Diffrax (Kvaerno) is refused above this many unknowns of the first-order
#: form (2 n_free in the plan; here those of its y, u and v on every dof, the energy [3] ([4] with contact) and the
#: counts [2]): measured at step 0, 95.6 ms per step at 800 (the LU of the Jacobian at each step). The modal analysis
#: has its own limit (`linalg.eigen.DENSE_LIMIT`).
DENSE_LIMIT = 2000
#: The default tolerances of an adaptive solver of Diffrax (those of the integrator of matrices before task TR1).
RTOL, ATOL = 1e-7, 1e-9
#: The checkpoints of the reverse mode by default when the number of steps is not known before the solve (central
#: differences, whose stable step is traced; an adaptive solver of Diffrax): Diffrax's default for 1e5 steps,
#: floor(sqrt(2e5)) (measured at step 0 on 1e4 and 1e5 explicit steps: 6.6 and 9.0 times the forward run).
CHECKPOINTS = 447
#: A step of an adaptive solver below this fraction of the path stops its case (``diffrax.RESULTS.dt_min_reached``):
#: tolerances below the round-off of the model, a solve that would never end.
SMALLEST = 1e-12
#: The Krylov solvers of lineax that make the Newton of an implicit solver of Diffrax iterative (matrix-free).
_KRYLOV = (lx.GMRES, lx.BiCGStab, lx.CG, lx.NormalCG)


# ------------------------------------------------------------------------------------------- the choice of a scheme
def _diffrax_solver(scheme):
    """The instance of a solver of Diffrax given by its name or as an instance (checked by `_scheme`)."""
    return getattr(dfx, scheme)() if isinstance(scheme, str) else scheme


def _scheme(scheme):
    """``scheme`` checked: the name of a structural scheme (`STRUCTURAL`), the name of a solver of Diffrax of the
    first-order form (a class of ``diffrax`` built without arguments whose term is one ODE term), or such an instance.
    Raises ValueError (TypeError for another type)."""
    known = f"choose among {STRUCTURAL} or a solver of Diffrax of an ODE ('Tsit5', 'Dopri5', 'Heun', 'Kvaerno5'...)"
    if isinstance(scheme, str):
        if scheme in STRUCTURAL:
            return scheme
        found = getattr(dfx, scheme, None)
        if not (isinstance(found, type) and issubclass(found, dfx.AbstractSolver)):
            raise ValueError(f"transient_settings: scheme={scheme!r} unknown; {known}")
        try:
            solver = found()
        except TypeError:
            raise ValueError(f"transient_settings: scheme={scheme!r} is no solver that Diffrax builds without "
                             f"arguments (an abstract class, or a wrapper): give an instance; {known}") from None
        _ordinary(solver, scheme)
        return scheme
    if isinstance(scheme, _Scheme):
        raise ValueError(f"transient_settings: the structural schemes of an analysis are chosen by name, "
                         f"{STRUCTURAL} (rho_inf= for generalized-alpha), got an instance of "
                         f"{type(scheme).__name__}: the schemes of dyna_jax.integrators integrate a system of your "
                         "own (integrators.SecondOrderSystem) through diffrax.diffeqsolve")
    if isinstance(scheme, dfx.AbstractSolver):
        _ordinary(scheme, type(scheme).__name__)
        if jax.tree.leaves(eqx.filter(scheme, eqx.is_array)):
            raise ValueError(f"transient_settings: scheme={type(scheme).__name__} holds arrays: a setting is static "
                             "(hashed by the compilation), give its tolerances as Python numbers")
        return scheme
    raise TypeError(f"transient_settings: scheme is a name or a diffrax.AbstractSolver, got {type(scheme).__name__}")


def _ordinary(solver, name: str) -> None:
    if solver.term_structure is not dfx.AbstractTerm:
        raise ValueError(f"transient_settings: scheme={name!r} is a solver of Diffrax for other terms "
                         f"({solver.term_structure}): the first-order form of a structure is one ODE term "
                         "y' = f(t, y) (Tsit5, Dopri5, Dopri8, Heun, Bosh3, Kvaerno5, ImplicitEuler, Euler...)")


def _adaptive(scheme) -> bool:
    """Whether ``scheme`` (checked) is a solver of Diffrax of adaptive steps."""
    return scheme not in STRUCTURAL and isinstance(_diffrax_solver(scheme), dfx.AbstractAdaptiveSolver)


def _free_steps(scheme) -> bool:
    """Whether the steps of ``scheme`` are not known before the solve: central differences (their stable step is
    traced) and the adaptive solvers of Diffrax."""
    return scheme == "central-difference" or _adaptive(scheme)


def _combination(scheme, rho_inf, substeps, derivatives, preconditioner, backend, rtol, atol) -> None:
    """The settings that ``scheme`` (checked) has no use for, refused: rho_inf (generalized-alpha), substeps with an
    adaptive solver (its steps are its own; central differences take it as a floor, task P6), ``derivatives="both"``
    (Diffrax's `DirectAdjoint` needs the number of steps before the solve), the solve of the step matrix (the explicit
    schemes and the solvers of Diffrax have none), rtol and atol (an adaptive solver of Diffrax)."""
    name = scheme if isinstance(scheme, str) else type(scheme).__name__
    if scheme != "generalized-alpha" and rho_inf != 0.5:
        raise ValueError(f"transient_settings: rho_inf is the spectral radius of generalized-alpha: scheme={name!r} "
                         "has none (leave rho_inf=0.5)")
    if _adaptive(scheme) and substeps != 1:
        raise ValueError(f"transient_settings: scheme={name!r} is a solver of adaptive steps (they fall on the "
                         "instants of the path): leave substeps=1")
    if derivatives == "both" and _free_steps(scheme):
        raise ValueError(f"transient_settings: derivatives='both' (diffrax.DirectAdjoint) needs the number of steps "
                         f"before the solve, which scheme={name!r} chooses during it: take 'reverse' (jax.grad) or "
                         "'forward' (jax.jvp, jax.jacfwd)")
    if scheme != "generalized-alpha" and (preconditioner != "auto" or backend is not None):
        raise ValueError(f"transient_settings: preconditioner and backend set the solve of the step matrix of "
                         f"generalized-alpha: scheme={name!r} solves none (leave preconditioner='auto', backend=None)")
    for label, value in (("rtol", rtol), ("atol", atol)):
        if value is None:
            continue
        if not _adaptive(scheme):
            raise ValueError(f"transient_settings: {label} is a tolerance of the steps of an adaptive solver of "
                             f"Diffrax: scheme={name!r} has none (leave {label}=None)")
        number = not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))
        if not number or not 0.0 < value or (label == "rtol" and not value < 1.0):
            span = "in (0, 1)" if label == "rtol" else "> 0 (in the units of u and v)"
            raise ValueError(f"transient_settings: {label} must be a number {span}, got {value!r}")


def _lumped(scheme, mass) -> bool:
    """The mass of an analysis: ``mass`` given, else lumped for every scheme but generalized-alpha."""
    return mass == "lumped" if mass is not None else scheme != "generalized-alpha"


# -------------------------------------------------------------------------------- what a structure may not take
def _refused(structure: Structure, settings, path) -> None:
    """The refusals of the explicit schemes and of the solvers of Diffrax on ``structure`` (before any array): the
    contacts that they do not take (central differences take the penalty, with friction and in large sliding, on the
    lumped mass; the solvers of Diffrax the frictionless penalty in small sliding only, whose forces have no history),
    the cells of central differences, a support moving along samples with the consistent mass, the dense Newton of an
    implicit solver of Diffrax above `DENSE_LIMIT` (allowed with an iterative root finder, with a WARNING)."""
    scheme = settings.scheme
    if scheme == "generalized-alpha":
        return
    name = scheme if isinstance(scheme, str) else type(scheme).__name__
    topology = structure.topology
    lumped = _lumped(scheme, settings.mass)
    if topology.contacts:
        contacts = list(structure.contacts)
        exact = [p.contact for p in topology.contacts if p.method != "penalty"]
        if scheme == "central-difference" and exact:
            raise ValueError(f"transient_analysis: central differences take the contacts of method 'penalty': the "
                             f"contacts {exact} of method 'augmented' or 'lagrange' find their multipliers by "
                             "iterations within a step (the outer fixed point of the augmented Lagrangian, the "
                             "bordered system of the Lagrange multipliers), which an explicit step does not make; give "
                             "them method='penalty', or take 'generalized-alpha'")
        if scheme == "central-difference" and not lumped:
            raise ValueError(f"transient_analysis: central differences with contact (the contacts {contacts}) take the "
                             "lumped mass (mass='lumped' or None): the bound of their stable step on the springs of "
                             "the pairs is that of the lumped masses of their nodes; take 'generalized-alpha' for the "
                             "consistent mass")
        if scheme != "central-difference":
            _without_history(structure, name)
    if scheme == "central-difference":
        beams = [b.keys[0][1].rsplit(".", 1)[0] for b in topology.discrete if b.formulation == "beam"]
        if beams:
            raise ValueError("transient_analysis: central differences take the trusses, not the beams (the "
                             f"elements {sorted(set(beams))}): the lumped inertia of the rotations of a beam, rho I L "
                             "/ 2, gives a stable step of the order of the time a wave takes to cross the section, "
                             "minuscule without a scaling of the rotary inertia (deferred); take 'generalized-alpha'")
        shells = [b.keys[0][1].rsplit(".", 1)[0] for b in topology.discrete if b.formulation == "shell"]
        if shells:
            raise ValueError("transient_analysis: central differences do not take the shells (the elements "
                             f"{sorted(set(shells))}): the inertia of their rotations, rho t^3 / 12, gives a stable "
                             "step of the order of the time a wave takes to cross the thickness, minuscule without a "
                             "scaling of the rotary inertia (deferred); take 'generalized-alpha'")
        other = sorted({ref.name for ref in topology.full_references if ref.name not in LINEAR})
        if other:
            raise ValueError(f"transient_analysis: central differences take the linear cells {LINEAR} (their lumped "
                             f"mass is the row sums of the consistent one), the structure has {other}: the quadratic "
                             "cells in explicit are deferred by the decision of 26/11 (take 'generalized-alpha', or a "
                             "solver of Diffrax such as 'Tsit5')")
        reduced = [ref.name for ref, full in zip(topology.references, topology.full_references) if ref is not full]
        if reduced:
            raise ValueError(f"transient_analysis: central differences take the full integration, the structure has "
                             f"{sorted(set(reduced))} cells in reduced integration")
    moving = sorted(key for key, _ in topology.lifting if isinstance(path, Mapping) and key in path)
    sampled = [key for key in moving if not callable(path[key])]
    if sampled and not lumped:
        raise ValueError(f"transient_analysis: the imposed displacements {sampled} move along the path: scheme={name!r}"
                         " takes the lumped mass then (mass='lumped'), the consistent one couples the free dofs to "
                         "the accelerations of the support, which the explicit schemes do not see on samples (the "
                         "impulses of their linear interpolation at the instants); or give them as functions of time "
                         "(their accelerations exact), or take 'generalized-alpha'")
    _related(structure, name, path, moving)
    if scheme == "central-difference":
        return
    _dense(scheme, 2 * structure.dofmap.n_dofs + (6 if topology.contacts else 5),    # y: u, v, energy, counts
           "u and v on every dof, the energy and the counts")


def _without_history(structure: Structure, name: str) -> None:
    """The contacts that a solver of Diffrax refuses, on a structure and on a reduced model (one message): those with a
    history (friction, large sliding, the augmented Lagrangian, the Lagrange multipliers), which the first-order form
    y = (u, v) does not hold; it takes the frictionless penalty in small sliding (`model.contact._PENALTY`: the forces
    of an energy of u)."""
    if structure.topology.contacts and _contact._hook(structure) is not _contact._PENALTY:
        raise ValueError(f"transient_analysis: the model has contacts {list(structure.contacts)} with a history "
                         f"(friction, large sliding, the augmented Lagrangian or Lagrange multipliers): a solver of "
                         f"Diffrax (scheme={name!r}) integrates the first-order form y = (u, v), which holds no "
                         "history (it takes the frictionless penalty in small sliding, an energy); take a structural "
                         "scheme: 'generalized-alpha' (every contact) or 'central-difference' (the penalty, with "
                         "friction; on a structure in large sliding too)")


def _dense(scheme, unknowns: int, what: str) -> None:
    """The dense Newton of an implicit solver of Diffrax (Kvaerno) ``scheme`` refused above `DENSE_LIMIT` ``unknowns``
    of the first-order form (``what`` says them: those of a structure, of a reduced model), allowed with an iterative
    root finder (``optimistix.Newton`` with a Krylov solver of lineax), with a WARNING."""
    solver = _diffrax_solver(scheme)
    if not isinstance(solver, dfx.AbstractImplicitSolver) or unknowns <= DENSE_LIMIT:
        return
    name = scheme if isinstance(scheme, str) else type(scheme).__name__
    iterative = isinstance(solver.root_finder, optx.Newton) and isinstance(solver.root_finder.linear_solver, _KRYLOV)
    if not iterative:
        raise ValueError(f"transient_analysis: scheme={name!r} solves its stages by a dense Newton on the {unknowns} "
                         f"unknowns of the first-order form ({what}), above DENSE_LIMIT = {DENSE_LIMIT}: give it an "
                         f"iterative root finder, diffrax.{type(solver).__name__}(root_finder=optimistix.Newton(rtol, "
                         "atol, linear_solver=lineax.GMRES(rtol, atol))), or take 'generalized-alpha', the implicit "
                         "scheme of structures and of reduced models")
    _log.warning("transient analysis: %s on %d unknowns of the first-order form solves its stages by a matrix-free "
                 "Newton: slow on a structure (measured at step 0: 50 ms per step on 800 unknowns, half of the steps "
                 "rejected without damping) and on a reduced model; 'generalized-alpha' is the implicit scheme of "
                 "structures and of reduced models", name, unknowns)


def _related(structure: Structure, name: str, path, moving: list) -> None:
    """The refusals of the linear relations (`model.Setup.constraint`, `bond`) by the explicit schemes and the solvers
    of Diffrax: a second member on the path, or an imposed displacement on the path that enters a relation (the slave
    follows T_S q of its masters there, not the accelerations of its imposed part, B_S u_P + V_S v), and with central
    differences a contact when a slave has two masters (T^T M_L T is not diagonal: the bound of the contact springs of
    its stable step is on diagonal masses; the solvers of Diffrax choose their steps and take the conjugate gradient
    of T^T M_L T)."""
    topology, dofmap = structure.topology, structure.dofmap
    relations = dofmap._relations
    if relations is None:
        return
    given = path if isinstance(path, Mapping) else {}
    values = sorted(key for key, _ in topology.relation_values if key is not None and key in given)
    held = set(relations.held_cols.tolist())
    d = dofmap.dofs_per_node
    coupled = [key for key, nodes in topology.lifting
               if key in moving and
               held & set((d * np.asarray(nodes) + _COMPONENTS.index(key.rsplit(".", 1)[1])).tolist())]
    if values or coupled:
        moved = values + coupled
        raise ValueError(f"transient_analysis: {moved} move along the path and impose the motion of slaves of linear "
                         f"relations: the imposed motion of a slave takes 'generalized-alpha' (scheme={name!r} "
                         "moves the slaves with their masters only)")
    if name == "central-difference" and topology.contacts and not dofmap._diagonal_lumping:
        owners = ", ".join(dict.fromkeys(topology.relation_owners))
        raise ValueError(f"transient_analysis: a slave of the linear relations ({owners}) has two masters, so that the "
                         f"lumped mass of the free dofs T^T M T is not diagonal, and the structure has contacts: the "
                         f"bound of the stable step on their springs takes diagonal masses; take 'generalized-alpha' "
                         f"(scheme={name!r})")


def _undamped(structure: Structure, params, settings, path) -> None:
    """The WARNING of central differences with contact whose highest frequencies nothing damps: a cell of the contacts
    (`_contact_cells`) without a damping of the stiffness: in no damping, or in one without stiffness (beta = 0, known
    when the values are concrete; a mass damping alpha M does not reach omega_max). A pair that opens and closes within
    a step leaves its spring with energy that the motion did not give it, and the vibrations that it starts stay: the
    prototype of 26/11 measured the energy balance of the block on the incline drifting by its whole kinetic energy
    without damping, by 3e-5 of it with beta = 2e-6 s, about 2 / omega_max (beta omega_max / 2 = 1: the highest
    frequency damped critically, the rigid motion not at all). The WARNING gives that beta, 2 / omega with omega the
    bound of omega_max of the stable step (`_highest`), when the values are concrete (and omega a positive number: a
    cell without mass raises later), and where to put it: the dampings of the cells of the contacts whose stiffness is 0
    (the damping of the structure, the materials), or the materials of those of no damping. A damping whose stiffness is
    traced (``jax.jit``, ``jax.vmap`` over it) is taken as damping: its value is not known at the trace (the others of
    the cells of the contacts are checked), and the WARNING is said once per trace, not per case. Nothing is computed
    when the logger does not take WARNINGs."""
    if settings.scheme != "central-difference" or not structure.topology.contacts:
        return
    if not _log.isEnabledFor(logging.WARNING):
        return
    t = structure.topology
    names, index = t.damping, t.damping_cells
    if names is None:
        how = "Setup.damping(stiffness=beta)"
    else:
        kinds = t.declarations
        if index is None:
            damping = np.zeros(1, np.int64) if t.damping_slots else np.full(1, -1, np.int64)
        else:
            damping = index[_contact_cells(structure)]
        regional = structure._slot_values(params, "stiffness")               # the stiffness term of each slot
        whole = structure._global_value(params, "stiffness")

        def small(x):
            return not isinstance(x, jax.core.Tracer) and not np.asarray(x) > 0.0

        zero, defined = [], []
        for i in np.unique(damping):
            total = whole if i < 0 else regional[i] if whole is None else _plus(regional[i], whole)
            if total is None or not small(total):
                continue
            involved = [] if i < 0 else [names[j] for j in t.damping_slots[i]]
            involved += [] if whole is None else [t.damping_global]
            for name in involved:
                (defined if kinds[name].kind == "material" else zero).append(name)
        zero, defined = list(dict.fromkeys(zero)), list(dict.fromkeys(defined))
        none = int(np.sum(damping < 0)) if whole is None else 0
        if not zero and not defined and not none:
            return
        pieces = ["Setup.damping(stiffness=beta)"] if zero else []
        if defined:
            pieces.append(f"damping_stiffness=beta in the material{'s' * (len(defined) > 1)} "
                          f"{', '.join(map(repr, defined))}")
        if none:
            pieces.append(f"damping_stiffness=beta in the materials of the {none} cells of the contacts in no "
                          "damping (or Setup.damping(stiffness=beta) for the whole structure)")
        how = " and ".join(pieces)
    omega = np.nan if _traced(structure, params, path) else float(_compiled_highest(structure, params, lumped=True,
                                                                                    path=path))
    if np.isfinite(omega) and omega > 0.0:
        advice = (f"beta = {2.0 / omega:.3g} s = 2 / omega_max (omega_max {omega:.4g} rad/s, the bound of the stable "
                  "step)")
    else:
        advice = "beta = 2 / omega_max of each case (the bound of its stable step)"
    _log.warning("transient analysis: central differences with the contacts %s and no damping of the stiffness: the "
                 "pairs that open and close within a step give their springs energy that nothing takes out, and the "
                 "energy balance drifts by the order of the kinetic energy (measured on the block of the prototype of "
                 "26/11: by its whole kinetic energy); %s, with %s, damps the highest frequency critically and not "
                 "the rigid motion (the stable step times sqrt(2) - 1)", list(structure.contacts), how, advice)


def _contact_cells(structure: Structure) -> np.ndarray:
    """The cells of the contacts (host): those of their slave facets and the master cell of each pair, and in large
    sliding the cells of every facet of the master surface (its pairs found again along it): the cells that hold all
    the nodes of a facet of it."""
    t = structure.topology
    pieces = []
    for p in t.contacts:
        pieces += [p.facet_cells, p.cell]
        if p.sliding == "large":
            surface, size = np.unique(p.surface), p.surface.shape[1]
            pieces += [cells[np.isin(conn, surface).sum(axis=1) >= size]
                       for cells, conn in zip(t.cells, t.connectivities)]
    return np.unique(np.concatenate(pieces))


# --------------------------------------------------------------------------------------------- the stable step
#: The bisections of `_sturm_largest`: the interval of the largest eigenvalue, at most twice the norm of the matrix
#: (Gershgorin), halved down to the round-off of the Sturm counts (2^-64 of it).
BISECTIONS = 64


def _sturm_largest(d, e):
    """The largest eigenvalue of the symmetric tridiagonal matrices of diagonals ``d`` [..., m] and off-diagonals
    ``e`` [..., m - 1], by bisection on the Sturm count (the inertia of T - x I by its LDL^T, all pivots negative when
    every eigenvalue is below x; each pivot below the smallest magnitude taken as minus it before it is counted, as
    LAPACK's bisection does)
    from [max d, Gershgorin's bound], `BISECTIONS` times: the upper end, within the round-off of the counts (a few
    ulps of the norm; measured 2e-15 of the eigenvalue of LAPACK's eigh on the cells of a hex8 beam). The matrices
    are scaled by a power of 2 (exact) to entries of magnitude at most 1, so that e^2 neither overflows nor
    underflows."""
    m = d.shape[-1]
    largest = jnp.maximum(jnp.max(jnp.abs(d), axis=-1), jnp.max(jnp.abs(e), axis=-1, initial=0.0))
    scale = jnp.ldexp(jnp.ones_like(largest), jnp.frexp(largest)[1])[..., None]       # largest in [scale / 2, scale)
    d, e = d / scale, e / scale
    radius = jnp.abs(e)
    zero = jnp.zeros_like(d[..., :1])
    lo = jnp.max(d, axis=-1)                                     # a Rayleigh quotient of a unit vector
    hi = jnp.max(d + jnp.concatenate([radius, zero], -1) + jnp.concatenate([zero, radius], -1), axis=-1)
    e2 = e * e
    pivmin = jnp.finfo(d.dtype).tiny * jnp.maximum(1.0, jnp.max(e2, axis=-1, initial=0.0))

    def pivot(q):                                                # a pivot below pivmin: minus pivmin
        return jnp.where(jnp.abs(q) < pivmin, -pivmin, q)

    def below(x):                                                # every eigenvalue below x: every pivot negative
        q = pivot(d[..., 0] - x)
        negative = q < 0.0
        for i in range(1, m):           # unrolled: m <= 24 (the linear cells of central differences, hex8 the largest)
            q = pivot(d[..., i] - x - e2[..., i - 1] / q)
            negative = negative & (q < 0.0)
        return negative

    def bisect(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        under = below(mid)
        return jnp.where(under, lo, mid), jnp.where(under, mid, hi)

    return jax.lax.fori_loop(0, BISECTIONS, bisect, (lo, hi))[1] * scale[..., 0]


def _largest(A):
    """The largest eigenvalue of symmetric matrices [..., m, m]: on the CPU LAPACK's tridiagonal reduction then
    `_sturm_largest` (its eigh computes the eigenvectors too: 3.5 to 4.5 times slower on the cells of a hex8 beam,
    task P4), elsewhere ``eigvalsh`` (the batched eigh of cuSOLVER)."""
    def bisected(A):
        _, d, e, _ = jax.lax.linalg.tridiagonal(A, lower=True)
        return _sturm_largest(d, e)

    return jax.lax.platform_dependent(A, cpu=bisected, default=lambda A: jnp.linalg.eigvalsh(A)[..., -1])


def _cell_bound(stiffness, mass, lumped: bool):
    """The largest eigenvalue of K_e x = lambda M_e x of one cell: M_e the lumped masses of its dofs [d n] or its
    consistent mass [d n, d n]."""
    if lumped:
        scale = 1.0 / jnp.sqrt(mass)
        A = scale[:, None] * stiffness * scale[None, :]
    else:
        L = jnp.linalg.cholesky(mass)
        A = jax.scipy.linalg.solve_triangular(L, jax.scipy.linalg.solve_triangular(L, stiffness, lower=True).T,
                                              lower=True)
    return _largest(0.5 * (A + A.T))


def _springs_bound(structure: Structure, params, path=None):
    """Weyl's term of the contact springs in the bound of omega_max^2 (without gradient): Gershgorin's largest row sum
    of M^-1/2 K_s M^-1/2 on the free dofs, M the lumped mass and K_s the springs of every pair closed and stuck, normal
    and tangential, at the pairing of the build (`model.contact._springs_term`), their stiffnesses at the largest
    penalty of the ``path`` (the values of its instants [n_t, ...]: the penalty interpolated linearly in time is
    largest at an instant, k grows with it)."""
    if path:
        peaks = {p.penalty: jnp.max(path[p.penalty], axis=0) for p in structure.topology.contacts if p.penalty in path}
        params = {**params, **peaks}
    return _contact._springs_term(structure, params)


def _room(structure: Structure, params, step, path=None, stiffness=None):
    """The largest Weyl's term of the springs that the step ``step`` of central differences tolerates on the lumped
    mass (without gradient): lambda = (4 - 2 alpha h) / (h (h + 2 beta)), the largest omega^2 whose critical step 2 /
    (sqrt(omega^2 + c^2) + c), c = (alpha + beta omega^2) / 2, is h, the smallest over the dampings of the cells (the
    bound of `_stable_step`), minus Irons' bound of the cells. The step of a contact in large sliding is bounded with
    the pairing of the build: `_transient_system._StructureSystem` checks the springs of the current pairing against
    this room at each step. ``stiffness``: the element stiffness of the analysis (`_cells_square`)."""
    structure, params, h = jax.lax.stop_gradient((structure, params, step))
    rayleigh = structure._rayleigh(params)
    alpha, beta = (jnp.zeros(1), jnp.zeros(1)) if rayleigh is None else rayleigh   # [r]: the smallest room of them
    return jnp.min((4.0 - 2.0 * alpha * h) / (h * (h + 2.0 * beta))) - _cells_square(structure, params, lumped=True,
                                                                                     stiffness=stiffness)


def _cells_square(structure: Structure, params, *, lumped: bool, chunk: int = 256, stiffness=None):
    """Irons' bound of the largest eigenvalue of (K, M), without gradient: the largest over the cells of their own
    (`_cell_bound`, their element matrices by chunks of ``chunk`` cells); ``stiffness`` the element stiffness of every
    block when the analysis has it (`model.Structure._element_stiffness` with ``scaled``: the K_e of K), else computed
    so. A block of a law with a scale (`model.structure._Scaled`: K_e = E_c K_e(1), task P12) takes the eigenvalue of
    its unit K_e with the mass of its cells at rho = 1 (built from ones, never M_e / rho), lambda_c = (E_c / rho_c)
    lambda(K_e(1), M_e(1)), exact (the mass is linear in rho, lumped or consistent; a few ulps apart in floats): under
    ``jax.vmap`` over E and rho the eigenvalues of the cells are computed once for the batch. A cell without mass
    (rho = 0) gives an infinite bound (NaN when its E is 0 too), so that `_stable_step` raises either way, as with K_e
    whole (NaN). A truss (`elements.beam`, task T04.6) adds its own exactly, the largest eigenvalue of its stiffness
    on its mass: 4 E / (rho L^2) on its lumped mass (its critical step L / c, c = sqrt(E / rho)), 12 E / (rho L^2) on
    its consistent one (review of T04.6: the lumped value let a consistent run diverge, its step 1.56 times the
    critical one)."""
    structure, params, stiffness = jax.lax.stop_gradient((structure, params, stiffness))
    d = structure.dofmap.dimension
    stiffness = structure._element_stiffness(params, scaled=True) if stiffness is None else stiffness
    rho = structure._block_values(params, "rho")
    unit = [jnp.ones(r.shape, r.dtype) if isinstance(K_e, _Scaled) else r for K_e, r in zip(stiffness, rho)]
    masses = structure._cell_masses(params, unit) if lumped else structure._element_mass(params, unit)
    largest = []
    for K_e, M_e, r in zip(stiffness, masses, rho):
        scale = None
        if isinstance(K_e, _Scaled):
            K_e, scale = K_e
        if lumped:
            M_e = jnp.repeat(M_e, d, axis=1)                     # the dofs of a cell are node-major, a d + i
        bound = jax.lax.map(lambda km: _cell_bound(*km, lumped), (K_e, M_e), batch_size=min(chunk, K_e.shape[0]))
        largest.append(jnp.max(bound if scale is None else scale / r * bound))
    for b, x in zip(structure.topology.discrete, structure.discrete_nodes):
        if b.formulation == "truss":                  # K_e on rho A L / 2 I (lumped), on rho A L / 6 [[2, 1], [1, 2]]
            E, rho = structure._line_values(params, b, "E", "rho")
            length = jnp.linalg.norm(x[:, 1] - x[:, 0], axis=-1)
            largest.append(jnp.max((4.0 if lumped else 12.0) * E / (rho * length ** 2)))
    return (jnp.max(jnp.stack(largest)) if largest else 0.0) + _springs_term(structure, params)


def _springs_term(structure: Structure, params):
    """Weyl's term of the discrete springs (`elements.discrete`) in a bound of omega_max^2 of the lumped model, without
    gradient: the largest of Gershgorin's row sums of M^-1/2 K_s M^-1/2 on the free dofs, M the lumped mass (that of
    the continuous cells and the point masses) and K_s the springs of every block, the sum of their |K_e| entries
    (`model.Structure._discrete_rows`); 0 without a spring. lambda_max(A + B) <= lambda_max(A) + lambda_max(B) adds it
    to Irons' bound of the cells. A node of a spring without mass gives an infinite term (a zero lumped mass: the
    step is then not a positive number, `_stable_step` raises); with linear relations M_q^-1/2 |T|^T |K_s| |T|
    M_q^-1/2, as `model.contact._springs_term`."""
    if not any(b.formulation == "spring" for b in structure.topology.discrete):
        return 0.0
    structure, params = jax.lax.stop_gradient((structure, params))
    dofmap = structure.dofmap
    if dofmap._relations is not None:
        s = 1.0 / jnp.sqrt(structure._lumped_mass(params).diagonal())          # M_q^-1/2 1 on the free dofs
        rows = structure._discrete_rows(params, dofmap._expand(s, absolute=True))
        return jnp.max(s * dofmap._project(rows, absolute=True))
    masses = structure._lumped(params).reshape(-1)                                   # [n_dofs], every dof
    scale = dofmap.expand(1.0 / jnp.sqrt(dofmap.restrict(masses)))              # M^-1/2 1, zero on the held dofs
    return jnp.max(dofmap.restrict(scale * structure._discrete_rows(params, scale)))


def _highest(structure: Structure, params, *, lumped: bool, path=None, chunk: int = 256, stiffness=None):
    """The bound of the highest frequency omega_max of (K + K_c, M), without gradient: the square root of Irons' bound
    of the cells (`_cells_square`) plus with contact Weyl's term of the springs (`_springs_bound`, at the largest
    penalty of the ``path``): lambda_max(A + B) <= lambda_max(A) + lambda_max(B) for the symmetric M^-1/2 K M^-1/2
    and M^-1/2 K_c M^-1/2, K_c any stiffness of the pairs (open, closed, stuck, sliding). ``stiffness``: that of
    `_cells_square`."""
    square = _cells_square(structure, params, lumped=lumped, chunk=chunk, stiffness=stiffness)
    if structure.topology.contacts:
        square = square + _springs_bound(structure, params, path)
    return jnp.sqrt(square)


def _stable_step(structure: Structure, params, *, lumped: bool, path=None, chunk: int = 256, stiffness=None):
    """The automatic step of central differences: `SAFETY` x 2 / omega (sqrt(1 + xi^2) - xi), omega the bound of
    omega_max (`_highest`: Irons' bound of the cells, with contact plus Weyl's term of the springs of every pair closed
    and stuck at the largest penalty of the ``path``), and xi = alpha / (2 omega) + beta omega / 2 the damping ratio
    of Rayleigh's damping there, the largest of the dampings of the cells (the critical step of central differences,
    whose damping takes v_n+1/2, decreases with omega and with xi: the bound gives a step below the critical one).
    With several dampings, the scheme is stable when M - h C / 2 - h^2 (K + K_c) / 4 is positive definite (its energy,
    with the effective mass M - h C / 2 and the damping C centred, decreases); with K_e <= I M_e on each cell (I
    Irons' bound) and K_c <= W M (W Weyl's term of the springs), that matrix is at least the sum over the cells of
    (1 - h alpha_c / 2 - h beta_c I / 2 - h^2 (I + W) / 4) M_e, positive when h is below the critical step of omega^2
    = I + W at the ratio of each damping, so at the largest one. Without gradient, traced (a scalar per case under
    ``jax.vmap``). Raises at run time when it is not a positive number: a cell without mass (rho = 0).
    ``stiffness``: the element stiffness of the analysis (`_cells_square`), else computed."""
    structure, params = jax.lax.stop_gradient((structure, params))
    omega = _highest(structure, params, lumped=lumped, path=path, chunk=chunk, stiffness=stiffness)
    xi = jnp.zeros_like(omega)
    rayleigh = structure._rayleigh(params)
    if rayleigh is not None:
        alpha, beta = rayleigh                                    # [r]: the largest ratio of the dampings there
        xi = jnp.max(alpha / (2.0 * omega) + beta * omega / 2.0)
    step = SAFETY * 2.0 / (omega * (jnp.sqrt(1.0 + xi**2) + xi))      # 2 / omega (sqrt(1 + xi^2) - xi)
    return eqx.error_if(step, ~(jnp.isfinite(step) & (step > 0.0)),
                        "transient_analysis: the stable step of central differences is not a positive number: every "
                        "cell needs a mass (rho > 0) and finite values (Irons' bound takes the mass of each cell)")


# ---------------------------------------------------------------------------------------- the work of a support
def _held_kinetic(system, v):
    """The kinetic energy of the held dofs, v_h . M v_h / 2 (zero without held dofs, and on supports that do not
    move)."""
    if system.held is None:
        return jnp.zeros((), v.dtype)
    v = jnp.where(system.held, v, 0.0)
    return 0.5 * jnp.vdot(v, system.inertia(v))


def _moving(system) -> bool:
    """Whether a support of the system moves along samples: a value of its imposed motions (``_supports()``: the
    second members of the linear relations on the path are refused before, `_related`; a matrix model has none) is on
    the path, interpolated linearly (its velocity jumps at the instants). Given as functions of time (the system's
    ``exact_motion``), the velocity and the acceleration of the supports are those of the functions: no jump."""
    return system.path is not None and not system.exact_motion() and \
        any(key in system.path.ys for key in system._supports())


class _HeldWork(_Balanced):
    """Central differences with their energy balance (`_transient_system._Balanced`), whose work counts that of a
    moving support on its held masses: their velocity is that of the path interpolated linearly, constant in an
    interval and jumping at its instants, so that their kinetic energy changes there, by an impulse of the support
    that the forces of the steps (a = 0 on the held dofs) do not carry; each step adds that change to the work. Taken
    only when a support moves along samples (`_moving`): on fixed supports the velocity of the held dofs is exactly
    zero, and so is that impulse (`_Balanced` alone, the same results bit for bit); given as functions of time, their
    accelerations carry the inertia of the held masses in the applied forces of the steps (`_Balanced` alone)."""

    def _made(self, terms, t0, t1, y0, args, solver_state, made_jump):
        y1, error, _, solver_state, result = super()._made(terms, t0, t1, y0, args, solver_state, made_jump)
        impulse = _held_kinetic(args, y1.v) - _held_kinetic(args, y0.v)
        y1 = y1._replace(history={**y1.history, "energy": y1.history["energy"].at[1].add(impulse)})
        return y1, error, dict(y0=y0, y1=y1), solver_state, result


# ---------------------------------------------------------------------------------------- the first-order form
class _FirstOrder(eqx.Module):
    """The first-order form of a `_transient_system._StructureSystem` for the solvers of Diffrax (the ``args`` of
    ``diffrax.diffeqsolve``): y = (u, v, energy [3], counts [2]), u and v [n_nodes, d] on every dof; with contact (the
    frictionless penalty in small sliding: its forces those of the energy of the springs at u, no history) energy
    [4], the dissipation of a friction that it has not staying zero. The same form of the system of a reduced model
    (`analysis._reduced._ReducedSystem`, task TR2): u and v its unknowns [m + n_lifts], the coordinates then the
    imposed values (the held ones), its correction None, its contact read without a state (``forces(t, u, v, None,
    None)``: the history None, the frictionless penalty of the rest).

    The held dofs follow their imposed motion: u the path at t, v its velocity (``jax.jvp`` of the linear interpolation
    in t: a step that ends on an instant of a moving support stops just before it, ``jump_ts``, so that the velocity is
    that of its interval; given as functions of time, u, v and a those of the functions, the system's ``motion``, no
    ``jump_ts``). The free dofs: u' = v, v' = M^-1 (-F(t, u, v)) (with functions, M^-1 (-F - M a_h) + a_h: the inertia
    of the held masses, which a consistent mass couples to the free dofs), the correction evaluated at (t, u, v) at each
    stage; energy' = (0, P . v, C v . v), the power of the applied forces P (the loads, the correction and on the held
    dofs the supports, `_StructureSystem._applied`) and of the damping, so that `_StructureSystem.energies` makes the
    balance of `TransientResult.energy`; counts' = 0 (`_Counted` adds the steps). On samples the work in y is that of
    the applied forces minus the kinetic energy of the held dofs (`_held_kinetic`), continuous where the velocity of a
    moving support jumps (the instants of the path: an impulse of the support on its held masses), so that the work of
    a state (`state`) counts that impulse; with functions the power of the supports holds the inertia of the held
    masses, and the work in y is that of the applied forces alone."""

    system: Any

    def _kinematics(self, t, u, v):
        """(u, v, a_h) at t, the held dofs on their motion; a_h the acceleration of the motion (zero on the free dofs)
        when it is given as functions of time, None otherwise."""
        system = self.system
        if system.held is None:
            return u, v, None
        if system.exact_motion():
            imposed, velocity, accelerated = system.motion(t)
        else:
            imposed, velocity = jax.jvp(system.imposed, (t,), (jnp.ones_like(t),))
            accelerated = None
        return jnp.where(system.held, imposed, u), jnp.where(system.held, velocity, v), accelerated

    def _motion(self, t, u, v):
        """(u, v, a, F, the history of the instant) at t, the held dofs on their motion."""
        system = self.system
        u, v, accelerated = self._kinematics(t, u, v)
        forces = system.forces(t, u, v, None, None)
        if accelerated is None:
            a = system.inverse_mass(-forces)
        else:
            a = system.inverse_mass(-forces - system.inertia(accelerated)) + accelerated
        history = {} if system.correction is None else {"correction": system._evaluated(t, u, v)}
        return u, v, a, forces, history

    def vector_field(self, t, y):
        u, v, energy, counts = y
        u, v, a, forces, history = self._motion(t, u, v)
        applied = self.system._applied(t, u, a, forces, history)
        power = jnp.zeros_like(energy).at[1].set(jnp.vdot(applied, v)).at[2].set(jnp.vdot(self.system._damping(v), v))
        return v, a, power, jnp.zeros_like(counts)

    def state(self, t, y):
        """The `integrators.SecondOrderState` of y at t (what `transient_analysis` saves): u, v, a, the forces F, the
        history {"applied", "energy", "correction" with a correction, "contact" and "contact_step" with contact (None:
        the frictionless penalty in small sliding has no state)}, the counts."""
        u, v, energy, counts = y
        u, v, a, forces, history = self._motion(t, u, v)
        if not self.system.exact_motion():              # samples: the impulses of the supports (the class)
            energy = energy.at[1].add(_held_kinetic(self.system, v))
        history = {**history, "applied": self.system._applied(t, u, a, forces, history), "energy": energy}
        if self.system.hook is not None:
            history.update(contact=None, contact_step=None)
        return SecondOrderState(u, v, a, forces, history, counts)


class _FreeNorm(eqx.Module):
    """The norm of the errors of an adaptive solver of Diffrax on the first-order form: the root mean square of those
    of u and v on their free unknowns (the held dofs follow their motion, the energy integrals and the counts are no
    state of the motion): the free dofs of a structure (``dofmap``), the norm of the integrator of matrices before task
    TR1 on the same unknowns; the coordinates q and q' of a reduced model (``dofmap`` None, its first ``m`` unknowns;
    task TR2), in their own units (a basis orthonormal in M gives q the units of sqrt(mass) times a length), so that
    ``atol`` is in those units there (`_norm`)."""

    dofmap: Any = eqx.field(static=True)
    m: int | None = eqx.field(static=True, default=None)

    def _free(self, x):
        return x[:self.m] if self.dofmap is None else self.dofmap.restrict(x)

    def __call__(self, y):
        return optx.rms_norm((self._free(y[0]), self._free(y[1])))


def _norm(system) -> _FreeNorm:
    """The `_FreeNorm` of a structure system (its free dofs) or of the system of a reduced model (its coordinates: a
    choice of task TR2, the rule of the structure on the unknowns of the model rather than the displacements of its kept
    nodes, which a reduced model need not keep where the motion is)."""
    if isinstance(system, _StructureSystem):
        return _FreeNorm(system.structure.dofmap)
    return _FreeNorm(None, system.m)


class _Counted(dfx.AbstractSolver):
    """A solver of Diffrax on the first-order form (`_FirstOrder`) whose steps also count themselves (counts + (0, 1)
    at each step: the accepted ones are kept) and save the states of their ends (`_StepEnds`: the steps fall on the
    instants of the path, so that the saved states are those of the steps). A step of a solver of fixed steps whose u
    or v is not finite (a correction or values that give NaN) returns ``diffrax.RESULTS.nonfinite``: Diffrax stops its
    case there, instead of taking NaN to its last step. An adaptive solver rejects such a step and tries a smaller one
    (a step too large for the stability of an explicit solver, or the Newton of an implicit one that diverges): one
    that stays not finite stops its case at ``dtmin``, ``diffrax.RESULTS.dt_min_reached`` (`SMALLEST`)."""

    solver: dfx.AbstractSolver
    term_structure: ClassVar = dfx.AbstractTerm
    interpolation_cls: ClassVar = _StepEnds

    def order(self, terms):
        return self.solver.order(terms)

    def strong_order(self, terms):
        return self.solver.strong_order(terms)

    def error_order(self, terms):
        return self.solver.error_order(terms)

    def init(self, terms, t0, t1, y0, args):
        return self.solver.init(terms, t0, t1, y0, args)

    def func(self, terms, t0, y0, args):
        return self.solver.func(terms, t0, y0, args)

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        y1, error, _, solver_state, result = self.solver.step(terms, t0, t1, y0, args, solver_state, made_jump)
        u, v, energy, _ = y1
        if error is None:                                     # fixed steps: no step to reject
            finite = jnp.all(jnp.isfinite(u)) & jnp.all(jnp.isfinite(v))
            result = dfx.RESULTS.where(finite, result, dfx.RESULTS.nonfinite)
        y1 = (u, v, energy, y0[3] + jnp.asarray([0.0, 1.0], y0[3].dtype))
        return y1, error, dict(y0=y0, y1=y1), solver_state, result


def _through(fn, t, y, args):
    """A function of `TransientResult`'s saves (t, `SecondOrderState`, the structure system) applied to y of the
    first-order form."""
    return fn(t, args.state(t, y), args.system)


def _stepping(system, y0, time, saveat, settings, step=None, stiffness=None) -> tuple:
    """``(term, solver, controller, max_steps, y0, args, saveat)`` of ``diffrax.diffeqsolve`` for central differences
    and the solvers of Diffrax (`analysis.transient._transient`), from the structure system, its start (a
    `SecondOrderState`), the instants, the saves of `SecondOrderState` and the settings; max_steps None when the steps
    are chosen during the solve.
    ``step`` the stable step of central differences already computed (`_concrete_step`), None to compute it here;
    ``stiffness``: the element stiffness of the analysis, for that stable step and the room (`_stable_step`). The
    solvers of Diffrax of a reduced model take it too (`analysis.transient._reduced_transient`, task TR2: ``system``
    its `analysis._reduced._ReducedSystem`, never central differences, which it steps by its own stable step), and
    those of a matrix model (task TR3, `analysis._matrices._MatrixModelSystem`, which refuses central differences)."""
    scheme = settings.scheme
    if scheme == "central-difference":
        structure = system.structure
        path = None if system.path is None else system.path.ys
        if step is None:
            step = _stable_step(structure, system.params, lumped=system.lumped, path=path, stiffness=stiffness)
        if any(p.sliding == "large" for p in structure.topology.contacts):    # the check of the sliding slaves
            system = eqx.tree_at(lambda s: s.room, system, _room(structure, system.params, step, path, stiffness),
                                 is_leaf=lambda x: x is None)
        scheme = (_HeldWork if _moving(system) else _Balanced)(CentralDifference())
        return TERM, scheme, PathSteps(time, dt=step, substeps=settings.substeps), None, y0, system, saveat
    solver = _diffrax_solver(scheme)
    norm = _norm(system)
    rtol = RTOL if settings.rtol is None else settings.rtol
    atol = ATOL if settings.atol is None else settings.atol
    if isinstance(solver, dfx.AbstractImplicitSolver):        # Diffrax gives its tolerances to the root finder
        finder = solver.root_finder
        given = [name for name in ("rtol", "atol", "norm") if getattr(finder, name) is use_stepsize_tol]
        values = {"rtol": rtol, "atol": atol, "norm": norm}
        solver = eqx.tree_at(lambda s: tuple(getattr(s.root_finder, name) for name in given), solver,
                             tuple(values[name] for name in given))
    if isinstance(solver, dfx.AbstractRungeKutta) and solver.scan_kind is None:   # as Diffrax's adjoints do
        kind = {"forward": "lax", "both": "bounded"}.get(settings.derivatives)
        if kind is not None:
            solver = eqx.tree_at(lambda s: s.scan_kind, solver, kind, is_leaf=lambda x: x is None)
    if isinstance(solver, dfx.AbstractAdaptiveSolver):
        span = time[-1] - time[0]
        pid = dfx.PIDController(rtol=rtol, atol=atol, norm=norm, dtmin=SMALLEST * span, force_dtmin=False)
        controller = dfx.ClipStepSizeController(pid, jump_ts=time) if _moving(system) else \
            dfx.ClipStepSizeController(pid, step_ts=time)
        n_steps = None
    else:
        controller = PathSteps(time, substeps=settings.substeps)
        n_steps = (time.shape[0] - 1) * settings.substeps
    energy = y0.history["energy"]
    if not system.exact_motion():           # samples: the work in y less the kinetic energy of the held dofs
        energy = energy.at[1].add(-_held_kinetic(system, y0.v))
    first = (y0.u, y0.v, energy, y0.counts)
    subs = jax.tree.map(lambda s: dfx.SubSaveAt(t0=s.t0, t1=s.t1, ts=s.ts, steps=s.steps, fn=partial(_through, s.fn)),
                        saveat.subs, is_leaf=lambda x: isinstance(x, dfx.SubSaveAt))
    return TERM, _Counted(solver), controller, n_steps, first, _FirstOrder(system), dfx.SaveAt(subs=subs)


def _traced(*trees) -> bool:
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(trees))


#: `_stable_step` and `_highest` compiled (once per structure, settings and shapes of the values; the values
#: arguments), for the INFO message and the WARNING of an analysis whose values are concrete, instead of operation by
#: operation (task P4: 0.33 s per call of a beam of 1200 free dofs on the CPU, before the step computed again in the
#: analysis).
_compiled_step = eqx.filter_jit(_stable_step)
_compiled_highest = eqx.filter_jit(_highest)


def _concrete_step(structure: Structure, params, settings, path=None):
    """The stable step of central differences for the INFO message of an analysis whose values are concrete
    (`_compiled_step`; ``path`` the values of the path [n_t, ...]), given to the analysis too so that it is computed
    once; None for another scheme, when the logger does not take INFO (the analysis computes the step in its trace, as
    before: no other compiled program per structure) and when a value is traced (``jax.jit``, ``jax.vmap``,
    ``jax.grad`` of the analysis: its trace computes the step of each case)."""
    if settings.scheme != "central-difference" or not _log.isEnabledFor(logging.INFO) or \
            _traced(structure, params, path):
        return None
    return _compiled_step(structure, params, lumped=_lumped(settings.scheme, settings.mass), path=path)


def _steps_text(structure: Structure, settings, n_t: int, step=None) -> str:
    """The steps of an analysis in a few words (its INFO message): the stable step ``step`` when its values are
    concrete (`_concrete_step`, None when they are traced)."""
    scheme = settings.scheme
    if scheme == "central-difference":
        floor = "" if settings.substeps == 1 else f"at least {settings.substeps} steps per interval, more where "
        if step is None:
            if floor:
                return f"{n_t} instants, {floor}the stable step of a case needs it"
            return f"{n_t} instants, steps of at most the stable step of each case"
        bound = "Irons' bound with the contact springs" if structure.topology.contacts else "Irons' bound"
        if floor:
            return f"{n_t} instants, {floor}the stable step {float(step):.4g} ({SAFETY:g} times {bound}) needs it"
        return f"{n_t} instants, steps of at most the stable step {float(step):.4g} ({SAFETY:g} times {bound})"
    if _adaptive(scheme):
        rtol = RTOL if settings.rtol is None else settings.rtol
        atol = ATOL if settings.atol is None else settings.atol
        return f"{n_t} instants, adaptive steps (rtol {rtol:g}, atol {atol:g})"
    return f"{n_t} instants, {(n_t - 1) * settings.substeps} steps"
