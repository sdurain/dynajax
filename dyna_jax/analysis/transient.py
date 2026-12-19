"""Transient analysis of a `Structure`: its motion in time under its declared loads, imposed motions, damping and
initial velocities, by a structural scheme written as a Diffrax solver.

    t = jnp.linspace(0.0, 0.01, 201)
    history = transient_analysis(structure, None, {"time": t})              # generalized-alpha, rho_inf 0.5
    history.displacement        [201, n_nodes, d], at the instants of the path (velocity, acceleration, reactions)
    history.energy              {"kinetic", "strain", "external", "damping", "numerical"}, each [201]
    history.state               TransientState stacked per instant: a restart from any of them is exact

    path = {"time": t, "push.y": -50.0 * jnp.sin(2e3 * t)}                  # values interpolated in time
    path = {"time": t, "push.y": lambda t: -50.0 * jnp.sin(2e3 * t)}        # a load as a function of time
    path = {"time": t, "clamp.z": lambda t: 1e-3 * jnp.sin(2e3 * t)}        # a moving support, its v and a exact
    preload = static_analysis(structure, {"push.y": -50.0})
    after = transient_analysis(structure, {"push.y": -50.0}, {"time": t}, preload)   # at rest: positional
    settings = transient_settings(rho_inf=1.0, substeps=4, mass="lumped")  # checked, JSON-ready
    OBSERVE = {"tip": lambda r: r.displacement[node, 2],                    # r: the result of the instant
               "N": lambda r: r.contact["rub"].normal.sum()}                # a contact by its name
    tip = transient_analysis(structure, None, path, settings=settings, observe=OBSERVE)
    tip.observed["tip"]         [201]: evaluated inside Diffrax, the fields never stored
    OBSERVE["N"](preload)       the same function on a static result

    fast = transient_analysis(structure, None, {"time": t},                 # explicit: lumped mass, stable step
                              settings=transient_settings(scheme="central-difference"))
    other = transient_analysis(structure, None, {"time": t},                # a solver of Diffrax on y = (u, v)
                               settings=transient_settings(scheme="Tsit5", rtol=1e-8))
    modal = transient_analysis(structure, {"damping.ratio": 0.02}, {"time": t},   # on its 30 lowest modes (T02.7)
                               settings=transient_settings(modes=30))

    reduced = dj.reduction.reduce(basis, structure)                         # a reduced model with contact (R2)
    squeal = transient_analysis(reduced, values, {"time": t}, static_analysis(reduced, values))
    squeal.displacement         [201, n_kept, d], at reduced.nodes; squeal.state of its coordinates

with d = ``structure.dofmap.dofs_per_node``. The scheme is a Diffrax
solver (`integrators._schemes`), the structure its system (`analysis._transient_system`), Diffrax keeps the time loop,
the saves, the adjoints and the restart; central differences and the solvers of Diffrax on the first-order form are in
`analysis._explicit` (decision ``2026-11-27-explicit-transient.md``). Generalized-alpha takes every contact of the
library (step I2: decision ``2026-11-27-transient-contact.md``), central differences the penalty with and without
friction, in small and large sliding, and the solvers of Diffrax the frictionless penalty in small sliding (step X2:
decision ``2026-11-27-explicit-contact.md``). A reduced model with contact (`reduction.reduce`) takes the same
entry, its system in `analysis._reduced` (step R2 of the plan ``docs/plans/2026-11-27-pin-disc.md``; decision
``2026-11-27-pin-disc.md``, section "Step R2"). A structure on its modes (``transient_settings(modes=n)``, task
T02.7, decision ``2026-12-11-modal-transient.md``) is the system of a matrix model (`analysis._matrices`) on its
modal coordinates, its saves the nodal fields (`analysis._modal_basis`).

`transient_analysis` writes its settings at INFO level to the logger ``dyna_jax.analysis.transient`` when it runs in
Python (once per trace under ``jit``), the device last; on the GPU, a WARNING when ``"auto"`` takes a path of the host
(the Lagrange multipliers, the search of large sliding, the static correction of the modes: `linalg._devices`).
"""
from __future__ import annotations

import functools
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from time import perf_counter as _clock
from collections.abc import Callable
from typing import Any, NamedTuple

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import Partial

from dyna_jax import _messages as _say
from dyna_jax.analysis import _explicit, _matrices, _modal_basis, _monitor, _reduced
from dyna_jax.analysis._reduced import _ReducedState
from dyna_jax.analysis.modal import ModalSettings
from dyna_jax.analysis._transient_system import (_Balanced, _hoisted, _lost, _mass_inverse, _no_load, _path,
                                                 _rested, _StructureSystem, _turned)
from dyna_jax.reduction.reduced import ReducedModel
from dyna_jax.analysis.static import (_ITERATIVE, _TO_THE_CPU, CONTACT_TOL, PRECONDITIONERS,
                                      StaticResult, _arm_out_of_reach, _contact_path, _hierarchy, _last_values,
                                      _out_of_reach, _short_solver, _solve_paths, _texts)
from dyna_jax.integrators._schemes import CentralDifference, GeneralizedAlpha, PathSteps, _finite
from dyna_jax.integrators._system import TERM, _MatrixSystem, SecondOrderState
from dyna_jax.linalg import _devices
from dyna_jax.linalg.backends import _default, _label, _refuse_platform, _where, get_backend
from dyna_jax.model import contact as _contact
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.structure import Structure, _whole

_log = logging.getLogger(__name__)
#: The end line of an analysis (`_told_end`, task MD7): a logger of its own, so that the messages of
#: ``dyna_jax.analysis.transient`` stay the start alone (as those of the statics, `static._end`).
_end = logging.getLogger(__name__ + ".end")

#: The structural schemes of `transient_settings`: Chung and Hulbert's generalized-alpha (step I1 of the plan) and
#: central differences (step X1); ``scheme`` also takes the name of a solver of Diffrax, or an instance.
SCHEMES = _explicit.STRUCTURAL
#: The derivatives of `transient_settings`: the adjoint of Diffrax that each one takes.
DERIVATIVES = ("reverse", "forward", "both")
#: The masses of `transient_settings` (``mass=None``: consistent with generalized-alpha).
MASSES = ("consistent", "lumped")
#: The checkpoints of the reverse mode hold at most this many bytes of states by default (decision, "checkpoints").
CHECKPOINT_BYTES = 2**30
#: The text of each status of a `TransientResult` (``result.message``), by the name of its item of ``diffrax.RESULTS``:
#: the failures that the analysis reports with ``throw=False`` (`_transient_system._RESULTS`, `_reduced._RESULTS`, a
#: step that is not finite, the smallest step of an adaptive solver), in the terms of dyna_jax (Diffrax's own messages
#: speak of its solvers: "increase max_steps", "this is a bug"). Several failures share an item: with ``throw=True``
#: the first one raises its own message. An item that the library never sets keeps the message of Diffrax.
_STATUSES = {
    "successful": "successful",
    "nonfinite": "transient_analysis: a time step, or its equilibrium, gave values that are not finite (NaN or inf): "
                 "check the values (finite, E > 0 and rho > 0 in every cell), the loads, the correction and the start, "
                 "or take smaller time steps (substeps)",
    "nonlinear_max_steps_reached": "transient_analysis: the equilibrium of a time step was not found within max_steps "
                                   "Newton steps (or the multipliers of a contact of method 'augmented', to "
                                   "contact_tol, within max_steps updates): raise max_steps (transient_settings), or "
                                   "take smaller time steps (substeps)",
    "nonlinear_divergence": "transient_analysis: the Newton of a time step diverged (its backtracking found no finite "
                            "residual): take smaller time steps (substeps), or check the values (a penalty too stiff)",
    "max_steps_reached": "transient_analysis: a linear solve of a time step (a conjugate gradient, or BiCGStab with "
                         "friction or large sliding) did not converge within its iterations: take smaller time steps "
                         "(substeps), preconditioner='factorization', or raise tol",
    "breakdown": "transient_analysis: BiCGStab broke down in a linear solve of a time step (friction or large "
                 "sliding): take smaller time steps (substeps), or preconditioner='factorization'",
    "stagnation": "transient_analysis: a linear solve of a time step stayed above its tolerance after its refinements "
                  "(BiCGStab, the exact solve on the contact dofs, the factorization): the model may be too "
                  "ill-conditioned for that tol: raise tol",
    "singular": "transient_analysis: a linear solve of a time step met a singular matrix: check the values (finite, "
                "E > 0 and rho > 0 in every cell)",
    "conlim": "transient_analysis: a linear solve of a time step met a matrix whose condition number exceeds the limit "
              "of its solver: raise tol, or check the values",
    "internal_error": "transient_analysis: the equilibrium of a time step failed: a pair of a contact of method "
                      "'lagrange' held by the displacements along its normal or its slip (release the displacement of "
                      "its slave node there, or take method='augmented'), or a failure of a solver that dyna_jax does "
                      "not name (throw=True raises its message)",
    "dt_min_reached": f"transient_analysis: a step of the adaptive solver of Diffrax fell below {_explicit.SMALLEST:g} "
                      "of the path (a motion too stiff for it, or values that are not finite): take "
                      "scheme='generalized-alpha', or check the values",
}


# ------------------------------------------------------------------------------------------------ the settings
@dataclass(frozen=True)
class TransientSettings:
    """The settings of `transient_analysis`, checked and normalised: what `transient_settings` returns, and what
    ``transient_analysis(..., settings=)`` takes. Build them by `transient_settings` (`transient_analysis` checks them
    again).

    Fields (``dataclasses.asdict(settings)`` gives them by name, JSON-ready: ``transient_settings(**mapping)`` builds
    them again): ``scheme``, ``rho_inf``, ``substeps``, ``mass``, ``derivatives``, ``checkpoints``, ``tol``,
    ``preconditioner``, ``backend``, ``throw``, ``rtol``, ``atol``, ``max_steps``, ``contact_tol``, ``modes``,
    ``residual``, ``modal``, as Python values (``float`` rho_inf, tol, rtol, atol and contact_tol, ``int``
    substeps, checkpoints, max_steps and modes, ``bool`` throw and residual), None where the default applies
    (``mass=None``: the mass
    of the scheme, ``checkpoints=None``: automatic, ``backend=None``: that of `linalg.factorize`, ``rtol=None`` and
    ``atol=None``: those of an adaptive solver of Diffrax; ``modes=None``: every free dof, then ``residual`` and
    ``modal`` None). With ``modes``, ``residual`` is a bool and ``modal`` the settings of the modes, from
    `analysis.modal_settings` (``asdict`` unfolds them into the dict of their fields, taken by ``transient_settings``).
    an instance of a solver of Diffrax: the one field that JSON does not hold (``asdict`` unfolds it into the dict of
    its fields, which ``transient_settings`` does not take). Frozen and compared by value."""

    scheme: Any
    rho_inf: float
    substeps: int
    mass: str | None
    derivatives: str
    checkpoints: int | None
    tol: float
    preconditioner: str
    backend: str | None
    throw: bool
    rtol: float | None = None
    atol: float | None = None
    max_steps: int = 50
    contact_tol: float = CONTACT_TOL
    modes: int | None = None
    residual: bool | None = None
    modal: ModalSettings | None = None


def transient_settings(*, scheme: str = "generalized-alpha", rho_inf: float = 0.5, substeps: int = 1,
                       mass: str | None = None, derivatives: str = "reverse", checkpoints: int | None = None,
                       tol: float = 1e-10, rtol: float | None = None, atol: float | None = None,
                       max_steps: int = 50, preconditioner: str = "auto", backend: str | None = None,
                       contact_tol: float = CONTACT_TOL, throw: bool = True, modes: int | None = None,
                       residual: bool | None = None, modal: dict | ModalSettings | None = None) -> TransientSettings:
    """Check and gather the settings of `transient_analysis`.

    Parameters
    ----------
    scheme : str, default "generalized-alpha"
        ``"generalized-alpha"`` (implicit, unconditionally stable), ``"central-difference"`` (explicit, linear cells,
        lumped mass, automatic steps), or a Diffrax solver name (``"Tsit5"``, ``"Kvaerno5"``, ...).
    rho_inf : float, default 0.5
        Spectral radius at infinity of generalized-alpha, in [0, 1]. 1.0 is the trapezoidal rule (no numerical damping).
    substeps : int, default 1
        Steps per interval of the path (at least that many with central differences). Adaptive solvers refuse another
        value.
    mass : {"consistent", "lumped"}, optional
        Default: consistent for generalized-alpha, lumped for the other schemes.
    derivatives : {"reverse", "forward", "both"}, default "reverse"
        Adjoint: ``jax.grad``, ``jax.jvp`` and ``jacfwd``, or second derivatives by ``jacfwd(grad)``.
    checkpoints : int, optional
        States kept by the reverse mode. Default: Diffrax's, capped at 1 GiB.
    tol : float, default 1e-10
        Relative tolerance of the conjugate gradients and of the Newton of a contact step, in (0, 1).
    rtol, atol : float, optional
        Tolerances of an adaptive Diffrax solver, on u and v. Default 1e-7 and 1e-9.
    max_steps : int, default 50
        Newton steps of one equilibrium with contact.
    preconditioner : {"auto", "factorization", "jacobi", "multigrid"}, default "auto"
        Solve of each step of generalized-alpha. ``"auto"``: the factorization on the CPU, Jacobi on the GPU.
    backend : str, optional
        Sparse solver of the factorization (`linalg.backend_names`). Default: the best of the device.
    contact_tol : float, default 1e-4
        Tolerance in (0, 1) of ``method="augmented"`` contacts, relative to the size of the slave facets.
    throw : bool, default True
        A failed step raises. False: the case stops with its ``status`` and NaN after it, its derivatives NaN or zero
        (those of the other cases of a ``jax.vmap``: the guide, ``throw``).
    modes : int, optional
        Integrate the superposition of the ``modes`` lowest modes instead of every dof.
    residual : bool, optional
        With ``modes``, the static correction of the modes left out (default True).
    modal : ModalSettings or dict, optional
        With ``modes``, the settings of the modes (`modal_settings`).

    Returns
    -------
    TransientSettings
        Raises ``ValueError`` on a wrong or incompatible choice.

    Notes
    -----
    Which scheme takes which setting, and how to choose the steps:
    ``docs/guide/transient-analysis.md#transient_settings``.

    Examples
    --------
    >>> settings = dj.analysis.transient_settings(modes=30, rho_inf=1.0)
    """
    return _settings(scheme, rho_inf, substeps, mass, derivatives, checkpoints, tol, preconditioner, backend, throw,
                     rtol, atol, max_steps, contact_tol, modes, residual, modal)


def _number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))


def _integer(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, np.integer))


def _settings(scheme, rho_inf, substeps, mass, derivatives, checkpoints, tol, preconditioner, backend, throw,
              rtol=None, atol=None, max_steps=50, contact_tol=CONTACT_TOL, modes=None, residual=None,
              modal=None) -> TransientSettings:
    """The one check of the settings."""
    scheme = _explicit._scheme(scheme)
    modes, residual, modal = _modal_settings_of(scheme, preconditioner, backend, modes, residual, modal)
    if not _number(rho_inf) or not 0.0 <= rho_inf <= 1.0:
        raise ValueError(f"transient_settings: rho_inf must be a number in [0, 1], got {rho_inf!r}")
    if not _integer(substeps) or substeps < 1:
        raise ValueError(f"transient_settings: substeps must be an integer >= 1, got {substeps!r}")
    if mass is not None and (not isinstance(mass, str) or mass not in MASSES):
        raise ValueError(f"transient_settings: mass={mass!r} unknown; choose among {MASSES} or None")
    if not isinstance(derivatives, str) or derivatives not in DERIVATIVES:
        raise ValueError(f"transient_settings: derivatives={derivatives!r} unknown; choose among {DERIVATIVES}")
    if checkpoints is not None:
        if not _integer(checkpoints) or checkpoints < 1:
            raise ValueError(f"transient_settings: checkpoints must be an integer >= 1 or None, got {checkpoints!r}")
        if derivatives != "reverse":
            raise ValueError(f"transient_settings: checkpoints are those of the reverse mode; derivatives="
                             f"{derivatives!r} keeps none (give checkpoints=None)")
    for name, value in (("tol", tol), ("contact_tol", contact_tol)):
        if not _number(value) or not 0.0 < value < 1.0:
            raise ValueError(f"transient_settings: {name} must be a number in (0, 1), got {value!r}")
    if not _integer(max_steps) or max_steps < 1:
        raise ValueError(f"transient_settings: max_steps must be an integer >= 1, got {max_steps!r}")
    if not isinstance(preconditioner, str) or preconditioner not in PRECONDITIONERS:
        raise ValueError(f"transient_settings: preconditioner={preconditioner!r} unknown; choose among "
                         f"{PRECONDITIONERS}")
    if backend is not None:
        if preconditioner in _ITERATIVE:
            raise ValueError(f"transient_settings: backend is the solver of the factorization: it has no use with "
                             f"preconditioner={preconditioner!r}")
        if not isinstance(backend, str):
            raise TypeError(f"transient_settings: backend is the name of a sparse solver or None, got {backend!r}")
        get_backend(backend)                                  # an unknown name raises here
    if not isinstance(throw, (bool, np.bool_)):
        raise TypeError(f"transient_settings: throw is True or False, got {throw!r}")
    # with modes, backend is the solver of the factorization of K of the static correction, not of a step matrix
    _explicit._combination(scheme, rho_inf, substeps, derivatives, preconditioner, None if modes else backend, rtol,
                           atol)
    return TransientSettings(scheme, float(rho_inf), int(substeps), mass, derivatives,
                             None if checkpoints is None else int(checkpoints), float(tol), preconditioner, backend,
                             bool(throw), None if rtol is None else float(rtol), None if atol is None else float(atol),
                             int(max_steps), float(contact_tol), modes, residual, modal)


def _modal_settings_of(scheme, preconditioner, backend, modes, residual, modal) -> tuple:
    """``(modes, residual, modal)`` checked and normalized (`transient_settings`: ``modes``, ``residual``,
    ``modal``): an int, a bool and the `ModalSettings` of the modes with ``modes``, (None, None, None) without."""
    if modes is None:
        if residual is not None:
            raise ValueError("transient_settings: residual is the static correction of the modes left out by modes=n: "
                             "give modes, or leave residual=None")
        if modal is not None:
            raise ValueError("transient_settings: modal is the setting of the modes of modes=n (modal_settings(...)): "
                             "give modes, or leave modal=None")
        return None, None, None
    if not _integer(modes) or modes < 1:
        raise ValueError(f"transient_settings: modes must be an integer >= 1 (the modes superposed) or None (every "
                         f"free dof), got {modes!r}")
    if scheme == "central-difference":
        raise ValueError("transient_settings: central differences on the modes (modes=n): the step of "
                         "generalized-alpha on the modes is a diagonal solve: take scheme='generalized-alpha' or a "
                         "solver of Diffrax")
    if preconditioner != "auto":
        raise ValueError(f"transient_settings: preconditioner={preconditioner!r} sets the solve of the step matrix of "
                         "a structure: on the modes (modes=n) a step is a dense solve of n unknowns (leave "
                         "preconditioner='auto')")
    if residual is None:
        residual = True
    if not isinstance(residual, (bool, np.bool_)):
        raise TypeError(f"transient_settings: residual is True, False or None, got {residual!r}")
    if backend is not None:
        if not residual:
            raise ValueError("transient_settings: backend is the sparse solver of the factorization of K of the static "
                             "correction (residual=True): residual=False factorizes nothing (leave backend=None)")
        if not isinstance(backend, str):
            raise TypeError(f"transient_settings: backend is the name of a sparse solver or None, got {backend!r}")
    modal = _modal_basis._modal_of("transient_settings", "modes=n", modal)
    return int(modes), bool(residual), modal


# --------------------------------------------------------------------------------------- the state and the result
class TransientState(NamedTuple):
    """The complete state of a transient analysis at an instant, what a restart needs (the y of its scheme):
    `TransientResult.state`, stacked per instant; ``jax.tree.map(lambda a: a[k], result.state)`` is the state at
    the instant k, which ``transient_analysis(structure, values, path, start=state)`` continues exactly, and from which
    ``static_analysis(structure, values, path, state)`` finds the equilibrium (the history of the contact kept).

    displacement, velocity, acceleration : [n_nodes, d], every dof (the held ones: their imposed motion)
    forces : [n_nodes, d], the forces without inertia F = K u + C v - f - c of the end of the step (generalized-
        alpha interpolates them)
    history : a dict of floats: ``"applied"`` [n_nodes, d], the applied forces of the end of the step (loads,
        correction, supports); ``"energy"`` [3], the mechanical energy of the start of the analysis, the work of the
        applied forces and the energy dissipated by the damping since then ([4] with contact: and the energy
        dissipated by the friction; [5] with a drive: and the work of the drives); with a correction ``"correction"``
        [n_nodes, d], the correction of the start of
        the next step; with contact ``"contact"``, the state of the contact at the start of the next step (per contact
        the plastic slips of the friction [p, d], in large sliding its contact points, the master facet of each an
        exact float, with the multipliers of the methods ``"augmented"`` and ``"lagrange"``: ``StaticResult.state``
        as floats), and ``"contact_step"``, that of the equilibrium of the step (its start with the multipliers of
        its solution: the `model.ContactState` of the instant is computed from it); with a drive (``Setup.contact(...,
        drive=)``) ``"contact_time"``, the instant of ``"contact"`` (where the anchors of the slips are; a restart
        takes it at its first instant, so that the times of a window may be relative to its start); with a rigid that
        turns under friction (``Setup.rigid(..., angle=)``) ``"contact_turn"`` [n, d, d], its rotation at the instant
        since its declared angle, one per such contact (a restart whose path begins at another angle says so: a
        WARNING). The candidate facets of large sliding are no state: a restart searches them again
    counts : [2] (floats), the Newton steps and the steps since the start of the analysis

    Of a reduced model (``transient_analysis(reduced, ...)``), the state of its unknowns: displacement, velocity,
    acceleration and forces [m + n_lifts], the reduced coordinates q then the values of its imposed displacements; its
    history has no ``"correction"`` and, with contact, ``"factorizations"`` [2] (the tangents inverted and updated by
    a low-rank correction since the start, floats) and ``"rubbed"`` [2] (the friction dissipated and the work of the
    drives in the last step).
    """

    displacement: jax.Array
    velocity: jax.Array
    acceleration: jax.Array
    forces: jax.Array
    history: dict
    counts: jax.Array


class TransientResult(NamedTuple):
    """The motion of a structure at the instants of the path (``path["time"]``, [n_t]); under ``jax.vmap`` every
    field with a leading axis of cases.

    time : [n_t], the instants
    displacement, velocity, acceleration : [n_t, n_nodes, d], every dof: the held ones their imposed motion (u the
        path interpolated, v and a those of the scheme on that u; given as functions of time, u, v and a those of the
        functions, `reactions`); None with ``observe``
    reactions : [n_t, n_nodes, d], the forces of the supports on the prescribed dofs and on the nodes held in a frame
        (``Setup.frame``), in global components, M a + K u + C v - f - c - f_c along what they hold (zero elsewhere;
        f_c the contact forces); of the order of the acceleration of the scheme (second order at rho_inf = 1, first
        order below: the acceleration of generalized-alpha is of second order at t + (alpha_m - alpha_f) h); with a
        moving support given per instant at rho_inf = 1, the accelerations of the held dofs (Newmark's relations on the
        sampled motion, the trapezoidal rule) keep an oscillation of period 2h that does not decay, and so do the
        reactions (off by 0.18 on a test beam, whatever the step) and with the consistent mass the
        accelerations of the free dofs, not their displacements: take rho_inf < 1 for them (at 0.5 they converge), or
        give the support as a function of time (below: 1.3e-3 at 1600 steps on that beam); with central differences
        and the solvers of Diffrax the accelerations of the held dofs on samples are zero (the path interpolated
        linearly), so that the reactions lack the inertia of the held masses, M u'' there (1.5e-2 of the reactions on a
        test beam), which a function of time gives them. A moving support given as a function of time: v and a of the
        held dofs those of the function (generalized-alpha: a at t + (alpha_m - alpha_f) h, the time where its
        accelerations are of second order); None with ``observe``
    contact : the `model.ContactState` of the contacts at each instant ([n_t, ...] each: gaps, pressures, contact
        forces, the energy of their springs, tractions, slips, statuses (int32: 0, `model.OPEN`, at an instant not
        reached), normal and tangential forces of the pairs), computed at each saved instant from its
        displacements and the state of the equilibrium of its step, as ``StaticResult.contact`` (a slip is the plastic
        slip at the end of the step); None without contact, and with ``observe`` (its fields are those of observe)
    energy : a dict of [n_t] (also with ``observe``): ``"kinetic"`` v . M v / 2 and ``"strain"`` W(u) (every dof; of a
        `model.MatrixModel` u . K u / 2, no energy when its K is not symmetric: the work of its antisymmetric part is
        then in ``"numerical"``), with contact ``"contact"`` the elastic energy of its springs
        (`model.ContactState.energy`), ``"external"`` the work of the applied forces since the start of the analysis
        (the loads, the correction and the supports: Delta u . (P_n + P_n+1) / 2 over each step), ``"damping"`` the
        energy dissipated by the damping (Delta u . C (v_n + v_n+1) / 2; with central differences Delta u . C v_n+1/2,
        the work of their damping force of the step), with contact ``"friction"`` the energy dissipated by the friction
        (the work of the tangential forces of the pairs on the increments of their plastic slips, against the matter of
        the master with a drive: |t . (s_n+1 - s_n - Delta D)|, Delta D the motion of the matter over the step), with a
        drive ``"drive"`` the work that the matter of the masters gives to the pairs (t . Delta D), and ``"numerical"``
        the rest, the energy of the start plus the works minus the dissipated and the energy of the instant: the
        numerical dissipation of the scheme (zero to round-off on a linear structure at rho_inf = 1, positive and
        decreasing with the step below; with contact also what the springs of the pairs that close or open within a step
        gain or lose, and the work of a rigid master that the path moves or turns: the energy that its friction
        dissipates is in ``"friction"``)
    observed : ``{name: [n_t, ...]}``, the choices of ``observe`` at each instant (an integer or a boolean in its
        dtype with ``throw=True``, as floats with ``throw=False``: ``observe`` below); None without
    iterations : [n_t] int, the Newton steps between the previous instant and this one (0 at the start; 1 per step
        of generalized-alpha without contact, a linear solve; with contact those of the equilibrium of each step, its
        predictor included; 0 with central differences and the solvers of Diffrax)
    steps : [n_t] int, the steps between the previous instant and this one (``substeps``; with central differences
        the most of ``substeps`` and those of the stable step; the accepted ones of an adaptive solver of Diffrax; 0
        at the start)
    status : ``diffrax.RESULTS``, ``diffrax.RESULTS.successful`` or the failure that stopped the case (with
        ``throw=False``; read it by ``result.ok`` and ``result.message`` below, without importing Diffrax); the
        fields NaN from the instant of the step that failed, ``iterations`` and ``steps`` 0 after it, and with
        ``observe`` the state NaN. With contact, the failure of the equilibrium of a step: ``nonfinite``,
        ``nonlinear_max_steps_reached`` (its Newton, or the multipliers of ``method="augmented"``, beyond
        ``max_steps``), ``max_steps_reached`` (a linear solve of the step beyond its iterations: the steps of the
        analysis never run out, Diffrax's ``max_steps`` is the number of steps of the path), ``breakdown``,
        ``stagnation`` (BiCGStab), ``internal_error`` (a pair of a contact of method ``"lagrange"`` held by the
        displacements)
    values : the named values given (checked, float64), {} when none
    path : the path given (checked, float64), ``"time"`` included
    state : `TransientState` stacked per instant ([n_t, ...] each); with ``observe`` the state of the last instant
        alone (no leading axis): the start of the next window

    Two properties read ``status`` (task E8): ``ok``, whether the case succeeded (a boolean, one per case under
    ``jax.vmap``; always True with ``throw=True``, where a failure raises), and ``message``, the text of the status in
    the terms of dyna_jax (`_STATUSES`: what failed and what to do).
    """

    time: jax.Array
    displacement: jax.Array | None
    velocity: jax.Array | None
    acceleration: jax.Array | None
    reactions: jax.Array | None
    contact: Any
    energy: dict
    observed: dict | None
    iterations: jax.Array
    steps: jax.Array
    status: Any
    values: dict
    path: dict
    state: TransientState

    @property
    def ok(self) -> jax.Array:
        """Whether the case succeeded (``status`` successful): a boolean per case (``jax.vmap``).

        Traceable. """
        return jnp.asarray(self.status == dfx.RESULTS.successful)

    @property
    def message(self) -> str | np.ndarray:
        """The text of ``status``: ``"successful"``, or the failure that stopped the case and what to do.

        A ``str``, or a NumPy array of them under ``jax.vmap``. Read outside any JAX transformation. """
        return _texts(jax.tree.leaves(self.status)[0], _status_text, "TransientResult")


def _status_text(code: int) -> str:
    """The text of the status of code ``code`` (an item of ``diffrax.RESULTS``): `_STATUSES`, else Diffrax's message."""
    texts = _status_texts()
    if code in texts:
        return texts[code]
    return dfx.RESULTS[jax.tree.unflatten(jax.tree.structure(dfx.RESULTS.successful), [np.asarray(code, np.int32)])]


@functools.cache
def _status_texts() -> dict:
    """`_STATUSES` by the integer code of each item, built once."""
    return {int(jax.tree.leaves(getattr(dfx.RESULTS, name))[0]): text for name, text in _STATUSES.items()}


# ------------------------------------------------------------------------------------------------- the entry
#: What to take instead of a modal damping ratio in an analysis of every free dof (`Structure._unmodal`; task T02.7).
_UNMODAL = "take settings modes=n (transient_settings(modes=n)), or a Rayleigh damping (mass=, stiffness=)"


def transient_analysis(structure: Structure | ReducedModel | MatrixModel, values: dict | None, path: dict,
                       start: StaticResult | TransientState | dict | None = None, *,
                       settings: TransientSettings | None = None, correction: Callable | None = None,
                       observe: dict | None = None) -> TransientResult:
    """Compute the motion of ``structure`` along the instants of ``path``.

    Solves ``M a + C v + K u = f(t)`` under the declared loads, contacts and damping, by generalized-alpha, central
    differences or a solver of Diffrax.

    Parameters
    ----------
    structure : Structure or ReducedModel or MatrixModel
        A built model. Its materials need ``rho``.
    values : dict or None
        Named values ``{"<declaration>.<keyword>": value}`` (partial; None: the declared ones), the same at every
        instant. Those of K, M, C and the initial velocities go here, not in ``path``.
    path : dict
        ``{"time": [n_t]}`` strictly increasing (n_t >= 2, in the units of the model). Other keys: named load or imposed
        displacement values [n_t, ...] interpolated linearly, or functions ``lambda t: ...`` of a JAX scalar.
    start : StaticResult, TransientState, dict, optional
        Initial state. Default None: rest, with the declared initial velocities. A `StaticResult` (a preload), a
        `TransientState` (an exact restart), or ``{"displacement": [n_nodes, d], "velocity": [n_nodes, d]}``.
    settings : TransientSettings, optional
        From `transient_settings`. Default: generalized-alpha.
    correction : callable, optional
        ``correction(t, u, v) -> [n_nodes, d]``: a force added to the loads (a learned correction), held through each
        step.
    observe : dict, optional
        ``{name: function}`` of the result of one instant (or a ``doe.Select``): the outputs kept in place of the
        fields.

    Returns
    -------
    TransientResult
        Fields [n_t, ...], ``reactions``, ``contact``, ``energy``, ``state``, ``status``. Differentiable.

    Notes
    -----
    Many cases: ``jax.vmap``. More: ``docs/guide/transient-analysis.md#transient_analysis``.

    Examples
    --------
    >>> t = jnp.linspace(0.0, 1e-2, 101)
    >>> motion = dj.analysis.transient_analysis(structure, None, {"time": t, "tip.z": -1e3 * t})
    """
    began = _clock()
    with _say.raised():                 # a failure: the message of dyna_jax first (task MD7)
        result = _analysed(structure, values, path, start, settings, correction, observe)
        concrete = not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(result))
        if concrete:
            jax.block_until_ready(result)       # its failure raised here, on the GPU too (asynchronous there)
    if concrete and _end.isEnabledFor(logging.INFO):
        _told_end(result, began)
    return result


def _told_end(result: TransientResult, began: float) -> None:
    """The line of the end of a transient analysis that runs in Python (task MD7; not under ``jax.jit`` nor
    ``jax.vmap``): at INFO the time (the compilation included), its steps and their Newton iterations (not where
    each step counts one: a linear step, one solve); a run stopped by a failure (``throw=False``) a WARNING of its
    last instant reached, its steps and its message (the independent review of MD7: it said "done" at INFO). It never
    raises: a result that lacks a field says so at DEBUG."""
    try:
        steps = int(np.asarray(result.steps).sum())
        iterations = int(np.asarray(result.iterations).sum())
        took = _say.took(_clock() - began)
        # the Newton iterations where they are not one solve per step (a linear step counts 1: no Newton)
        counts = _say.counted(steps, "step") + (f", {_say.counted(iterations, 'Newton iteration')}"
                                                if iterations and iterations != steps else "")
        stopped = not bool(np.asarray(result.ok))
        if stopped:
            reached = np.asarray(result.time)[np.isfinite(np.asarray(result.energy["kinetic"]))]
            t = float(reached[-1]) if reached.size else float("nan")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
        _end.debug("transient analysis: the end line is not written (%s: %s)", type(error).__name__, error)
        return
    if stopped:
        _end.warning("transient analysis: stopped at t = %.6g after %s, in %s: %s", t, counts, took, result.message)
    else:
        _end.info("transient analysis: done in %s, %s", took, counts)


def _analysed(structure, values, path, start, settings, correction, observe) -> TransientResult:
    """`transient_analysis` inside its clean failures (`_messages.raised`), without its end line."""
    if isinstance(structure, MatrixModel):
        return _matrix_analysis(structure, values, path, start, settings, correction, observe)
    if isinstance(structure, ReducedModel):
        return _reduced_analysis(structure, values, path, start, settings, correction, observe)
    settings = _checked_settings(settings)
    if settings.modes is not None:
        structure._unspun("transient_analysis", "settings modes=n is the transient on its real modes, which do not "
                          "hold its Coriolis forces G: take the transient of the structure itself (modes=None)")
        return _modal_analysis(structure, values, path, start, settings, correction, observe)
    _functions(structure, path)
    _explicit._refused(structure, settings, path)
    _spin_refused(structure, settings)
    topology = structure.topology
    params, given = structure._merged(values, "transient_analysis", path=path)
    params = structure._unmodal(params, "transient_analysis", _UNMODAL)
    time, steps, functions = _instants(structure, path, given)
    missing = [m for m in topology.materials if f"{m}.rho" not in params]
    if missing:
        raise ValueError(f"transient_analysis: the materials {missing} have no rho (setup.material(name, ..., "
                         "rho=...)): a transient analysis needs the mass of every cell")
    form, payload = _start(structure, start)
    choices = _observations(observe)
    if correction is not None:
        if not callable(correction):
            raise TypeError(f"transient_analysis: correction is a function (t, u, v) -> [n_nodes, d] (an "
                            f"eqx.Module, a jax.tree_util.Partial, a function), got {type(correction).__name__}")
        field = jnp.zeros((structure.dofmap.n_nodes, structure.dofmap.dofs_per_node))
        correction = _hoisted(correction, jnp.zeros(()), field, field)
    # after the checks: no WARNING before a refusal; the start and the correction may be the committed arrays
    platform = _devices.platform((structure, params, steps, time, payload, correction))
    implicit = settings.scheme == "generalized-alpha"
    kind, backend, paths = _solve_paths("transient_analysis", structure, settings.preconditioner, settings.backend,
                                        platform, _log, solves=implicit)
    step = _explicit._concrete_step(structure, params, settings, steps)       # with INFO: once, message and analysis
    levels = _hierarchy(structure, platform, "transient_analysis") if implicit and kind == "multigrid" else None
    if _log.isEnabledFor(logging.INFO):
        joined = " " if settings.scheme == "generalized-alpha" else ", "        # "SuperLU on cpu"; ", on cpu"
        _log.info("transient analysis: %s%s%s", _short(structure, time, settings, kind, backend, levels, step),
                  joined, _suffix(settings, platform, paths)[2:])
        described = _described(structure, time, settings, kind, backend, form, correction, choices, step, levels)
        _log.debug("transient analysis: %s%s", described, _suffix(settings, platform, paths))   # the solver in full
    _explicit._undamped(structure, params, settings, steps)
    _tied(structure, settings)
    _arm_out_of_reach()
    _turning(structure, params, steps, settings, start)
    result = _transient(structure, params, steps, time, form, payload, correction, choices, settings, kind, backend,
                        step, levels, functions, monitor=_monitor.current())
    _turning(structure, params, steps, settings, start, result)
    return result._replace(values=given, path={"time": time, **steps})


def _spin_refused(structure: Structure, settings) -> None:
    """The refusals of a transient analysis in the rotating frame of a spin (``Setup.spin``, task T06.1): central
    differences (their Coriolis forces at the half step v_n+1/2 are unstable at the step they choose: the stiff modes
    grow at about 0.14 to 0.2 Omega per unit of time whatever the speed, decision ``2026-12-15-spin.md``), with contact
    (the step with contact, `static._balanced`, takes a symmetric affine term) and with ``preconditioner="multigrid"``
    (a V-cycle of a symmetric step matrix); the step matrix c_a M + c_v (C + G) + c_u (K - K_s) is not symmetric."""
    if settings.scheme == "central-difference":
        structure._unspun("transient_analysis", "central differences in a rotating frame are not in dyna_jax: their "
                          "Coriolis forces at the half step v_n+1/2 make the stiff modes grow, at about 0.14 to 0.2 "
                          "times the speed per unit of time at the stable step whatever the speed (an energy 4.65e7 "
                          "times its start after 5 turns of a ring at 30 000 rpm); take scheme='generalized-alpha' "
                          "(the default) or a solver of Diffrax (scheme='Tsit5')")
    if structure.topology.contacts:
        structure._unspun("transient_analysis", "a transient analysis in a rotating frame with contact is not in "
                          f"dyna_jax (the contacts {list(structure.contacts)}): model the rotating body in the fixed "
                          "frame and its contact with the drive velocity of the contact (Setup.contact(..., "
                          "drive='rotation'))")
    if settings.scheme == "generalized-alpha" and settings.preconditioner == "multigrid":
        structure._unspun("transient_analysis", "its step matrix c_a M + c_v (C + G) + c_u (K - K_s) is not "
                          "symmetric, which the conjugate gradient of preconditioner='multigrid' needs: take "
                          "'jacobi' (BiCGStab then) or 'factorization'")


def _tied(structure: Structure, settings, bounded: bool = True) -> None:
    """The WARNING of relations that tie the nodes of an augmented contact together where a step does not bound their
    resistance (`model.contact._tied`; ``bounded`` False: a reduced model, any tied nodes)."""
    text = _contact._tied(structure, settings.contact_tol, bounded)
    if text:
        _log.warning("transient_analysis: %s", text)


def _turning(structure: Structure, params, steps: dict, settings, start, result=None) -> None:
    """The WARNINGs of a rigid that turns under a contact with friction. Before the analysis (``result`` None): a
    `TransientState` whose rigid is at another orientation than the first instant of the path
    (`model.contact._jumped`), and an increment of the implicit scheme that turns it by much (`_coarse_turn`), the first
    one from the orientation at which the pairs are anchored at the ``start``: the declared one from rest and from
    displacements and velocities, that of the last increment of a static result. After it: the increments of the
    other schemes, whose steps between two instants are known then (``result.steps``), and the pairs that stick to a
    curved rigid turned under them (`_lagging`; with ``observe``, those of the last instant)."""
    if not structure.topology.contacts:
        return
    implicit, texts, anchored = settings.scheme == "generalized-alpha", [], {}
    if isinstance(start, TransientState):
        anchored = None
    elif isinstance(start, StaticResult):
        anchored = _last_values(start)
    if result is None:
        if isinstance(start, TransientState):
            texts.extend(_contact._jumped(structure, params, steps, start.history.get("contact_turn")))
        if implicit:
            texts.append(_contact._coarse_turn(structure, params, steps, settings.substeps, anchored))
    else:
        if not implicit and not isinstance(result.steps, jax.core.Tracer):
            made = np.asarray(result.steps)[1:]                       # 0: not reached (throw=False)
            texts.append(_contact._coarse_turn(structure, params, steps, np.where(made > 0, made, np.inf), anchored))
        if "contact" in result.state.history:
            texts.append(_contact._lagging(structure, params, steps, result.state.history["contact"]))
    for text in filter(None, texts):
        _log.warning("transient_analysis: %s", text)


def _checked_settings(settings) -> TransientSettings:
    if settings is None:
        return transient_settings()
    if not isinstance(settings, TransientSettings):
        raise TypeError(f"transient_analysis: settings= takes what dj.analysis.transient_settings(...) returns, got "
                        f"{type(settings).__name__}")
    # the one check, again: a hand-made one too (field by field: astuple would unfold a solver of Diffrax)
    return _settings(*(getattr(settings, field.name) for field in fields(settings)))


def _functions(structure: Structure | ReducedModel | MatrixModel, path) -> dict:
    """The values of ``path`` given as functions of time, ``{key: function}``, checked to be values of the loads (the
    forces, the pressures, the gravities) or of the imposed motions (the displacements and the second members of the
    linear relations, task TR4), and the moving supports all functions or all samples; a key that is no named value is
    left to the check of the path (its message and the close names)."""
    if not isinstance(path, Mapping):
        return {}
    functions = {key: value for key, value in path.items() if key != "time" and callable(value)}
    if not functions or isinstance(structure, MatrixModel):     # every value of a matrix model scales a load
        return functions
    whole = structure.structure if isinstance(structure, ReducedModel) else structure
    topology = whole.topology
    loads = [entry[0] for entry in (*topology.forces, *topology.pressures, *topology.gravities)]
    supports = [key for key, _ in topology.lifting] + [key for key, _ in topology.relation_values if key is not None]
    other = sorted(key for key in functions if key not in loads and key not in supports and key in topology.places)
    if other:
        raise ValueError(f"transient_analysis: the values of the path {other} are given as functions of time: only "
                         f"the values of the loads (the forces, the pressures, the gravities) and of the imposed "
                         f"motions (the displacements, the second members of the linear relations) may be: "
                         f"{sorted(set(loads + supports))}; give the others per instant, [n_t, ...] (a value of a "
                         "contact: the largest penalty along the path bounds the stable step of central differences, "
                         "and a drive moves the matter of its master linearly over a step, h (V_n + V_n+1) / 2); "
                         "a displacement whose dofs others hold already moves nothing: give the function to these")
    moving = [key for key in supports if key in path]
    sampled = sorted(key for key in moving if key not in functions)
    if sampled and len(sampled) < len(moving):
        raise ValueError(f"transient_analysis: the imposed motions {sorted(set(moving) - set(sampled))} are given as "
                         f"functions of time and {sampled} per instant: give them all as functions (their velocities "
                         "and accelerations exact, the derivatives of the functions) or all per instant (those of the "
                         "scheme on their samples)")
    return functions


def _instants(structure: Structure | ReducedModel | MatrixModel, path, given) -> tuple:
    """``(time [n_t], the other values of the path, checked, the functions of time among them)``: a value given as a
    function of time (`_functions`, a load or an imposed motion) is checked and kept in the path by its values at the
    instants (``jax.vmap`` of the function over them), the function by `_transient_system._hoisted` (``keep``: static
    when it captures no traced value)."""
    if not isinstance(path, Mapping) or "time" not in path:
        raise TypeError(f"transient_analysis: path is a dict with the instants under 'time' ({{'time': t, "
                        f"'<declaration>.<keyword>': values per instant}}), got "
                        f"{type(path).__name__ if not isinstance(path, Mapping) else sorted(path)}")
    time = jnp.asarray(path["time"], dtype=jnp.float64)
    if time.ndim != 1 or time.shape[0] < 2:
        raise ValueError(f"transient_analysis: path['time'] holds the instants [n_t], n_t >= 2, got shape "
                         f"{list(time.shape)}")
    if not isinstance(time, jax.core.Tracer):
        host = np.asarray(time)
        if not np.all(np.isfinite(host)) or not np.all(np.diff(host) > 0.0):
            raise ValueError("transient_analysis: path['time'] must be finite and strictly increasing")
    others = {key: value for key, value in path.items() if key != "time"}
    functions = {key: _hoisted(value, jnp.zeros(()), keep=True) for key, value in _functions(structure, path).items()}
    others.update({key: jax.vmap(function)(time) for key, function in functions.items()})
    steps = structure._path(others, given, "transient_analysis", analysis="transient")
    lengths = {key: value.shape[0] for key, value in steps.items() if value.shape[0] != time.shape[0]}
    if lengths:
        raise ValueError(f"transient_analysis: the values of the path have one entry per instant of path['time'] "
                         f"({time.shape[0]}), got {lengths}")
    return time, steps, functions


def _start(structure: Structure | MatrixModel, start, entry: str = "transient_analysis") -> tuple:
    """``(form, arrays)`` of a start: ``("rest", None)``, ``("static", (u, the state of its contact))``,
    ``("state", TransientState)`` or ``("data", (u, v))``, the fields checked to be [n_nodes, d] (a structure) or
    [n] (a `model.MatrixModel`: no contact, its static state None). ``entry``: the public entry of the messages (the
    start of `static_analysis` is read here too: `analysis._static_start`)."""
    matrices = isinstance(structure, MatrixModel)
    shape = (structure.n_dofs,) if matrices else (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
    contacts = not matrices and bool(structure.topology.contacts)
    kind = "a vector [n]" if matrices else "a nodal field"

    def field(value, what):
        value = jnp.asarray(value, dtype=jnp.float64)
        if value.shape != shape:
            raise ValueError(f"{entry}: {what} is {kind} {list(shape)}, got shape {list(value.shape)}")
        return value

    if start is None:
        return "rest", None
    if isinstance(start, StaticResult):
        if isinstance(start.state, _ReducedState):
            raise ValueError(f"{entry}: this StaticResult is that of a reduced model (its fields at the kept nodes): "
                             "the analysis of a structure or of a MatrixModel does not start from it; start that of "
                             f"the reduced model from it, {entry}(reduced, values, path, static)")
        u = jnp.asarray(start.displacement)
        state = start.state
        axes = u.ndim - len(shape)                           # 1: a load path or cases of a jax.vmap; 2: both
        if axes >= 2 or (axes == 1 and not start.path):
            paths = "each on a load path" if axes >= 2 else "no load path"
            raise ValueError(f"{entry}: this StaticResult holds cases of a jax.vmap ({paths}): map the analysis over "
                             f"them, jax.vmap({entry}, in_axes=(None, None, None, 0))(structure, values, path, "
                             "static)")
        if axes == 1:                                        # a load path: its last increment
            u, state = u[-1], jax.tree.map(lambda a: a[-1], state)
        if contacts and state is None:
            raise ValueError(f"{entry}: the StaticResult start has no contact state (StaticResult.state), "
                             "but the structure has contacts: start from a static analysis of this structure")
        return "static", (field(u, "the displacement of the StaticResult start"), state)
    if isinstance(start, TransientState):
        u = jnp.asarray(start.displacement)
        if u.ndim == len(shape) + 1 and u.shape[1:] == shape:
            raise ValueError(f"{entry}: this TransientState is stacked per instant (result.state); take "
                             "one instant, jax.tree.map(lambda a: a[k], result.state)")
        history = start.history
        needed = {"applied", "energy"} | ({"contact", "contact_step"} if contacts else set())
        if not isinstance(history, Mapping) or not needed <= set(history):
            raise ValueError(f"{entry}: the history of a TransientState start holds {sorted(needed)} (the "
                             f"state of a TransientResult of this {'MatrixModel' if matrices else 'structure'})")
        state = TransientState(*(field(getattr(start, name), f"the {name} of the TransientState start")
                                 for name in ("displacement", "velocity", "acceleration", "forces")),
                               {key: jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), value)
                                for key, value in history.items()},
                               jnp.asarray(start.counts, dtype=jnp.float64))
        return "state", state
    if isinstance(start, Mapping):
        if set(start) != {"displacement", "velocity"}:
            raise ValueError(f"transient_analysis: a start given as a dict holds 'displacement' and 'velocity', got "
                             f"{sorted(start)}")
        return "data", (field(start["displacement"], "start['displacement']"),
                        field(start["velocity"], "start['velocity']"))
    raise TypeError(f"transient_analysis: start is None, a StaticResult, a TransientState or a dict "
                    f"{{'displacement', 'velocity'}}, got {type(start).__name__}")


# ------------------------------------------------------------------------------------------- a reduced model
def _reduced_analysis(reduced: ReducedModel, values, path, start, settings, correction, observe) -> TransientResult:
    """`transient_analysis` of a reduced model (step R2 of the plan ``docs/plans/2026-11-27-pin-disc.md``; the
    docstring of `transient_analysis`, "A reduced model"): its checks, then `_reduced_transient`."""
    settings = _checked_settings(settings)
    scheme = settings.scheme
    name = scheme if isinstance(scheme, str) else type(scheme).__name__
    if settings.modes is not None:
        raise ValueError("transient_analysis: modes=n superposes the modes of a structure; a reduced model is already "
                         "on its basis (its modes: modal_analysis, then dj.reduction.reduce; leave modes=None)")
    if correction is not None:
        raise ValueError("transient_analysis: a reduced model takes no correction (a force on every node, whose "
                         "projection needs the basis on every node: not in the plan docs/plans/2026-11-27-pin-disc.md)")
    if settings.mass is not None:
        raise ValueError("transient_analysis: the mass of a reduced model is that of its build (B^T M B of the "
                         f"consistent mass, dense): mass={settings.mass!r} has no use (give mass=None)")
    if settings.preconditioner != "auto" or settings.backend is not None:
        raise ValueError("transient_analysis: a reduced model is solved densely in JAX: preconditioner and backend "
                         "have no use (give neither)")
    structure = reduced.structure
    params, given = reduced._merged(values, "transient_analysis", path=path)
    time, steps, functions = _instants(reduced, path, given)
    projected = getattr(reduced._host, "velocities", ())
    for key, _ in structure.topology.velocities:
        if (key in given and jnp.ndim(given[key]) != 0) or (key not in projected and not isinstance(start,
                                                                                                   TransientState)):
            raise ValueError(f"transient_analysis: the initial velocity {key!r} of a reduced model is a number at its "
                             "build and in the analysis (its basis holds one projection per value): declare a number "
                             f"and rebuild (got shape {list(jnp.shape(given.get(key, params[key])))})")
    contacts = structure.topology.contacts
    if scheme == "central-difference":
        exact = [p.contact for p in contacts if p.method != "penalty"]
        if exact:
            raise ValueError(f"transient_analysis: central differences take the contacts of method 'penalty': the "
                             f"contacts {exact} of method 'augmented' find their multipliers by iterations within a "
                             "step, which an explicit step does not make; take 'generalized-alpha'")
    elif scheme != "generalized-alpha":     # a solver of Diffrax: the first-order form of `_explicit` (task TR2)
        _explicit._without_history(structure, name)
        _explicit._dense(scheme, 2 * (reduced.n_dofs + len(reduced._host.lifts)) + (6 if contacts else 5),
                         "q and the imposed values, their rates, the energy and the counts")
    if scheme != "generalized-alpha":
        moving = sorted(key for key in reduced._host.lifts if key in steps and key not in functions)
        if moving:
            what = "central differences on a reduced model do not" if scheme == "central-difference" else \
                f"a solver of Diffrax on a reduced model (scheme={name!r}) does not"
            raise ValueError(f"transient_analysis: the imposed displacements {moving} move along the path: {what} "
                             "see the accelerations of their samples (zero between the instants, the impulses of "
                             "their linear interpolation at the instants), which its mass couples to its coordinates "
                             "(B^T M L); give them as functions of time (their accelerations exact), or take "
                             "'generalized-alpha'")
    form, payload = _reduced_start(reduced, start, scheme)
    choices = _observations(observe)
    reuse = bool(_reduced.REUSE)
    if _log.isEnabledFor(logging.INFO):
        platform = _devices.platform((reduced, params, steps, time, payload))
        n_t = time.shape[0]
        pairs = int(reduced._rows.shape[0]) // structure.dofmap.dofs_per_node
        if scheme == "generalized-alpha":
            solve = "Woodbury on the rows of the pairs" if reduced._rows.shape[0] <= reduced.n_dofs else \
                "Woodbury on the coordinates (more rows of pairs than coordinates)"
            solve += (", the tangent kept while the statuses of the pairs hold" if reuse else ", exact Newton") + \
                f", tol {settings.tol:g}, at most {settings.max_steps} steps"
            if _contact._augmented(structure):
                solve += f", the augmented Lagrangian to contact_tol {settings.contact_tol:g}"
            parts = [f"generalized-alpha (rho_inf {settings.rho_inf:g})", f"{n_t} instants, "
                     f"{(n_t - 1) * settings.substeps} steps", f"each step by {solve if contacts else 'one solve'}"]
        elif scheme == "central-difference":
            parts = ["central-difference", f"{n_t} instants, steps of at most {_explicit.SAFETY:g} times the "
                                           "critical step of the reduced model"]
        else:                               # the first-order form: its tolerances on q and q'
            parts = [f"{name} on the first-order form", _explicit._steps_text(structure, settings, n_t) +
                     (" on q and q'" if _explicit._adaptive(scheme) else "")]
        span = _over(time)
        short = (f"generalized-alpha (rho_inf {settings.rho_inf:g}), "
                 f"{_say.counted((n_t - 1) * settings.substeps, 'step')}{span}, " +
                 ("Woodbury" if contacts else "one solve")) if scheme == "generalized-alpha" else parts[0] + span
        _log.info("transient analysis of a reduced model: %s, %s %s", _say.counted(reduced.n_dofs, "dof"), short,
                  _devices.suffix(platform)[2:])                    # the rest at DEBUG (task MD7)
        _log.debug("transient analysis of a reduced model: %d dofs, %d imposed values, %d contact pairs, %s, "
                   "derivatives %s, start %s%s%s", reduced.n_dofs, len(reduced._host.lifts), pairs, ", ".join(parts),
                   settings.derivatives, form, f", observe {[name for name, _ in choices]}" if choices else "",
                   _devices.suffix(platform))
    _tied(structure, settings, bounded=False)
    _arm_out_of_reach()
    _turning(structure, params, steps, settings, start)
    result = _reduced_transient(reduced, params, steps, time, form, payload, choices, settings, reuse, functions,
                                monitor=_monitor.current())
    _turning(structure, params, steps, settings, start, result)
    return result._replace(values={**reduced.values, **given}, path={"time": time, **steps})


def _reduced_start(reduced: ReducedModel, start, scheme="generalized-alpha",
                   entry: str = "transient_analysis") -> tuple:
    """``(form, payload)`` of the start of a reduced model: ``("rest", None)``, ``("static", the _ReducedState of a
    static of the reduced model)`` or ``("state", TransientState of its unknowns)``. A solver of Diffrax (``scheme``)
    reads the applied forces and the energy of a state, the structural schemes with contact its contact too (a state
    of a solver of Diffrax holds none: the frictionless penalty has no state); with contact the keys of the contact and
    an energy of 4 or 5 terms (that of a state of a model without contact, [3], would be read out of bounds).
    ``entry``: as `_start` (`static_analysis` reads no more of a state than a solver of Diffrax: ``scheme`` None)."""
    n = reduced.n_dofs + len(reduced._host.lifts)
    if start is None:
        return "rest", None
    if isinstance(start, StaticResult):
        state = start.state
        if not isinstance(state, _ReducedState):
            raise ValueError(f"{entry}: a reduced model starts from a static of the reduced model "
                             "(static_analysis(reduced, ...)), not from that of the structure (its fields on every "
                             "node: their projection on the basis needs it whole)")
        coordinates = jnp.asarray(state.coordinates)
        if coordinates.ndim > 2 or (coordinates.ndim == 2 and not start.path):
            raise ValueError(f"{entry}: this StaticResult holds cases of a jax.vmap (no load path): map the analysis "
                             f"over them, jax.vmap({entry}, in_axes=(None, None, None, 0))(reduced, values, path, "
                             "static)")
        if coordinates.ndim == 2:                              # a load path: its last increment
            state = jax.tree.map(lambda a: a[-1], state)
        return "static", state
    if isinstance(start, TransientState):
        u = jnp.asarray(start.displacement)
        if u.ndim != 1 or u.shape[0] != n:
            what = "stacked per instant (result.state): take one instant, jax.tree.map(lambda a: a[k], " \
                   "result.state)" if u.ndim == 2 and u.shape[1] == n else \
                f"not that of this reduced model (its unknowns [{n}]: the coordinates, then the imposed values)"
            raise ValueError(f"{entry}: the TransientState start is {what}")
        history = start.history
        contacts = bool(reduced.structure.topology.contacts)
        needed = {"applied", "energy"} | ({"contact", "contact_step"} if contacts else set()) | \
            ({"factorizations", "rubbed"} if contacts and scheme in SCHEMES else set())
        if not isinstance(history, Mapping) or not needed <= set(history) or \
                (contacts and np.size(history["energy"]) < 4):     # with contact: [4], [5] with a drive
            raise ValueError(f"{entry}: the history of a TransientState start holds {sorted(needed)}, "
                             f"its energy [{'4 or 5' if contacts else 3}] (the state of a TransientResult of this "
                             "reduced model; with contact, a structural scheme starts from a state of a structural "
                             "scheme, whose history holds the contact)")
        floats = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), start)
        return "state", floats
    raise TypeError(f"{entry}: a reduced model starts from None, a StaticResult of the reduced model or a "
                    f"TransientState of its transient, got {type(start).__name__} (a start from data needs the basis "
                    "on every node)")


@eqx.filter_jit
def _reduced_transient(reduced: ReducedModel, params, steps, time, form, payload, choices, settings, reuse: bool,
                       functions=None, monitor=None) -> TransientResult:
    """The transient of a reduced model once its inputs are checked: its system (`_reduced._ReducedSystem`), its start
    (`_reduced._initial`), ``diffrax.diffeqsolve`` and the result (`_integrated`); central differences in steps of at
    most the stable step of the reduced model (`_reduced._ReducedSystem.stable_step`); a solver of Diffrax on the
    first-order form of a structure (`_explicit._stepping`, task TR2). Compiled once per reduced model, keys and
    shapes, settings, start form, observations and functions of the path."""
    system = _reduced._system(reduced, params, steps, time, settings, reuse, functions)
    y0 = _reduced._initial(system, time, form, payload)

    def stepping(saveat):
        if settings.scheme == "generalized-alpha":
            n_steps = (time.shape[0] - 1) * settings.substeps
            return (TERM, _Balanced(GeneralizedAlpha(settings.rho_inf)), PathSteps(time, substeps=settings.substeps),
                    n_steps, y0, system, saveat)
        if settings.scheme != "central-difference":
            return _explicit._stepping(system, y0, time, saveat, settings)
        step = system.stable_step(_explicit.SAFETY)
        return (TERM, _Balanced(CentralDifference()), PathSteps(time, dt=step, substeps=settings.substeps), None, y0,
                system, saveat)

    return _integrated(system, time, choices, settings, stepping, monitor)


# --------------------------------------------------------------------------------------------- a matrix model
def _matrix_analysis(model: MatrixModel, values, path, start, settings, correction, observe) -> TransientResult:
    """`transient_analysis` of a `model.MatrixModel` (task TR3; the docstring of `transient_analysis`, "A matrix
    model"): its checks, then `_matrix_transient`."""
    settings = _checked_settings(settings)
    scheme = settings.scheme
    name = scheme if isinstance(scheme, str) else type(scheme).__name__
    if settings.modes is not None:
        raise ValueError("transient_analysis: modes=n superposes the modes of a structure (its mesh, its loads and "
                         "its fields); a MatrixModel takes its matrices as given (its modes: modal_analysis(K, M, n), "
                         "then MatrixModel of the projected matrices; leave modes=None)")
    if scheme == "central-difference":
        raise ValueError("transient_analysis: a MatrixModel takes generalized-alpha or a solver of Diffrax: central "
                         "differences need a lumped mass and the bound of their stable step on the cells of a mesh "
                         "(Irons' theorem), which matrices given have not; take 'generalized-alpha' or a solver of "
                         "Diffrax ('Tsit5', its steps chosen by itself)")
    if settings.mass is not None:
        raise ValueError(f"transient_analysis: the mass of a MatrixModel is its M: mass={settings.mass!r} has no use "
                         "(give mass=None; a lumped mass: MatrixModel(K, diagonal M))")
    if settings.preconditioner in ("jacobi", "multigrid"):
        raise ValueError(f"transient_analysis: the step matrix of a MatrixModel is factorized: preconditioner="
                         f"{settings.preconditioner!r} has no use (its conjugate gradient needs a step matrix "
                         "symmetric positive definite, and the multigrid the mesh of a structure); give 'auto' or "
                         "'factorization'")
    if settings.backend is not None and not model.sparse:
        raise ValueError("transient_analysis: a dense MatrixModel is factorized in JAX (LU): backend is the sparse "
                         "solver of a sparse one (give backend=None)")
    model = model._rechecked()
    params, given = model._merged(values, "transient_analysis")
    time, steps, functions = _instants(model, path, given)
    form, payload = _start(model, start)
    choices = _observations(observe)
    for label, choice in choices or ():
        if type(choice).__module__.startswith("dyna_jax.doe"):
            raise TypeError(f"transient_analysis: observe[{label!r}] is a {type(choice).__name__} of dj.doe, which "
                            "reads a nodal field of a mesh by its regions; a MatrixModel has none: give a function of "
                            "the result of the instant, lambda r: r.displacement[i] (its fields [n])")
    if correction is not None:
        if not callable(correction):
            raise TypeError(f"transient_analysis: correction is a function (t, u, v) -> [n] (an eqx.Module, a "
                            f"jax.tree_util.Partial, a function), got {type(correction).__name__}")
        field = jnp.zeros(model.n_dofs)
        correction = _hoisted(correction, jnp.zeros(()), field, field)
    if scheme != "generalized-alpha":
        _explicit._dense(scheme, 2 * model.n_dofs + 5, "u and v, the energy and the counts")
    # the sparse solver chosen here, on the concrete arrays (under the trace the platform is the default device's)
    backend = _matrices._backend(model, settings.backend, _devices.platform((model, params, steps, time, payload,
                                                                             correction)))
    if _log.isEnabledFor(logging.INFO):
        n_t = time.shape[0]
        if scheme == "generalized-alpha":
            solve = f"factorization ({_label(backend, settings.backend)})" if model.sparse else "LU in JAX"
            parts = [f"generalized-alpha (rho_inf {settings.rho_inf:g})", f"{n_t} instants, "
                     f"{(n_t - 1) * settings.substeps} steps", f"the step by {solve}"]
        else:
            parts = [f"{name} on the first-order form", _explicit._steps_text(None, settings, n_t)]
        platform = _devices.platform((model, params, steps, time, payload, correction))
        span = _over(time)
        short = (f"generalized-alpha (rho_inf {settings.rho_inf:g}), "
                 f"{_say.counted((n_t - 1) * settings.substeps, 'step')}{span}, " +
                 (_short_solver("factorization", backend, None) if model.sparse else "dense LU")) \
            if scheme == "generalized-alpha" else f"{name}, {parts[1]}{span}"
        _log.info("transient analysis of a MatrixModel: %s, %s %s", _say.counted(model.n_dofs, "dof"), short,
                  _devices.suffix(platform)[2:])                    # the rest at DEBUG (task MD7)
        _log.debug("transient analysis of a MatrixModel: %d dofs, %s, %s, %s, %s, derivatives %s, start %s%s%s%s",
                   model.n_dofs, "sparse" if model.sparse else "dense",
                   "damping" if model.damping() is not None else "no damping", _say.counted(len(model.names), "load"),
                   ", ".join(parts), settings.derivatives, form, ", a correction" if correction is not None else "",
                   f", observe {[label for label, _ in choices]}" if choices else "", _devices.suffix(platform))
    result = _matrix_transient(model, params, steps, time, form, payload, correction, choices,
                               replace(settings, backend=backend), functions, monitor=_monitor.current())
    return result._replace(values=given, path={"time": time, **steps})


@eqx.filter_jit
def _matrix_transient(model: MatrixModel, params, steps, time, form, payload, correction, choices, settings,
                      functions=None, monitor=None) -> TransientResult:
    """The transient of a matrix model once its inputs are checked: its system (`_matrices._MatrixModelSystem`), its
    start (`_matrices._initial`), ``diffrax.diffeqsolve`` and the result (`_integrated`): generalized-alpha, or a
    solver of Diffrax on the first-order form of a structure (`_explicit._stepping`). Compiled once per model (its
    patterns, names and what its build verified), keys and shapes, settings, start form, observations, static part
    of the correction and functions of the path."""
    system = _matrices._system(model, params, steps, time, correction, settings, functions)
    y0 = _matrices._initial(system, time, form, payload)

    def stepping(saveat):
        if settings.scheme == "generalized-alpha":
            n_steps = (time.shape[0] - 1) * settings.substeps
            return (TERM, _Balanced(GeneralizedAlpha(settings.rho_inf)), PathSteps(time, substeps=settings.substeps),
                    n_steps, y0, system, saveat)
        return _explicit._stepping(system, y0, time, saveat, settings)

    return _integrated(system, time, choices, settings, stepping, monitor)


# ------------------------------------------------------------------------------------- a structure on its modes
def _modal_analysis(structure: Structure, values, path, start, settings, correction, observe) -> TransientResult:
    """`transient_analysis` of a structure on its n lowest modes (``transient_settings(modes=n)``, task T02.7; the
    docstring of `transient_analysis`, "On the modes"; `analysis._modal_basis`): its refusals, the device of the
    static correction, its INFO message, then `_modal_transient`."""
    n = settings.modes
    topology, dofmap = structure.topology, structure.dofmap
    if topology.contacts:
        raise ValueError(f"transient_analysis: modal superposition is linear: a structure with contact takes the full "
                         f"structure (the contacts {list(structure.contacts)}; leave modes=None)")
    if correction is not None:
        raise ValueError("transient_analysis: a correction is a force of the nodal fields (t, u, v): not with modes "
                         "(modes=n); take the full structure (modes=None)")
    if n >= dofmap.n_free:
        raise ValueError(f"transient_analysis: modes={n} superposes fewer modes than the {dofmap.n_free} free dofs of "
                         "the structure (modal_analysis: n < n_free); take fewer modes, or the full structure "
                         "(modes=None)")
    params, given = structure._merged(values, "transient_analysis", path=path)
    time, steps, functions = _instants(structure, path, given)
    supports = [key for key, _ in topology.lifting] + [key for key, _ in topology.relation_values if key is not None]
    moving = sorted(key for key in supports if key in steps)
    if moving:
        raise ValueError(f"transient_analysis: the imposed displacements {moving} move along the path: an imposed "
                         "motion along the path needs the full structure (modes=None); on the modes an imposed "
                         "displacement is constant (in values, or declared)")
    missing = [m for m in topology.materials if f"{m}.rho" not in params]
    if missing:
        raise ValueError(f"transient_analysis: the materials {missing} have no rho (setup.material(name, ..., "
                         "rho=...)): a transient analysis needs the mass of every cell")
    form, payload = _start(structure, start)
    choices = _observations(observe)
    scheme = settings.scheme
    if scheme != "generalized-alpha":
        _explicit._dense(scheme, 2 * n + 5, "the modal coordinates q and q', the energy and the counts")
    platform = _devices.platform((structure, params, steps, time, payload))
    solve, given_backend = None, settings.backend
    if settings.residual:
        unheld = _modal_basis._unheld(structure)
        if unheld is not None:
            raise ValueError(f"transient_analysis: residual=True needs K invertible: the structure is not held; take "
                             f"residual=False (its displacements leave rigid-body modes free, of zero frequency: they "
                             f"are superposed, their static correction does not exist): {unheld}")
        impl = _default(platform, dofmap.n_free) if settings.backend is None else get_backend(settings.backend)
        _refuse_platform("transient_analysis", impl, platform)
        solve = _devices.resolved("transient_analysis.residual", "auto" if settings.backend is None else
                                  "factorization", platform, entry="transient_analysis",
                                  places={"factorization": _where(impl)})
        if solve.fallback:
            _log.warning(_devices.fallback_message(
                "transient_analysis", "the static correction of the modes (residual=True, the default with modes)",
                "K is factorized on the host once per analysis (K goes to the host, the corrections of the instants "
                "come back)", "take residual=False (the analysis on the GPU alone), backend='cudss' when it is "
                f"installed, or the CPU ({_TO_THE_CPU})"))
        settings = replace(settings, backend=impl.name)
    if _log.isEnabledFor(logging.INFO):
        exact = form == "state" and _modal_basis._exact(payload, n)
        parts = [f"{n} modes of {dofmap.n_free} free dofs ({int(np.count_nonzero(topology.prescribed))} prescribed)",
                 "damping" if topology.damping is not None else "no damping"]
        mass = "lumped" if settings.mass == "lumped" else "consistent"
        if scheme == "generalized-alpha":
            parts += [f"generalized-alpha (rho_inf {settings.rho_inf:g}), {mass} mass",
                      f"{time.shape[0]} instants, {(time.shape[0] - 1) * settings.substeps} steps",
                      f"the step by a dense solve of {n} unknowns"]
        else:
            name = scheme if isinstance(scheme, str) else type(scheme).__name__
            parts += [f"{name} on the first-order form of the modes, {mass} mass",
                      _explicit._steps_text(None, settings, time.shape[0]) +
                      (" on q and q'" if _explicit._adaptive(scheme) else "")]
        parts.append(f"the static correction by the factorization of K ({_label(settings.backend, given_backend)})"
                     if settings.residual else "no static correction")
        projection = "projected on the modes: q0 = Phi^T M u0_f, q0' = Phi^T M v0_f"
        start_text = "" if form == "rest" else f" ({projection})" if not exact else \
            f" (its modal state when its modes are those of this analysis, else {projection})"
        parts += [f"derivatives {settings.derivatives}", f"start {form}{start_text}"]
        if choices is not None:
            parts.append(f"observe {[label for label, _ in choices]}")
        span = _over(time)
        if scheme == "generalized-alpha":
            short = (f"generalized-alpha (rho_inf {settings.rho_inf:g}), "
                     f"{_say.counted((time.shape[0] - 1) * settings.substeps, 'step')}{span}")
        else:
            short = f"{name}, " + _explicit._steps_text(None, settings, time.shape[0]) + span
        _log.info("transient analysis on the modes: %s of %s, %s%s%s", _say.counted(n, "mode"),
                  _say.counted(dofmap.n_free, "free dof"), short, "" if settings.residual else ", no static correction",
                  _devices.suffix(platform, solve))                 # the rest at DEBUG (task MD7)
        _log.debug("transient analysis on the modes: %s%s", ", ".join(parts), _devices.suffix(platform, solve))
    result = _modal_transient(structure, params, steps, time, form, payload, choices, settings, functions,
                              monitor=_monitor.current())
    return result._replace(values=given, path={"time": time, **steps})


@eqx.filter_jit
def _modal_transient(structure: Structure, params, steps, time, form, payload, choices, settings,
                     functions=None, monitor=None) -> TransientResult:
    """The transient of a structure on its modes once its inputs are checked: the modes at the values
    (`_modal_basis._modal_basis`), the system of the modes (`_modal_basis._system`: a `_matrices._MatrixModelSystem`
    whose saved state is the nodal one), its start (`_modal_basis._initial`), ``diffrax.diffeqsolve`` and the result
    (`_integrated`): generalized-alpha, or a solver of Diffrax on the first-order form of the modes
    (`_explicit._stepping`). Compiled once per structure, keys and shapes, settings, start form, observations and
    functions of the path."""
    basis = _modal_basis._modal_basis(structure, params, settings.modes, settings.modal,
                                      lumped=settings.mass == "lumped")
    system = _modal_basis._system(structure, params, steps, time, basis, settings, functions)
    y0 = _modal_basis._initial(system, basis, time, form, payload)

    def stepping(saveat):
        if settings.scheme == "generalized-alpha":
            n_steps = (time.shape[0] - 1) * settings.substeps
            return (TERM, _Balanced(GeneralizedAlpha(settings.rho_inf)), PathSteps(time, substeps=settings.substeps),
                    n_steps, y0, system, saveat)
        return _explicit._stepping(system, y0, time, saveat, settings)

    return _integrated(system, time, choices, settings, stepping, monitor)


def _observations(observe, entry: str = "transient_analysis", of: str = "an instant",
                  result: str = "TransientResult") -> tuple | None:
    """``observe`` as a tuple of (name, choice), None without (``entry``, ``of`` and ``result`` for the messages: the
    analysis, what a choice reads (``"an instant"``, ``"a frequency"``) and the type of its result)."""
    if observe is None:
        return None
    what = f"a function of the result of {of} (a {result} of {of}: r.displacement, r.contact...; a dj.doe.Select)"
    if not isinstance(observe, Mapping) or not observe:
        raise TypeError(f"{entry}: observe is a non-empty dict {{name: choice}}, a choice {what}")
    for name, choice in observe.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{entry}: the names of observe are non-empty strings, got {name!r}")
        if not callable(choice):
            raise TypeError(f"{entry}: observe[{name!r}] is {what}, got {type(choice).__name__}")
    return tuple(observe.items())


def _suffix(settings: TransientSettings, platform: str, paths: tuple) -> str:
    """The device at the end of the INFO message (`linalg._devices.suffix`): the solve of the step is generalized-
    alpha's alone (the other schemes solve no step matrix), the search of large sliding that of every scheme."""
    solve, search = paths
    return _devices.suffix(platform, solve if settings.scheme == "generalized-alpha" else None, search)


def _over(time) -> str:
    """`` over 0.001 s``: the span of the instants ``time`` for an INFO line, read on the host (a constant array inside
    a trace too: its indexing would be traced); empty when they are traced."""
    if isinstance(time, jax.core.Tracer):
        return ""
    instants = np.asarray(time)
    return f" over {float(instants[-1] - instants[0]):.4g} s"


def _short(structure, time, settings, kind, backend, levels, step) -> str:
    """The analysis in a few words, for its INFO line (task MD7; the solver in full at DEBUG, `_described`): its
    scheme, its steps and its span, the solver of its steps; an explicit scheme or a solver of Diffrax also its mass,
    its damping and what bounds its steps (central differences: the floor of steps per interval, the stable step and
    Irons' bound)."""
    scheme = settings.scheme
    n_t = time.shape[0]
    span = _over(time)
    if scheme == "generalized-alpha":
        steps = _say.counted((n_t - 1) * settings.substeps, "step")
        solver = _short_solver(kind, backend, levels)
        return f"generalized-alpha (rho_inf {settings.rho_inf:g}), {steps}{span}, {solver}"
    # an explicit scheme or a solver of Diffrax: its mass, its damping and what bounds its steps (the floor of steps
    # per interval, the stable step and Irons' bound of central differences: the full run of the fiche of MD7)
    mass = "lumped" if _explicit._lumped(scheme, settings.mass) else "consistent"
    damping = "damping" if structure.topology.damping is not None else "no damping"
    name = "central differences (explicit)" if scheme == "central-difference" else \
        scheme if isinstance(scheme, str) else type(scheme).__name__
    return f"{name}{span}, {mass} mass, {damping}, " + _explicit._steps_text(structure, settings, n_t, step)


def _described(structure, time, settings, kind, backend, form, correction, choices, step, levels=None) -> str:
    """The settings of one analysis in a few words, for its INFO message (``step`` the stable step of central
    differences, `_explicit._concrete_step`; ``levels`` those of the multigrid)."""
    dofmap = structure.dofmap
    held = int(np.count_nonzero(structure.topology.prescribed))
    scheme, n_t = settings.scheme, time.shape[0]
    mass = "lumped" if _explicit._lumped(scheme, settings.mass) else "consistent"
    if scheme == "generalized-alpha":
        solve = f"factorization ({_label(backend, settings.backend)})" if kind == "factorization" else \
            "conjugate gradient (jacobi)"
        if levels is not None:
            solve = f"conjugate gradient (multigrid, {levels.described()})"
        solve += _contact_path(structure, kind)[1]      # with contact: the exact solves on its contact dofs
        parts = [f"{scheme} (rho_inf {settings.rho_inf:g}), {mass} mass", f"{n_t} instants, "
                 f"{(n_t - 1) * settings.substeps} steps", f"the step by {solve}"]
    else:
        name = scheme if isinstance(scheme, str) else type(scheme).__name__
        parts = [f"{name}, {mass} mass", _explicit._steps_text(structure, settings, n_t, step)]
    parts[1:1] = ["damping" if structure.topology.damping is not None else "no damping"]
    parts = [f"{dofmap.n_free} free dofs, {held} prescribed", *parts, f"derivatives {settings.derivatives}",
             f"start {form}"]
    if correction is not None:
        parts.append("a correction")
    if choices is not None:
        parts.append(f"observe {[name for name, _ in choices]}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------------------------- the computation
@eqx.filter_jit
def _transient(structure: Structure, params, steps, time, form, payload, correction, choices, settings, kind,
               backend, step=None, levels=None, functions=None, monitor=None) -> TransientResult:
    """`transient_analysis` once its inputs are checked: the system, the start, ``diffrax.diffeqsolve`` and the
    result without the values and the path given. Compiled once per structure, keys and shapes, settings, start form,
    observations, static part of the correction and functions of the path (``eqx.filter_jit``: the arrays traced, the
    rest static). ``step`` the stable step of central differences computed before (`_explicit._concrete_step`), None
    to compute it here. ``levels``: the patterns of the multigrid of the step matrix with ``kind="multigrid"`` (an
    argument: its index arrays traced, not constants), else None. ``functions``: the values of the path given as
    functions of time (`_instants`), evaluated at the time of each step in place of the interpolation of their
    samples. ``monitor``: the lines of ``dj.log(every=)`` (`analysis._monitor`, static: a change compiles again), None
    for none."""
    dofmap = structure.dofmap
    lumped = _explicit._lumped(settings.scheme, settings.mass)
    # once: K, C, the stable step and the forces; the blocks of a law with a scale (E of the isotropic law) as their
    # unit K_e and E of each cell, so that under jax.vmap over E the steps read one unit K_e for the batch (task P12)
    stiffness = structure._element_stiffness(params, scaled=True)
    whole = [_whole(K_e) for K_e in stiffness]
    K = structure.assembler.assemble(whole)
    M = structure._lumped_mass(params) if lumped else structure.assembler.assemble(structure._element_mass(params))
    C = structure._damping(params, lumped=lumped, stiffness=whole)
    if structure._spins:          # the matrix of the velocities of the step, C + G: not symmetric (task T06.1)
        G = structure._gyroscopic(params)
        C = G if C is None else C + G
    # S = c_a M + c_v C + c_u K, all c > 0 (generalized-alpha), M positive definite, C and K semi-definite: the hint
    # (with a spin, S is not symmetric: no hint, the LU of the factorization or BiCGStab, `_transient_system`)
    # with linear relations whose slaves have two masters, T^T M_L T is not diagonal: its conjugate gradient
    free = _MatrixSystem(K=K, M=M, C=C, mass=_mass_inverse(M, lumped and dofmap._diagonal_lumping, settings.tol),
                         load=Partial(_no_load, dofmap.n_free), backend=backend, definite=not structure._spins)
    shape = (dofmap.n_nodes, dofmap.dofs_per_node)
    held = dofmap.fixed.reshape(shape)
    # the invariants of the steps, once (`_StructureSystem`): the masses, and the loads and the imposed displacements
    # when none of their values is on the path
    topology = structure.topology
    loaded = any(entry[0] in steps for entry in (*topology.forces, *topology.pressures, *topology.gravities))
    moving = any(key in steps for key, _ in (*topology.lifting, *topology.relation_values))
    masses = damping_masses = None
    if lumped:
        masses = structure._lumped(params)
        if topology.damping is not None:
            damping_masses = masses if topology.damping_cells is None else \
                structure._lumped(params, structure._cell_rayleigh(params)[0])      # the regions' (the global: masses)
    # the forces by the cell matrices for the values and the reverse mode; the forward mode would hold one tangent of
    # K_e per direction through the loop (jacfwd over N values, under a batch of B cases: B (N + 1) K_e, which no
    # budget sees; 3.2 times the temporaries of the energy over 3 directions, measured): the gradient of the energy
    forces_by_cells = settings.derivatives == "reverse"
    system = _StructureSystem(structure=structure, params=params, path=_path(time, steps, functions), free=free,
                              correction=correction, held=held if held.any() else None,
                              lumped=lumped, damped=topology.damping is not None, preconditioner=kind, tol=settings.tol,
                              hook=_contact._hook(structure), max_steps=settings.max_steps,
                              contact_tol=settings.contact_tol, throw=settings.throw, masses=masses,
                              damping_masses=damping_masses,
                              loads=None if loaded else structure._external(params),
                              lifted=None if moving else structure._lifting(params), levels=levels,
                              cells=structure._cell_matrices(params, stiffness) if forces_by_cells else None)
    y0 = _initial(system, time, form, payload)

    def stepping(saveat):
        if settings.scheme == "generalized-alpha":
            n_steps = (time.shape[0] - 1) * settings.substeps
            return (TERM, _Balanced(GeneralizedAlpha(settings.rho_inf)), PathSteps(time, substeps=settings.substeps),
                    n_steps, y0, system, saveat)
        # central differences, a solver of Diffrax (`analysis._explicit`)
        return _explicit._stepping(system, y0, time, saveat, settings, step, stiffness)

    return _integrated(system, time, choices, settings, stepping, monitor)


def _integrated(system, time, choices, settings: TransientSettings, stepping, monitor=None) -> TransientResult:
    """``diffrax.diffeqsolve`` of the system ``system`` (a `_StructureSystem`, the `_reduced._ReducedSystem` of a
    reduced model or the `_matrices._MatrixModelSystem` of a matrix model) on the instants ``time``, its saves (the
    observations ``choices``, None: the fields and the state) and the result without the values and the path given;
    ``stepping(saveat)`` gives ``(term, solver, controller, n_steps, y0, args, saveat)`` of the scheme (n_steps None
    when the steps are chosen during the solve). What it reads of the system, not its type (task TR3): its fields
    (`_transient_system._Mechanical.fields`; ``FIELDS_APART``: a reduced model's, at its kept nodes, saved apart from
    its state; a structure's and a matrix model's are its state), its reactions (None: a reduced model, a matrix
    model) and its contact (None without). With a contact of method ``"augmented"``, generalized-alpha carries the
    largest bound of `static._reach` of its steps in its state (`integrators.StepSolution.reach`): the WARNING of
    `static._out_of_reach`, after the steps. ``monitor`` (task MD4): the lines of ``dj.log(every=)``, given to the
    structural scheme (`_transient_system._Balanced`) and to the system whose Newton says its failures; a solver of
    Diffrax writes none (a WARNING says so)."""
    apart = system.FIELDS_APART
    implicit = settings.scheme == "generalized-alpha"       # whose steps check the equilibria that they accept
    structure = getattr(system, "structure", None)
    reached_tol = implicit and structure is not None and any(
        p.method == "augmented" for p in structure.topology.contacts)
    dtypes = {}                             # the dtype of each observation, read when Diffrax traces ``save``

    def save(t, y, system):
        # the state of a case that failed (throw=False: NaN from its failed step on, Diffrax saves the state at the
        # end of that step, keep_step of PathSteps) and what is computed from it are taken at rest and NaN, so that no
        # NaN derivative reaches the adjoint solves of the steps of a jax.vmap through the lane of that case, nor the
        # NaN cotangent of a loss that reads that state, through jnp.where(ok, ...) or jnp.nansum too (task T09.7)
        alive = _finite(*jax.tree.leaves(y))
        rest = _rested(alive, y)
        contact = system.contact_state(t, rest)
        energy = system.energies(t, rest, contact)
        out = {"energy": _lost(alive, energy), "counts": y.counts}
        y = system.saved(t, y)              # a structure on its modes: its nodal state (task T02.7)
        rest = _rested(alive, y)
        if choices is None:                 # the statuses as floats: Diffrax fills the instants not reached with inf
            saved = None if contact is None else contact._replace(status=contact.status.astype(jnp.float64))
            state = _lost(alive, rest)._replace(counts=y.counts)
            out = {**out, "state": state, **_lost(alive, {"reactions": system.reactions(rest), "contact": saved})}
            return {**out, "fields": _lost(alive, system.fields(rest))} if apart else out
        u, v, a = system.fields(rest)
        # the result of the instant (`transient_analysis`, ``observe``): what is not known before the end, None
        instant = TransientResult(t, u, v, a, system.reactions(rest), contact, energy, None, None, None, None, {}, {},
                                  TransientState(*rest))
        observed = {name: jnp.asarray(choice(instant)) for name, choice in choices}
        dtypes.update({name: value.dtype for name, value in observed.items()})
        return {**out, "observed": _lost(alive, {name: _floats(value) for name, value in observed.items()})}

    if choices is None:
        saveat = dfx.SaveAt(ts=time, fn=save, solver_state=reached_tol)
    else:
        saveat = dfx.SaveAt(subs=[dfx.SubSaveAt(ts=time, fn=save), dfx.SubSaveAt(t1=True, fn=_final)],
                            solver_state=reached_tol)
    term, solver, controller, n_steps, y0, args, saveat = stepping(saveat)
    if monitor is not None and isinstance(solver, _Balanced):     # its steps and their failures written
        solver = replace(solver, monitor=monitor)
        if _monitor.journal(monitor):                             # a hundred rows over its span (task MD7)
            solver = replace(solver, span=(time[0], time[-1]), total=n_steps)
        if hasattr(args, "monitor"):
            args = replace(args, monitor=monitor)
    elif _monitor.journal(monitor):         # the journal: no row (the review of MD7: no WARNING never asked for)
        _log.debug("transient_analysis: the journal has no rows for a solver of Diffrax (%s), which chooses its steps "
                   "inside itself", type(solver.solver).__name__)
    elif monitor is not None:
        _log.warning("transient_analysis: dj.log(every=) writes no line of the steps of a solver of Diffrax (%s), "
                     "which chooses them inside itself, the rejected ones among them: take scheme='generalized-alpha' "
                     "or 'central-difference' to see them", type(solver.solver).__name__)
    carried = (y0, jax.eval_shape(lambda: solver.init(term, time[0], time[-1], y0, args)))
    solution = dfx.diffeqsolve(term, solver, t0=time[0], t1=time[-1], dt0=None, y0=y0, args=args, saveat=saveat,
                               stepsize_controller=controller, adjoint=_adjoint(settings, carried, n_steps),
                               max_steps=n_steps, throw=settings.throw)
    if reached_tol:                         # (cache, size, the largest bound of its steps) of `GeneralizedAlpha`
        _out_of_reach(solution.solver_state[2], settings.contact_tol)
    saved, ts = (solution.ys, solution.ts) if choices is None else (solution.ys[0], solution.ts[0])
    result = solution.result
    reached = jnp.isfinite(ts)

    def kept(x):
        x = jnp.asarray(x)
        return jnp.where(reached.reshape(reached.shape + (1,) * (x.ndim - 1)), x, jnp.nan)

    counts = kept(saved["counts"])
    first = counts[:1]
    iterations, made = (jnp.nan_to_num(jnp.diff(counts[:, i], prepend=first[:, i]), nan=0.0).astype(jnp.int32)
                        for i in range(2))
    energy = {key: kept(value) for key, value in saved["energy"].items()}
    if choices is None:
        state = TransientState(*jax.tree.map(kept, saved["state"]))
        contact = saved["contact"]
        if contact is not None:                                  # an instant not reached: NaN, its pairs open
            contact = jax.tree.map(kept, contact)
            contact = contact._replace(status=jnp.nan_to_num(contact.status, nan=0.0).astype(jnp.int32))
        u, v, a = (kept(x) for x in saved["fields"]) if apart else \
            (state.displacement, state.velocity, state.acceleration)
        reactions = None if saved["reactions"] is None else kept(saved["reactions"])
        return TransientResult(time, u, v, a, reactions, contact, energy, None, iterations, made, result, {},
                               {}, state)
    ok = result == dfx.RESULTS.successful                       # a failed case: no state to start from
    state = TransientState(*jax.tree.map(lambda x: jnp.where(ok, x[-1], jnp.nan), solution.ys[1]))
    observed = {name: _restored(kept(value), dtypes.get(name, value.dtype), settings.throw)
                for name, value in saved["observed"].items()}
    return TransientResult(time, None, None, None, None, None, energy, observed, iterations, made, result, {},
                           {}, state)


def _final(t, y, system):
    """The state kept at the end with ``observe`` (`_integrated`): that of the result (`_Mechanical.saved`)."""
    return system.saved(t, y)


def _floats(value):
    """An observation as floats: Diffrax fills the instants not reached with inf, which an integer cannot hold (they
    are NaN in `TransientResult.observed`)."""
    value = jnp.asarray(value)
    return value if jnp.issubdtype(value.dtype, jnp.inexact) else value.astype(jnp.float64)


def _restored(value, dtype, throw: bool):
    """An observation saved as floats (`_floats`) back to its ``dtype`` (an integer or a boolean: a status, a count of
    pairs) with ``throw`` (a failure raises: every instant is reached, the floats hold the integers exactly; 0 at an
    instant not reached all the same, `model.OPEN` for a status as in `TransientResult.contact`, should a failure not
    raise, under ``EQX_ON_ERROR=nan``); as floats without (NaN at the instants that a failed case did not reach) and
    for the inexact dtypes (``dtype`` that of the floats when the observation was not traced)."""
    if not throw or jnp.issubdtype(dtype, jnp.inexact):
        return value
    return jnp.nan_to_num(value, nan=0.0).astype(dtype)


def _adjoint(settings: TransientSettings, carried, n_steps: int | None):
    """The adjoint of Diffrax of ``settings.derivatives``; the checkpoints of the reverse mode by default
    floor(sqrt(2 n_steps)) (`_explicit.CHECKPOINTS` when the number of steps is not known before the solve, n_steps
    None), at most `CHECKPOINT_BYTES` of what each one keeps, at least 1: ``carried``, the state y and the state of the
    solver (the cache of the step: with the factorization, the step matrix and its pattern, nnz values and indices, 23
    to 26 times y on hex8 cantilevers of 3000 and 4860 free dofs, measured)."""
    if settings.derivatives == "forward":
        return dfx.ForwardMode()
    if settings.derivatives == "both":
        return dfx.DirectAdjoint()
    checkpoints = settings.checkpoints
    if checkpoints is None:
        size = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(carried))
        count = _explicit.CHECKPOINTS if n_steps is None else math.floor(math.sqrt(2 * n_steps))
        checkpoints = max(1, min(count, CHECKPOINT_BYTES // max(size, 1)))
    return dfx.RecursiveCheckpointAdjoint(checkpoints=checkpoints)


def _initial(system: _StructureSystem, time, form: str, payload) -> SecondOrderState:
    """The state of the start (``transient_analysis``, ``start``): a `TransientState` as it is (its correction
    evaluated at the start when it has none and the analysis has one, dropped when the analysis has none; then its
    forces F_n and its applied forces computed again with the correction of the analysis); else u and v given, the
    held dofs on their imposed motion (u the path at t0, v its slope over the first interval, a = 0; given as functions
    of time, u, v and a their values and derivatives at t0, `_StructureSystem.motion`), the correction at (t0, u0, v0),
    the contact (`_StructureSystem.contact_start`), F0, a0 = M^-1 (-F0) on the free dofs (with functions, the inertia
    of the held masses with it, M^-1 (-F0 - M a_h) + a_h), the applied forces and the energy of the start (that of the
    contact springs in it)."""
    t0, structure = time[0], system.structure
    if form == "state":
        u, v, a, F = payload.displacement, payload.velocity, payload.acceleration, payload.forces
        history = dict(payload.history)
        history.pop("modes", None)          # the modal state of a transient on the modes (task T02.7): no use here
        had = "correction" in history
        if system.correction is None:
            history.pop("correction", None)
        elif not had:
            history["correction"] = system._evaluated(t0, u, v)
        if system._driven():                 # the anchors of the state are where the matter is at its first instant
            history["contact_time"] = jnp.asarray(t0, jnp.float64)
        history.update(_turned(structure, system._at(t0)))
        if had != (system.correction is not None):           # added or dropped: the forces of the start again
            F = system.forces(t0, u, v, history, None)
            history["applied"] = system._applied(t0, u, a, F, history)
        return SecondOrderState(u, v, a, F, history, payload.counts)
    shape = (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
    u = jnp.zeros(shape) if form == "rest" else payload[0]
    v = structure._velocity(system.params) if form in ("rest", "static") else payload[1]
    dofmap = structure.dofmap
    exact = system.exact_motion()           # the moving supports as functions of time: their derivatives at t0
    if system.held is not None or dofmap._relations is not None:
        if exact:
            imposed, slope, accelerated = system.motion(t0)
        else:
            imposed = system.imposed(t0)
            slope = (system.imposed(time[1]) - imposed) / (time[1] - t0)
        if dofmap._relations is None:
            u, v = jnp.where(system.held, imposed, u), jnp.where(system.held, slope, v)
        else:                               # u = T q + u_0: the slaves follow their masters and the imposed part
            u, v = structure._admissible(u, imposed), structure._admissible(v, slope)
    history = {} if system.correction is None else {"correction": system._evaluated(t0, u, v)}
    if system.hook is not None:            # the rest, the state of the static analysis, or the rest at u (data)
        history.update(system.contact_start(t0, u, None if form == "rest" else payload[1] if form == "static"
                                            else "data"))
    F = system.forces(t0, u, v, history, None)
    # with functions, M a0 = -F0 on the free rows with the inertia of the held masses: a0 = M^-1 (-F0 - M a_h) + a_h
    a = system.inverse_mass(-F - system.inertia(accelerated)) + accelerated if exact else system.inverse_mass(-F)
    history["applied"] = system._applied(t0, u, a, F, history)
    start = 0.5 * jnp.vdot(v, system.inertia(v)) + structure._energy(system.params, u)
    start = start + system.contact_energy(t0, u, history)
    zero = jnp.zeros_like(start)
    history["energy"] = jnp.stack([start, zero, zero] + ([zero] if system.hook is not None else []) +
                                  ([zero] if system._driven() else []))
    return SecondOrderState(u, v, a, F, history, jnp.zeros(2))
