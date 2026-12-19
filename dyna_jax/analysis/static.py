"""Static equilibrium of a `Structure`: loads, imposed displacements and reactions, by Newton-CG.

    result = static_analysis(structure)                         # the values declared in its Setup
    result = static_analysis(structure, {"press.y": -0.1})      # values: optional and partial
    result.displacement     [n_nodes, d]: the free dofs solved, the imposed values on the prescribed ones
    result.reactions        [n_nodes, d]: the forces of the supports on the prescribed dofs, zero elsewhere
    result.contact          `model.ContactState` at the equilibrium (gaps, pressures, contact forces, energy;
                            tangential tractions, slips and statuses of the friction) of the declared contacts,
                            None without contact
    result.values           the values given (checked, float64), which the scene of the result merges with
                            the declared ones
    result.state            the internal state of the contact at the end (slips, contact points, multipliers),
                            the start of what follows

    over = jax.vmap(static_analysis, in_axes=(None, 0))         # the structure shared, not captured
    sweep = over(structure, {"press.y": -deltas})               # one case per value, one compilation

    t = jnp.linspace(0.0, 1.0, 20)                              # a load path of 20 increments
    history = static_analysis(structure, None, {"press.y": -0.1 * t})
    history.displacement    [20, n_nodes, d]: every field has a leading axis of increments
    history.path            the path given (checked, float64)
    on_path = jax.vmap(static_analysis, in_axes=(None, 0, None))    # cases on one path

    # the equilibrium from a state instead of rest: the slips of the friction of what came before
    released = static_analysis(structure, {"press.y": -0.02}, None, history)

with d = ``structure.dofmap.dofs_per_node`` (3, or 2 for planar cells: x, y; r, z in axisymmetry, where forces and
reactions are those of the whole revolution).

The unknowns are the free dofs u_f; the prescribed dofs carry the imposed field u_p (lifting). The residual is

    R(u_f) = K u_f + r_imp - f + grad E_c          (on the free dofs)

with K the assembled stiffness on the free dofs and r_imp the coupling of the free dofs to the imposed
ones, both from `Structure.strain_energy` (r_imp is its gradient at the imposed field alone), f the loads of
the declarations (forces, pressures, gravities: `Structure.load`), and E_c the penalty contact energy of the
structure (absent without contact; grad E_c is minus the contact forces of the private hook of `model.contact`,
given the contact state at the start of the increment: the rest, or on a path the state at the end of the
previous increment): the Jacobian of R costs one sparse product plus the contact term, never assembled
(``jax.linearize``). optimistix cancels it
(``optx.root_find`` with ``optx.Newton``, full steps), lineax's conjugate gradient solves each Newton step through
`_PreconditionedCG`, and ``optx.ImplicitAdjoint`` differentiates the root with the same wrapper (decision
``docs/decisions/2026-11-20-static-analysis-newton-cg.md``). Without contact, with every law linear and K factorized
(the default on the CPU), the preconditioner is the inverse of the Jacobian itself: every linear solve is then exact,
one host solve checked by its residual (`_FactorizedSolve`, see "The linear solves without contact" below).
The reactions are the internal and contact forces minus the external ones on the prescribed dofs (the loads put on
a support included).

Friction. With Coulomb's friction on a contact (``Setup.contact(..., friction=)``), the contact forces are those of
the pairs, not an energy's gradient, and their tangent is not symmetric where pairs slide (decisions
``docs/decisions/2026-11-24-contact.md`` and ``2026-11-25-coulomb-friction.md``): every linear solve (the predictor,
the Newton steps, the derivatives) is non-symmetric, solved exactly on the contact dofs (see "The linear solves with
contact" below) or by `_PreconditionedBiCGStab` (the same preconditioners; its round-off floor `BICGSTAB_FLOOR`; 0 for
a zero right-hand side; the operator transposed for the adjoint), and the root finder
`_DampedNewton`: its first `WHOLE_STEPS` steps whole, then halved until they decrease 1/2 |R|^2 (Newton's whole steps
alone may cycle between stuck and sliding pairs), its steps counting the rejected trials. The predictor of an
increment is the root of the trial forces of the hook (the pairs closed or touching taken stuck, the elastic trial of
the radial return; `TRIAL_PASSES` linear solves, the closed pairs of each chosen at the root of the previous one),
not the tangent at its start (at rest every pair is open). The state of the friction, the plastic slip of the pairs,
is history: along a path it goes from an increment to the next; without a path, one increment from rest.

Large sliding. A contact declared with ``sliding="large"`` (decision ``docs/decisions/2026-11-25-large-sliding.md``)
takes the same solvers, also without friction: its forces act along a smoothed normal of the master, not as the
gradient of an energy. Its state carries, from an increment to the next, the candidate facets of each slave node (a
search on the host at the start of the increment, from the previous equilibrium) and its contact point; at the
equilibrium of each increment the ``check`` of the hook raises when a closed pair lies on an edge that none of its
candidates shares (the increment slid it too far: take more increments). With the default penalty, a few Newton
steps per increment; a stiff one (c = 100) makes the increments of large sliding much harder (more increments).

Drive. A contact declared with a drive (``Setup.contact(..., friction=, drive=)``: the velocity V of the matter of its
master along its mesh, a belt, a disc that turns; step S of the plan ``docs/plans/2026-11-27-pin-disc.md``) slides
steadily: a static analysis has no time, so each closed pair whose drive along the master PV is not zero carries the
tangential force mu N PV / |PV| (the limit of Coulomb's law under a matter that keeps moving, exact), its tangent
mu PV / |PV| times that of N (the private hooks of `model.contact`, ``steady``; the pairs without a drive along their
master keep Coulomb's law). The state at the end of the increment is the update of the friction, s + e + t / k, so
that a transient analysis that starts from the result has the forces of the statics at its start and stays there.

Augmented Lagrangian. A contact declared with ``method="augmented"`` (decision
``docs/decisions/2026-11-25-augmented-lagrangian.md``) gives its pairs multipliers, in the state of the hook: their
normal (and tangential, with friction) forces, which shift the law of the penalty. Each increment is then an outer
fixed point (`_multiplied`: ``optx.fixed_point`` with `_Uzawa`, Anderson's mixing, ``optx.ImplicitAdjoint``) whose
map is the equilibrium above with the multipliers given and the forces of the law there (the ``uzawa`` of the hook),
until the penetration (and the elastic slip of the stuck pairs) is below ``contact_tol`` times h; then the equilibrium
at the converged multipliers, carried to the next increment with the state.

In a time step (``affine``, the implicit transient; decision ``docs/decisions/2026-12-14-augmented-transient.md``) that
test on positions says nothing of the forces: with B = K + A, a gap off by g is a force off by (G B^-1 G^T)^-1 g, about
m g / (beta dt^2), so that contact_tol h is a force that grows as 1 / dt^2 without bound (a body at rest on a rising
plane bounced by 237 times its weight). The updates of a step stop when its contact forces are also within
``contact_tol`` of the largest one: an update whose forces change by dL leaves them off by at most (G B^-1 G^T)^-1 / k
times dL, k the stiffness of the pairs (`_force_change`). For that bound to be known and small, the stiffness of the
pairs is raised in the step to a multiple of (a bound of) that resistance (`_compliance`,
`model.contact._stiffened`), whatever the declared penalty; the multipliers found are then turned into those with which
the declared penalty gives the same forces (`model.contact._lowered`), the history of the next step. The statics do
none of it: their resistance, that of K, does not grow, and contact_tol h bounds their forces by contact_tol h / u
times theirs, u the displacements.

Lagrange multipliers. With a contact of method ``"lagrange"`` (decisions ``docs/decisions/2026-11-24-contact.md``, "The
solvers", and ``2026-11-25-lagrange-multipliers.md``), the forces of the pairs are unknowns: each increment solves
F(u_f, w, lam) = 0 for the free dofs, the local kinematics w of the pairs (their gaps and, with friction, their slips)
and their multipliers lam (normal and tangential forces), its last rows the complementarity functions of the pairs
(lam_N - <lam_N - k g>, lam_T minus the projection of P lam_T - k s on Coulomb's disc: `model.contact`), by a
semi-smooth Newton (`_semismooth`) whose every step factorizes the bordered matrix [[K, 0, -G^T], [-G, I, 0], [0, C_w,
C_lam]] (G the Jacobian of the kinematics, constant in small sliding) on a sparse pattern fixed for the structure
(`_layout`) by the sparse direct solver of the host (``backend``), on the GPU too: its matrix then goes to the host at
every step, and a WARNING says so (decision ``docs/decisions/2026-11-28-device-choice.md``). With friction, the Newton
starts from the root of the trial (the pairs closed at the start taken stuck), then takes whole steps and halves them as
the damped Newton above. The root is differentiated by ``jax.lax.custom_root``, whose tangent solve factorizes the same
matrix. The other contacts of such a structure (method ``"penalty"``, small sliding) are pairs of the same system, their
multipliers the forces of their law. In an implicit time step (task T08.9, decision
``docs/decisions/2026-12-15-contact-small-steps.md``) the Newton stops on the forces of the step, its loads, K u,
the inertia of the motion in the step A (u - u_start) and G^T lam, not on A u, which grows as 1 / dt^2 and let the
prediction pass at small steps; the rows of the complementarity are weighed by the resistance of their pairs over k
(k raised to `model.contact.STEP_LAGRANGE` times it, a scale only), so that a gap off by g, a force off by that
resistance times g, is read as a force; each test no lower than the round-off of its terms.

Load path. ``path`` (positional, so that ``jax.vmap(static_analysis, in_axes=(None, 0, None))`` maps the values
and shares the path: ``jax.vmap`` maps the keyword arguments too) is a dict of named values whose leading axis is
that of the increments, the same number n for every key; the values absent from it are those of ``values``, else
the declared ones. The increments are a ``lax.scan``: each one is the equilibrium above at the values of its slice,
from the equilibrium of the previous one (the first from rest, u = 0 and the rest state of the contact: one
increment from rest is the analysis without path). The state of the contact at the end of an increment (the
``update`` of the hook, nothing for the frictionless penalty) starts the next one, through the arguments of the
root find (never through its start alone: the implicit adjoint differentiates it). A path holds the values that
load the model or move its contacts (forces, pressures, gravities and rho, imposed displacements, rigid planes, given
gaps, penalties); the others of the materials and those of the elements declarations, which enter K, are refused:
K, its magnitude
|K| and its factorization (the preconditioner) are built once, outside the ``scan``, so that neither the store of
factorizations nor the memory of the reverse mode grows with the increments (decision
``docs/decisions/2026-11-24-contact.md``, "The load path").

Start (task T02.6, decision ``docs/decisions/2026-12-14-static-from-a-state.md``). ``start``, a `StaticResult` or the
`TransientState` of an instant, gives what the first increment takes from the one before it, in place of the rest
(`analysis._static_start`): the displacements, where its Newton begins; the state of the contact, the history that
its equilibrium depends on, in the arguments of the root find (with their gradient);
the imposed displacements it had; the unit of the displacements ("Scales"). A path in two parts, the second from the
result of the first, is the path in one piece, to the round-off of what XLA compiles otherwise for other numbers of
increments.

Scales. optimistix stops Newton when the last step and the residual are both below ``tol`` component by
component (``atol + rtol |y|``, and ``atol`` for the residual), so the problem is solved in the scaled
variables y = u_f / u_ref, r = R / f_ref. The first Newton step, the linear predictor (the tangent at
the start of the increment, u_f = 0 without path, solved by the same CG), sets them: u_ref is its largest
displacement (imposed ones included), on a path the largest over the increments so far (a running maximum: the
unit of the displacements never shrinks, and an increment unloaded to zero keeps the unit of the path; a ``start``
brings its own, and a start far from the equilibrium loosens the step test alone, not the residual one), f_ref the
largest force of the increment: of its loads (the coupling to its imposed displacements and the contact forces
included), measured as the smaller of its residual at rest and its residual at its start (the out-of-balance of the
previous equilibrium; the same without path), and of the internal forces of the predictor on every dof (the
reactions included). Those of the increment alone, so that an increment far smaller than the previous ones meets
``tol`` relative to its own forces (optimistix requires the residual test as well as the step test); a predictor far
from the solution (the closed pairs of the previous increment, an unloading that opens them) overestimates them, and
the residual test of that increment is then relative to the forces of its predictor (more increments there). A
residual evaluated in floating point sits at the round-off of the internal forces, which a slender structure makes
much larger than its loads: relative to the loads alone it could not reach ``tol``. In a model with rotations (shells,
beams), the bending forces of a thin section are the small difference of shear and membrane terms (t / L)^-2 times
larger, and the assembled internal forces no longer show those terms: f_ref is then at least ``FLOOR / tol`` times the
largest of |K| |u_first|, the bound at which the linear solves themselves stop (a cantilever strip of shells of L / t =
1000 stopped at 5e-10 of its forces and no Newton step went below; task T04.4); the step keeps its own test. Without
rotations nothing changes. The limit that stays: the round-off of the displacements themselves grows with (L / t)^2 and
with the number of cells along L, and the step may no longer go below ``tol``: the strip at L / t = 2000 takes 33 to 42
steps in 64 and 128 cells and raises after ``max_steps`` in 256, at L / t = 5000 from 32 cells on. Give ``tol=1e-8``
there (2 or 3 steps, the same deflection to 1e-6).
optimistix's loop starts from the predictor.

The linear solves with contact (task T01.7, decision ``docs/decisions/2026-11-29-contact-linear-solve.md``). The
contact forces depend on the free dofs of the nodes of the pairs alone and act on them alone (E, `_contact_dofs`:
in large sliding the slaves and the whole master surface), so that the Jacobian is J = B + E H E^T, B = K (K + A in
an implicit step) and H [m, m] the tangent of the contact. On the factorization (the CPU path), every linear solve of
an equilibrium with contact (every method but the Lagrange multipliers, with and without friction, in small and large
sliding) is **Woodbury's exact solve** (`_ContactSolve`): H read on the operator of the solve itself (one product per
colour of the contact dofs, `_probing`, then B_EE subtracted: whatever the state of the pairs there, the trial's for
the predictor), Z = K^-1 E made once per analysis by the same factorization (one host call for its m columns, outside
the ``scan`` of a path), then one host solve per linear solve, checked against the bound of the wrappers and refined
only where it misses (at most `REFINEMENTS` times; measured: never on the cases of the task). With
``"jacobi"`` (the GPU path), the wrapper preconditioned by the **block Jacobi**: the inverse diagonal of K off E, the
inverse of the block J_EE of the operator on E. With ``"multigrid"``, beyond `WOODBURY_DOFS` contact dofs,
`WOODBURY_PROBES` products per solve or `WOODBURY_BYTES` of Z, the wrappers preconditioned by the preconditioner alone,
as before (the INFO message says which, and why). Measured against the wrappers alone (decision): the same equilibria
to round-off, from 384 to 8 host solves (and the 60 columns of Z) on a hex8 block dragged in full sliding, and Hertz's
frictionless cylinder in 190 instead of 409 ms.

The linear solves without contact (task P11, decision ``docs/decisions/2026-11-30-host-callbacks.md``). Without
contact, with every law linear in small strains (``structure.topology.linear``: the Jacobian is K) and the
preconditioner ``"factorization"`` (P = K^-1 to round-off), every linear solve of an equilibrium (the predictor, the
Newton steps, the implicit derivatives) is **exact** (`_FactorizedSolve`): z = P b, one host solve, its residual
checked against the bound of the conjugate gradient below and refined only where it misses (as Woodbury's exact solve,
`_refined`). A linear equilibrium takes 2 host solves (6 with the conjugate gradient of one iteration, whose estimate,
first residual and second residual each apply P), its gradient 3 (9), for the same 2 Newton steps; the displacements
are those of the conjugate gradient to round-off. A law that is not linear (a law added outside
`elements.materials._LINEAR`) keeps the conjugate gradient preconditioned by the factorization; the residual of the
statics is K u + b whatever the law (`_residual`), only the contact makes it nonlinear.

Each conjugate gradient stops on its residual alone, relative to its right-hand side: at most
``CG_FRACTION * tol`` times it, but never below ``FLOOR`` times the terms |J| |z| of the product (the
round-off of J z for the estimate z = P b of the preconditioner), nor below ``CG_FRACTION * tol`` in the
scaled units for the Newton steps. lineax's own test also compares each step of CG to the components of
its unknown, which a solve cannot know in advance (a tangent, a cotangent, or a Newton correction of
round-off size): the wrapper writes the unknown in a unit large enough for that test to always pass.

The equilibrium of an increment is `_balanced` (private; decision ``docs/decisions/2026-11-26-time-integration.md``:
the implicit step of the transient analysis reuses it): every method of contact and the friction go through it, it
raises none of its failures but returns them as its status (`_FAILURES`), which `static_analysis` raises with the
messages of the module, and it takes an affine term besides (`_Affine`, A u_f - g: the inertia and the damping of an
implicit step), whose forces A u at the predictor enter f_ref. ``StaticResult.state`` keeps the state of the contact
at the end of each increment, the start of what follows.

`static_analysis` writes its settings at INFO level to the logger ``dyna_jax.analysis.static`` when it runs
in Python (once per trace under ``jit``), the device last; on the GPU, a WARNING when ``"auto"`` takes a path of the
host (the Lagrange multipliers, the search of large sliding: `linalg._devices`).
"""
from __future__ import annotations

import logging
import time
from functools import partial
from functools import reduce as functools_reduce
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import lineax as lx
import lineax.internal as lxi
import numpy as np
import optimistix as optx
from jax.flatten_util import ravel_pytree
from scipy.sparse import csr_matrix

from dyna_jax import _messages as _say
from dyna_jax.reduction.reduced import ReducedModel
from dyna_jax.analysis import _monitor
from dyna_jax.elements.materials import _positive
from dyna_jax.linalg import _devices, _multigrid
from dyna_jax.linalg.backends import _default, _host, _label, _refuse_platform, _usable, _where, get_backend
from dyna_jax.linalg.factorization import _factorize, factorize
from dyna_jax.linalg.sparse import _CSCStructure, SparseMatrix, SparsePattern
from dyna_jax.model import contact as _contact
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.structure import Structure

if TYPE_CHECKING:
    from dyna_jax.analysis.transient import TransientState


_log = logging.getLogger(__name__)
#: The end line of an analysis (`_told_end`): a logger of its own, so that the messages of ``dyna_jax.analysis.static``
#: are those of the start alone (the tests and the applications that count them).
_end = logging.getLogger(__name__ + ".end")

#: Preconditioners of the conjugate gradient: ``"auto"`` follows the device of the computation (`linalg._devices`).
PRECONDITIONERS = ("auto", "factorization", "jacobi", "multigrid")
#: Tolerance of each conjugate gradient, as a fraction of the Newton tolerance ``tol``.
CG_FRACTION = 0.1
#: Round-off level of a residual J z, relative to the largest term of |J| |z| (about 1e3 machine epsilons:
#: measured below 3e-16 on assembled stiffnesses); no conjugate gradient is asked to go below it: its bound has this
#: floor with z estimated by P b, and a CG that stalls below it with z its iterate stops there (`_PreconditionedCG`).
FLOOR = 1e3 * float(np.finfo(np.float64).eps)
#: The conjugate gradient computes its true residual b - J z every this many iterations (as lineax's ``lx.CG``); in
#: between, the residual of its recurrence.
STABILISE = 10
#: A conjugate gradient stalls when its true residual (max norm) has not gone below its smallest value so far for this
#: many computations of it in a row (`STABILISE` iterations each; a CG still converging, however slowly, goes on):
#: below `FLOOR` |J| |z| it then stops, at the round-off of its iterate z. A slender beam preconditioned by Jacobi
#: (hex20, 360 free dofs, L / h = 10): |K| |z| is 3.8e5 times the |K| |P b| of its bound, its true residual stops
#: decreasing at 4e-16 to 8e-16 |K| |z|, 60 times above that bound, and its CG stops after 260 iterations instead of
#: running to its limit (task T01.8, `test_static_analysis.py`).
STALLS = 3
#: A CG stops on a stall only when its true residual is also below this times |b| (max norms): K singular (a structure
#: that nothing holds) under a load it cannot balance keeps a residual of the order of |b| while its iterate runs away
#: along a rigid motion, and |J| |z| with it (the cantilever of `tests/test_equilibrium_increment.py` without its
#: clamp: 280 |b|, its iterate 5.5e7, `FLOOR` |K| |z| 1.1e6); a stall at round-off is far below (the slender beam:
#: 1e-9 |b|). Above it the CG runs to its limit and raises, as before (task T01.8).
STALL_RESIDUAL = 1e-6
#: The last Newton step is checked at ``STEP_FACTOR * tol`` relative to the largest displacement (the unknown
#: is written in units of STEP_FACTOR times it), the residual at ``tol``: round-off on the displacements is
#: about the condition number of K times that on the residual.
STEP_FACTOR = 100.0
#: Unit of the unknown inside each conjugate gradient and BiCGStab (`_PreconditionedCG`, `_PreconditionedBiCGStab`),
#: relative to the estimate P b of its solution: large enough that lineax's test on the steps always passes, so that
#: the solve stops on its residual.
UNIT = 1e20
#: The round-off level of BiCGStab (friction): 10 machine epsilons times the terms |J| |z| (decision
#: ``docs/decisions/2026-11-24-contact.md``: with `FLOOR`, its floor of every pair closed and stuck stopped it above
#: what the Newton steps of a stiff penalty need, from c = 1e5).
BICGSTAB_FLOOR = 10.0 * float(np.finfo(np.float64).eps)
#: BiCGStab starts from P b plus this times max |P b| times a fixed normal vector (lineax takes the initial residual as
#: its shadow vector: from 0 or P b, a right-hand side on a few dofs, the cotangent of a reaction, breaks it down).
START = 1e-2
#: The true residual |b - J z| of a BiCGStab solve is checked at the end against this times its bound; above it,
#: BiCGStab runs again from z (`_PreconditionedBiCGStab`), then the check raises.
RESIDUAL_CHECK = 10.0
#: The most runs of a BiCGStab solve after its first (`_PreconditionedBiCGStab`), each from the iterate of the one
#: before, within its budget of iterations: after a true residual above its check, or a breakdown (task T07.4: on
#: a tangent that is not symmetric, a cantilever of 320 dofs and a condition number of 1.9e6, Jacobi's BiCGStab broke
#: down, r_0 . r exactly 0, in one Newton step of four; restarted, it converged, 1 to 3 restarts in 570 to 1560
#: iterations, measured on these systems).
BICGSTAB_RESTARTS = 10
#: Woodbury's exact solve on the contact dofs (`_ContactSolve`) keeps the columns Z = B^-1 E [n_free, m] of the free
#: contact dofs E (`_contact_dofs`) when they hold at most this many bytes (float64, for one case); beyond, the
#: linear solves of the equilibrium are those of the preconditioner alone (`_contact_path`). Under ``jax.vmap`` over
#: values of B (E, rho, the damping), each case holds its own columns (the memory times the cases), and in a transient
#: analysis they are in the cache of the solver, which the checkpoints of the reverse mode count
#: (`transient.CHECKPOINT_BYTES`).
WOODBURY_BYTES = 2**28
#: The exact solves on the contact dofs (Woodbury's, and the block Jacobi of the GPU path) take at most this many
#: contact dofs m: each linear solve probes its operator on the contact dofs (one product per colour of `_probing`, m
#: in large sliding) and factorizes a dense m x m matrix by LU. Measured on the cases of the task (decision
#: ``docs/decisions/2026-11-29-contact-linear-solve.md``): a hex8 block on a hex8 plate, m = 150 in 39 colours, its
#: steps 25 times faster than BiCGStab; the pin-disc whole (m = 2646, Z 7.1 GB) takes the solves of the preconditioner
#: alone (its reduced model is the answer of the plan).
WOODBURY_DOFS = 1024
#: The exact solves on the contact dofs make at most this many products of the operator per linear solve (its probes:
#: the colours of `_probing` in small sliding, every contact dof in large sliding); beyond, the solves of the
#: preconditioner alone (`_contact_path`). Measured (decision ``docs/decisions/2026-11-29-contact-linear-solve.md``):
#: 104 probes per solve in large sliding still made the steps 1.35 times faster than BiCGStab (its 25 iterations of two
#: products and two host solves); the probes grow with m, the iterations of BiCGStab hardly.
WOODBURY_PROBES = 128
#: The contact dofs are probed this many at a time: one ``jax.vmap`` of the operator up to this many probes, beyond it
#: ``jax.lax.map`` of batches of this many (the probes completed by zero ones to a whole number of batches: one copy of
#: the operator in the program).
_PROBES = 32
#: Woodbury's exact solve refines its solution, z <- z + P (b - J z), at most this many times where its residual is
#: above twice its bound (round-off: one refinement on the cases measured, none in most solves); beyond, above
#: `RESIDUAL_CHECK` times its bound, it fails (the status ``"contact solve residual"``).
REFINEMENTS = 10
#: The LU of the dense matrix of an exact solve on the contact dofs (C = I + Z_E H of Woodbury, the block J_EE of the
#: block Jacobi) whose smallest pivot is at most this times its largest (or not finite) is singular to working
#: precision: Woodbury's solve gives NaN there (the status "contact solve not finite"), the block Jacobi takes the
#: inverse diagonal of B on the block instead.
_SINGULAR = 1e3 * float(np.finfo(np.float64).eps)
#: With friction, the first Newton steps of each increment taken whole (from the predictor; a step whose residual is
#: not finite is not), before the backtracking of the damped Newton (`_WholeThenArmijo`).
WHOLE_STEPS = 5
#: With friction, the linear solves of the predictor of each increment: the root of the trial forces of the hook (the
#: closed pairs stuck), its closed pairs those of the previous solve (the start for the first).
TRIAL_PASSES = 2
#: The default ``contact_tol`` of `static_analysis`: the multipliers of a contact of method ``"augmented"`` are updated
#: until the penetration of every closed pair (the elastic slip of every stuck one) is below this times the size h of
#: its slave facets (decision ``docs/decisions/2026-11-25-augmented-lagrangian.md``: measured at the default penalty,
#: the reactions within 6e-5 of the exact contact from strains of 1e-3 to Hertz's; with 1e-3, where the penetration of
#: the penalty alone is below it, a single update left them at 1e-3).
CONTACT_TOL = 1e-4
#: The linear solves of the derivative of the multipliers (the adjoint of their fixed point, each product an inner
#: implicit solve at ``CG_FRACTION * tol``) stop at this times ``tol``, relative to their right-hand side.
MULTIPLIER_FRACTION = 10.0
#: The updates of the multipliers mixed by Anderson over this many previous ones (`_Uzawa`; measured: the tight solves
#: in half the Newton steps, the same stops at the default ``contact_tol``).
ANDERSON = 5

#: The round-off of a position in the updates of the multipliers of a time step, in machine epsilons times the largest
#: coordinate or displacement: a change of the multipliers below that times the stiffness of the pairs is round-off.
POSITION_ROUNDING = 10.0

#: The spread of the diagonal preconditioner of the derivative of the multipliers of a time step with friction: the
#: pairs of a body in flight are open, their Jacobian is -I, and lineax's BiCGStab, whose first half step is then
#: exact, gives NaN (0 / 0); with different diagonal entries it converges in a few iterations.
SPREAD = 0.1

#: A row of a contact of method "lagrange" in the bordered system whose entries of G on the free dofs are all below
#: this times the largest entry of G is held by the displacements (a slave node on a symmetry plane, its slip across
#: it): its multiplier is zero (`_exact`; its law must give it no force there, or the analysis raises).
UNMOVED = 1e-12
#: The backtracking of the semi-smooth Newton of the Lagrange multipliers (`_semismooth`, after its first
#: `WHOLE_STEPS` steps): a step is halved until |F|^2 decreases by this times twice its fraction (Armijo's rule on the
#: merit 1/2 |F|^2, whose slope along a Newton step is -|F|^2).
SLOPE = 0.1

_SPD = (lx.symmetric_tag, lx.positive_semidefinite_tag)
_BICGSTAB = ("static_analysis: a BiCGStab solve (a tangent that is not symmetric: friction, large sliding) {}; the "
             "model may be too ill-conditioned for that tol (with "
             "preconditioner='jacobi', take 'multigrid' or 'factorization'; with 'multigrid', take 'factorization'; or "
             "raise tol), the penalty too stiff for it (raise tol), or the model not held by its displacements (K "
             "singular)")
_NOT_FINITE = ("static_analysis: K, the initial residual or the linear predictor is not finite: check the values "
               "(finite, E > 0 in every cell), the loads and the imposed displacements")
#: The failures of a BiCGStab solve, in the message `_BICGSTAB` (`_PreconditionedBiCGStab`, `_messages`).
_BICGSTAB_FAILURES = {"limit": "did not converge within 10 iterations per unknown", "breakdown": "broke down",
                      "not finite": "gave a result that is not finite",
                      "residual": f"ended with a residual above {RESIDUAL_CHECK:g} times its tolerance"}
#: The failures of Woodbury's exact solve on the contact dofs (`_ContactSolve`), with and without friction: their
#: statuses ``"contact solve not finite"`` and ``"contact solve residual"`` (`_FAILURES`).
_CONTACT_SOLVE = {
    "not finite": "static_analysis: Woodbury's exact solve on the contact dofs gave a result that is not finite: the "
                  "tangent of the contact makes the Jacobian singular, or the values are not finite (check them: "
                  "finite, E > 0 in every cell)",
    "residual": f"static_analysis: Woodbury's exact solve on the contact dofs ended with a residual above "
                f"{RESIDUAL_CHECK:g} times its tolerance after {REFINEMENTS} refinements: the model may be too "
                f"ill-conditioned for that tol (raise tol), or the contact forces depend on dofs out of the contact "
                f"dofs (a limit of the library: preconditioner='multigrid' takes the Krylov solves)"}
#: The failures of the exact solve by the factorization of K (`_FactorizedSolve`, no contact): a result that is not
#: finite is the status ``"not finite"`` (`_NOT_FINITE`), a residual above its check ``"factorization residual"``.
_FACTORIZED = {
    "not finite": _NOT_FINITE,
    "residual": f"static_analysis: a linear solve by the factorization of K ended with a residual above "
                f"{RESIDUAL_CHECK:g} times its tolerance after {REFINEMENTS} refinements: the model may be too "
                f"ill-conditioned for that tol (raise tol), or not held by its displacements (K singular)"}
_CG_LIMIT = ("static_analysis: a conjugate gradient did not converge within 10 iterations per free dof; the model may "
             "be too ill-conditioned for that tol (with preconditioner='jacobi', take 'multigrid' or 'factorization'; "
             "with 'multigrid', take 'factorization'; or raise tol), or not held by its displacements (K singular)")
_MULTIPLIER_SOLVE = ("static_analysis: a linear solve of the derivative of the multipliers of the augmented "
                     "Lagrangian (the adjoint of their fixed point, by {}) {}; it is preconditioned by the identity, "
                     "each of its products an implicit solve of the equilibrium: raise tol, or the penalty (the "
                     "updates of the multipliers then contract faster)")
_MULTIPLIERS = ("static_analysis: the multipliers of the contacts of method 'augmented' did not bring the penetration "
                "below contact_tol={:g} times h within max_steps={} updates; each update divides the penetration by "
                "about 1 + penalty: raise the penalty (10 or more), contact_tol or max_steps")
_STEP_MULTIPLIERS = ("{}: the multipliers of the contacts of method 'augmented' did not bring the contact forces "
                     "within contact_tol={:g} of the largest one (and the penetration below contact_tol times h) "
                     "within max_steps={} updates: raise contact_tol or max_steps, or take smaller time steps "
                     "(substeps)")
_EXACT_STEPS = ("static_analysis: the semi-smooth Newton of the Lagrange multipliers found no equilibrium within "
                "max_steps={} steps (its rejected trials counted); raise max_steps, or take smaller increments (a load "
                "path); an ill-conditioned model can stay above tol by round-off: raise tol")
_EXACT_NOT_FINITE = ("static_analysis: the semi-smooth Newton of the Lagrange multipliers reached a point where its "
                     "equations are not finite: check the values (finite, E > 0 in every cell), or take smaller "
                     "increments (a load path)")
_HELD = ("static_analysis: a pair of a contact of method 'lagrange' is held by the displacements along its normal or "
         "its slip (no free dof moves it there: the contact cannot act on it), and its law gives it a force there (the "
         "displacements imposed make it penetrate its master, or slip): release the displacement of its slave node "
         "along the normal of the contact, or take method='augmented'")
#: The failures of optimistix and lineax that an equilibrium reports with their own message (that of
#: ``result.error_if``) where no message of the module names them (`_status`).
_SOLVER = ("max_steps_reached", "singular", "breakdown", "stagnation", "conlim", "nonfinite_input",
           "nonlinear_max_steps_reached", "nonlinear_divergence", "nonfinite")
#: The statuses of an equilibrium (`_balanced`, which raises none of its failures): 0 when it succeeded, else the
#: index here of its first failure, whose message (`_messages`) `static_analysis` raises: those of the module, then
#: ``"solver"`` (a failure of optimistix that dyna_jax does not know) and those of `_SOLVER`.
_FAILURES = ("successful", "not finite", "conjugate gradient", "BiCGStab limit", "BiCGStab breakdown",
             "BiCGStab not finite", "BiCGStab residual", "Newton", "multipliers", "exact steps", "exact not finite",
             "held", "contact solve not finite", "contact solve residual", "factorization residual",
             "solver") + _SOLVER
_ITERATIVE_LAGRANGE = ("{}: the contact {!r} is of method 'lagrange': preconditioner={!r} is refused, its bordered "
                       "system being factorized at every Newton step (nothing to precondition); take 'auto' or "
                       "'factorization'")
#: The message of a coarsest matrix of the multigrid that is not positive definite (`linalg._multigrid.built`).
_NOT_HELD = ("{}: the coarsest matrix of the multigrid is not positive definite: is the structure held by its "
             "displacements?")
_ITERATIVE = ("jacobi", "multigrid")
#: The end of the messages of the conjugate gradient and of the Newton steps of a structure that spins (``Setup.spin``,
#: task T06.1, decision ``docs/decisions/2026-12-15-spin.md``).
_SPUN = ("; with a spin (Setup.spin) beyond the first critical speed of the rotating body, K - K_s is not positive "
         "definite (the softening of the centrifugal forces exceeds the elastic stiffness: a divergence, the physics), "
         "where the conjugate gradient of preconditioner='jacobi' fails and the equilibrium is unstable: lower the "
         "speed, or hold the body more stiffly")
#: When the paths of the host of `static_analysis` and `transient_analysis` run, for their WARNING on the GPU: the
#: factorization of the bordered system of the Lagrange multipliers, the search of the candidate facets of large
#: sliding.
_WHEN = {"static_analysis": ("at every Newton step", "at the start of every increment"),
         "transient_analysis": ("at every Newton step of every time step",
                                "at the start of every time step of generalized-alpha, and in central differences "
                                "whenever a slave has moved by half the margin of the search")}
_TO_THE_CPU = "jax.default_device(jax.devices('cpu')[0])"
#: The message of a `StaticResult` that is not finite (``StaticResult.message``).
_NOT_FINITE_RESULT = ("static_analysis: the equilibrium is not finite: a failure of the analysis made NaN instead of "
                     "raising (EQX_ON_ERROR=nan): unset EQX_ON_ERROR to read its message")


def _texts(values, text, kind: str):
    """``text(value)`` of each element of ``values`` (a concrete array: ``StaticResult.ok``, the codes of a status),
    called once per distinct value: a ``str`` for a scalar, else a NumPy array of them of its shape (the cases of a
    ``jax.vmap``). A traced array (a result inside ``jax.jit``, ``jax.vmap``, ``jax.grad``, ``jax.eval_shape``) raises
    TypeError: the message of ``kind`` is read on a returned result."""
    if isinstance(values, jax.core.Tracer):
        raise TypeError(f"{kind}.message reads the status of a returned result, outside any JAX transformation "
                        "(jax.jit, jax.vmap, jax.grad, jax.eval_shape): read it on the result they return (ok is "
                        "traceable)")
    values = np.asarray(values)
    if values.ndim == 0:
        return text(values.item())
    distinct, inverse = np.unique(values, return_inverse=True)
    return np.array([text(value) for value in distinct.tolist()])[inverse.ravel()].reshape(values.shape)


class StaticResult(NamedTuple):
    """Equilibrium of a structure; on a load path, one per increment, stacked on a leading axis of increments
    (``displacement`` [n_increments, n_nodes, d], ``iterations`` [n_increments], the fields of ``contact`` too). The
    start of another analysis: ``static_analysis(structure, values, path, result)``, ``transient_analysis`` likewise,
    and ``linearize(structure, result)``.

    displacement : [n_nodes, d], the solution on the free dofs and the imposed values on the prescribed ones
    reactions : [n_nodes, d], the forces the supports apply on the prescribed dofs, and on the nodes that a
       displacement holds in a frame (``Setup.frame``), in global components (zero elsewhere): the internal
        and contact forces minus the external ones there
    contact : `model.ContactState` of the displacement (the declared contacts), None without contact
    iterations : number of Newton steps, the predictor included (int, one per case under ``jax.vmap``, one per
        increment on a path); with a contact of method ``"augmented"``, those of the equilibria of every update of its
        multipliers and of the last one; with a contact of method ``"lagrange"``, the factorizations of the bordered
        system (the steps of the semi-smooth Newton, its rejected trials and with friction the linear solves of its
        predictor; none when the start of an increment is its equilibrium)
    values : the named values given to `static_analysis` (``{"<declaration>.<keyword>": float64 array}``, {} when
        none; under ``jax.vmap`` with a leading axis of cases): the scene of the result merges them with the declared
        ones, so that they are never given twice
    path : the load path given to `static_analysis` (the same dict, its values float64 arrays with their leading
        axis of increments), {} without path; under ``jax.vmap`` with a leading axis of cases before it, as the values,
        also when the cases share the path (``in_axes=(None, 0, None)``: each case holds a copy)
    state : the internal state of the contact at the end of the increment, the start of the next one: the plastic
        slips of the friction, the candidate facets and the contact points of large sliding, the multipliers of the
        methods ``"augmented"`` and ``"lagrange"`` (the private types of `model.contact`; ``()`` for the frictionless
        penalty, None without contact); on a path every array of it with the leading axis of increments, so that
        ``jax.tree.map(lambda a: a[i], result._replace(values={}))`` is the increment i (the ``values`` have no axis of
        increments); under ``jax.vmap`` with a leading axis of cases. A field added after ``path``

    Two properties read a static and a transient result alike (`TransientResult.ok`; task E8): ``ok``, whether the
    equilibrium of each case (of each increment of a path) is finite, and ``message``, its text. `static_analysis`
    raises every failure of its equilibrium with its message (it has no ``throw``), so that a result it returns is
    ``ok``; a failure is NaN only where equinox is told not to raise (``EQX_ON_ERROR=nan``).
    """

    displacement: jax.Array
    reactions: jax.Array
    contact: Any
    iterations: jax.Array
    values: dict
    path: dict
    state: Any

    @property
    def ok(self) -> jax.Array:
        """Whether the equilibrium is finite: a boolean per case (``jax.vmap``) and per increment of a path.

        Traceable. """
        iterations = jnp.asarray(self.iterations)
        return jnp.all(jnp.isfinite(self.displacement).reshape(iterations.shape + (-1,)), axis=-1)

    @property
    def message(self) -> str | np.ndarray:
        """The text of ``ok``: ``"successful"``, or the reason it is not.

        A ``str``, or a NumPy array of them. Read outside any JAX transformation. """
        return _texts(self.ok, lambda ok: "successful" if ok else _NOT_FINITE_RESULT, "StaticResult")


def _last_values(result: StaticResult) -> dict:
    """The named values at the last increment of ``result``, those given to its analysis: its ``values``, with those
    of the last entry of its path in place (of one increment sliced from it, its own)."""
    path = dict(result.path or {})
    if jnp.ndim(result.iterations):
        path = {key: value[-1] for key, value in path.items()}
    return {**(result.values or {}), **path}


class _PreconditionedCG(lx.AbstractLinearSolver):
    """The preconditioned conjugate gradient of the analyses, its preconditioner carried by the solver, stopping on
    its residual alone, or at the round-off of its iterate when it stalls there.

    ``optx.Newton`` and ``optx.ImplicitAdjoint`` call ``lx.linear_solve`` without options: this solver carries its
    preconditioner, for the Newton steps and the derivatives alike. The preconditioner and ``magnitude`` are built
    on ``stop_gradient`` values (lineax marks the solver non-differentiable); the preconditioner is symmetric, so the
    transposed solve uses it unchanged.

    A CG beyond ``max_steps`` iterations raises `_CG_LIMIT`, whichever solve it serves (the predictor, a Newton
    step, a derivative), or ``limit`` when given (the derivative of the multipliers of the augmented Lagrangian);
    with ``throw`` False it returns lineax's ``max_steps_reached`` instead (the forward solves of `_balanced`, which
    raises none of its failures).

    A solve of J z = b stops when ``|b - J z| <= 2 max(atol, rtol |b|, FLOOR |J| |P b|)`` (max norms):
    ``magnitude`` is an operator z -> |J| z (|J| entrywise, or a bound of it), for the round-off term.
    lineax's CG tests the residual against ``atol + rtol |b_i|``, component by component: it runs on b / c
    with c that maximum over ``rtol``, so its test becomes this one; and on the unknown in the unit ``UNIT |P b|``, so
    that its test on the steps (``atol + rtol |z_i|``, which no solve can calibrate in advance) always passes.

    Or when it stalls at the round-off of its iterate z: its true residual (max norm), computed every `STABILISE`
    iterations, has not gone below its smallest value `STALLS` times in a row and is below ``FLOOR |J| |z|`` and
    `STALL_RESIDUAL` |b| (|J| |z| computed only when a case stalls, one decision for the cases of a ``jax.vmap``);
    ``stops_on_stall`` False keeps lineax's rule alone, for a solve whose ``magnitude`` is no bound of |J| (the
    derivative of the multipliers, the identity). P b can be far from z: on a slender beam preconditioned by Jacobi, |K|
    |P b| is 3.8e5 times below |K| |z|, and the bound asked the CG for a residual 60 times below what float64 reaches;
    lineax's CG, whose test cannot see z, then ran to its limit (task T01.8; the trap ``cg-jacobi-gpu-stagne``). The
    loop is therefore written here, with the arithmetic of lineax's ``lx.CG`` 0.1.1 step for step (its scaled problem,
    its products ``tree_dot``, its tests, the true residual every `STABILISE` iterations decided once for a
    ``jax.vmap``, NaN at a breakdown, ``max_steps_reached`` at the limit): a solve that does not stall gives lineax's
    result to the bit. A CG that stalls above that floor or above `STALL_RESIDUAL` |b| (K singular under a load it
    cannot balance, a model too ill-conditioned) still runs to its limit.
    """

    rtol: float
    atol: float
    max_steps: int
    preconditioner: lx.AbstractLinearOperator
    magnitude: lx.AbstractLinearOperator
    limit: str = eqx.field(static=True, default=_CG_LIMIT)
    throw: bool = eqx.field(static=True, default=True)
    stops_on_stall: bool = eqx.field(static=True, default=True)

    def _cg(self) -> lx.CG:
        return lx.CG(rtol=self.rtol, atol=self.rtol, max_steps=self.max_steps)

    def init(self, operator, options):
        return self._cg().init(operator, options)

    def compute(self, state, vector, options):
        del options                                 # none are passed (a y0 would be in another unit)
        operator, nsd = state                       # lineax's init: J linearised, -J if it was negative definite
        guess = self.preconditioner.mv(vector)
        bound = jnp.maximum(jnp.maximum(self.atol, self.rtol * jnp.max(jnp.abs(vector))),
                            FLOOR * jnp.max(self.magnitude.mv(jnp.abs(guess))))
        c = _positive(bound / self.rtol)
        unit = UNIT * _positive(jnp.max(jnp.abs(guess))) / c        # J z = b with z = c unit w
        scaled = operator * unit
        b = vector / c
        b_scale = self.rtol + self.rtol * jnp.abs(b)                # lineax's atol + rtol |b|, atol = rtol
        precondition = lambda r: self.preconditioner.mv(r) / unit
        breakdown = 100 * (2 * jnp.finfo(b.dtype).eps * b.size)     # lineax: 100 times its rcond

        def going(carry):
            diff, w, r, _, gamma, step, _, _, settled = carry
            y_scale = self.rtol + self.rtol * jnp.abs(w)
            unsolved = (lxi.max_norm(r / b_scale) > 1) | (lxi.max_norm(diff / y_scale) > 1)
            return (gamma > 0) & (step < self.max_steps) & unsolved & ~settled

        def checked(w, best, stalled):
            """The true residual at w; whether the CG stalls at the round-off of its iterate."""
            r = b - scaled.mv(w)
            size = lxi.max_norm(r)
            lower = size < best
            best, stalled = jnp.where(lower, size, best), jnp.where(lower, 0, stalled + 1)
            if not self.stops_on_stall:
                return r, best, stalled, jnp.zeros_like(lower)
            stalls = stalled >= STALLS                  # below, |r| <= FLOOR |J| |z| in the unit of r = (b - J z) / c
            stalls = stalls & (size <= STALL_RESIDUAL * jnp.max(jnp.abs(b)))
            settled = jax.lax.cond(eqxi.nonbatchable(eqxi.unvmap_any(stalls)),
                                   lambda: stalls & (size <= FLOOR * unit * jnp.max(self.magnitude.mv(jnp.abs(w)))),
                                   lambda: jnp.zeros_like(stalls))
            return r, best, stalled, settled

        def iteration(carry):
            _, w, r, p, gamma, step, best, stalled, _ = carry
            Jp = scaled.mv(p)
            curvature = lxi.tree_dot(Jp, p)
            alpha = jnp.where(jnp.abs(curvature) > breakdown * jnp.abs(gamma), gamma / curvature, jnp.nan)
            diff = alpha * p
            w = w + diff
            step = step + 1
            stable = eqxi.nonbatchable(eqxi.unvmap_max(step) % STABILISE == 0)     # one decision for a vmap
            r, best, stalled, settled = jax.lax.cond(stable, lambda: checked(w, best, stalled),
                                                     lambda: (r - alpha * Jp, best, stalled, jnp.array(False)))
            s = precondition(r)
            gamma, previous = lxi.tree_dot(s, r), gamma
            return diff, w, r, s + (gamma / previous) * p, gamma, step, best, stalled, settled

        zero = jnp.zeros_like(b)
        r = b - scaled.mv(zero)
        s = precondition(r)
        start = (jnp.full_like(b, jnp.inf), zero, r, s, lxi.tree_dot(s, r), 0, lxi.max_norm(r), 0, jnp.array(False))
        _, w, *_, steps, _, _, settled = jax.lax.while_loop(going, iteration, start)
        result = lx.RESULTS.where((steps == self.max_steps) & ~settled, lx.RESULTS.max_steps_reached,
                                  lx.RESULTS.successful)
        if self.throw:
            w = eqx.error_if(w, result == lx.RESULTS.max_steps_reached, self.limit)
        w = -w if nsd.value else w
        return w * (unit * c), result, {"num_steps": steps, "max_steps": self.max_steps}

    def transpose(self, state, options):
        return self._cg().transpose(state, options)

    def conj(self, state, options):
        return self._cg().conj(state, options)

    def assume_full_rank(self):
        return True


class _PreconditionedBiCGStab(lx.AbstractLinearSolver):
    """``lx.BiCGStab`` (right preconditioning) with its preconditioner carried by the solver, for the non-symmetric
    tangent of the friction (decision ``docs/decisions/2026-11-24-contact.md``, "The BiCGStab wrapper").

    As `_PreconditionedCG`: the preconditioner (K factorized, or the inverse diagonal of K: both symmetric, so the
    transposed solve uses them unchanged) and ``magnitude`` (|J| z or a bound of it) on ``stop_gradient`` values; a
    solve stops when ``|b - J z| <= 2 max(atol, rtol |b|, BICGSTAB_FLOOR |J| |P b|)`` (max norms), in the units that
    make lineax's tests this one (its test on the steps always passing). And:

    * a zero right-hand side gives 0 (lineax's BiCGStab gives NaN there: rho = 0, then 0 / 0), by a ``lax.cond``
      whose branch that solves is given a stand-in right-hand side (ones) for the zero ones, so that the lanes of a
      ``jax.vmap`` that it masks stay finite;
    * the start ``P b + START max|P b| xi``, xi a fixed normal vector (``jax.random.PRNGKey(0)``);
    * the true residual |b - J z| checked at the end against `RESIDUAL_CHECK` times the bound (a restart after a
      breakdown can report success far from the solution), which alone decides: a finite z that passes it is the
      solution, whatever ended its run (a breakdown or the limit at the solution: task T07.4); above it after a run that
      lineax reports converged, or after a breakdown (task T07.4), BiCGStab runs again from z, whose initial residual
      (and shadow vector) is then the true one (its recursive residual drifts from the true one by round-off: measured
      once in the 1252 solves of the block of `tests/test_transient_contact.py` in small sliding, 14 times the bound
      after 24 iterations with the step matrix factorized in SuperLU's symmetric mode; 9 more iterations, then 0.998
      times it; every other solve of the run, and every one with partial pivoting, below 1; a breakdown, r_0 . r exactly
      0: `BICGSTAB_RESTARTS`), at most `BICGSTAB_RESTARTS` times, each run from the result of the one before, in the
      lanes of a ``jax.vmap`` that need it only (the others keep their result and run no iteration; no run when no lane
      needs it, `eqxi.unvmap_any`), with the iterations that the runs before left (``max_steps`` in all: at the end of
      them, the iteration limit), a lane stopping at a run that is not finite; the check is made on the result whose
      true residual is the smallest, among those that are finite (the first one's and its failed check when no later run
      is below it); above the check, the iteration limit (at which no run follows), a breakdown that its runs again did
      not cure and a result that is not finite raise too (`_BICGSTAB`, or ``message`` when given: the derivative of the
      multipliers of the augmented Lagrangian), whichever solve it serves (the predictor, a Newton step, a derivative);
      with ``throw`` False they are its result instead, the first of them, in lineax's terms (the forward solves of
      `_balanced`, which raises none of its failures): ``max_steps_reached``, ``breakdown``, ``nonfinite_input`` (the
      result not finite) and ``stagnation`` (the true residual above its check);
    * ``transpose``: the operator transposed (lineax's), the preconditioner unchanged; no symmetric or positive tag.
    """

    rtol: float
    atol: float
    max_steps: int
    preconditioner: lx.AbstractLinearOperator
    magnitude: lx.AbstractLinearOperator
    message: str = eqx.field(static=True, default=_BICGSTAB)
    throw: bool = eqx.field(static=True, default=True)

    def _bicgstab(self, max_steps=None) -> lx.BiCGStab:
        """lineax's BiCGStab, with ``max_steps`` iterations (an array for the second run: those left) or the
        solver's."""
        return lx.BiCGStab(rtol=self.rtol, atol=self.rtol, max_steps=self.max_steps if max_steps is None else max_steps)

    def init(self, operator, options):
        return self._bicgstab().init(operator, options)

    def compute(self, state, vector, options):
        del options                                 # none are passed (a y0 would be in another unit)
        operator = state
        zero = ~jnp.any(vector != 0.0)

        def solved(b):
            guess = self.preconditioner.mv(b)
            size = jnp.max(jnp.abs(guess))
            bound = jnp.maximum(jnp.maximum(self.atol, self.rtol * jnp.max(jnp.abs(b))),
                                BICGSTAB_FLOOR * jnp.max(self.magnitude.mv(jnp.abs(guess))))
            c = _positive(bound / self.rtol)
            unit = UNIT * _positive(size) / c                       # J z = b with z = c unit w
            scaled = lx.FunctionLinearOperator(lambda r: self.preconditioner.mv(r) / unit,
                                               self.preconditioner.in_structure())
            xi = jax.random.normal(jax.random.PRNGKey(0), b.shape, b.dtype)
            start = (guess + START * size * xi) / (c * unit)

            def run(y0, steps, budget=None):
                w, result, stats = self._bicgstab(budget).compute(operator * unit, b / c,
                                                                   {"preconditioner": scaled, "y0": y0})
                return w, result, steps + jnp.asarray(stats["num_steps"], jnp.int32)

            def residual(w):                                   # the true residual |b - J z| (max norm)
                return jnp.max(jnp.abs(b - operator.mv(w * (unit * c))))

            def again_needed(result, r, steps):
                """Converged on its recursive residual or broken down (task T07.4), its true residual above the
                check."""
                ended = (result == lx.RESULTS.successful) | (result == lx.RESULTS.breakdown)
                return ended & (r > RESIDUAL_CHECK * bound) & (steps < self.max_steps)

            def going(carry):
                return eqxi.unvmap_any(carry[0]) & (carry[-1] < BICGSTAB_RESTARTS)

            def again(carry):
                live, origin, w, result, steps, r, k = carry
                w_2, result_2, steps_2 = run(origin, steps, jnp.where(live, self.max_steps - steps, 0))
                r_2 = residual(w_2)
                finite = live & jnp.all(jnp.isfinite(w_2))
                better = finite & (r_2 < r)                                       # a NaN residual is not
                w, r = jnp.where(better, w_2, w), jnp.where(better, r_2, r)
                result = lx.RESULTS.where(better, result_2, result)
                steps = jnp.where(live, steps_2, steps)
                live = finite & again_needed(result_2, r_2, steps)
                return live, jnp.where(finite, w_2, origin), w, result, steps, r, k + 1

            w, result, steps = run(start, jnp.array(0, jnp.int32))
            r = residual(w)
            # again from w (its initial residual and shadow vector then the true ones), with the iterations left, in
            # the lanes that need it only (the others none), each run from the one before; the result kept is the
            # finite one closest to b, the first one (and its failed check) when no later run is
            carry = (again_needed(result, r, steps), w, w, result, steps, r, jnp.array(0, jnp.int32))
            _, _, w, result, steps, r, _ = jax.lax.while_loop(going, again, carry)
            # the true residual decides: an iterate that passes its check is a solution, however its run ended
            missed = ~(r <= RESIDUAL_CHECK * bound)                              # a NaN residual misses it
            return (w * (unit * c), missed & (result == lx.RESULTS.max_steps_reached),
                    missed & (result == lx.RESULTS.breakdown), missed, steps)

        def nothing(b):
            no = jnp.array(False)
            return jnp.zeros_like(b), no, no, no, jnp.array(0, jnp.int32)

        ones = jnp.ones_like(vector)
        z, limit, broke, missed, steps = jax.lax.cond(zero, nothing, solved, jnp.where(zero, ones, vector))
        stats = {"num_steps": steps, "max_steps": self.max_steps}
        if not self.throw:
            R = lx.RESULTS
            result = R.where(limit, R.max_steps_reached, R.where(broke, R.breakdown, R.where(
                ~jnp.all(jnp.isfinite(z)), R.nonfinite_input, R.where(missed, R.stagnation, R.successful))))
            return z, result, stats
        z = eqx.error_if(z, limit, self.message.format(_BICGSTAB_FAILURES["limit"]))
        z = eqx.error_if(z, broke, self.message.format(_BICGSTAB_FAILURES["breakdown"]))
        z = eqx.error_if(z, ~jnp.all(jnp.isfinite(z)), self.message.format(_BICGSTAB_FAILURES["not finite"]))
        z = eqx.error_if(z, missed, self.message.format(_BICGSTAB_FAILURES["residual"]))
        return z, lx.RESULTS.successful, stats

    def transpose(self, state, options):
        return self._bicgstab().transpose(state, options)

    def conj(self, state, options):
        return self._bicgstab().conj(state, options)

    def assume_full_rank(self):
        return True


class _ContactSolve(lx.AbstractLinearSolver):
    """The linear solves of the equilibrium with a contact on the contact dofs (task T01.7, decision
    ``docs/decisions/2026-11-29-contact-linear-solve.md``), every solve of `_balanced` (the predictor and its trials,
    the Newton steps, the implicit derivatives), every method but the Lagrange multipliers, with and without friction,
    in small and large sliding.

    The Jacobian in u is J = B + E H E^T: B = K, or K + A in an implicit step (`_Affine`), sparse, symmetric, its
    factorization or its diagonal given; the contact forces depend on the free contact dofs E alone (``dofs``,
    `_contact_dofs`) and act on them alone, so that their tangent is a block H [m, m] (not symmetric with friction or in
    large sliding; zero on the open pairs; that of the trial for the solves of the predictor). ``init`` reads it **on
    the operator itself**: J_EE = (J e_j)[E] by m products (`_PROBES` at a time), H = J_EE / ``scale`` - B_EE
    (``block``, B_EE on its pattern, `_block_of`), symmetrized with ``symmetric`` (a hook with an energy: the
    conjugate gradient's operator), whatever the hook, the state of its pairs and the solve. The operator is ``scale``
    times J (the unknown of the Newton y = u / u_ref, its residual R / f_ref: ``scale`` u_ref / f_ref; 1 for the
    predictor).

    * **Woodbury** (``columns`` Z = B^-1 E [n, m], the factorization's path): for any H, singular included,
      J^-1 = B^-1 - Z H (I + Z_E H)^-1 Z^T (Sherman, Morrison and Woodbury: Golub and Van Loan, *Matrix
      Computations*, section 2.1.4), Z_E = E^T Z; so J^-1 b = y - Z H C^-1 y_E with y = B^-1 b (``base``, one host
      solve) and C = I + Z_E H factorized by LU in JAX (singular when J is: below `_SINGULAR`, NaN). Transposed: J^-T b
      = y - Z C^-T H^T y_E (``lu_solve(..., trans=1)``). Each solve applies it once, checks ``|b - J z| <= 2
      max(atol, rtol |b|, floor |J| |z|)`` (max norms, the floor that of the CG wrapper, `FLOOR`, or of the BiCGStab
      wrapper, `BICGSTAB_FLOOR`; ``magnitude`` the operator |J| z of the wrappers), and where it does not hold refines
      it, z + P (b - J z), at most `REFINEMENTS` times (a ``lax.while_loop`` on ``unvmap_any``: it runs only when a
      case of a ``jax.vmap`` needs it, for those cases alone); beyond, a residual above `RESIDUAL_CHECK` times the
      bound is its failure (``stagnation``). P is J^-1 to round-off by construction, so a refinement is what a miss
      needs (Wilkinson's iterative refinement); BiCGStab, a fallback of the task, is not one: with an exact P its
      residual vanishes at its first half step (0 / 0, the trap of 27/11), and its code in every solve made the
      compilation of the derivatives with contact 1.6 times longer (measured, decision).
    * **The block Jacobi** (``columns`` None, the GPU path ``"jacobi"``): the wrapper preconditioned by P r = (r / diag
      B) / scale off E and J_EE^-1 r_E on E (J_EE^-T transposed; the inverse diagonal of scale B there where J_EE is
      singular): the springs of the contact, which the diagonal of B does not see, are inverted exactly.

    ``transpose``: the operator transposed (lineax's), H^T or J_EE^T, never a symmetric tag with friction. The fields
    are without gradient (``stop_gradient`` by the caller: lineax refuses a solver with a tangent). The block Jacobi
    has the statuses and the refusals of the wrappers (``throw``); Woodbury's its own (`_status` with ``exact``): a
    result that is not finite (C singular) ``nonfinite_input``, ``"contact solve not finite"``, and a residual above
    its check after its refinements ``stagnation``, ``"contact solve residual"`` (`_CONTACT_SOLVE`), never a silent
    result.
    """

    rtol: float
    atol: float
    max_steps: int
    scale: Any
    base: lx.AbstractLinearOperator
    magnitude: lx.AbstractLinearOperator
    block: Any
    columns: Any
    probes: Any
    dofs: tuple = eqx.field(static=True)
    colours: int = eqx.field(static=True)
    symmetric: bool = eqx.field(static=True)
    throw: bool = eqx.field(static=True, default=True)

    def _tangent(self, operator):
        """H [m, m] read on ``operator`` (``scale`` J): one product per colour of ``probes`` (`_probing`: the
        contact dofs of a colour summed into one probe v_c, H v_c = (J v_c)_E / scale - B_EE v_c, each entry of the
        pattern read from the probe of its column), or per contact dof (``probes`` None)."""
        unknowns = operator.in_structure()
        E = jnp.asarray(self.dofs)
        m = len(self.dofs)
        if self.probes is None:
            masks = jnp.eye(m, dtype=unknowns.dtype)
        else:
            colour, rows, columns = self.probes
            masks = (colour[None, :] == jnp.arange(self.colours)[:, None]).astype(unknowns.dtype)
        def probed(v):
            return operator.mv(jnp.zeros(unknowns.shape, unknowns.dtype).at[E].set(v))[E]

        count = masks.shape[0]
        if count <= _PROBES:
            J = jax.vmap(probed)(masks)                                # [probes, m]: (J v_c)_E
        else:                                                          # whole batches: one copy of the operator
            padded = jnp.concatenate([masks, jnp.zeros((-count % _PROBES, m), masks.dtype)])
            J = jax.lax.map(probed, padded, batch_size=_PROBES)[:count]
        Hv = J / self.scale - masks @ self.block.T
        if self.probes is None:
            H = Hv.T                                                   # column j: (H e_j)_E
        else:
            H = jnp.zeros((m, m), Hv.dtype).at[rows, columns].set(Hv[colour[columns], rows])
        return 0.5 * (H + H.T) if self.symmetric else H

    def init(self, operator, options):
        del options
        operator = lx.linearise(operator)
        E = np.asarray(self.dofs)
        H = self._tangent(operator)
        m = E.size
        if self.columns is None:          # the block Jacobi: J_EE = scale (B_EE + H), inverted once (a dense product
            lu = jsl.lu_factor(self.scale * (self.block + H))          # per application, not two triangular solves)
            singular = _singular(lu[0])
            inverse = jnp.where(singular, jnp.diag(1.0 / (self.scale * jnp.diagonal(self.block))),
                                jsl.lu_solve(lu, jnp.eye(m, dtype=H.dtype)))
            return operator, (inverse,), False
        # Z_E H dense: XLA's product beats a sum over the entries of H from 3 entries per column (measured, decision)
        lu = jsl.lu_factor(jnp.eye(m, dtype=H.dtype) + self.columns[E] @ H)
        return operator, (H, lu, _singular(lu[0])), False

    def _apply(self, state, b):
        """P b, P = J^-1 (Woodbury) or the block Jacobi, transposed with the state."""
        _, factors, transposed = state
        E = np.asarray(self.dofs)
        if self.columns is None:
            inverse, = factors
            z = self.base.mv(b) / self.scale
            return z.at[E].set((inverse.T if transposed else inverse) @ b[E])
        H, lu, singular = factors
        y = self.base.mv(b)
        w = jsl.lu_solve(lu, H.T @ y[E], trans=1) if transposed else H @ jsl.lu_solve(lu, y[E])
        return jnp.where(singular, jnp.nan, (y - self.columns @ w) / self.scale)

    def _krylov(self, state, preconditioner, atol):
        """The wrapper of the operator of ``state`` preconditioned by ``preconditioner`` (r -> P r)."""
        operator = state[0]
        tags = _SPD if self.symmetric else ()
        P = lx.FunctionLinearOperator(preconditioner, operator.in_structure(), tags=tags)
        if self.symmetric:
            return _PreconditionedCG(self.rtol, atol, self.max_steps, P, self.magnitude, throw=self.throw)
        return _PreconditionedBiCGStab(self.rtol, atol, self.max_steps, P, self.magnitude, throw=self.throw)

    def compute(self, state, vector, options):
        del options
        operator = state[0]
        if self.columns is None:                                   # the block Jacobi: the wrapper
            krylov = self._krylov(state, partial(self._apply, state), self.atol)
            return krylov.compute(krylov.init(operator, {}), vector, {})
        return _refined(partial(self._apply, state), operator, vector, self.magnitude, rtol=self.rtol,
                        atol=self.atol, floor=FLOOR if self.symmetric else BICGSTAB_FLOOR, throw=self.throw,
                        messages=_CONTACT_SOLVE)

    def transpose(self, state, options):
        operator, factors, transposed = state
        return (operator.transpose(), factors, not transposed), options

    def conj(self, state, options):
        return state, options

    def assume_full_rank(self):
        return True


def _refined(apply, operator, b, magnitude, *, rtol: float, atol, floor: float, throw: bool, messages: dict) -> tuple:
    """The exact solve of ``operator`` z = b by ``apply`` (r -> P r, P the inverse of the operator to round-off by
    construction): ``(z, result, stats)`` as lineax's ``compute``. z = P b (one application of P: one host solve on the
    factorization), checked: ``|b - J z| <= 2 max(atol, rtol |b|, floor |J| |z|)`` (max norms; ``magnitude`` the
    operator z -> |J| z, or a bound of it, for the round-off term), and where it does not hold refined, z + P (b - J z),
    at most `REFINEMENTS` times (Wilkinson's iterative refinement; a ``lax.while_loop`` on ``unvmap_any``: it runs
    only when a case of a ``jax.vmap`` needs it, for those cases alone, and never otherwise: no host call). Beyond, a
    residual above `RESIDUAL_CHECK` times the bound is its failure: with ``throw`` False lineax's ``stagnation``, and
    ``nonfinite_input`` for a result that is not finite (a singular operator); with ``throw``, ``messages["residual"]``
    and ``messages["not finite"]`` raised (`eqx.error_if`). ``stats``: the refinements made (``num_steps``). The solves
    of Woodbury on the contact dofs (`_ContactSolve`) and of the factorization of K itself (`_FactorizedSolve`)."""
    z = apply(b)
    bound = jnp.maximum(jnp.maximum(atol, rtol * jnp.max(jnp.abs(b))), floor * jnp.max(magnitude.mv(jnp.abs(z))))

    def residual(z):
        return b - operator.mv(z)

    def missed(z, r):
        """Finite, but its residual above twice the bound."""
        return jnp.all(jnp.isfinite(z)) & ~(jnp.max(jnp.abs(r)) <= 2.0 * bound)

    def refining(carry):
        z, r, k = carry
        return eqxi.unvmap_any(missed(z, r)) & (k < REFINEMENTS)

    def refined(carry):
        """z + P (b - J z) where it misses (the lanes of a ``jax.vmap`` that hold keep theirs)."""
        z, r, k = carry
        z = jnp.where(missed(z, r), z + apply(r), z)
        return z, residual(z), k + 1

    z, r, steps = jax.lax.while_loop(refining, refined, (z, residual(z), jnp.array(0, jnp.int32)))
    stats = {"num_steps": steps, "max_steps": REFINEMENTS}
    finite = jnp.all(jnp.isfinite(z))
    stagnated = finite & ~(jnp.max(jnp.abs(r)) <= RESIDUAL_CHECK * bound)
    R = lx.RESULTS
    if not throw:
        return z, R.where(~finite, R.nonfinite_input, R.where(stagnated, R.stagnation, R.successful)), stats
    z = eqx.error_if(z, ~finite, messages["not finite"])
    z = eqx.error_if(z, stagnated, messages["residual"])
    return z, R.successful, stats


class _FactorizedSolve(lx.AbstractLinearSolver):
    """The linear solves of an equilibrium whose preconditioner is the factorization of its Jacobian itself (task P11,
    decision ``docs/decisions/2026-11-30-host-callbacks.md``): no contact, every law linear in small strains
    (``structure.topology.linear``), K factorized (``"factorization"``), so that J = K and P = K^-1 to round-off. Every
    solve of `_balanced` (the predictor, the Newton steps, the implicit derivatives) applies P once, checks its
    residual against the bound of the CG wrapper (``FLOOR``) and refines only where it misses (`_refined`, the check
    of Woodbury's exact solve): one host solve per linear solve, where the CG wrapper of one iteration made three (its
    estimate P b, then lineax's p0 = P r0, the same, and z = P r1 on a residual of round-off). Its result is P b
    where the CG's was alpha P b, alpha = 1 to round-off.

    ``inverse`` the operator r -> P r in the unit of the solve (P / ``scale`` of `_balanced`), ``magnitude`` z -> |J| z
    in that unit; both without gradient (lineax refuses a solver with a tangent: it differentiates the equation, not
    the solver). ``transpose``: K is symmetric (the Hessian of an energy), so P serves the transposed solves too, the
    adjoint of ``optx.ImplicitAdjoint`` and the cotangents of the reverse mode. Its statuses, with ``throw`` False:
    ``nonfinite_input`` (``"not finite"``) and ``stagnation`` (``"factorization residual"``, `_FACTORIZED`); with
    ``throw`` the same messages raised.
    """

    rtol: float
    atol: float
    inverse: lx.AbstractLinearOperator
    magnitude: lx.AbstractLinearOperator
    throw: bool = eqx.field(static=True, default=True)

    def init(self, operator, options):
        del options
        return lx.linearise(operator)

    def compute(self, state, vector, options):
        del options
        return _refined(self.inverse.mv, state, vector, self.magnitude, rtol=self.rtol, atol=self.atol, floor=FLOOR,
                        throw=self.throw, messages=_FACTORIZED)

    def transpose(self, state, options):
        return state.transpose(), options

    def conj(self, state, options):
        return state, options

    def assume_full_rank(self):
        return True


def _exact_solver(structure: Structure, B: SparseMatrix, precondition, contact_dofs: _ContactDofs, magnitude,
                  symmetric: bool, rtol: float):
    """``(scale, atol, throw) -> _ContactSolve``, the exact solves on the contact dofs of an equilibrium (`_balanced`)
    whose Jacobian in u is B + E H E^T: B (``stop_gradient``, K or K + A) for its block B_EE (`_block_of`),
    ``precondition`` r -> B^-1 r (Woodbury's, ``contact_dofs.columns`` Z = B^-1 E) or the inverse diagonal of B (the
    block Jacobi, ``columns`` None), ``magnitude`` z -> |J| z (or a bound of it) in u, ``symmetric`` (a hook with an
    energy), ``rtol`` that of every solve (`CG_FRACTION` times ``tol``); the probes of H by `_probing` of
    ``structure``, built here once (host) for the solves of the equilibrium (``structure`` None: every contact dof
    probed alone). ``scale`` is the unit of the operator of the solve (see `_ContactSolve`), ``atol`` and ``throw``
    those of the wrappers."""
    n = B.n
    unknowns = jax.ShapeDtypeStruct((n,), B.values.dtype)
    base = lx.FunctionLinearOperator(precondition, unknowns, tags=_SPD)
    dofs = np.asarray(contact_dofs.dofs)
    block = _block_of(jax.lax.stop_gradient(B), dofs)
    columns = jax.lax.stop_gradient(contact_dofs.columns)
    probing = None if structure is None else _probing(structure, dofs)
    probes = None if probing is None else tuple(jnp.asarray(a, jnp.int32) for a in probing)
    colours = 0 if probing is None else int(probing[0].max()) + 1
    indices = tuple(int(i) for i in dofs)

    def solver(scale, atol, throw=False):
        M = lx.FunctionLinearOperator(lambda z: magnitude(z) * scale, unknowns)
        return _ContactSolve(rtol, atol, 10 * n, scale, base, M, block, columns, probes, indices, colours, symmetric,
                             throw)
    return solver


def _singular(U) -> jax.Array:
    """Whether the LU whose upper factor is ``U`` is singular to working precision (`_SINGULAR`)."""
    pivots = jnp.abs(jnp.diagonal(U))
    return ~(jnp.min(pivots) > _SINGULAR * jnp.max(pivots))


def _quiet(**kwargs) -> None:
    """The ``verbose`` of `_DampedLoop`: nothing printed."""


class _WholeThenArmijo(optx.AbstractSearch):
    """The search of `_DampedNewton`: its first `WHOLE_STEPS` Newton steps whole (those whose residual is finite), then
    optimistix's backtracking
    Armijo rule (``optx.BacktrackingArmijo(decrease_factor=0.5, slope=0.1)``: the step halved until 1/2 |R|^2 decreases
    by a tenth of its linear prediction). Whole steps change the set of stuck, sliding and open pairs at once, and
    settle it in a few steps in most cases, but may cycle; the backtracking cannot cycle, but where a Newton step
    crosses the border of a pair (open and closed, stuck and sliding: a pair that slides has no tangential stiffness in
    plane) it crawls along it. Measured on a block pressed and dragged on a rigid line (196 cases of mu, of the drag,
    of one increment and of paths of 2 to 8): whole steps alone cycled in 20, the backtracking alone took up to 148
    steps (one failed at 200), and this search at most 39 (13.5 for 90 % of them, 4 in the median). A whole step
    whose residual is not finite goes to the backtracking."""

    armijo: optx.BacktrackingArmijo = optx.BacktrackingArmijo(decrease_factor=0.5, slope=0.1)

    def init(self, y, f_info_struct):
        return self.armijo.init(y, f_info_struct), jnp.array(0)

    def step(self, first_step, y, y_eval, f_info, f_eval_info, state):
        inner, steps = state                        # the Newton steps evaluated so far (the first call evaluates none)
        size, accept, result, inner = self.armijo.step(first_step, y, y_eval, f_info, f_eval_info, inner)
        whole = (steps < WHOLE_STEPS) & jnp.all(jnp.isfinite(f_eval_info.residual))
        size = jnp.where(whole, jnp.ones_like(size), size)
        inner = eqx.tree_at(lambda s: s.step_size, inner, size)
        return size, accept | whole, result, (inner, steps + jnp.where(first_step, 0, 1))


class _DampedLoop(optx.AbstractGaussNewton):
    """optimistix's Gauss-Newton loop with a Newton descent and the search `_WholeThenArmijo` (`_DampedNewton`)."""

    rtol: float
    atol: float
    norm: Callable
    descent: optx.NewtonDescent
    search: _WholeThenArmijo
    verbose: Callable


class _DampedNewton(optx.AbstractRootFinder):
    """A damped Newton for the equilibrium with friction (decision ``docs/decisions/2026-11-24-contact.md``, "The
    damped Newton"): optimistix's Gauss-Newton loop (`_DampedLoop`: Newton steps solved by ``linear_solver``, the
    BiCGStab wrapper; the first `WHOLE_STEPS` whole, the next ones shortened by halves until they decrease 1/2 |R|^2
    by a tenth of their linear prediction, `_WholeThenArmijo`), declared as a root finder so that ``optx.root_find``
    keeps its rewrite R(y): ``optx.ImplicitAdjoint`` then solves with J, not with J^T J. Whole Newton steps alone may
    cycle between stuck and sliding pairs.

    It stops after an accepted step when the Newton step from its point is below ``atol + rtol |y|`` component by
    component (as the step of ``optx.Newton``) and its residual below ``atol`` (max norms): its state is that of the
    loop and the point of its last step (optimistix's loop gives ``terminate`` the point before the step). Its steps
    count the trials that the search rejects."""

    rtol: float
    atol: float
    linear_solver: lx.AbstractLinearSolver
    norm: Callable = optx.max_norm

    def _loop(self) -> _DampedLoop:
        return _DampedLoop(self.rtol, self.atol, self.norm, optx.NewtonDescent(linear_solver=self.linear_solver),
                           _WholeThenArmijo(), _quiet)

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        return self._loop().init(fn, y, args, options, f_struct, aux_struct, tags), y

    def step(self, fn, y, args, options, state, tags):
        y, state, aux = self._loop().step(fn, y, args, options, state[0], tags)
        return y, (state, y), aux

    def terminate(self, fn, y, args, options, state, tags):
        state, y = state                            # the point of the last step
        accepted = ~state.first_step & (state.num_steps_since_acceptance == 0)
        scale = self.atol + self.rtol * jnp.abs(y)
        small = self.norm(jnp.abs(state.y_eval - y) / scale) < 1.0       # the next Newton step, whole
        balanced = self.norm(state.f_info.residual) < self.atol
        return accepted & small & balanced, state.result

    def postprocess(self, fn, y, aux, args, options, state, tags, result):
        return y, aux, {}


class _Watched(optx.AbstractRootFinder):
    """The root finder ``inner`` (``optx.Newton``, `_DampedNewton`) of the equilibrium of an increment, each of whose
    iterations writes its row of the journal (task MD7, `analysis._monitor`): ``row(iteration, residual, correction,
    y, args, number, run, live)`` (`_iteration_row`) after each step, its token folded into the next iterate (bit for
    bit). The row of the step k (the iteration k + 1: the predictor is the first) gives, as the predictor's, the
    largest force out of balance at a point (times f_ref: in force units) and the Newton step from that point,
    max|dy| / max|y|: for ``optx.Newton`` the point where the step starts and the step it makes; for the Gauss-Newton
    loop of `_DampedNewton` the point it accepts (its first step: the predictor) and the next step it proposes, as its
    test reads them; so the last row of a converged increment of the damped Newton shows a residual below ``tol``
    times f_ref. The state is that of
    ``inner``, the steps made and whether the case is still iterating: under ``jax.vmap`` the loop steps every case
    until the last one ends, and the cases done write nothing (``live``, from ``inner.terminate`` as optimistix reads
    it). Its results are those of ``inner``, bit for bit."""

    inner: optx.AbstractRootFinder
    rtol: float
    atol: float
    norm: Callable
    number: jax.Array                               # the increment (int32, from 1)
    run: jax.Array                                  # the run of the rows (`_monitor.opened`)
    row: Callable = eqx.field(static=True)

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        return (self.inner.init(fn, y, args, options, f_struct, aux_struct, tags), jnp.zeros((), jnp.int32),
                jnp.ones((), bool))

    def step(self, fn, y, args, options, state, tags):
        inner, made, live = state
        new_y, new_inner, aux = self.inner.step(fn, y, args, options, inner, tags)
        if isinstance(self.inner, _DampedNewton):            # the point accepted, the step proposed from it
            r, at, step = new_inner[0].f_info.residual, new_y, new_inner[0].y_eval - new_y
        else:                                               # the start of the step, the step made
            r, at, step = new_inner.f, y, new_y - y
        residual = args[3] * jnp.max(jnp.abs(r))            # f_ref: in force units
        correction = jnp.max(jnp.abs(step)) / jnp.maximum(jnp.max(jnp.abs(at)), jnp.finfo(y.dtype).tiny)
        token = self.row(made + 2, residual, correction, at, args, self.number, self.run, live)
        new_y = jnp.where(token == 0, new_y, jnp.nan)
        done, result = self.inner.terminate(fn, y, args, options, new_inner, tags)      # as optimistix reads it
        live = live & ~done & (result == optx.RESULTS.successful) & jnp.all(jnp.isfinite(y))
        return new_y, (new_inner, made + 1, live), aux

    def terminate(self, fn, y, args, options, state, tags):
        return self.inner.terminate(fn, y, args, options, state[0], tags)

    def postprocess(self, fn, y, aux, args, options, state, tags, result):
        return self.inner.postprocess(fn, y, aux, args, options, state[0], tags, result)


def _iteration_row(monitor, total: int, limit: int, steady: bool, iteration, residual, correction, y, args, number,
                   run, live) -> jax.Array:
    """The token of the row of the journal of an iteration of the equilibrium of the increment ``number`` of ``total``
    (`_Watched`, and the predictor in `_balanced`): its residual and its correction, given, and the statuses of the
    pairs of its contacts at the point ``y`` of its residual (scaled, ``args`` those of `_scaled_residual`), computed
    in its branch; ``limit`` the ``max_steps`` of the alarm of the iterations (`_monitor._alarms`)."""
    (structure, params, _, _, lifted, state), _, u_ref, _ = args

    def columns():
        out = [("residual", residual), ("correction", correction)]
        if structure.topology.contacts:
            u = structure.dofmap.expand(u_ref * y) + lifted
            out += _monitor.contact_columns(_contact._state(structure, params, u, state, steady=steady))
        return out

    return _monitor.told(monitor, "static analysis", number, columns, total=total, run=run, due=live,
                         iteration=iteration, limit=limit)


class _Uzawa(optx.AbstractFixedPointSolver):
    """The outer loop of the augmented Lagrangian (decisions ``docs/decisions/2026-11-24-contact.md`` and
    ``2026-11-25-augmented-lagrangian.md``): the scaled multipliers y updated to F(y), their image at the equilibrium
    they give, until the change ``norm(y - F(y))`` is below ``atol`` (``contact_tol``; ``norm`` `_weighted`, whose
    weights make it the penetration |g| / h of the closed pairs and the elastic slip |e| / h of the stuck ones;
    ``rtol`` 0), the solution then F(y). The next iterate is F(y) (optimistix's ``FixedPointIteration``) with
    ``memory`` 0; otherwise Anderson's mixing (type II) of the last ``memory`` iterates: y + g - (dY + dG) gamma, g =
    F(y) - y, dY and dG the differences of the current iterate and residual with the previous ones, gamma their least
    squares fit of g, restarted (a plain update) where the change does not decrease (a set of closed, stuck or sliding
    pairs that changed). The mixing changes the iterates, not the fixed point (the implicit adjoint differentiates it).
    Its map returns the Newton steps of its inner equilibrium and the status of that one (`_FAILURES`) as its aux: the
    loop sums the steps, ``stats["newton"]`` of the solution, and stops at the first inner failure (its result then
    ``nonlinear_divergence``), ``stats["failure"]`` (0 without), on the iterate whose equilibrium failed (not its
    image, which that equilibrium made). In a time step, ``force`` (`_force_change`, None in the statics) adds a second
    test to that of ``norm``: ``force(F(y) - y, F(y))`` below 1."""

    rtol: float
    atol: float
    norm: Callable
    memory: int = 0
    force: Callable | None = None

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        inf = jnp.array(jnp.inf, y.dtype)
        history = jnp.zeros((max(self.memory, 1),) + y.shape, y.dtype)
        steps, failure = (jnp.zeros(s.shape, s.dtype) for s in aux_struct)
        return inf, steps, history, history, jnp.array(0), inf, failure

    def step(self, fn, y, args, options, state, tags):
        _, newton, ys, gs, count, previous, failure = state
        image, (steps, status) = fn(y, args)
        failure = _first(failure, status)
        g = image - y
        change = self.norm(-g) / (self.atol + self.rtol * jnp.max(jnp.abs(image)))
        if self.force is not None:
            change = jnp.maximum(change, self.force(g, image))
        if not self.memory:
            image = jnp.where(status != 0, y, image)
            return image, (change, newton + steps, ys, gs, count, change, failure), (steps, status)
        # Anderson's mixing over the last iterates (type II): y + g - (dY + dG) gamma, gamma the least-squares fit of
        # g by the differences dG of the residuals; restarted where the change does not decrease
        restart = ~(change < previous)
        count = jnp.where(restart, 0, count)
        m = self.memory
        valid = jnp.arange(m) < jnp.minimum(count, m)
        dY = jnp.where(valid[:, None], y[None] - ys, 0.0)
        dG = jnp.where(valid[:, None], g[None] - gs, 0.0)
        gram = dG @ dG.T
        ridge = 1e-12 * jnp.trace(gram) + jnp.finfo(y.dtype).tiny
        gram = jnp.where(valid[:, None] & valid[None], gram, 0.0) + jnp.diag(jnp.where(valid, ridge, 1.0))
        gamma = jnp.linalg.solve(gram, jnp.where(valid, dG @ g, 0.0))
        mixed = image - (dY + dG).T @ gamma
        new_y = jnp.where(status != 0, y, jnp.where(change < 1.0, image, mixed))
        slot = count % m
        ys, gs = ys.at[slot].set(y), gs.at[slot].set(g)
        return new_y, (change, newton + steps, ys, gs, count + 1, change, failure), (steps, status)

    def terminate(self, fn, y, args, options, state, tags):
        failed = state[6] != 0
        return (state[0] < 1.0) | failed, optx.RESULTS.where(failed, optx.RESULTS.nonlinear_divergence,
                                                             optx.RESULTS.successful)

    def postprocess(self, fn, y, aux, args, options, state, tags, result):
        return y, aux, {"newton": state[1], "failure": state[6]}


def _weighted(weight, change):
    """``max |change| weight``: the norm of `_Uzawa` (``jax.tree_util.Partial`` of its weights)."""
    return jnp.max(jnp.abs(change) * weight)


def _force_change(scale, start, floor, tol, change, image):
    """The second test of `_Uzawa` in a time step (``jax.tree_util.Partial`` of the first four): the largest change
    of a multiplier in an update over its tolerance, ``tol`` (per multiplier) times the largest multiplier (that of
    ``image`` and of the ``start`` of the step), no less than ``floor`` (a force at the round-off of the positions);
    ``scale`` turns the unknown of `_Uzawa` into forces."""
    reference = jnp.maximum(start, jnp.max(jnp.abs(image) * scale))
    allowed = jnp.maximum(jnp.maximum(tol * reference, floor), jnp.finfo(image.dtype).tiny)    # no contact: 0 / tiny
    return jnp.max(jnp.abs(change) * scale / allowed)


def _free_compliance(matrix: SparseMatrix, absolute: SparseMatrix):
    """D^-1 [n_free] of `_compliance`, D_i = sqrt(B_ii) sum_j |B_ij| / sqrt(B_jj): D >= B in the order of symmetric
    matrices."""
    root = jnp.sqrt(matrix.diagonal())
    return 1.0 / (root * (absolute @ (1.0 / root)))


def _compliance(dofmap, matrix: SparseMatrix, absolute: SparseMatrix, free=None):
    """The compliance [n_nodes, d] of every dof, zero on the held ones, from the symmetric positive definite
    ``matrix`` B [n_free, n_free] of a time step and ``absolute``, a bound of |B| on its pattern: diag(T D^-1 T^T), D
    the diagonal matrix of D_i = sqrt(B_ii) sum_j |B_ij| / sqrt(B_jj). D - B is diagonally dominant in the units of
    sqrt(B_ii), so that B <= D and T D^-1 T^T <= T B^-1 T^T in the order of symmetric matrices: this diagonal is a bound
    in that order without relations (T D^-1 T^T is diagonal), entry by entry only with them (`model.contact._coupled`
    bounds the tied pairs together). ``free``: D^-1 [n_free] (`_free_compliance`), computed here when None. Without
    gradient."""
    free = _free_compliance(matrix, absolute) if free is None else free
    full = jnp.zeros(dofmap.n_dofs, free.dtype).at[dofmap.free].set(free)
    relations = dofmap._relations
    if relations is not None:
        full = full.at[relations.slaves].set(
            jnp.zeros(relations.size, free.dtype).at[relations.rows].add(free[relations.cols] * relations.vals ** 2))
    return full.reshape(dofmap.n_nodes, dofmap.dofs_per_node)


def static_analysis(structure: Structure | ReducedModel | MatrixModel, values: dict | None = None,
                    path: dict | None = None, start: StaticResult | TransientState | None = None, *, tol: float = 1e-10,
                    max_steps: int = 50, preconditioner: str = "auto", backend: str | None = None,
                    contact_tol: float = CONTACT_TOL) -> StaticResult:
    """Compute the static equilibrium of ``structure`` under its forces, imposed displacements and contacts.

    One increment from rest, from a given state, or along a load path. Differentiable in the values, the path and the
    coordinates.

    Parameters
    ----------
    structure : Structure or ReducedModel or MatrixModel
        A built model (``Setup.build``), its reduced model, or a matrix model.
    values : dict, optional
        Named values ``{"<declaration>.<keyword>": number or field}`` that replace the declared ones (a partial set).
    path : dict, optional
        Load path: named values with a leading axis of n increments, the same n for every key. Each increment starts
        from the previous one. The result stacks the n equilibria.
    start : StaticResult or TransientState, optional
        State that the first increment starts from, in place of rest. Matters only with friction.
    tol : float, default 1e-10
        Relative tolerance of the Newton iterations, on the residual.
    max_steps : int, default 50
        Most Newton steps per increment (and per multiplier update); beyond, the analysis raises.
    preconditioner : {"auto", "factorization", "jacobi", "multigrid"}, default "auto"
        Preconditioner of the conjugate gradient. ``"auto"``: the factorization on the CPU, Jacobi on the GPU.
    backend : str, optional
        Sparse direct solver of the factorization (`linalg.backend_names`). Default: the best of the device.
    contact_tol : float, default `CONTACT_TOL`
        Tolerance in (0, 1) of the contacts of method ``"augmented"``, relative to the size of their slave facets.

    Returns
    -------
    StaticResult
        Displacements, reactions and contact state, with the ``values`` and the ``path`` used.

    Notes
    -----
    A structure left free by its supports raises. Give a large load as a path of increments. The details, the history of
    the friction, the GPU and the gradients: ``docs/guide/static-analysis.md``.

    Examples
    --------
    >>> result = static_analysis(structure, {"press.p": 2e6})
    >>> path = static_analysis(structure, None, {"press.p": jnp.linspace(0.0, 2e6, 10)})
    """
    with _say.raised():                 # a failure: the message of dyna_jax first (task MD7)
        result = _static(structure, values, path, start, tol=tol, max_steps=max_steps, preconditioner=preconditioner,
                         backend=backend, contact_tol=contact_tol)
        if not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(result)):
            jax.block_until_ready(result)       # its failure raised here, on the GPU too (asynchronous there)
    return result


def _static(structure, values, path, start, *, tol, max_steps, preconditioner, backend, contact_tol) -> StaticResult:
    """`static_analysis` inside its clean failures (`_messages.raised`)."""
    kind = _settings(tol, max_steps, preconditioner, backend, contact_tol)
    monitor = _monitor.current()                     # the lines of dj.log(every=), read at the trace (task MD4)
    if isinstance(structure, ReducedModel):          # the dense code of a reduced model (which imports this module)
        from dyna_jax.analysis import _reduced
        return _reduced._static(structure, values, path, start, tol=float(tol), max_steps=int(max_steps),
                                preconditioner=kind, backend=backend, contact_tol=float(contact_tol), monitor=monitor)
    if isinstance(structure, MatrixModel):           # K u = f (task TR3; `_matrices` imports this module)
        from dyna_jax.analysis import _matrices
        if start is not None:
            raise ValueError("static_analysis: the equilibrium of a MatrixModel, K u = f, is that of its loads "
                             "whatever the state before it: give no start")
        if monitor is not None and not _monitor.journal(monitor):        # asked for: every=; the journal: a note
            _log.warning("static_analysis: dj.log(every=) writes no line for a MatrixModel: its equilibrium is one "
                         "direct solve of K u = f per load, with no increment nor Newton step to follow")
        elif monitor is not None:
            _log.debug("static_analysis: no row of the journal for a MatrixModel: its equilibrium is one direct solve "
                       "of K u = f per load")
        return _matrices._static(structure, values, path, preconditioner=preconditioner, backend=backend)
    params, given = structure._merged(values, "static_analysis", path=path)
    increments = structure._path(path, given, "static_analysis") if path is not None else {}
    contact = bool(structure.topology.contacts)
    if contact and structure.topology.unheld is not None:      # the contact holds no body: K singular
        raise ValueError(f"static_analysis: {structure.topology.unheld}")
    hook = _contact._hook(structure, steady=True)                   # None without contact; a drive: steady
    exact = hook is not None and hook.bordered is not None          # Lagrange multipliers: factorized on the host
    carried, told = None, ""
    if start is not None:                           # read and checked by a module that imports this one
        from dyna_jax.analysis import _static_start
        carried, told = _static_start._carried(structure, start, hook)
    platform = _devices.platform((structure, params, increments, carried))
    chosen = backend                                            # None: the default, said so in the message
    kind, backend, paths = _solve_paths("static_analysis", structure, kind, backend, platform, _log)
    if not contact and kind == "factorization":     # the iterative solvers say their own (a free body may converge)
        unheld = _unheld_once(structure)
        if unheld is not None:
            raise ValueError(f"static_analysis: {unheld}")
    levels = _hierarchy(structure, platform) if kind == "multigrid" else None   # host: once per structure
    used = hook is not None and hook.uzawa is not None          # without, contact_tol compiles nothing again
    if _log.isEnabledFor(logging.INFO):
        solver = f"factorization ({_label(backend, chosen)})" if kind == "factorization" else kind
        if levels is not None:
            solver = f"multigrid ({levels.described()})"
        pairs = f", {structure.contact_nodes.size} contact pairs" if contact else ""
        followed = f", a path of {next(iter(increments.values())).shape[0]} increments" if increments else ""
        followed += told
        method = "Newton-CG" if hook is None or hook.energy is not None else \
            "damped Newton-BiCGStab (friction or large sliding)"
        if used:
            method += f" inside the augmented Lagrangian (contact_tol {contact_tol:g})"
        how = f"{method} preconditioned by {solver}"
        if _exact_solves(structure, hook, kind == "factorization"):
            how = f"Newton with exact solves by {solver}"
        solves = "" if exact else _contact_path(structure, kind)[1]
        where = _devices.suffix(platform, *paths)
        n_inc = next(iter(increments.values())).shape[0] if increments else 1
        _log.info("static analysis: %s%s, %s, tol %g, at most %s, %s %s", _say.counted(n_inc, "increment"), told,
                  _short_method(structure, hook, exact, used), tol, _say.counted(max_steps, "iteration"),
                  _short_solver(kind, backend, levels), where[2:])
        if exact:           # the solver in full, for "detailed" (task MD7)
            _log.debug("static analysis: %d free dofs%s, a semi-smooth Newton on the bordered system of the Lagrange "
                       "multipliers by factorization (%s), tol %g, at most %d steps%s%s", structure.dofmap.n_free,
                       pairs, _label(backend, chosen), tol, max_steps, followed, where)
        else:
            _log.debug("static analysis: %d free dofs%s, %s%s, tol %g, at most %d steps%s%s",
                       structure.dofmap.n_free, pairs, how, solves, tol, max_steps, followed, where)
    if start is not None:
        _static_start._told(structure, params, increments, given, start)
    elif contact:
        coarse = _contact._coarse_turn(structure, params, increments)
        if coarse:
            _log.warning("static_analysis: %s", coarse)
    began = time.perf_counter()
    result = _equilibrium(structure, params, increments or None, levels, carried, kind=kind, tol=float(tol),
                          max_steps=int(max_steps), backend=backend, hook=hook,
                          contact_tol=float(contact_tol) if used else CONTACT_TOL, monitor=monitor)
    if _end.isEnabledFor(logging.INFO) and not isinstance(result.iterations, jax.core.Tracer):
        _told_end(structure, result, began)
    lagging = _contact._lagging(structure, params, increments, result.state) if contact else None
    if lagging:
        _log.warning("static_analysis: %s", lagging)
    return result._replace(values=given, path=increments)


def _unheld_once(structure: Structure) -> str | None:
    """The message of a body that no displacement holds (K singular: said here, not by the host traceback of the
    factorization; U-06), None when every body is held or when springs or trusses may hold it (`_modal_basis._unheld`
    does not count them: the factorization says), and with linear relations (a dense rank per body: +7.2 s at the
    first call on 36 000 dofs, 9.19 s against 1.97 s, paid by every structure that a DOE rebuilds). Kept on its
    ``DofMap``."""
    dofmap = structure.dofmap
    if "_unheld_memo" not in vars(dofmap):
        from dyna_jax.analysis import _modal_basis
        counted = dofmap._relations is None and not any(
            b.formulation in ("spring", "truss") for b in structure.topology.discrete)
        object.__setattr__(dofmap, "_unheld_memo", _modal_basis._unheld(structure) if counted else None)
    return vars(dofmap)["_unheld_memo"]


def _short_method(structure: Structure, hook, exact: bool, used: bool) -> str:
    """The method of the equilibria in a few words, for the INFO line of `static_analysis` (task MD7; its detail, the
    linear solves and the preconditioner, at DEBUG)."""
    if exact:
        return "semi-smooth Newton (Lagrange multipliers)"
    if hook is None or hook.energy is not None:
        method = "Newton"
    else:
        method = "damped Newton (" + ("large sliding" if any(p.sliding == "large" for p in structure.topology.contacts)
                                      else "friction") + ")"
    if used:
        method += ", augmented Lagrangian"
    return method


def _short_solver(kind: str, backend, levels) -> str:
    """The solver of the linear systems in a word (``PARDISO``, ``SuperLU``, ``cuDSS``, ``Jacobi``, ``multigrid``),
    for the INFO line of an analysis (task MD7)."""
    if kind == "factorization":
        return {"pardiso": "PARDISO", "superlu": "SuperLU", "cudss": "cuDSS"}.get(backend, str(backend))
    return "multigrid" if levels is not None or kind == "multigrid" else "Jacobi" if kind == "jacobi" else kind


def _told_end(structure: Structure, result: StaticResult, began: float) -> None:
    """The INFO line of the end of an analysis that runs in Python (not under ``jit`` nor ``jax.vmap``, whose results
    are not values yet): the time (the compilation included), the Newton iterations, and per contact the pairs closed
    with the status of the last increment. Reading the results waits for them: written only when the INFO is on. It
    never raises (a message is not worth an analysis): a result that lacks a field says so at DEBUG."""
    try:
        steps = np.asarray(result.iterations)
        text = f"converged in {_say.took(time.perf_counter() - began)}, " + _say.counted(
            int(steps.sum()), "iteration")
        if steps.ndim:
            text += f" over {_say.counted(steps.size, 'increment')}"
        for pairs in structure.topology.contacts if result.contact is not None else ():
            status = np.asarray(result.contact[pairs.contact].status)
            status = status.reshape(-1, status.shape[-1])[-1]
            counts = np.bincount(status, minlength=3)
            closed = status.size - counts[_contact.OPEN]
            text += (f"; {pairs.contact!r}: {_say.count(closed)} of {_say.count(status.size)} pairs closed "
                     f"({_say.count(counts[_contact.STUCK])} stuck, {_say.count(counts[_contact.SLIDING])} "
                     "sliding)")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
        _end.debug("static analysis: the end line is not written (%s: %s)", type(error).__name__, error)
        return
    _end.info("static analysis: %s", text)


def _settings(tol, max_steps, preconditioner, backend, contact_tol) -> str:
    """The checks of the settings (ValueError), before any array is touched."""
    if not isinstance(preconditioner, str) or preconditioner not in PRECONDITIONERS:
        raise ValueError(f"static_analysis: preconditioner={preconditioner!r} unknown; choose among {PRECONDITIONERS}")
    for name, value in (("tol", tol), ("contact_tol", contact_tol)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or \
                not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be a number in (0, 1), got {value!r}")
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
    if backend is not None:
        if preconditioner in _ITERATIVE:
            raise ValueError(f"static_analysis: backend is the solver of the factorization: it has no use with "
                             f"preconditioner={preconditioner!r}; give no backend, or preconditioner='factorization'")
        get_backend(backend)                                  # an unknown name raises here
    return preconditioner


def _solve_paths(entry: str, structure: Structure, preconditioner: str, backend, platform: str, log, *,
                 solves: bool = True) -> tuple:
    """The solves of `static_analysis` and `transient_analysis` (``entry``) on ``platform`` (`linalg._devices`):
    ``(kind, backend, paths)``, ``kind`` the preconditioner taken (``"factorization"``, ``"jacobi"`` or
    ``"multigrid"``; with a contact of method ``"lagrange"``, ``"factorization"``: its bordered system is factorized
    whatever the preconditioner, which it does not use), ``backend`` the name of the backend of the factorization
    (None with Jacobi and the multigrid; given, else that of the platform, `linalg.factorize`: cuDSS on the GPU when
    it is installed; for the bordered system of Lagrange the host's (`backends._host_default`), unless given:
    its default on the GPU is task T01.5's), ``paths`` the `_devices.Resolved` of the solve (its place that of the
    backend) and of the search of large sliding (None without it), for the end of the INFO message. A fallback of
    ``"auto"`` to the host on the GPU writes its WARNING on ``log``, once per call in Python. ``solves=False``: the
    computation solves nothing with it (an explicit scheme of `transient_analysis`): no backend is resolved nor
    refused (backend None). The backend is resolved only where a factorization is taken (Jacobi and the multigrid
    never read ``DYNA_JAX_SOLVER``). Raises ValueError: ``preconditioner="jacobi"`` or ``"multigrid"`` with a contact
    of method ``"lagrange"``, ``backend`` where ``"auto"`` takes one of them, a backend of the device (cuDSS) on
    another platform."""
    contacts = structure.topology.contacts
    exact = next((p.contact for p in contacts if p.method == "lagrange"), None)
    newton, search = _WHEN[entry]
    if exact is not None:
        if preconditioner in _ITERATIVE:
            raise ValueError(_ITERATIVE_LAGRANGE.format(entry, exact, preconditioner))
        impl = _host(backend, structure.dofmap.n_free)
        _refuse_platform(entry, impl, platform)
        # whatever the preconditioner (unused there): the backend is the choice of the bordered system
        solve = _devices.resolved("contact.lagrange", "auto" if backend is None else "factorization", platform,
                                  entry=entry, places={"factorization": _where(impl)})
        if solve.fallback:          # backend None: the host's (cuDSS when given, T01.5 decides the default)
            cudss = _usable("cudss")                # registered and its library loads
            device = " backend='cudss' (the bordered system factorized on the GPU)," if cudss else ""
            log.warning(_devices.fallback_message(
                entry, f"the bordered system of the contact {exact!r} (method 'lagrange')"
                       + (", with backend=None," if cudss else ""),
                f"it is factorized on the host {newton} (its matrix and residual go to the host, the Newton step "
                f"comes back)", f"take{device} method='augmented' (the exact contact to contact_tol, on the GPU), or "
                f"the CPU ({_TO_THE_CPU})"))
        kind = solve.choice
    else:
        solve = _devices.resolved(f"{entry}.preconditioner", preconditioner, platform, entry=entry)
        kind, impl = solve.choice, None
        if kind in _ITERATIVE and backend is not None:     # from "auto": the settings refuse them given
            raise ValueError(f"{entry}: backend={backend!r} is the solver of the factorization, but the computation "
                             f"runs on {platform}, where preconditioner='auto' takes {kind!r}; give "
                             f"preconditioner='factorization' (the factorization on the "
                             f"{_where(get_backend(backend))}), or no backend")
        if kind == "factorization" and solves:              # where it factorizes: its place is its backend's
            impl = _default(platform, structure.dofmap.n_free) if backend is None else get_backend(backend)
            _refuse_platform(entry, impl, platform)
            solve = _devices.resolved(f"{entry}.preconditioner", preconditioner, platform, entry=entry,
                                      places={"factorization": _where(impl)})
    large = [p.contact for p in contacts if p.sliding == "large"]
    found = None
    if large:
        found = _devices.resolved("contact.search", "auto", platform, entry=entry)
        if found.fallback:
            log.warning(_devices.fallback_message(
                entry, f"the search of the candidate facets of the contacts {large} (sliding='large')",
                f"SciPy's k-d tree runs on the host {search} (the positions of the slaves and of the master facets "
                "go to the host, the candidates come back)", f"keep it, or run on the CPU ({_TO_THE_CPU})"))
    return kind, (impl.name if impl is not None and kind == "factorization" else None), (solve, found)


@partial(jax.jit, static_argnames=("kind", "tol", "max_steps", "backend", "hook", "contact_tol", "monitor"))
def _equilibrium(structure: Structure, params, path=None, levels=None, start=None, *, kind: str, tol: float,
                 max_steps: int, backend, hook, contact_tol: float = CONTACT_TOL, monitor=None) -> StaticResult:
    """`static_analysis` once its settings are checked and its preconditioner chosen, without the values and the
    path given (``values`` and ``path`` {}: `static_analysis` puts them in).

    ``params``: the merged named values (the forces and the imposed displacements come from them). ``path``: None
    (one increment from rest), or the checked load path (`Structure._path`): a ``lax.scan`` of `_increment` over its
    slices, the results stacked. ``levels``: the patterns of the multigrid (`_hierarchy`, an argument: its index
    arrays are not baked in as constants) with ``kind="multigrid"``, else None. K, |K| and the preconditioner are
    built here, once, outside the ``scan`` (the path
    holds no value of K). The increment of the ``scan`` is rematerialized (``jax.checkpoint``): the reverse mode
    keeps its carry alone (the free displacements, the state, a number) and solves it again (measured on 4192 free
    dofs: 37 bytes per increment and free dof instead of 470, and a gradient in 2.4 times the time of the analysis
    instead of 1.55); and without it JAX's reverse mode of a ``scan`` drops the custom JVP of the implicit root
    and fails on its loop at the second order (``jax.grad(jax.grad(...))``). ``hook``: None (no contact), or the
    private hook of the contacts of the structure
    (`model.contact._hook`: global functions, so that the compiled program is reused): its ``rest(structure,
    params)`` (at the values of the first increment) is the state at the start of the first increment, which
    `_increment` carries from one increment to the next. ``start``: the carry of the first increment (`_increment`),
    that of a state (`analysis._static_start`), or None, the rest. ``contact_tol``: that of `static_analysis` (the
    multipliers of the augmented Lagrangian). ``monitor``: the lines of ``dj.log(every=)`` (`analysis._monitor`; a
    static argument, so that a change of them compiles again), None: none, the program of before task MD4. With it the
    ``scan`` numbers its increments (its second input) and its rematerialization saves the tokens of the lines.
    """
    K = structure.assembler.assemble(structure._element_stiffness(params))
    K_sg = jax.lax.stop_gradient(K)                  # the preconditioner and |K|: constants for the derivatives
    absolute = K_sg.with_values(jnp.abs(K_sg.values))
    exact = hook is not None and hook.bordered is not None      # the bordered system: factorized at each step
    precondition, inverse = (None, False) if exact else _preconditioner(kind, K_sg, backend, levels)
    # the exact solves on the contact dofs: Woodbury's columns K^-1 E by the same factorization, once for the path
    contact_dofs = None if exact or hook is None else _contact_columns(structure, kind, precondition)
    if start is None:
        first = {key: value[0] for key, value in path.items()} if path else {}
        state = hook.rest(structure, {**params, **first}) if hook is not None else None
        start = (jnp.zeros(structure.dofmap.n_free), state, jnp.zeros(()))
    n = next(iter(path.values())).shape[0] if path else 1
    run = _monitor.opened() if _monitor.journal(monitor) else None     # the rows of the journal: their run (MD7)
    increment = partial(_increment, structure, params, K, absolute, precondition, hook=hook, tol=tol,
                        max_steps=max_steps, contact_tol=contact_tol, backend=backend, contact_dofs=contact_dofs,
                        inverse=inverse, kind=kind, monitor=monitor, total=n, run=run)
    if not path:
        return increment(start, {})[1]
    if monitor is not None:                                  # numbered, the tokens of the lines saved
        return jax.lax.scan(jax.checkpoint(lambda carry, x: increment(carry, x[0], number=x[1]), prevent_cse=False,
                                           policy=_monitor.policy(monitor)), start, (path, _monitor.numbered(n)))[1]
    # rematerialized: the reverse mode keeps the carry of each increment, not its residuals, and runs it again
    return jax.lax.scan(jax.checkpoint(increment, prevent_cse=False), start, path)[1]


def _increment(structure: Structure, params, K, absolute, precondition, carry, step, *, hook, tol: float,
               max_steps: int, contact_tol: float = CONTACT_TOL, backend=None, contact_dofs=None,
               inverse: bool = False, kind: str = "factorization", monitor=None, total: int = 1, number=1,
               run=None) -> tuple:
    """One increment of `_equilibrium`: ``(carry, StaticResult)`` at the values ``params`` with the slice ``step`` of
    the path in place ({} without path), from ``carry`` = (the free displacements of the previous equilibrium [n_free]
    (zero at rest, without gradient: a start), the contact state at the start of the increment, the largest
    displacement of the increments so far (0 at rest)), to the same three at its end.

    Its equilibrium is `_balanced`, the root of R(u_f) = K u_f + b - (the contact forces of the ``hook`` on the free
    dofs, given the state), K shared by the increments. Its failures, its status, are raised here, with their messages
    (`_messages`). The ``check`` of the hook checks its displacements (large sliding: no pair stranded on an edge); the
    ``update`` of the hook gives the state at the end of the increment, at the solution, carried to the next one and
    kept in the result (``StaticResult.state``). The `model.ContactState` of the result is computed from the state of
    the equilibrium, that of its start with the multipliers of its solution (its slip is that of the update, computed
    inside `model.contact._state`): given the updated state, the elastic slip would be counted twice. The internal
    forces (b, the reactions, the scales) are the gradient of the strain energy (`model.Structure._internal_force`
    without cell matrices): a few evaluations an increment, for which the cell matrices would hold their K_e through
    the solve (20 % more temporaries in the compiled analysis of a hex8 beam of 55 488 dofs, 38 % under ``jax.vmap``
    of 16 cases over E, measured) for no measured time (decision ``2026-11-29-cell-matrices.md``).

    ``monitor`` (task MD4): the line of the increment ``number`` of ``total`` (`_told`), before its failures are
    raised, so that a failed increment is written with its last residuals. With the journal (task MD7; ``run`` the
    number of its run, `_monitor.opened`), a row per Newton iteration of `_balanced` (``watch``) and the line of a
    failure alone here; with multipliers, a row per increment here.
    """
    dofmap = structure.dofmap
    params = {**params, **step}
    external = structure._external(params)
    lifted = structure._lifting(params)
    previous, state, largest = carry
    # the rows of the journal of its Newton iterations: without multipliers (task MD7)
    watched = _monitor.journal(monitor) and (hook is None or (hook.uzawa is None and hook.bordered is None))
    watch = None
    if watched:
        watch = (partial(_iteration_row, monitor, total, max_steps, hook is not None and hook.steady),
                 jnp.asarray(number, jnp.int32), run)
    b = dofmap._project(structure._internal_force(params, lifted) - external)   # R(u_f) = K u_f + b (- contact)
    u_f, solved = _balanced(structure, params, K, b, lifted, (previous, state, largest),
                            precondition=precondition, absolute=absolute, hook=hook, tol=tol, max_steps=max_steps,
                            contact_tol=contact_tol, backend=backend, contact_dofs=contact_dofs, inverse=inverse,
                            watch=watch)
    if monitor is not None:                         # its line, then its checks: a failed increment is written
        due = None if not _monitor.journal(monitor) else not watched      # the journal: its failure alone, or a row
        # the alarm near max_steps on the Newton steps alone: not on a count with the updates of the multipliers
        limit = None if hook is not None and hook.uzawa is not None else max_steps
        token = _told(monitor, structure, params, u_f, solved, external, lifted, number, total, hook=hook, run=run,
                      due=due, limit=limit)
        u_f = jnp.where(token == 0, u_f, jnp.nan)                    # u_f bit for bit, after the line
        solved = solved._replace(iterations=jnp.where(token == 0, solved.iterations, -1))    # read alone, too
    paired = hook is not None and hook.energy is None                # friction or large sliding: say more
    u_f = eqx.branched_error_if(u_f, solved.status != 0, solved.status,
                                _messages(max_steps, contact_tol, paired, spun=bool(structure._spins)))
    state = solved.state
    u = dofmap.expand(u_f) + lifted
    if hook is not None and hook.check is not None:
        u = hook.check(structure, params, u, state)          # large sliding: no pair stranded on an edge
    forces = structure._internal_force(params, u)
    contact = end = None
    if hook is not None:
        forces = forces - hook.forces(structure, params, u, state)
        end = hook.update(structure, params, u, state)
    if structure.topology.contacts:                                  # the state of the equilibrium: its start
        contact = _contact._state(structure, params, u, state, steady=hook is not None and hook.steady)
    reactions = structure._reactions(forces - external)              # with relations, + B_S^T r_S
    result = StaticResult(u, reactions, contact, solved.iterations, {}, {}, end)
    return (jax.lax.stop_gradient(u_f), end, solved.largest), result


def _told(monitor, structure: Structure, params, u_f, solved, external, lifted, number, total: int, *, hook,
          run=None, due=None, limit=None) -> jax.Array:
    """The token of the line of an increment of `_increment` (`_monitor.told`; task MD4): its columns from its free
    displacements ``u_f`` before its checks, as the result reads them after: the Newton steps (and the updates of the
    multipliers of a contact of method ``"augmented"``), the residual on the free dofs, the internal and contact forces
    minus the loads, the `model.ContactState` of its state, the strain
    energy (`model.Structure.strain_energy` of the result) and the energy of the springs; computed at the increments
    written only. ``run``, ``due`` and ``limit`` those of `_monitor.told` (the journal, task MD7)."""
    show = monitor.show

    def columns():
        out = []
        if "iterations" in show:
            out.append(("newton", solved.iterations))
            if solved.updates is not None:
                out.append(("updates", solved.updates))
        u = structure.dofmap.expand(u_f) + lifted
        contact = None
        if structure.topology.contacts and ("contact" in show or "energy" in show):
            contact = _contact._state(structure, params, u, solved.state, steady=hook is not None and hook.steady)
        if "residual" in show:
            forces = structure._internal_force(params, u)
            if hook is not None:
                forces = forces - hook.forces(structure, params, u, solved.state)
            out.append(("residual", _monitor.residual(structure.dofmap._project(forces - external))))
        if "contact" in show and contact is not None:
            out += _monitor.contact_columns(contact)
        if "energy" in show:
            out.append(("strain", structure._energy(params, u)))
            if contact is not None:
                out.append(("springs", contact.energy))
        return out

    return _monitor.told(monitor, "static analysis", number, columns, total=total, failed=solved.status != 0, run=run,
                         due=due, limit=limit)


class _Affine(NamedTuple):
    """An affine term of the equilibrium of an increment (`_balanced`): its residual gains ``operator @ u_f - rhs``, so
    that it solves (K + A) u_f = f + g (beside the contact forces). A, the ``operator``, a `SparseMatrix` [n_free,
    n_free] on the pattern of K, symmetric and positive semidefinite: the inertia and the damping of an implicit step,
    (c_a M + c_v C) / c_u; g, the ``rhs`` [n_free], what the step adds to the loads (A times its prediction, ...)."""

    operator: SparseMatrix
    rhs: jax.Array


class _Balanced(NamedTuple):
    """The result of `_balanced` beside its free displacements.

    iterations : the Newton steps, its predictor included (int; ``StaticResult.iterations``)
    state : the contact state of the equilibrium: that of the start, with the multipliers of the solution (methods
        ``"augmented"`` and ``"lagrange"``); None without contact
    largest : the largest displacement of the increments so far, this one included (the unit u_ref of the next)
    status : int32, 0 when the equilibrium succeeded, else the index of its first failure in `_FAILURES`
    reach : in a time step with a contact of method ``"augmented"``, the bound of `_reach` (float, without gradient:
        the transient says the largest of its steps once, after them, `_out_of_reach`), else None
    updates : with a contact of method ``"augmented"``, the updates of its multipliers (int: the steps of their fixed
        point, `_multiplied`), else None; the lines of ``dj.log(every=)`` alone read it (task MD4)
    """

    iterations: jax.Array
    state: Any
    largest: jax.Array
    status: jax.Array
    reach: jax.Array | None = None
    updates: jax.Array | None = None


def _balanced(structure: Structure, params, K, b, lifted, start, *, precondition, absolute, hook, tol: float,
              max_steps: int, contact_tol: float = CONTACT_TOL, backend=None, affine: _Affine | None = None,
              contact_dofs: _ContactDofs | None = None, cells=None, inverse: bool = False, watch=None,
              live=None) -> tuple:
    """The equilibrium of an increment: ``(u_f, _Balanced)``, u_f [n_free] the root of the residual

        R(u_f) = K u_f + b - (the contact forces of the ``hook`` on the free dofs, given the state)  [+ A u_f - g]

    from ``start`` = (the free displacements of the start [n_free], the contact state there, the largest displacement
    so far: the carry of `_increment`), at the values ``params``: K [n_free, n_free], b [n_free] (the internal forces
    of ``lifted``, the nodal field of the imposed displacements, minus the loads), the hook of `model.contact` (None
    without contact), the settings of `static_analysis`. ``affine`` (`_Affine`, None: none) adds A u_f - g, the inertia
    and the damping of an implicit step. ``precondition`` (r -> P r, P close to the inverse of K, or of K + A with the
    affine term; None with Lagrange multipliers, whose bordered system is factorized) and ``absolute`` (|K|, a
    `SparseMatrix` on its pattern; |K| + |A| with the affine term) are built by the caller, once for many increments.
    ``inverse`` (static, `_preconditioner`): P is that inverse to round-off (its factorization); without contact and
    with every law linear (``structure.topology.linear``) the Jacobian is K itself, and every linear solve is then the
    exact solve of `_FactorizedSolve` (one application of P, its residual checked) instead of the CG wrapper.
    ``cells``: the cell matrices of the analysis (`model.Structure._cell_matrices`; None: none, the gradient of the
    energy), for the internal forces of the scale (an implicit step with contact of a transient analysis). The
    predictor is the residual linearized at (``previous``, ``lifted``).

    It raises none of its failures: they are its status (`_Balanced.status`, the first one met: values that are not
    finite, a linear solve at its limit or broken down, no root within ``max_steps``, the multipliers not converged, a
    pair held by the displacements...), its displacements then those where the root find stopped, NaN when the
    failure came before it (the solves after a failure are given NaN, which ends them at once, also in a lane of
    ``jax.vmap``); `static_analysis` raises them (`_increment`). The solves of the derivatives keep raising at their
    limit (the wrappers with ``throw``), and so does the ``check`` of a hook in large sliding inside the updates of
    the multipliers of the augmented Lagrangian (`model.contact`), on the equilibria that succeeded only.

    The solves (see the module): the predictor and the scales, then ``optx.root_find`` (``optx.Newton`` with the CG
    wrapper, or its exact solve `_FactorizedSolve` (``inverse``, no contact, linear laws), or `_DampedNewton` with the
    BiCGStab one when the hook has no energy: friction, large sliding) of the
    scaled residual, its root differentiated by ``optx.ImplicitAdjoint``; with the ``uzawa`` of the hook (a contact of
    method ``"augmented"``) the outer fixed point of the multipliers around it (`_multiplied`), and the root at the
    converged multipliers; with its ``bordered`` (``"lagrange"``) the semi-smooth Newton of the bordered system
    (`_exact`), K + A in its block. With the affine term, the multipliers of ``"augmented"`` settle with the penalty
    raised to the stiffness of the step, and to ``contact_tol`` in force too; the state holds those of the declared
    penalty (the module, "Augmented Lagrangian").
    The scales: u_ref the largest displacement of the predictor and of the increments
    so far, f_ref the largest force of the loads (the smaller of the residual at rest and at the start), of the
    internal forces of the predictor on every dof, and of the term A u of the predictor: the residual of an implicit
    step sits at the round-off of its inertia (A u and g cancel; a small step makes them much larger than the other
    forces), which a test relative to the other forces alone could not meet. In a model with rotations f_ref is at
    least ``FLOOR / tol`` times |K| |u| of the predictor (the module, "Scales").

    ``watch`` (task MD7): ``(row, number, run)``, the rows of the journal of its iterations (`_iteration_row`, the
    predictor its first one, then each Newton step through `_Watched`), with neither multipliers (``"augmented"``,
    ``"lagrange"``: a row per increment there, `_increment`); None: none, the program of before.

    ``live`` (a time step of a transient analysis, task T09.6): a bool, False in a lane of ``jax.vmap`` that solves the
    rest on a zeroed state in place of a case that failed (``throw=False``: its loads or state not finite); the
    ``check`` of the hook inside the updates of the multipliers does not look at it (`_live_check`). None: every lane
    is a case, the program of before.
    """
    dofmap = structure.dofmap
    previous, state, largest = start
    if affine is not None:
        if affine.operator.pattern.csc is not K.pattern.csc:
            raise ValueError("the operator of the affine term of an equilibrium must be a SparseMatrix on the "
                             "pattern of K")
        inertia = jax.lax.stop_gradient(affine.operator)
        stiffness = jax.lax.stop_gradient(K)
        K = K.with_values(K.values + affine.operator.values)
        b = b - affine.rhs
        absolute = absolute.with_values(absolute.values + jnp.abs(inertia.values))
    if hook is not None and hook.bordered is not None:              # Lagrange multipliers: the bordered system
        step = None
        if affine is not None:          # a time step: the scale of the pairs raised to its stiffness, a test of forces
            free = _free_compliance(*jax.lax.stop_gradient((K, absolute)))
            resistances = _contact._resistances(structure, jax.lax.stop_gradient(params),
                                                _compliance(dofmap, None, None, free), "lagrange")
            coupled = _contact._coupled(structure, jax.lax.stop_gradient(params), free, "lagrange")
            if coupled is not None:     # tied pairs: the resistance of their group
                resistances = tuple(r if c is None else jnp.maximum(r, c) for r, c in zip(resistances, coupled))
            params = _contact._stiffened(structure, params, resistances)[0]
            step = _ExactStep(inertia, stiffness, jax.lax.stop_gradient(absolute), resistances, _contact._extents(
                structure, jax.lax.stop_gradient(params), dofmap.expand(previous) + jax.lax.stop_gradient(lifted)))
        u_f, iterations, state, status = _exact(structure, params, K, b, lifted, previous, state, hook=hook, tol=tol,
                                                max_steps=max_steps, backend=backend, step=step)
        largest = jnp.maximum(largest, jnp.max(jnp.abs(jax.lax.stop_gradient(dofmap.expand(u_f) + lifted))))
        return u_f, _Balanced(iterations, state, largest, status)
    symmetric = hook is None or hook.energy is not None             # an energy: a symmetric tangent
    factorized = affine is None and _exact_solves(structure, hook, inverse)   # one application of P, checked (an
    # affine term makes the Jacobian K + A, which P = K^-1 does not invert)
    tags = _SPD if symmetric else ()
    n = b.shape[-1]
    unknowns = jax.ShapeDtypeStruct((n,), b.dtype)
    cg_tol = CG_FRACTION * tol

    stepped = affine is not None and hook is not None and hook.uzawa is not None     # a time step, multipliers
    if stepped:                                         # their penalty raised to the stiffness of the step
        free = _free_compliance(*jax.lax.stop_gradient((K, absolute)))
        params, shares, ratios = _contact._stiffened(structure, params, _contact._resistances(
            structure, jax.lax.stop_gradient(params), _compliance(dofmap, None, None, free)))
        ratios = _contact._tied_ratios(structure, jax.lax.stop_gradient(params), ratios, _contact._coupled(
            structure, jax.lax.stop_gradient(params), free))

    def equilibrium(state, failed=0):
        """(u_f, the Newton steps with the predictor, the running maximum of the displacements, the status): the root
        of the residual given the contact ``state``, from the predictor of the increment; ``failed``, a status met
        before it, which it keeps first (its solves then given NaN)."""
        args = (structure, params, K, b, lifted, state)
        # the predictor and the scales, on stop_gradient values: constants for the derivatives
        args_sg = jax.lax.stop_gradient(args)
        K_sg = args_sg[2]

        def magnitude(z):
            """|J| z, or a bound of it: |K| z (|K + A| bounded by |K| + |A|) plus the bound of the contact term."""
            Kz = absolute @ z
            if hook is None:
                return Kz
            return Kz + dofmap._project(hook.bound(args_sg[0], args_sg[1], dofmap._expand(z, absolute=True),
                                                   args_sg[5]), absolute=True)          # |T|^T bound(|T| z)

        # the exact solves on the contact dofs: Woodbury's, or the block Jacobi (`_ContactSolve`)
        exact_solver = None if contact_dofs is None or hook is None else \
            _exact_solver(structure, K_sg, precondition, contact_dofs, magnitude, symmetric, cg_tol)
        woodbury = exact_solver is not None and contact_dofs.columns is not None     # its own failures

        def solver(scale, atol, throw=False):
            """The CG (BiCGStab without an energy; the exact solve by the factorization of K when ``factorized``) of
            the problem in which the unknown is ``scale`` times the free displacements; ``throw``: raising at its
            limit (the derivatives), else returning it (the solves)."""
            if exact_solver is not None:
                return exact_solver(scale, atol, throw)
            M = lx.FunctionLinearOperator(lambda z: magnitude(z) * scale, unknowns)
            P = lx.FunctionLinearOperator(lambda r: precondition(r) / scale, unknowns, tags=_SPD)
            if factorized:
                return _FactorizedSolve(cg_tol, atol, P, M, throw)
            return (_PreconditionedCG if symmetric else _PreconditionedBiCGStab)(cg_tol, atol, 10 * n, P, M,
                                                                                throw=throw)

        def predicted(tangent, rhs, status):
            """The start plus the solution of the linear predictor (the ``tangent`` of a residual ``rhs`` at the
            start), and ``status`` with the failures of that solve (NaN after a failure: it ends at once)."""
            rhs = jnp.where(status != 0, jnp.nan, rhs)
            first = lx.linear_solve(lx.FunctionLinearOperator(tangent, unknowns, tags=tags), -rhs, solver(1.0, 0.0),
                                    throw=False)
            u = previous + first.value
            status = _first(status, _status(optx.RESULTS.promote(first.result), symmetric, exact=woodbury,
                                            factorized=factorized))
            return u, _first(status, _flagged(~jnp.all(jnp.isfinite(u)), "not finite"))

        r0, tangent = jax.linearize(lambda u_f: _residual(u_f, args_sg, hook), previous)
        status = _first(failed, _flagged(~(jnp.all(jnp.isfinite(r0)) & jnp.all(jnp.isfinite(K_sg.values))),
                                         "not finite"))
        if hook is None or hook.trial is None:
            u_first, status = predicted(tangent, r0, status)
        else:                       # the root of the trial forces, its closed pairs chosen at the previous root
            u_first = previous
            for _ in range(TRIAL_PASSES):
                at = dofmap.expand(u_first) + args_sg[4]
                linear = jax.linearize(lambda u_f: _residual(u_f, args_sg, hook, trial=at), previous)[::-1]
                u_first, status = predicted(*linear, status)
        if watch is not None:                   # the row of the predictor, the first iteration (task MD7)
            row, number, run = watch
            moved = jnp.max(jnp.abs(u_first - previous)) / jnp.maximum(jnp.max(jnp.abs(u_first)),
                                                                        jnp.finfo(b.dtype).tiny)
            token = row(1, jnp.max(jnp.abs(r0)), moved, previous, (args_sg, hook, 1.0, 1.0), number, run,
                        jnp.ones((), bool))
            u_first = jnp.where(token == 0, u_first, jnp.nan)
        whole = dofmap.expand(u_first) + args_sg[4]
        top = jnp.maximum(largest, jnp.max(jnp.abs(whole)))               # a running maximum along the path
        u_ref = STEP_FACTOR * _positive(top)
        forces = args_sg[0]._internal_force(args_sg[1], whole, jax.lax.stop_gradient(cells))
        at_rest = _residual(jnp.zeros_like(b), args_sg, hook)       # r0 itself without path: from rest
        loads = jnp.minimum(jnp.max(jnp.abs(at_rest)), jnp.max(jnp.abs(r0)))
        largest_force = jnp.maximum(loads, jnp.max(jnp.abs(forces)))
        if affine is not None:                                       # the inertia and the damping of the predictor
            largest_force = jnp.maximum(largest_force, jnp.max(jnp.abs(inertia @ u_first)))
        if dofmap.dofs_per_node == 6:        # a thin shell, a slender beam: the round-off of K u, that of |K| |u|
            terms = jax.lax.stop_gradient(magnitude(jnp.abs(u_first)))
            largest_force = jnp.maximum(largest_force, FLOOR / tol * jnp.max(terms))
        f_ref = _positive(largest_force)

        # the scaled problem: y = u_f / u_ref, r = R / f_ref, from the predictor (NaN after a failure: no step made)
        finder = (optx.Newton if symmetric else _DampedNewton)(rtol=tol, atol=tol,
                                                                linear_solver=solver(u_ref / f_ref, cg_tol))
        if watch is not None:                   # each Newton iteration its row (task MD7)
            finder = _Watched(finder, finder.rtol, finder.atol, finder.norm, watch[1], watch[2], watch[0])
        y0 = jnp.where(status != 0, jnp.nan, u_first / u_ref)
        solution = optx.root_find(_scaled_residual, finder, y0, (args, hook, u_ref, f_ref),
                                  max_steps=max_steps, tags=frozenset(tags), throw=False,
                                  adjoint=optx.ImplicitAdjoint(linear_solver=solver(u_ref / f_ref, 0.0, throw=True)))
        status = _first(status, _status(solution.result, symmetric, exact=woodbury, factorized=factorized))
        return u_ref * solution.value, 1 + solution.stats["num_steps"], top, status

    if hook is None or hook.uzawa is None:
        u_f, iterations, largest, status = equilibrium(state)
        return u_f, _Balanced(iterations, state, largest, status)
    if watch is not None:
        raise ValueError("_balanced: the rows of the iterations are not written inside the augmented Lagrangian")

    def image(inner):
        """The multipliers updated at the equilibrium of the state ``inner`` (its displacements checked by the
        ``check`` of the hook: large sliding, no pair stranded on an edge; NaN where it failed: no pair near its
        master, so that it raises nothing there), its Newton steps and its status."""
        u_f, iterations, _, status = equilibrium(inner)
        u = structure.dofmap.expand(u_f) + lifted
        if hook.check is not None:
            u = _live_check(hook, structure, params, u, inner, status, live)
        return hook.uzawa(structure, params, u, inner), iterations, status

    step = (_contact._extents(structure, jax.lax.stop_gradient(params),
                              dofmap.expand(previous) + jax.lax.stop_gradient(lifted)), ratios) if stepped else None
    state, outer, failure, reach, updates = _multiplied(structure, params, state, image, scales=hook.scales,
                                                        symmetric=symmetric, tol=tol, max_steps=max_steps,
                                                        contact_tol=contact_tol, step=step)
    u_f, iterations, largest, status = equilibrium(state, failure)
    if stepped:                                         # the multipliers of the declared penalty, the same forces
        forces = hook.uzawa(structure, params, dofmap.expand(u_f) + lifted, state)
        state = state._replace(multipliers=_contact._lowered(state.multipliers, forces, shares))
    return u_f, _Balanced(iterations + outer, state, largest, status, reach=reach, updates=updates)


def _live_check(hook, structure: Structure, params, u, inner, status, live):
    """The displacements ``u`` of the equilibrium of an update of the multipliers (the ``image`` of `_multiplied`, in
    `_balanced`) after the ``check`` of the ``hook`` (large sliding: no pair stranded on an edge), NaN where that
    equilibrium failed (``status``: no pair near its master, so that it raises nothing there).
    ``live`` (a bool of the lane, task T09.6): where False, a lane of ``jax.vmap`` that solves the rest on a zeroed
    state in place of a case that failed, nothing is checked and the update gets what it got before (``u``, NaN
    where that equilibrium failed); None, the program of before."""
    seen = jnp.where(status != 0, jnp.nan, u)
    if live is None:
        return hook.check(structure, params, seen, inner)
    checked = hook.check(structure, params, jnp.where(live, seen, jnp.nan), inner)
    return jnp.where(live, checked, seen)


def _multiplied(structure: Structure, params, state, image, *, scales, symmetric: bool, tol: float, max_steps: int,
                contact_tol: float, step=None) -> tuple:
    """The augmented Lagrangian of an increment (decision ``docs/decisions/2026-11-24-contact.md``, "The solvers"):
    ``(state, steps, status)``, the contact ``state`` (a `model.contact._Lagrange`) with its multipliers L at the fixed
    point of their update ``L <- image(state with L)`` (it returns the multipliers updated at the equilibrium of that
    state, the Newton steps of the equilibrium and its status: the ``uzawa`` of the hook at the root u(L) of the
    statics, `_balanced`; that of the law of the pairs at the root of a reduced model, `analysis._reduced`); the
    Newton steps of all the equilibria of the updates; and the status (`_FAILURES`): the first failure of an
    equilibrium of an update (the updates stop there, the state then with the multipliers of that equilibrium), else
    ``"multipliers"`` beyond ``max_steps`` updates, 0 when they converged. It raises none of them (`static_analysis`
    does: `_MULTIPLIERS`). In a time step, a fourth: the bound of `_reach` at its multipliers (None in the statics);
    a fifth, the number of the updates (the steps of the fixed point: the lines of ``dj.log(every=)``, task MD4).

    ``optx.fixed_point`` (`_Uzawa`, its updates mixed by Anderson over `ANDERSON` previous ones, from the multipliers of
    the state: the previous increment's, zero at rest) on the unknown y = L / sqrt(k) (``scales``, the hook's, without
    gradient: a change of variables), so that without friction nor large sliding (an energy, ``symmetric``) the Jacobian
    of F(y) - y is symmetric negative semidefinite (-I on the open pairs, -k^1/2 G (K + G^T k G)^-1 G^T k^1/2 on the
    closed ones): ``optx.ImplicitAdjoint`` solves it by the conjugate gradient (`_PreconditionedCG`, the identity as
    preconditioner and magnitude), and by the BiCGStab wrapper otherwise (friction, large sliding: not symmetric), at
    `MULTIPLIER_FRACTION` times ``tol`` (raising at their limit: the derivatives). The updates stop when the weighted
    change of y (the penetration over h of the closed pairs, the elastic slip over h of the stuck ones) is below
    ``contact_tol``. In a time step (``step`` = (the extents of the kinematics of the pairs, `model.contact._extents`,
    the ratios of `model.contact._stiffened`); None in the statics) the contact forces must also be within
    ``contact_tol`` of the largest one (that of the start or of the update): the change of each in an update below
    ``contact_tol`` times the ratio of its stiffness to the resistance of its nodes, or below the round-off of the
    kinematics of its pair times its stiffness (`POSITION_ROUNDING`; decision
    ``docs/decisions/2026-12-15-contact-small-steps.md``). The BiCGStab of its derivative then has an uneven
    preconditioner (`SPREAD`)."""
    flat, unravel = ravel_pytree(state.multipliers)
    scale, weight = (ravel_pytree(x)[0] for x in jax.lax.stop_gradient(scales(structure, params)))

    def update(y, _):
        """F(y): the scaled multipliers updated at the equilibrium of ``y``, and the Newton steps and the status of
        that one."""
        multipliers, steps, status = image(state._replace(multipliers=unravel(y * scale)))
        return ravel_pytree(multipliers)[0] / scale, (steps, status)

    m = flat.shape[0]
    identity = lx.FunctionLinearOperator(lambda r: r, jax.ShapeDtypeStruct((m,), flat.dtype), tags=_SPD)
    if symmetric:
        linear = _PreconditionedCG(MULTIPLIER_FRACTION * tol, 0.0, 10 * m, identity, identity, limit=_MULTIPLIER_SOLVE
                                   .format("the conjugate gradient", "did not converge within 10 iterations per "
                                           "multiplier"), stops_on_stall=False)
    else:
        uneven = identity
        if step is not None:            # pairs all open in a step: the Jacobian is -I, on which BiCGStab divides 0 by 0
            spread = 1.0 + SPREAD * jax.random.uniform(jax.random.PRNGKey(0), (m,), flat.dtype)
            uneven = lx.FunctionLinearOperator(lambda r: spread * r, jax.ShapeDtypeStruct((m,), flat.dtype), tags=_SPD)
        linear = _PreconditionedBiCGStab(MULTIPLIER_FRACTION * tol, 0.0, 10 * m, uneven, identity,
                                         message=_MULTIPLIER_SOLVE.format("BiCGStab", "{}"))
    tags = frozenset((lx.symmetric_tag, lx.negative_semidefinite_tag)) if symmetric else frozenset()
    force = None
    if step is not None:
        extents, ratios = jax.lax.stop_gradient(step)
        start = jax.lax.stop_gradient(jnp.max(jnp.abs(flat)))
        rounding = POSITION_ROUNDING * jnp.finfo(flat.dtype).eps * scale ** 2 * ravel_pytree(
            _contact._spread(extents, state.multipliers))[0]
        allowed = contact_tol * ravel_pytree(_contact._spread(ratios, state.multipliers))[0]
        force = jax.tree_util.Partial(_force_change, scale, start, rounding, allowed)
    finder = _Uzawa(rtol=0.0, atol=contact_tol, norm=jax.tree_util.Partial(_weighted, weight), memory=ANDERSON,
                    force=force)
    solution = optx.fixed_point(update, finder, flat / scale, None, has_aux=True, max_steps=max_steps, tags=tags,
                                throw=False, adjoint=optx.ImplicitAdjoint(linear_solver=linear))
    status = _first(solution.stats["failure"], _status(solution.result, steps="multipliers"))
    reach = None if step is None else _reach(solution.value, scale, start, rounding, allowed, contact_tol)
    return (state._replace(multipliers=unravel(solution.value * scale)), solution.stats["newton"], status, reach,
            solution.stats["num_steps"])


def _reach(y, scale, start, floor, allowed, contact_tol: float):
    """The bound (float, without gradient) of the contact forces of a time step whose augmented Lagrangian cannot
    settle them to ``contact_tol``, above ``contact_tol`` where it cannot: at the multipliers ``y`` (scaled by
    ``scale``; ``start``, ``floor`` and ``allowed`` those of `_force_change` in `_multiplied`), the largest ratio of
    the round-off ``floor`` of a closed pair to its tolerance ``allowed`` times the largest force, times
    ``contact_tol``: the test may then stop at forces off by ``floor`` over the ratio of the pair (``allowed`` /
    ``contact_tol``), and the next steps start from them (a slender body tied over close feet at a step far below the
    stable one: task T08.9, decision ``docs/decisions/2026-12-15-contact-small-steps.md``). The transient carries the
    largest over its steps and says it once, after them (`_out_of_reach`)."""
    forces = jax.lax.stop_gradient(jnp.abs(y) * scale)
    reference = jnp.maximum(start, jnp.max(forces))
    tiny = jnp.finfo(forces.dtype).tiny
    return jax.lax.stop_gradient(jnp.max(jnp.where(forces > 0.0, floor * contact_tol / jnp.maximum(
        allowed * reference, tiny), 0.0)))


#: Whether the WARNING of `_out_of_reach` was said in the transient analysis that runs (`_arm_out_of_reach` clears
#: it as one begins): its callback runs once per case under ``jax.vmap``, the WARNING once per analysis.
_OUT_OF_REACH = {"said": False}


def _arm_out_of_reach() -> None:
    """Let `_out_of_reach` say its WARNING once in the transient analysis that begins (on the host, before it runs;
    under a ``jax.jit`` of the caller, when it is traced: its later runs say it no more)."""
    _OUT_OF_REACH["said"] = False


def _out_of_reach(bound, contact_tol: float) -> None:
    """The WARNING of a transient analysis whose largest ``bound`` of `_reach` over its steps is above
    ``contact_tol``: one host callback (``jax.debug.callback``, in a ``jax.lax.cond``) after the steps (one per case
    under ``jax.vmap``), said once per analysis (`_OUT_OF_REACH`); none without the CPU platform of JAX, which the
    callback needs."""
    if _devices.cpu() is None:
        return
    _devices.host("the WARNING of the contact forces of a time step out of the reach of contact_tol")
    jax.lax.cond(jnp.any(bound > contact_tol), lambda b: jax.debug.callback(_said_out_of_reach, b, contact_tol),
                 lambda b: None, bound)


def _said_out_of_reach(bound, contact_tol: float) -> None:
    """The host side of `_out_of_reach`: its WARNING where the ``bound`` is above ``contact_tol``, once per analysis."""
    if float(np.max(np.asarray(bound))) <= contact_tol or _OUT_OF_REACH["said"]:
        return
    _OUT_OF_REACH["said"] = True
    _log.warning("transient_analysis: the contact forces of method 'augmented' of a time step cannot be settled to "
                 "contact_tol=%g of the largest one: the round-off of the positions of their pairs, over the rate at "
                 "which an update settles them, is above it (a slender body tied over close feet, a step far below "
                 "the stable one), and their error may grow from step to step beyond it (said once per analysis): "
                 "take method='lagrange', or larger steps", contact_tol)


class _Layout(NamedTuple):
    """The fixed sparse pattern of the bordered system of the Lagrange multipliers (`_exact`), built once on the host
    for a structure (`_layout`), N = n + 2 L unknowns: the free dofs u_f [n], the local kinematics w [L] and the scaled
    multipliers y [L] of the rows of the pairs (`model.contact._Rows`). Its CSC structure ``csc`` [N, N]: in each
    column of K (j < n) the entries of K, then those of the other blocks below them (rows >= n), so that the entry e of
    K, in column j, is at e + ``shift[j]``; the other entries at ``positions`` (host), rows ``rows`` and columns
    ``columns``, in the order of the blocks: -G^T s (u_f, y) and -s G (w, u_f), ``entries`` each; s (w, w), L; C_w (the
    rows of the complementarity, w) and C_y (y), ``blocks`` each, per pair its m x m entries. G: ``entry_row`` and
    ``entry_dof`` [entries], the local row and the free dof of each entry; computed by pullbacks of the kinematics on
    sets of rows that share no node (`_coloured`): ``probe_of_row`` [L] the set of each row, ``probe_dofs`` [probes, E]
    the free dofs read in each set, ``entry_probe`` and ``entry_slot`` [entries] where each entry is read.
    ``block_row`` and ``block_column`` [blocks]: the local rows of the entries of the diagonal blocks of the pairs.
    ``component`` [L]: the component of each row in its pair; ``exact`` [L]: whether it is a row of a contact of
    method ``"lagrange"``; ``width``: the most rows of a pair."""

    csc: _CSCStructure
    shift: np.ndarray
    positions: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    entry_row: np.ndarray
    entry_dof: np.ndarray
    probe_of_row: np.ndarray
    probe_dofs: np.ndarray
    entry_probe: np.ndarray
    entry_slot: np.ndarray
    block_row: np.ndarray
    block_column: np.ndarray
    component: np.ndarray
    exact: np.ndarray
    width: int


def _coloured(support: np.ndarray) -> np.ndarray:
    """A colour [p] per pair such that two pairs of one colour share no node, ``support`` [p, K] the nodes of each (-1
    for none): greedy, in the order of the pairs (host). With linear relations, the free dofs that they reach in
    place of the nodes (`_support_dofs`)."""
    n_pairs = support.shape[0]
    pair, column = np.nonzero(support >= 0)
    incidence = csr_matrix((np.ones(pair.size), (pair, support[pair, column])),
                           shape=(n_pairs, int(support.max()) + 1))
    conflicts = (incidence @ incidence.T).tocsr()
    colour = np.full(n_pairs, -1, dtype=np.int64)
    for i in range(n_pairs):
        taken = colour[conflicts.indices[conflicts.indptr[i]:conflicts.indptr[i + 1]]]
        free = np.ones(taken.size + 2, dtype=bool)
        free[taken[(taken >= 0) & (taken < free.size)]] = False
        colour[i] = int(np.argmax(free))
    return colour


def _layout(structure: Structure, pattern: SparsePattern, bordered) -> _Layout:
    """The `_Layout` of the bordered system of ``structure`` (host), cached on the ``pattern`` of K (one per
    structure: its dof numbering and its contact pairs)."""
    dofmap = structure.dofmap
    rows = bordered.rows(structure)
    key = ("lagrange", dofmap, structure.topology.contacts)
    return pattern.csc.derived(key, lambda csc: _built_layout(csc, dofmap, rows))


def _built_layout(csc: _CSCStructure, dofmap, rows) -> _Layout:
    """`_layout` once: from the CSC structure of K, the dof numbering and the `model.contact._Rows`."""
    n, d = csc.n, dofmap.dofs_per_node
    L = rows.pair.size
    N = n + 2 * L
    # the entries of G: per row, the free dofs of the nodes of its pair (with linear relations, those they reach)
    nodes = rows.support[rows.pair]                                                      # [L, K]
    if dofmap._relations is None:
        dofs = d * np.maximum(nodes, 0)[..., None] + np.arange(d)
        free = np.where(nodes[..., None] >= 0, dofmap.index[dofs], -1)                    # [L, K, d]
        entry_row, a, c = np.nonzero(free >= 0)
        entry_dof = free[entry_row, a, c]
        colour = _coloured(rows.support)
    else:                                   # two pairs of a colour share no free dof (a master of slaves of both)
        pair, dof = _support_dofs(dofmap, rows.support)                 # sorted by pair
        per_pair = np.bincount(pair, minlength=rows.support.shape[0])
        start = np.concatenate([[0], np.cumsum(per_pair)])
        count = per_pair[rows.pair]                                     # the entries of each row
        entry_row = np.repeat(np.arange(L), count)
        offset = np.arange(entry_row.size) - np.repeat(np.cumsum(count) - count, count)
        entry_dof = dof[start[rows.pair[entry_row]] + offset]
        reached = np.full((rows.support.shape[0], max(int(per_pair.max(initial=0)), 1)), -1, dtype=np.int64)
        reached[pair, np.arange(pair.size) - start[pair]] = dof
        colour = _coloured(reached)
    # its probes: the rows of one component of the pairs of one colour
    width = int(rows.component.max()) + 1
    probe_of_row = colour[rows.pair] * width + rows.component
    probes = int(probe_of_row.max()) + 1
    entry_probe = probe_of_row[entry_row]
    order = np.argsort(entry_probe, kind="stable")
    counts = np.bincount(entry_probe, minlength=probes)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    entry_slot = np.empty_like(entry_row)
    entry_slot[order] = np.arange(order.size) - first[entry_probe[order]]
    probe_dofs = np.zeros((probes, max(int(counts.max()), 1)), dtype=np.int64)
    probe_dofs[entry_probe, entry_slot] = entry_dof
    # the diagonal blocks of the pairs: per row of the complementarity, the rows of its pair
    starts = np.flatnonzero(rows.component == 0)                     # the first row of each pair
    repeat = np.diff(np.append(starts, L))[rows.pair]                  # the rows of the pair of each row
    block_row = np.repeat(np.arange(L), repeat)
    block_column = starts[rows.pair[block_row]] + (np.arange(block_row.size) - np.repeat(np.cumsum(repeat) - repeat,
                                                                                         repeat))
    # the coordinates of the other blocks, and the bordered CSC structure
    w, y = n, n + L
    local = np.arange(L)
    extra_rows = np.concatenate([entry_dof, w + entry_row, w + local, y + block_row, y + block_row])
    extra_columns = np.concatenate([y + entry_row, entry_dof, w + local, w + block_column, y + block_column])
    of_K = np.zeros(N, dtype=np.int64)
    of_K[:n] = np.diff(csc.indptr)
    indptr = np.concatenate([[0], np.cumsum(of_K + np.bincount(extra_columns, minlength=N))])
    order = np.lexsort((extra_rows, extra_columns))
    sorted_columns = extra_columns[order]
    rank = np.arange(order.size) - np.searchsorted(sorted_columns, sorted_columns)
    positions = np.empty(order.size, dtype=np.int64)
    positions[order] = indptr[sorted_columns] + of_K[sorted_columns] + rank
    shift = indptr[:n] - csc.indptr[:n]
    indices = np.empty(indptr[-1], dtype=np.int64)
    indices[np.arange(csc.nnz) + shift[csc.column_of_entries()]] = csc.indices
    indices[positions] = extra_rows
    return _Layout(_CSCStructure(N, indptr, indices), shift, positions, extra_rows, extra_columns, entry_row,
                   entry_dof, probe_of_row, probe_dofs, entry_probe, entry_slot, block_row, block_column,
                   rows.component, rows.exact, width)


def _entries(pullback, layout: _Layout):
    """The entries of G [entries] (`_Layout`), the Jacobian of the local kinematics in the free dofs, from its
    ``pullback`` (G^T on the rows [L], a tuple): one pullback per set of rows of one component of pairs that share no
    node, each free dof of its nodes then holding the entry of the one row that reaches it (``jax.lax.map``: the
    pullbacks one at a time, each read at its dofs)."""
    probe_of_row = jnp.asarray(layout.probe_of_row)
    probe_dofs = jnp.asarray(layout.probe_dofs)

    def read(q):
        return pullback(jnp.where(probe_of_row == q, 1.0, 0.0))[0][probe_dofs[q]]

    values = jax.lax.map(read, jnp.arange(layout.probe_dofs.shape[0]))
    return values[layout.entry_probe, layout.entry_slot]


def _bordered_matrix(layout: _Layout, K, G, scale, linear) -> SparseMatrix:
    """The bordered matrix [[K, 0, -G^T s], [-s G, s, 0], [0, C_w, C_y]] (`_Layout`) of the system F of `_exact` at a
    point: K and the entries G of the kinematics given, s the scale of the rows [L], and the diagonal blocks of the
    pairs C_w and C_y, the derivatives of the complementarity functions in w and y, read from ``linear`` (x -> J x, J
    the Jacobian of F there: its Newton step, or the map that `jax.lax.custom_root` gives its tangent solve) by 2 m
    probes, m the most rows of a pair (``width``): w, then y, set to 1 on the rows of one component of every pair (the
    blocks are those of the pairs). The same function for the Newton steps and for the derivative."""
    n = K.n
    L = layout.component.size
    zeros_u, zeros_l = jnp.zeros(n), jnp.zeros(L)
    on_w, on_y = [], []
    for j in range(layout.width):
        mask = jnp.asarray(layout.component == j, dtype=jnp.float64)
        on_w.append(linear(jnp.concatenate([zeros_u, mask, zeros_l]))[n + L:])
        on_y.append(linear(jnp.concatenate([zeros_u, zeros_l, mask]))[n + L:])
    column = layout.component[layout.block_column]
    C_w = jnp.stack(on_w)[column, layout.block_row]
    C_y = jnp.stack(on_y)[column, layout.block_row]
    sG = scale[layout.entry_row] * G
    extra = jnp.concatenate([-sG, -sG, scale, C_w, C_y])
    nnz = layout.csc.nnz
    at_K = jnp.arange(K.nnz, dtype=jnp.int32) + jnp.asarray(layout.shift, dtype=jnp.int32)[K.pattern.cols]
    positions = jnp.asarray(layout.positions, dtype=jnp.int32)
    values = jnp.zeros(extra.shape[:-1] + (nnz,), extra.dtype).at[..., at_K].set(K.values).at[..., positions] \
        .set(extra)
    rows = jnp.zeros(nnz, jnp.int32).at[at_K].set(K.pattern.rows).at[positions].set(jnp.asarray(layout.rows,
                                                                                             dtype=jnp.int32))
    columns = jnp.zeros(nnz, jnp.int32).at[at_K].set(K.pattern.cols).at[positions].set(
        jnp.asarray(layout.columns, dtype=jnp.int32))
    return SparseMatrix(values, SparsePattern(rows, columns, layout.csc))


class _ExactStep(NamedTuple):
    """What `_exact` takes of a time step (`_balanced` with its affine term): the ``inertia`` A and the ``stiffness``
    K of the structure [n_free, n_free] (B = K + A is the matrix of the step), ``absolute`` (|K| + |A| on their
    pattern), the ``resistances`` of the pairs (`model.contact._resistances`, per contact [p] or None) and the
    ``extents`` of their gaps (`model.contact._extents`, per contact [p]): all without gradient."""

    inertia: SparseMatrix
    stiffness: SparseMatrix
    absolute: SparseMatrix
    resistances: tuple
    extents: tuple


def _exact(structure: Structure, params, K, b, lifted, previous, state, *, hook, tol: float, max_steps: int,
           backend, step: _ExactStep | None = None) -> tuple:
    """The equilibrium of an increment with Lagrange multipliers (decision ``docs/decisions/2026-11-24-contact.md``,
    "The solvers", and ``2026-11-25-lagrange-multipliers.md``): ``(u_f, steps, state, status)``, the free
    displacements, the steps of the semi-smooth Newton, the contact ``state`` (a `model.contact._Lagrange`) with the
    multipliers of its solution, and the status (`_FAILURES`: ``"exact not finite"`` and ``"exact steps"`` of
    `_semismooth`, then ``"held"``, a row held by the displacements whose law gives it a force there), raising none of
    them (the factorization of the host raises on a singular bordered matrix).

    The unknowns x = (u_f [n], w [L], y [L]) are the free dofs, the local kinematics of the pairs (their gaps and,
    with friction, their slips: ``hook.bordered.local``, w0 + G u_f, affine in u_f) and their multipliers over the
    scale s of their rows (``bordered.scale``: lam = s y, without gradient: a change of variables), and the
    equations, all forces,

        F(x) = (K u_f + b - G^T lam,  s (w - w0 - G u_f),  C(w, lam))

    C the complementarity functions of the pairs (``bordered.closure``, block diagonal: per pair its gap and normal
    force, its slip and tangential force). Their root, from the previous increment (its u_f and multipliers, w its
    kinematics there), is found by `_semismooth`, each step on the bordered matrix of `_bordered_matrix`, factorized
    on the host by the ``backend``; and differentiated by ``jax.lax.custom_root``, whose tangent solve factorizes the
    same matrix (K and G not stopped: the second derivatives see them). G is computed once by the pullbacks of the
    kinematics (`_entries`); the contact forces of the residual are its pullback (G^T lam).

    The Newton stops when every equation is below ``tol`` times the largest force of the iterate: of the loads, of the
    internal forces K u_f and of the contact forces. In a time step (``step``, `_ExactStep`; decision
    ``docs/decisions/2026-12-15-contact-small-steps.md``) K is K + A and b holds -A u^ (u^ the prediction, the start
    ``previous``): K u_f and b are then the inertia of the displacements since the start of the analysis, which grows
    as 1 / dt^2 and let a body pass through its master (no step at all). The forces of a step are then those that
    balance: of the loads b + A u^, of the internal forces K u_f, of the inertia of the step A (u_f - u^) and of the
    contact; the test no less than the round-off of the terms of the residual (`POSITION_ROUNDING` epsilons times |K +
    A| |u_f| + |b|; on the rows of the kinematics of the pairs k times the extent of their kinematics, on those of
    their complementarity the smaller of k and their resistance times it: not k alone, whose declared value then
    changed the reported forces); and the rows of the pairs,
    k g where a pair is closed, weighed by the resistance of the pairs over k (a gap off by g is a force off by about
    the resistance times g), at most 1 / `model.contact.STEP_LAGRANGE`: k is raised to that fraction of the resistance
    by `_balanced` (`model.contact._stiffened`)."""
    bordered = hook.bordered
    dofmap = structure.dofmap
    n = dofmap.n_free
    layout = _layout(structure, K.pattern, bordered)
    L = layout.component.size
    scale = jax.lax.stop_gradient(bordered.scale(structure, params))

    def kinematics(u_f):
        return bordered.local(structure, params, dofmap.expand(u_f) + lifted, state)

    w0, pullback = jax.vjp(kinematics, previous)            # affine in u_f: its pullback is G^T anywhere
    G = _entries(pullback, layout)
    size = jnp.abs(jax.lax.stop_gradient(G))
    moved = (jax.ops.segment_max(size, jnp.asarray(layout.entry_row), num_segments=L) > UNMOVED * jnp.max(size)) | \
        ~jnp.asarray(layout.exact)                  # the rows of a penalty contact: lam the law's, determined

    def split(x):
        return x[:n], x[n:n + L], scale * x[n + L:]

    def F(x, at=None):
        """The system at x; with ``at`` (an iterate), its trial: the pairs closed at ``at`` taken stuck."""
        u_f, w, lam = split(x)
        closure = bordered.closure(structure, params, w, lam, None if at is None else split(at)[1:])
        return jnp.concatenate([K @ u_f + b - pullback(lam)[0], scale * (w - kinematics(u_f)),
                                jnp.where(moved, closure, lam)])

    K_sg, b_sg = jax.lax.stop_gradient((K, b))

    if step is None:
        def forces(x):
            """The largest force of the iterate x: of the loads, of the internal forces K u_f, of the contact forces."""
            u_f, _, lam = split(x)
            return _positive(jnp.maximum(jnp.max(jnp.abs(b_sg)), jnp.maximum(jnp.max(jnp.abs(K_sg @ u_f)),
                                                                              jnp.max(jnp.abs(pullback(lam)[0])))))
    else:                           # a time step: its forces, the round-off of its terms, the rows of the pairs weighed
        def rowed(pieces):
            """The rows [L] of per contact [p] (zero for None), the same on the rows of its pair."""
            d = dofmap.dofs_per_node
            return _contact._rowed(structure, [
                (jnp.zeros(p.slave.size) if a is None else a, None if p.friction is None else
                 jnp.zeros((p.slave.size, d)) if a is None else jnp.broadcast_to(a[:, None], (a.size, d)))
                for p, a in zip(structure.topology.contacts, pieces)])

        resistance = rowed(step.resistances)
        weight = jnp.maximum(1.0, resistance / scale)
        loads = b_sg + step.inertia @ previous
        rounding = POSITION_ROUNDING * jnp.finfo(b.dtype).eps
        extents = rowed(step.extents)
        # the round-off of the kinematics of a pair: k times it in its rows s (w - w0 - G u_f), which k scales; in its
        # complementarity, whose k w is the force that the pair reports, a force of the smaller of k and its
        # resistance (a declared k far above the resistance read the round-off of a gap there as a large force, and
        # took steps with no Newton step: the review of task T08.9)
        kinematic = scale * extents
        closing = jnp.where(resistance > 0.0, jnp.minimum(scale, resistance), scale) * extents

        def largest(x):
            """(the largest force of a step at the iterate x, the round-off of its equations [n + 2 L]: of the
            equilibrium, then of the kinematics and of the complementarity of the pairs, times their weight)."""
            u_f, _, lam = split(x)
            terms = (loads, step.stiffness @ u_f, step.inertia @ (u_f - previous), pullback(lam)[0])
            found = functools_reduce(jnp.maximum, [jnp.max(jnp.abs(t)) for t in terms])
            return _positive(found), rounding * jnp.concatenate([
                step.absolute @ jnp.abs(u_f) + jnp.abs(b_sg), weight * (kinematic + jnp.abs(lam)),
                weight * (closing + jnp.abs(lam))])

        def forces(x):
            """The test of a step at the iterate x, one scale per equation."""
            found, floor = largest(x)
            allowed = jnp.maximum(found, floor / tol)
            return jnp.concatenate([allowed[:n], allowed[n:n + L] / weight, allowed[n + L:] / weight])

    def tangent_solve(linear, rhs):
        return factorize(_bordered_matrix(layout, K, G, scale, linear), backend).solve(rhs)

    friction = any(p.friction is not None for p in structure.topology.contacts)
    matrix = partial(_bordered_matrix, layout, K_sg, jax.lax.stop_gradient(G), scale)

    def newton(fn, x, r):
        """J^-1 r, J the bordered matrix of the linearization of ``fn`` at x, factorized by the backend."""
        return factorize(matrix(jax.linearize(fn, x)[1]), backend).solve(r)

    solve = partial(_semismooth, solve=newton, forces=forces, tol=tol, max_steps=max_steps,
                    trial=F if friction else None)
    start = jnp.concatenate([previous, w0, bordered.start(structure, state) / scale])
    x, (steps, status) = jax.lax.custom_root(F, start, solve, tangent_solve, has_aux=True)
    u_f, w, lam = split(x)
    # a row held by the displacements has no multiplier: its law must give it no force at the solution
    held = jnp.where(moved, 0.0, jnp.abs(bordered.closure(structure, params, w, lam)))
    if step is None:
        status = _first(status, _flagged(jnp.max(held) > tol * forces(jax.lax.stop_gradient(x)), "held"))
    else:
        found, floor = largest(jax.lax.stop_gradient(x))
        status = _first(status, _flagged(jnp.any(held * weight > jnp.maximum(tol * found, floor[n + L:])), "held"))
    return u_f, steps, bordered.held(structure, state, lam), status


def _semismooth(f, start, *, solve, forces, tol: float, max_steps: int, trial=None) -> tuple:
    """The root of the system ``f`` of `_exact` from ``start``, and (the number of its steps, its status): a
    semi-smooth Newton, each step the solution of the linearization J of f at the iterate, ``solve(fn, x, r) -> J^-1
    r`` for the function ``fn`` (f, or the trial) at x (the bordered matrix factorized by the backend of `_exact`); its
    first `WHOLE_STEPS` steps whole (those whose residual is finite), then halved until the merit |f|^2 decreases by
    `SLOPE` times twice the fraction taken (the rejected trials counted as steps). It stops when the largest component
    of f is below ``tol`` times the largest force of the iterate (``forces``: a number, or one scale per equation), at
    the start already; its status (`_FAILURES`) is ``"exact not finite"`` where it ends on equations that are not
    finite, ``"exact steps"`` beyond ``max_steps`` steps (the analysis raises them: `_EXACT_NOT_FINITE`,
    `_EXACT_STEPS`).

    With ``trial`` (friction: ``trial(x, at)`` the system whose pairs closed at the iterate ``at`` are stuck, affine in
    x), the Newton starts from its predictor, unless the start is converged: the root of the trial, its closed pairs
    those of the start, then those of that root (`TRIAL_PASSES` linear solves, counted as steps; at the start of an
    increment, a pair that slid lies on the rim of its disc, and the Newton steps from there cycled between sliding
    forward and back where the slip reverses)."""

    def converged(x, r):
        largest, scale = jnp.max(jnp.abs(r)), forces(x)
        if jnp.ndim(scale):                          # one per equation (the bordered system of `_exact`)
            return jnp.all(jnp.abs(r) <= tol * scale)
        return largest <= tol * scale

    def predicted(x):
        """The root of the trial from x, its closed pairs chosen at x, then at the previous root."""
        chosen = x
        for _ in range(TRIAL_PASSES):
            stuck = partial(trial, at=chosen)
            chosen = x - solve(stuck, x, stuck(x))
        return chosen, jnp.array(TRIAL_PASSES)

    def step(carry):
        x, r, steps, newtons, _ = carry
        d = -solve(f, x, r)
        merit = jnp.sum(r * r)
        whole = newtons < WHOLE_STEPS

        def rejected(attempt):
            fraction, _, r_t, tries = attempt
            accepted = jnp.all(jnp.isfinite(r_t)) & (whole | (jnp.sum(r_t * r_t) <= (1.0 - 2.0 * SLOPE * fraction)
                                                              * merit))
            return ~accepted & (steps + 1 + tries < max_steps)

        def halved(attempt):
            fraction, _, _, tries = attempt
            fraction = 0.5 * fraction
            x_t = x + fraction * d
            return fraction, x_t, f(x_t), tries + 1

        x_t = x + d
        _, x_t, r_t, tries = jax.lax.while_loop(rejected, halved, (jnp.array(1.0), x_t, f(x_t), jnp.array(0)))
        return x_t, r_t, steps + 1 + tries, newtons + 1, converged(x_t, r_t)

    r = f(start)
    done = converged(start, r)
    steps = jnp.array(0)
    if trial is not None:
        start, steps = jax.lax.cond(done, lambda x: (x, steps), predicted, start)
        r = f(start)
        done = converged(start, r)
    carry = (start, r, steps, jnp.array(0), done)
    x, r, steps, _, done = jax.lax.while_loop(lambda c: ~c[4] & (c[2] < max_steps), step, carry)
    status = _first(_flagged(~jnp.all(jnp.isfinite(r)), "exact not finite"), _flagged(~done, "exact steps"))
    return x, (steps, status)


def _failure(name: str) -> int:
    """The status of the failure ``name`` (an index of `_FAILURES`)."""
    return _FAILURES.index(name)


def _flagged(failed, name: str):
    """The status (int32) of the failure ``name`` where ``failed``, 0 elsewhere."""
    return jnp.where(failed, _failure(name), 0).astype(jnp.int32)


def _first(status, other):
    """The first failure of two statuses (int32): ``status``, else ``other`` where ``status`` is 0."""
    return jnp.where(status != 0, status, other).astype(jnp.int32)


def _status(result, symmetric: bool | None = None, steps: str = "Newton", exact: bool = False,
            factorized: bool = False):
    """The status (`_FAILURES`, int32) of the ``result`` of a solve of an equilibrium (``optx.RESULTS``, a linear one
    promoted): ``steps`` when its steps ran out (``nonlinear_max_steps_reached``: the Newton steps, or
    ``"multipliers"``, the updates of the augmented Lagrangian); the failures of the CG wrapper (``symmetric`` True: at
    its limit) and of the BiCGStab wrapper (False: at its limit, broken down, not finite, above its residual check),
    which a linear solve returns and a root find passes on (the wrappers with ``throw`` False); with ``exact``
    (Woodbury's exact solve, `_ContactSolve`), its own: a result not finite and a residual above its check; with
    ``factorized`` (the exact solve by the factorization of K, `_FactorizedSolve`), ``"not finite"`` and
    ``"factorization residual"``; every other failure its own, with the message of optimistix or lineax (which
    ``result.error_if`` raised)."""
    R = optx.RESULTS
    named = {"nonlinear_max_steps_reached": steps}
    if symmetric is True:
        named["max_steps_reached"] = "conjugate gradient"
    elif symmetric is False:
        named.update(max_steps_reached="BiCGStab limit", breakdown="BiCGStab breakdown",
                     nonfinite_input="BiCGStab not finite", stagnation="BiCGStab residual")
    if exact:
        named.update(nonfinite_input="contact solve not finite", stagnation="contact solve residual")
    if factorized:
        named.update(nonfinite_input="not finite", stagnation="factorization residual")
    status = jnp.where(result == R.successful, 0, _failure("solver"))
    for name in _SOLVER:
        status = jnp.where(result == getattr(R, name), _failure(named.get(name, name)), status)
    return status.astype(jnp.int32)


def _messages(max_steps: int, contact_tol: float, paired: bool, spun: bool = False) -> tuple:
    """The messages of `_FAILURES`, those that `static_analysis` raises at its settings (``paired``: friction or large
    sliding, whose Newton steps the message says more of; ``spun``: a spin, whose critical speed the messages of the
    conjugate gradient and of the Newton steps name, `_SPUN`)."""
    R = optx.RESULTS
    more = ("; with friction or large sliding, the damped Newton may need more steps (raise max_steps, its trials "
            "counted) or smaller increments (a load path)") if paired else ""
    more += _SPUN if spun else ""
    messages = {"successful": "", "not finite": _NOT_FINITE, "conjugate gradient": _CG_LIMIT + (_SPUN if spun else ""),
                **{f"BiCGStab {name}": _BICGSTAB.format(text) for name, text in _BICGSTAB_FAILURES.items()},
                "Newton": f"static_analysis: no equilibrium within max_steps={max_steps} Newton steps; an "
                          f"ill-conditioned model (slender, very fine) can stay above tol by round-off: raise "
                          f"tol{more}",
                "multipliers": _MULTIPLIERS.format(contact_tol, max_steps),
                "exact steps": _EXACT_STEPS.format(max_steps), "exact not finite": _EXACT_NOT_FINITE, "held": _HELD,
                "contact solve not finite": _CONTACT_SOLVE["not finite"],
                "contact solve residual": _CONTACT_SOLVE["residual"],
                "factorization residual": _FACTORIZED["residual"],
                "solver": "static_analysis: a solver of the equilibrium failed (a status of optimistix that dyna_jax "
                          "does not know)",
                **{name: R[getattr(R, name)] for name in _SOLVER}}
    return tuple(messages[name] for name in _FAILURES)


def _residual(u_f, args, hook, trial=None):
    """R(u_f) = K u_f + b, minus the contact forces of the ``hook`` on the free dofs (given the state of ``args``); with
    ``trial`` (nodal displacements), its trial forces, their closed pairs those of ``trial`` (the predictor)."""
    structure, params, K, b, lifted, state = args
    R = K @ u_f + b
    if hook is not None:
        u = structure.dofmap.expand(u_f) + lifted
        forces = hook.forces(structure, params, u, state) if trial is None else \
            hook.trial(structure, params, u, state, trial)
        R = R - structure.dofmap._project(forces)
    return R


def _scaled_residual(y, args):
    """The residual in the scaled variables: R(u_ref y) / f_ref."""
    args, hook, u_ref, f_ref = args
    return _residual(u_ref * y, args, hook) / f_ref


def _exact_solves(structure: Structure, hook, inverse: bool) -> bool:
    """Whether every linear solve of an equilibrium is the exact solve of `_FactorizedSolve`: its preconditioner the
    inverse of K to round-off (``inverse``, from `_preconditioner`: the factorization), no contact (``hook`` None) and
    every law linear in small strains (``structure.topology.linear``), so that the Jacobian is K itself. The guard on
    the laws is for the laws to come: today the residual is K u + b whatever the law (`_residual`)."""
    return bool(inverse) and hook is None and all(structure.topology.linear)


def _preconditioner(kind: str, K, backend, levels=None) -> tuple:
    """``(r -> P r, inverse)`` with P close to K^-1 (K on ``stop_gradient`` values): its factorization, its inverse
    diagonal, or the V-cycle of the multigrid of ``levels`` (`_hierarchy`); ``inverse`` (static) True for the
    factorization, P = K^-1 to round-off: the equilibria without contact whose laws are all linear solve exactly by it
    (`_FactorizedSolve`), the others precondition their Krylov solves. K is that of a held structure, symmetric
    positive definite (a structure that is not held is refused as singular), with friction too: factorized with the
    hint ``definite`` (`linalg.factorization._factorize`)."""
    if kind == "factorization":
        return _factorize(K, backend, definite=True).solve, True
    diagonal = K.diagonal()
    diagonal = eqx.error_if(diagonal, ~jnp.all(diagonal > 0),
                            "static_analysis: K has a diagonal entry that is not a positive number (values not "
                            "finite, or a dof without stiffness: E = 0 in all its cells): K is not positive definite")
    if kind == "multigrid":
        K = K.with_values(jnp.where(jnp.all(diagonal > 0), K.values, jnp.nan))    # after the check of the diagonal
        values = _multigrid.built(levels, K, _NOT_HELD.format("static_analysis"))
        return partial(_multigrid.cycle, levels, values, K), False
    inverse = 1.0 / diagonal
    return (lambda r: inverse * r), False


def _contact_dofs(structure: Structure) -> np.ndarray:
    """The free dofs [m] of the nodes on which the contact forces depend (host, sorted): the nodes of the pairs (the
    slave node or the nodes of its points, and the nodes of its master facet) in small sliding, the slave nodes and the
    master surface in large sliding; with linear relations, the free dofs that their dofs reach (the masters of a
    slave)."""
    dofmap, d = structure.dofmap, structure.dofmap.dofs_per_node
    nodes = []
    for p in structure.topology.contacts:
        if p.sliding == "large":
            slave = p.slave if p.points is None else p.carriers[0]
            nodes += [np.ravel(slave), np.ravel(p.surface)]
        else:
            nodes.append(p.support[p.support >= 0])
    nodes = np.unique(np.concatenate(nodes))
    return dofmap._reached((d * nodes[:, None] + np.arange(d)).ravel())         # with relations, their masters


class _ContactDofs(NamedTuple):
    """The exact solves on the contact dofs of an equilibrium (`_balanced`, `_ContactSolve`): ``dofs`` the free contact
    dofs E [m] (host, `_contact_dofs`), ``columns`` Z = B^-1 E [n_free, m] for Woodbury's (B = K, or K + A in an
    implicit step), None for the block Jacobi."""

    dofs: np.ndarray
    columns: Any = None


def _contact_path(structure: Structure, kind: str) -> tuple:
    """``(path, words)``: how the linear solves of an equilibrium with contact take its contact dofs, on the
    preconditioner ``kind``: ``"woodbury"`` (``"factorization"``: Woodbury's exact solve), ``"block"`` (``"jacobi"``:
    the block Jacobi), or None (the multigrid, the Lagrange multipliers, no free contact dof, beyond `WOODBURY_DOFS`,
    `WOODBURY_PROBES` or `WOODBURY_BYTES`: the solves of the preconditioner alone); ``words`` the end of the INFO
    messages, ", linear solves: ..." ("" without contact, with the multigrid or the Lagrange multipliers)."""
    contacts = structure.topology.contacts
    if not contacts or any(p.method == "lagrange" for p in contacts) or kind not in ("factorization", "jacobi"):
        return None, ""
    krylov = "the conjugate gradient" if _contact._hook(structure).energy is not None else "BiCGStab"
    alone = f", linear solves: {krylov} preconditioned by {kind} alone"
    m = _contact_dofs(structure).size
    if m == 0:
        return None, alone + " (no free contact dof)"
    if m > WOODBURY_DOFS:
        return None, alone + f" ({m} contact dofs > WOODBURY_DOFS = {WOODBURY_DOFS})"
    probing = _probing(structure, _contact_dofs(structure))
    probes = m if probing is None else int(probing[0].max()) + 1
    if probes > WOODBURY_PROBES:
        what = f"{m} contact dofs probed one by one in large sliding" if probing is None else \
            f"{probes} colours of the probes of {m} contact dofs"
        return None, alone + f" ({what} > WOODBURY_PROBES = {WOODBURY_PROBES})"
    if kind == "jacobi":
        return "block", f", linear solves: {krylov} preconditioned by block Jacobi ({m} contact dofs)"
    size = 8 * structure.dofmap.n_free * m
    if size > WOODBURY_BYTES:
        return None, alone + (f" (Woodbury's columns of {m} contact dofs: {size / 2**20:.0f} MiB > WOODBURY_BYTES = "
                              f"{WOODBURY_BYTES / 2**20:.0f} MiB)")
    return "woodbury", f", linear solves: Woodbury on {m} contact dofs (exact)"


def _contact_columns(structure: Structure, kind: str, solve) -> _ContactDofs | None:
    """The `_ContactDofs` of the equilibria of `static_analysis` on the preconditioner ``kind`` (`_contact_path`):
    for Woodbury's, Z = ``solve``(E) (the factorization of K, one host call for the m columns), without gradient."""
    path, _ = _contact_path(structure, kind)
    if path is None:
        return None
    E = _contact_dofs(structure)
    if path == "block":
        return _ContactDofs(E)
    units = jnp.zeros((structure.dofmap.n_free, E.size)).at[E, np.arange(E.size)].set(1.0)
    return _ContactDofs(E, jax.lax.stop_gradient(solve(units)))


def _probing(structure: Structure, dofs: np.ndarray) -> tuple | None:
    """How `_ContactSolve` probes the tangent H of the contact on the contact dofs ``dofs`` [m] (host): ``(colour [m],
    rows [k], columns [k])``, the entries (rows, columns) of H that the pairs can fill (two contact dofs of the support
    of one pair, `model.contact._Pairs.support`: the forces of a pair depend on its support alone and act on it alone),
    and a colour per contact dof such that two dofs of one colour fill no row in common (a distance-2 colouring of that
    pattern, greedy in the order of the dofs, as `_coloured`), so that one product of the operator per colour gives
    every column of its colour; None in large sliding (the pairs change facets: every contact dof probed alone)."""
    contacts = structure.topology.contacts
    if any(p.sliding == "large" for p in contacts):
        return None
    dofmap, d, m = structure.dofmap, structure.dofmap.dofs_per_node, dofs.size
    where = np.full(dofmap.n_free, -1)
    where[dofs] = np.arange(m)
    pairs, entries, first = [], [], 0
    for p in contacts:
        support = p.support                                               # [P, K] nodes, -1 for none
        if dofmap._relations is None:
            free = dofmap.index[(d * np.where(support >= 0, support, 0))[..., None] + np.arange(d)]
            position = np.where((support[..., None] >= 0) & (free >= 0), where[np.maximum(free, 0)], -1)
            position = position.reshape(support.shape[0], -1)
            pair, column = np.nonzero(position >= 0)
            pairs.append(first + pair)
            entries.append(position[pair, column])
        else:                                                             # the free dofs reached through T
            pair, column = _support_dofs(dofmap, support)
            kept = where[column] >= 0
            pairs.append(first + pair[kept])
            entries.append(where[column[kept]])
        first += support.shape[0]
    pairs, entries = np.concatenate(pairs), np.concatenate(entries)
    incidence = csr_matrix((np.ones(pairs.size), (pairs, entries)), shape=(first, m))
    filled = (incidence.T @ incidence).tocsr()                            # H[r, j] may be non-zero
    conflicts = (filled @ filled).tocsr()                                 # columns that fill a row in common
    colour = np.full(m, -1, dtype=np.int64)
    for j in range(m):
        taken = colour[conflicts.indices[conflicts.indptr[j]:conflicts.indptr[j + 1]]]
        free = np.ones(taken.size + 2, dtype=bool)
        free[taken[(taken >= 0) & (taken < free.size)]] = False
        colour[j] = int(np.argmax(free))
    rows, columns = filled.nonzero()
    return colour, rows, columns


def _support_dofs(dofmap, support: np.ndarray) -> tuple:
    """``(pair, dof)``: the free dofs that the nodes of the support of each pair reach (``support`` [P, K] nodes, -1
    for none), through the linear relations (`assembly.DofMap._transform`): one entry per (pair, free dof), sorted by
    pair then dof (host)."""
    d = dofmap.dofs_per_node
    pair, column = np.nonzero(support >= 0)
    dofs = (d * support[pair, column])[:, None] + np.arange(d)               # [entries, d]
    incidence = csr_matrix((np.ones(dofs.size), (np.repeat(pair, d), dofs.ravel())),
                              shape=(support.shape[0], dofmap.n_dofs))
    reached = (incidence @ abs(dofmap._transform())).tocsr()
    reached.sum_duplicates()
    reached.sort_indices()
    return np.repeat(np.arange(reached.shape[0]), np.diff(reached.indptr)), reached.indices.astype(np.int64)


def _block_of(A: SparseMatrix, dofs: np.ndarray):
    """The block A_EE [m, m] of the sparse matrix ``A`` on the rows and columns ``dofs`` (its entries on the pattern,
    gathered by positions found once on the host for the pattern and the dofs; zero where the pattern has none)."""
    def positions(csc):
        where = np.full(csc.n, -1)
        where[dofs] = np.arange(dofs.size)
        rows, columns = where[csc.indices], where[csc.column_of_entries()]
        kept = np.flatnonzero((rows >= 0) & (columns >= 0))
        return rows[kept], columns[kept], kept

    rows, columns, kept = A.pattern.csc.derived(("contact block", dofs.tobytes()), positions)
    return jnp.zeros((dofs.size, dofs.size), A.values.dtype).at[rows, columns].set(A.values[kept])


def _hierarchy(structure: Structure, platform: str, entry: str = "static_analysis") -> _multigrid.Levels:
    """The patterns of the multigrid of K of ``structure`` (`linalg._multigrid.hierarchy`): built on the host once per
    structure (cached on the pattern of K, its dof numbering the key), from the pattern of K, the node of each free
    dof and the near-null space of the free dofs at the coordinates of the build (`linalg._multigrid.near_null_space`:
    the six rigid modes in 3D, the three in plane, the translations along z and r in axisymmetry); its index arrays on
    ``platform``. A coarsest level too large to factorize densely raises ValueError, its message starting with
    ``entry``."""
    dofmap = structure.dofmap
    if dofmap.dofs_per_node == 6:
        raise ValueError(f"{entry}: preconditioner='multigrid' reads the translations of a node (its near-null space "
                         "is the rigid motions of the solids); this structure has rotational dofs: take "
                         "preconditioner='factorization' (the CPU) or 'jacobi'")

    def inputs():
        d = dofmap.dofs_per_node
        node, component = dofmap.free // d, dofmap.free % d
        points = np.asarray(structure.mesh.nodes, dtype=np.float64)[:, :d]
        axisymmetric = "axisymmetric" in structure.topology.hypotheses
        return node, _multigrid.near_null_space(points, node, component, axisymmetric=axisymmetric)

    return _multigrid.hierarchy(structure.assembler.pattern.csc, inputs, key=dofmap, platform=platform, entry=entry)
