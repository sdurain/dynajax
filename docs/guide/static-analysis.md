# Static analysis

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## static_analysis

The static equilibrium of ``structure`` (``Setup.build``) under its declared forces, imposed displacements
and contacts, in one increment from rest or from the state of another analysis (``start``), or along a load path.

Required: the structure, or its reduced model (`reduction.reduce(basis, structure)`: the same values and path, its
live values alone, the frozen ones refused; solved densely in JAX, ``preconditioner`` and ``backend`` refused,
``contact_tol`` that of its contacts of method ``"augmented"``; the fields of the result at the kept nodes
``reduced.nodes``, no reactions: `analysis._reduced`), or a `model.MatrixModel` (K u = sum_i s_i f_i, the scales
``"<name>.scale"`` of its loads its values and its path; K factorized once, by the backend of the platform when
sparse (``backend`` to choose another), by LU in JAX when dense; ``tol``, ``max_steps`` and ``contact_tol``
unused, ``preconditioner`` ``"jacobi"`` and ``"multigrid"`` refused; the displacement [n], or [n_inc, n] on a
path, reactions, contact and state None: `analysis._matrices`). Optional:

* ``values``: named values ``{"<declaration>.<keyword>": value}``, optional and partial (the others are
  ``structure.values``): a number, or a field of the size of the mesh where the declaration takes one. A key
  unknown fails with the close names. A new value never compiles again; a new key set or shape compiles
  once. The forces, pressures, gravities and imposed displacements are those of the declarations
  (``Setup.force``, ``Setup.pressure``, ``Setup.gravity``, ``Setup.displacement``): change them by their values.
* ``path`` (positional: ``jax.vmap`` maps the keyword arguments too): a load path, named values with a leading
  axis of increments, the same number n for every key (``{"press.y": -0.1 * t}``, t [n]; a field per increment
  [n, n_nodes]), each slice checked as a value is. The equilibrium is computed at each increment, from that of
  the previous one (the first from rest): the result stacks the n equilibria on a leading axis. The values
  absent from the path are those of ``values``, else the declared ones; a key cannot be in both. A path holds
  the values that load the model or move its contacts (forces, pressures, gravities, imposed displacements,
  rigid planes, given gaps, penalties, and rho, which enters the gravity alone); a value of a material or of an
  elements declaration that enters K (E, nu, the thickness) is refused: give it in ``values``, and ``jax.vmap``
  for a sweep. A new path of the same keys and shapes never compiles again. The frictionless penalty contact has
  no history: each increment is the equilibrium of its values from rest (to the tolerance), which the path reaches
  from the previous one. With friction, the plastic slips of the pairs at the end of an increment start the next
  one (the history of the friction; the friction coefficient may be on the path; the drive of a contact too, each
  increment sliding steadily along its own). In large sliding, the facets
  searched and the contact points at the end of an increment start the next one: an increment slides a slave by
  less than a facet of its master (beyond the facets found around it, the analysis raises: take more increments).
* ``start`` (positional, so that ``jax.vmap(static_analysis, in_axes=(None, None, None, 0))`` maps starts): the
  state that the first increment starts from, in place of rest:
  - None: rest, u = 0, a contact without history;
  - the `analysis.TransientState` of an instant (``jax.tree.map(lambda a: a[k], motion.state)``, or
    ``motion.state`` itself with ``observe``; a state stacked per instant is refused): where the structure would
    settle under the values given, its motion stopped. Its displacements and the history of its contact are read
    (the slips, the multipliers, the orientation of the rigids that turned under stuck pairs; in large sliding the
    candidate facets are searched again there); its velocities, its accelerations, its forces and
    ``"contact_time"`` are not;
  - a `StaticResult`: its last increment (on a path), with its contact (`StaticResult.state`): a path followed in
    two parts is the path in one piece.

  **What the equilibrium depends on is the history**: the friction. Without one (no contact, or a contact without
  friction) a start changes the number of Newton steps, not the equilibrium.
  **The values are those given here**, else the declared ones, never those of the analysis that made the start: give
  again the loads, the imposed displacements, the rigids that should stay where they were. The first increment goes
  from the start to them at once, as from an entry of a path to the next: the friction sees the
  straight way between the two, every value changing together (a rigid turned by more than 0.2 rad is told at
  WARNING). Where they change one after the other, or where the pairs slide along a direction that turns, give the
  path that says it, from the values of the start on (a block whose pressing is halved before its push is reversed:
  2 % of the displacement away from both at once, measured). A WARNING names the values that the start had and that
  are not given (of a `TransientState`, which keeps no load: its imposed displacements, the second members of its
  relations and its rigids that turn).
  The gradients go through the history of the start, to the transient analysis or the path that made it; its
  displacements have none (in reverse mode across a first analysis **without a path**, whose factorizations those of
  a long second one evict, `linalg.FactorizationEvictedError`: ``jax.checkpoint`` around the first).
  Refused, with what to do: a dict of displacements (no history to read, and without one the equilibrium does not
  depend on them), the result of a ``jax.vmap`` not mapped, a start that is not finite (under ``jax.vmap``, one
  raises for the whole batch), one of another structure where its shapes or its contacts tell it, a `MatrixModel`
  (its equilibrium is that of its loads). A reduced model takes the static or the state of the same reduced model.
  **Not told**: the start of another
  structure (another mesh, another material) whose shapes and contacts are the same is taken without a word, and a
  `TransientState`, which does not name its contacts, even from a contact of another name: its slips are then those
  of other pairs.

    after = jax.tree.map(lambda a: a[-1], motion.state)                   # a block that a shock has made slide
    settled = static_analysis(structure, {"press.y": -0.1}, None, after)
    there, away = history.path["press.y"][-1], -0.3                       # goes on, from a static path
    further = static_analysis(structure, None, {"press.y": jnp.linspace(there, away, 10)}, history)
* ``tol``: relative tolerance of the Newton iterations, on the residual (relative to the largest force
  of the problem: loads, coupling to the imposed displacements, reactions), and at ``STEP_FACTOR * tol``
  on the last step (relative to the largest displacement, of the increments so far on a path); each linear
  solve (a conjugate gradient, or the exact solve by the factorization) reduces its residual by ``CG_FRACTION *
  tol`` (the exact solve within twice that, refined beyond it, as Woodbury's), or to the round-off. A model whose
  round-off on the displacements (about 1e-16 times the condition number of K) exceeds ``STEP_FACTOR * tol``
  cannot meet it: raise it.
* ``max_steps``: the most Newton steps (of each increment, and of each equilibrium of an update of the
  multipliers of the augmented Lagrangian, whose updates are at most as many); beyond, the analysis raises. With
  friction or large sliding, the steps of the damped Newton count its rejected trials: a hard increment (pairs
  between stuck and sliding in 3D, a stiff penalty in large sliding) can need more than 50 (raise it), or smaller
  increments.
* ``preconditioner``: of the conjugate gradient, among `PRECONDITIONERS` (with a contact of method
  ``"lagrange"``, the bordered system is factorized: ``"auto"`` or ``"factorization"``, ``"jacobi"`` and
  ``"multigrid"`` refused). ``"factorization"``: K
  factorized once (``linalg.factorize`` with ``backend``; once for every increment of a path), so that a linear
  equilibrium takes 2 Newton steps of one exact solve each (without contact, with linear laws: P b checked by its
  residual; a CG preconditioned by the factorization otherwise): by SuperLU on the host on the CPU (a host
  callback per solve), by cuDSS on the card on the GPU when it is installed (the factors kept there; else
  SuperLU on the host, its INFO message says so). ``"jacobi"``: the inverse diagonal of K, pure JAX, on any
  device, with many CG iterations, and suited to models that are not too ill-conditioned (a slender structure
  under loads can stay above ``tol``: the hex8 cantilevers of 9720 and 69 360 dofs under their weight do not
  converge within its 10 iterations per free dof, the factorization by cuDSS solves them in 0.043 and 0.24 s).
  ``"multigrid"``: a V-cycle of
  algebraic multigrid by smoothed aggregation of K (``linalg._multigrid``):
  its patterns built once per structure on the host
  from the pattern of K and the mesh (the rigid modes of the free dofs at the coordinates of the build, and in
  axisymmetry the radial translation), its
  values once per analysis (once for every increment of a path; one host callback for the cases of a
  ``jax.vmap``, one hierarchy per case when K changes with them), its cycles in JAX on the device of the
  computation (Chebyshev smoothing, the coarsest level factorized densely by Cholesky): far fewer CG iterations
  than Jacobi, almost independent of the size, also on slender models and on materials in a ratio 1e3 (no filter
  of the strength of the connections: the aggregates are those of the mesh); a structure that its displacements
  do not hold raises (the coarsest matrix not positive definite). ``"auto"``: ``"factorization"`` on the CPU,
  ``"jacobi"`` on the GPU, also with cuDSS installed (faster on compact, well-conditioned models and in batches:
  0.07 s against 0.38 on a hollow cube of tet4 of 99 801 dofs, 1.2 to 1.5 times on the beams of the harness, 17 to
  18 times on its batches). The device is JAX's (the first committed
  input array, else ``jax.default_device``; under transformations the default device decides): see the README,
  section "CPU or GPU".
* ``backend``: the sparse direct solver of the factorization (`linalg.backend_names`; None: on the CPU
  ``DYNA_JAX_SOLVER`` if set, else PARDISO when Intel MKL is installed and SuperLU without it or below
  `linalg.backends.SMALL` free dofs, on the GPU cuDSS when it is installed, resolved at each call), and of the
  bordered system of the Lagrange multipliers (None: the default of the host, on every device); refused with
  ``preconditioner="jacobi"`` or ``"multigrid"``, when ``"auto"`` takes one of them, and a backend of the device
  (cuDSS) on the CPU.
* ``contact_tol``: the tolerance of the contacts of method ``"augmented"`` (``Setup.contact(..., method=)``), a
  number in (0, 1): their multipliers are updated until the penetration of every closed pair, and with friction
  the elastic slip of every stuck one, is below ``contact_tol`` times the size h of its slave facets (`CONTACT_TOL`,
  1e-4, by default: at the default penalty, the reactions within 6e-5 of the exact contact measured from strains of
  1e-3 to Hertz's). Each update is an equilibrium of the penalty with the multipliers in its law, from the start of
  the increment (the outer fixed point of the augmented Lagrangian; at most ``max_steps`` updates; each one divides
  the penetration by about 1 + penalty), and the increment ends with the equilibrium of the last ones:
  ``iterations`` counts the Newton steps of all of them. The test is relative to h: where the penetration of the
  penalty alone (about p h / (penalty E), p the pressure) is already below ``contact_tol`` h (small strains, coarse
  facets), a single update is made; tighten it there. On the quadratic faces of a solid (tri6, quad8: their pairs
  the means of the gap at points, which see the displacements alternating between corners and middle nodes
  poorly), the test is met while the forces are still far from the exact contact (measured on a block pressed on
  a plane at the default penalty: 6.6e-3 on hex20, 2.1e-2 on tet10, 2.4e-4 on hex8): take ``contact_tol=1e-8``
  there (3.2e-5 and 5.1e-5, in about 45 Newton steps). The updates are mixed by Anderson (`ANDERSON`). Unused
  without such a contact.
Returns a `StaticResult`, whose ``values`` and ``path`` are those given.
Everything is differentiable in the values (materials, thickness, penalty, rigid planes, forces, imposed
displacements), the path and the coordinates (`Structure.with_nodes`), in forward and reverse mode and to any order:
the root is differentiated by the implicit function theorem with the same preconditioned CG, never through the
iterations. For independent cases, ``jax.vmap(static_analysis, in_axes=(None, 0))(structure, values)``, and on one
path ``jax.vmap(static_analysis, in_axes=(None, 0, None))(structure, values, path)``: the structure is an argument,
shared, not captured in a ``jax.jit`` of the caller (which would bake its geometry into constants). K must be
invertible on the free dofs: a structure that its displacements do not hold raises (SuperLU's singular
matrix with the factorization, CG's iteration limit with Jacobi; with contact, a body that its displacements do
not hold raises at once, the contact holding no body: ``Structure.topology.unheld``, which the build finds).
Without contact the equilibrium is linear (the small strains): it equals
``linalg.factorize(K).solve(structure.load())``. With contact it is
piecewise linear: Newton's full steps change the set of closed pairs until it settles (no line search), and the
derivatives are those of the final set (a pair exactly at g = 0 counts as open). With a drive
(``Setup.contact(..., drive=)``), the closed pairs whose drive along the master is not zero slide steadily,
t = mu N PV / |PV| (see the module): a static analysis has no time, and that is the limit of Coulomb's law under a
matter that keeps moving. With friction, the damped
Newton of the module (its search),
and the derivatives are those of the final stuck, sliding and open pairs (a pair exactly on Coulomb's disc counts
as sliding); along a path with friction the reverse mode over the reverse mode (``jax.grad(jax.grad(...))``) fails
in JAX's partial evaluation of the ``scan`` (its carry, the slips, differentiable): take the second derivatives
by forward over reverse (``jax.jacfwd(jax.grad(...))``, ``jax.hessian``). With the augmented Lagrangian, the
derivatives are those of the converged multipliers, by the implicit function theorem on their fixed point too
(each product of its linear solve an implicit solve of the equilibrium: a conjugate gradient without friction nor
large sliding, BiCGStab otherwise, at `MULTIPLIER_FRACTION` times ``tol``).

With a contact of method ``"lagrange"`` (``Setup.contact(..., method=)``): the contact is exact to the round-off (a
closed pair has no penetration, a stuck one no slip), whatever its penalty, which only scales the complementarity
functions of its pairs (the Newton steps change, not the solution: its derivative in the penalty is zero). Each
increment is a semi-smooth Newton on the displacements, the kinematics of the pairs and their multipliers, every
step a factorization of the bordered system by ``backend`` on the host (on the GPU too, its matrix going to the host
at every step: a WARNING says so, and ``method="augmented"`` is the exact contact on the GPU; ``preconditioner=
"jacobi"`` and ``"multigrid"`` are refused), and the medium models (one
factorization of the size of K and the pairs per step; measured, 2 to 7 steps from rest without friction, at most 6
and 7 per increment with friction at the default penalty, the predictor's included, on 696 cases in plane and in 3D:
more with a stiffer penalty, 26 and 12 at 10). It stops when every equation is below ``tol`` times the largest force
of the iterate (loads, internal and contact forces); ``max_steps`` bounds its steps, its rejected trials included.
``contact_tol`` is unused. The multipliers of an increment start the next one along a path, with the slips. The
derivatives (``jax.lax.custom_root``: the same bordered matrix, its transpose in reverse mode) are those of the
final closed, stuck and sliding pairs, to any order, also by reverse over reverse along a path with friction. A
direction of a pair that the free dofs do not move (a slave node on a symmetry plane, its slip across it) has no
multiplier (`UNMOVED`), and its law must give it no force at the solution (a pair held by the displacements into its
master raises); kinematics of the pairs that the held dofs make dependent (a slab of quadratic cells, one cell thick
and held on both faces, with friction: more pairs stuck along its thickness than free dofs there) make the bordered
matrix singular (the factorization raises): take ``method="augmented"`` there.

## StaticResult

Equilibrium of a structure; on a load path, one per increment, stacked on a leading axis of increments (``displacement``
[n_increments, n_nodes, d], ``iterations`` [n_increments], the fields of ``contact`` too). The start of another
analysis: ``static_analysis(structure, values, path, result)``, ``transient_analysis`` likewise, and
``linearize(structure, result)``.

* ``displacement``: [n_nodes, d], the solution on the free dofs and the imposed values on the prescribed ones
* ``reactions``: [n_nodes, d], the forces the supports apply on the prescribed dofs, and on the nodes that a
  displacement holds in a frame (``Setup.frame``), in global components (zero elsewhere): the internal and contact
  forces minus the external ones there
* ``contact``: `model.ContactState` of the displacement (the declared contacts), None without contact
* ``iterations``: number of Newton steps, the predictor included (int, one per case under ``jax.vmap``, one per
  increment on a path); with a contact of method ``"augmented"``, those of the equilibria of every update of its
  multipliers and of the last one; with a contact of method ``"lagrange"``, the factorizations of the bordered system
  (the steps of the semi-smooth Newton, its rejected trials and with friction the linear solves of its predictor; none
  when the start of an increment is its equilibrium)
* ``values``: the named values given to `static_analysis` (``{"<declaration>.<keyword>": float64 array}``, {} when none;
  under ``jax.vmap`` with a leading axis of cases): the scene of the result merges them with the declared ones, so that
  they are never given twice
* ``path``: the load path given to `static_analysis` (the same dict, its values float64 arrays with their leading axis
  of increments), {} without path; under ``jax.vmap`` with a leading axis of cases before it, as the values, also when
  the cases share the path (``in_axes=(None, 0, None)``: each case holds a copy)
* ``state``: the internal state of the contact at the end of the increment, the start of the next one: the plastic slips
  of the friction, the candidate facets and the contact points of large sliding, the multipliers of the methods
  ``"augmented"`` and ``"lagrange"`` (the private types of `model.contact`; ``()`` for the frictionless penalty, None
  without contact); on a path every array of it with the leading axis of increments, so that ``jax.tree.map(lambda a:
  a[i], result._replace(values={}))`` is the increment i (the ``values`` have no axis of increments); under ``jax.vmap``
  with a leading axis of cases. A field added after ``path``

Two properties read a static and a transient result alike (`TransientResult.ok`): ``ok``, whether the
equilibrium of each case (of each increment of a path) is finite, and ``message``, its text. `static_analysis` raises
every failure of its equilibrium with its message (it has no ``throw``), so that a result it returns is ``ok``; a
failure is NaN only where equinox is told not to raise (``EQX_ON_ERROR=nan``).
