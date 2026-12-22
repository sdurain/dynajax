# Transient analysis

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## transient_analysis

The motion of ``structure`` (``Setup.build``) along the instants of ``path``, from ``start``, under its declared
loads, imposed displacements, contacts, damping (``Setup.damping``, by region: C = sum over the cells of alpha_c
M_c + beta_c K_c) and initial velocities (``Setup.initial_velocity``): M a + C v + K u = f(t) + c + f_c, by
generalized-alpha written as a Diffrax solver, central differences, or a solver of Diffrax on the first-order form
(``settings.scheme``).

Required:

* ``structure``: its materials need ``rho``; with central differences, linear cells. Its contacts
  (``Setup.contact``) are those of `static_analysis`: with generalized-alpha all of them, the penalty, the
  augmented Lagrangian (``method="augmented"``) and the Lagrange multipliers (``"lagrange"``, factorized on the
  host: on the GPU with a WARNING), Coulomb's friction, small and large sliding; with central differences the
  penalty, with and without friction,
  in small and large sliding, on the lumped mass (the multipliers iterate within a step, which an explicit step
  does not); with a solver of Diffrax the frictionless penalty in small sliding (its forces have no history). A
  body that no displacement holds is a free body (the contact holds it, its mass makes each step solvable: a block
  thrown onto the ground), which `static_analysis` refuses.
* ``values``: named values ``{"<declaration>.<keyword>": value}``, optional and partial (None: those of
  ``structure.values``), the same at every instant: those of K, M and C (E, nu, the thickness, rho, the
  damping) and the initial velocities stay here.
* ``path``: a dict whose reserved key ``"time"`` holds the instants [n_t], strictly increasing, n_t >= 2 (in the
  units of the model: s with N, mm, t). Its other keys are named values with a leading axis of instants [n_t,
  ...] (the loads, the imposed displacements, the gravities), interpolated linearly in time by Diffrax
  (``diffrax.LinearInterpolation``); a value of K, M or C, or an initial velocity, is refused there, as a key
  given in ``values``. The steps fall on the instants (``substeps`` uniform steps in each interval) and the
  fields are saved there: the saved states are the states of those steps, without interpolation. A new path of
  the same keys and shapes compiles nothing again. A value of a load (a force, a pressure, a gravity) may be a
  function of time instead, ``{"time": t, "tip.z": lambda t: -1e3 * jnp.sin(w * t)}``, a function of a JAX scalar
  t that returns the value at t: evaluated at the time of each step (and of each stage of a solver of Diffrax),
  not interpolated (the ``force=`` of the integrator of matrices removed); its values at the
  instants are in ``TransientResult.path``. It is static: defined once, it compiles once, and a second call
  compiles nothing again while it computes the same program (traced at each call: a global it reads, a number or
  an array, changed between two calls, is seen, and compiles again); a closure over traced values (under
  ``jax.grad``, ``jax.vmap`` or ``jax.jit``: an amplitude differentiated) is hoisted into the system
  (``jax.closure_convert``): the derivatives reach them. **An imposed displacement** (``"<displacement>.<x|y|z>"``,
  and the second member of a linear relation, ``"<constraint>.value"``) may be a function of time too: a base excitation, a shaker, a press that
  moves smoothly, ``{"time": t, "clamp.z": lambda t: A * jnp.sin(w * t)}``, on a structure and on a reduced model.
  Its velocity and its acceleration are exact, its first and second derivatives by ``jax.jvp`` (nothing more to
  write; it must be twice differentiable by JAX: at a kink, a ``jnp.where`` of a ramp or an ``abs``, JAX takes
  one side and the impulse of the acceleration there is lost, as with samples): the start takes them (below), the
  held dofs carry them at each step (generalized-alpha: v at the time of the step, a at t + (alpha_m - alpha_f) h,
  where the accelerations of the scheme are of second order, so that at rho_inf = 1 the reactions converge at
  order 2 where Newmark's relations on samples keep an oscillation of period 2h; central differences and the
  solvers of Diffrax: v and a at t, without ``jump_ts``), and the free rows take the inertia of the held masses,
  M_ff a_f = -F_f - M_fh a_h (the consistent mass with a moving support in explicit and with a solver of Diffrax,
  and central differences on a reduced model with a moving support, refused on samples, take it). The moving
  supports are all functions or all samples (a mix is refused). The energy balance counts the work of the supports
  on their exact motion: at rho_inf = 1 its numerical dissipation is of second order in the step (2e-5 to 1.3e-6 of
  the kinetic energy on a test beam, 400 to 1600 steps), zero to round-off on samples only (their Newmark
  relations are those of the trapezoidal rule). The values of the contacts are refused as functions: the largest
  penalty along the path bounds the stable step of central differences, and a drive moves the matter of its master
  linearly over a step.

Optional:

* ``start`` (positional, so that ``jax.vmap(transient_analysis, in_axes=(None, None, 0, 0))`` maps windows,
  each with its path and its start; their times may be relative to their starts):
  - None: the start of the setup, u = 0 on the free dofs and v the initial velocities of the declarations;
  - a `StaticResult` (its last increment on a load path): its displacement, the declared initial velocities and
    the state of its contact (``StaticResult.state``: the slips of the friction and the multipliers; a preload,
    then the motion);
  - a `TransientState`, ``result.state`` taken at an instant (``jax.tree.map(lambda a: a[k], result.state)``,
    or ``result.state`` itself with ``observe``): the restart, exact (its accelerations, its forces F_n, its
    history and its counts as they were), the state of the first instant of the path (with a drive, the anchors
    of its slips where the matter is then: the path starts at the instant of the state, or counts its time from
    it);
  - a dict ``{"displacement": [n_nodes, d], "velocity": [n_nodes, d]}`` (from data). Its contact starts from
    the history at rest, at those displacements: no slip (the anchors of the friction at the declared positions
    of the slave nodes), the contact points of large sliding found at those displacements, the multipliers zero
    (the augmented Lagrangian and the Lagrange multipliers find theirs at the first step). Right for a structure
    posed from its declared configuration (a block at rest on its springs); otherwise, in its first step, a
    closed pair whose tangential displacement from its declared position is beyond mu N / k slides back with
    mu N, and one within it pulls back with k times it, until the pairs slide to their places (the anchors then
    follow them): the first steps carry that error.

  But for a `TransientState`, the held dofs start on their imposed motion, whatever the start gives there: u
  the path at its first instant, v the slope of the path over its first interval (the velocity of its linear
  interpolation), a = 0; and a0 solves M a0 = -F(t0, u0, v0) on the free dofs (the consistent mass by the
  conjugate gradient preconditioned by its diagonal, to ``tol``). A smooth imposed motion given per instant that
  starts with a velocity or an acceleration is thus seen with an error of the order of the first interval, which
  generalized-alpha damps below rho_inf = 1: give it as a function of time for an exact start, u = f(t0), v =
  f'(t0) and a = f''(t0) on the held dofs, and a0 with the inertia of the held masses, M_ff a0_f = -F0_f - M_fh
  f''(t0) (on a reduced model likewise). A solver of Diffrax, whose first-order form takes the motion of the held
  dofs from the path at every instant, starts them so from a `TransientState` too: on a moving support whose
  velocity changes at the instant of the restart, their velocity at t0 is that of the first interval of the new
  path, not that of the state, and the work of the support counts the change of their kinetic energy (the free
  dofs restart exactly; given as functions of time, nothing changes at the restart).
* ``settings``: what `transient_settings` returns (the scheme, rho_inf, substeps, the mass, the derivatives and
  their checkpoints, the solve of the steps, throw); None: ``transient_settings()``.
* ``correction``: a force added to the loads, ``correction(t, u, v) -> [n_nodes, d]`` with u and v the nodal
  fields [n_nodes, d] (a learned force, the correction of a hybrid twin). It is evaluated at the start of each
  step, (t_n, u_n, v_n), and held through the step (decision, "The correction is history"): the step stays
  linear and symmetric, one solve per step, and generalized-alpha, which interpolates the forces, applies (1 -
  alpha_f) c_n + alpha_f c_n-1; central differences apply c_n with the forces at u_n+1 (one step late, at steps of
  the stable size); a solver of Diffrax evaluates it at each of its stages, at (t, u, v) there. The stable step of
  central differences ignores it (a stiff correction may need more instants). A pytree (an ``eqx.Module``, an
  equinox MLP, a ``jax.tree_util.Partial``) is a
  field of the system: the gradients reach its arrays and a new instance of the same structure compiles nothing
  again; differentiate a loss in its arrays by ``eqx.filter_grad`` (``jax.grad`` refuses the activation of an
  equinox MLP, a leaf that is no array). A plain function (a ``lambda``) is converted by ``jax.closure_convert``
  at each call (its closure read at the call, its traced values hoisted into the system): it compiles again for
  each new function. Its work is in the external work of `TransientResult.energy`.
* ``observe``: ``{name: choice}``, the outputs kept at each instant in place of the fields: a choice is a function
  of the result of the instant, a `TransientResult` whose fields are those of that instant, without the axis of
  the instants (``time`` a scalar, ``displacement``, ``velocity``, ``acceleration`` and ``reactions`` [n_nodes, d],
  ``contact`` the `model.ContactState` of the instant, None without contact, ``energy`` its dict of scalars,
  ``state`` its `TransientState`; ``observed``, ``iterations``, ``steps`` and ``status`` None, known after the
  solve, ``values`` and ``path`` {}), that returns an array: ``lambda r: r.displacement[tip, 2]``, ``lambda r:
  r.contact["rub"].normal.sum()`` (the normal force of the contact ``"rub"``: `model.ContactState`, by its name),
  or a ``dj.doe.Select`` (``Select("displacement", nodes="TIP", components="z", structure=structure)``: the same
  object as the outputs of ``doe.run``). The attributes are those of a `StaticResult`, so that a choice reads a
  static result too: ``observe["N"](static_analysis(structure))``. They are evaluated inside Diffrax at each saved
  instant (``diffrax.SaveAt(fn)``): the fields are never stored, so that the memory of a case is its observations
  (32 cases of 751 instants and 1e5 dofs keep 58 GB of u, v and a otherwise); the state is then kept at the end
  only (`TransientResult.state`). A choice is static, compared by identity: a dict of choices defined once compiles
  once (a second call with the same ``observe`` and arrays of the same shapes compiles nothing again, measured by
  ``jax.log_compiles``: no ``jax.jit`` around the call), a new function or `Select` (a ``lambda`` written in the
  call) compiles again; it must not close over traced values (give them by ``values``, the path or
  ``correction``). An integer or boolean observation (the statuses of the pairs, ``lambda r: r.contact.status``, a
  count of sliding pairs, ``jnp.sum(r.contact.status == dj.model.SLIDING)``) keeps its dtype with ``throw=True``
  (the default: a failure raises, every instant is reached); with ``throw=False`` it comes back as floats, NaN at
  the instants that a failed case did not reach (``np.asarray(x).astype(int)`` where ``result.status`` is
  successful).

Returns a `TransientResult` whose ``values`` and ``path`` are those given.

**A reduced model** (`reduction.reduce(basis, structure)`, in place of the structure; `analysis._reduced`). Its unknowns are the reduced coordinates q and the
values of its imposed displacements, u = sum_j v_j L_j + B q, its matrices those of its build (M_r, C_r, K_r,
and the blocks of the liftings), dense, in JAX alone (the GPU without a host callback): the same values and path
(its live values: the loads, the imposed displacements, the contacts, the rigid bodies, the initial velocities;
those of K, M and C refused, "reduce again"), generalized-alpha, central differences and the solvers of Diffrax
(``scheme``), ``rho_inf``, ``substeps``, the derivatives and their checkpoints, ``tol``, ``max_steps``,
``contact_tol``, ``rtol``, ``atol`` and ``throw``; ``mass``, ``preconditioner``, ``backend`` and a ``correction``
refused. The result: the fields
at its kept nodes (``reduced.nodes``: [n_t, n_kept, d]), ``reactions`` None, ``contact`` that of its pairs (its
``force`` at the kept nodes), ``energy`` that of the reduced motion (the blocks of the liftings in it: equal to
the full model's with a complete basis), ``state`` that of its unknowns (`TransientState`). The start: None, a
static of the reduced model (`static_analysis(reduced, ...)`: its coordinates and its contact; the initial
velocities projected on the basis, M_r q' = B^T M V, values that are numbers), or a `TransientState` of its
transient (a restart, exact). Each implicit step with contact solves its equilibrium on the rows of the pairs:
with x_lin the solution without the change of the contact forces, the motions of the pairs r solve r = r_lin + c_u
Y F(r), Y = W S^-1 W^T (W = G B, S = c_a M_r + c_v C_r + c_u I), by a damped Newton whose tangent I - c_u Y D (D
the tangent of the law of the pairs) is inverted once and **kept from a step to the next while the statuses of the
pairs (open, stuck, sliding) do not change** and its steps contract (chord steps: the same root to ``tol``;
measured on the pin-disc of the plan, one inversion every 300 steps while the squeal grows); S^-1, W S^-1 and Y are
made once per analysis, so that **the steps of an analysis are of one size** (a path of evenly spaced instants,
the same substeps; a step of another size raises: one analysis per spacing, each started from the state of the
previous); explicit inverses, so that a step is products of dense matrices (on the CPU one triangular solve of a
vector costs about ten products). Its root is differentiated by the implicit function theorem (the exact tangent
at the root). Central differences take the penalty (the augmented Lagrangian refused), a support that does not
move or moves as a function of time (its acceleration exact, B^T M L a_l on the coordinates), and steps of at
most 0.9 times the critical step of the reduced model (its largest frequency with every
pair closed and stuck, its largest damping ratio: exact, no bound of the cells). **The solvers of Diffrax** (task
TR2; ``transient_settings(scheme="Tsit5", rtol=1e-10,
atol=1e-14)``: a reference of a reduced model without contact at steps chosen by themselves) integrate its
first-order form, that of a structure on its unknowns: y = (q and the imposed values, their rates, the energy, the
counts), a_q = M_r^-1 (-F_q - B^T M L a_l) with a support moving as a function of time (one given by samples is
refused: its acceleration is zero between the instants), ``rtol`` and ``atol`` on q and q' (rms, in their units:
above), ``steps`` the accepted steps, ``iterations`` 0, the energy integrated with the motion (its rest the error
of the solver). With contact the rule of a structure: the frictionless penalty in small sliding (its forces those
of an energy); friction, a drive and the augmented Lagrangian refused, with the advice of generalized-alpha; the
steps collapse where pairs open or close (the force of a pair has a kink there; measured on two blocks of a
complete basis by Tsit5 at rtol 1e-10: 7 steps per interval before the contact, 62 and 112 where the pairs close,
32 to 36 after, the springs of the closed pairs). An explicit one (Tsit5) takes the stable step of the highest
mode of the basis, high where it holds static modes (of the contact, of a point force); an implicit one (Kvaerno5,
its dense Newton on 2 (m + n_lifts) + 5 or 6 unknowns, refused above 2000 without an iterative root finder) has no
such limit but costs 10 to 15 steps of Tsit5 per step (measured on example 03 with the static mode of a point
force, omega from 611 to 67 545 rad/s: 740 steps of Kvaerno5 for 814 of Tsit5 at rtol 1e-8, the modes of a modal
basis damped below critical, resolved by both; on a beam of 48 modes, a ratio of 168, 6917 steps for 15 129 at
rtol 1e-10, but 7.3 s for 0.93 s): generalized-alpha stays the scheme of a stiff reduced model (one product per
step, its unresolved modes damped by rho_inf). A restart with contact by a structural scheme from a state of a
solver of Diffrax is refused (its history holds no contact); a solver of Diffrax restarts from any.

**A matrix model** (`model.MatrixModel(K, M, C=None, *, loads=None)`, in place of the structure; `analysis._matrices`): M a + C v + K u = sum_i s_i(t) f_i
+ c on its n dofs, none held. Its named values are the scales ``"<name>.scale"`` of its loads (1 by default), in
``values`` or in the path (per instant, or a function of time), as those of a structure; ``result.path`` holds
them at the instants [n_t]. Generalized-alpha factorizes its step matrix c_a M + c_v C + c_u K once per step size
(sparse: on the host or by cuDSS, the backend of the platform, ``backend`` to choose another; dense: LU in JAX,
on the CPU and the GPU alike), ``iterations`` 1 per step; the solvers of Diffrax integrate its first-order form,
M factorized once (dense: its explicit inverse). Central differences are refused (no lumped mass is given: take
generalized-alpha or a solver of Diffrax), and ``mass``, ``preconditioner="jacobi"`` or ``"multigrid"`` (its
step matrix is factorized), and ``backend`` on a dense model. A ``correction(t, u, v) -> [n]`` reads vectors [n].
The start: None (rest), a `StaticResult` of the model (``static_analysis(model, values)``, K u = f: a preload),
a `TransientState` of its transient (a restart, exact), or ``{"displacement": [n], "velocity": [n]}``. The
result: the fields [n_t, n], ``reactions`` and ``contact`` None, ``energy`` (the strain energy 1/2 u.K u, the
work of the loads and of the correction), ``state``; ``observe`` takes functions of the result of the instant
(its fields [n]), a `doe.Select` refused (it reads the nodes of a mesh). The K, M, C and loads of a structure
(``structure.stiffness()``, ...) give its motion on its free dofs, without held dofs nor contact.

**On the modes** (``transient_settings(modes=n)``; `analysis._modal_basis`): the structure integrated on its n
lowest modes, computed at the values of the analysis by `modal_analysis` (``settings.modal``), normalized by the
mass: u_f = Phi q, q'' + C_r q' + Lambda q = Phi^T f(t), C_r = Phi^T C Phi + diag(2 zeta omega_j) (Rayleigh's
dampings of the cells projected, zeta the modal damping ratio of ``Setup.damping(..., ratio=)``), f(t) the loads of
the free dofs at the values of t, minus K_fp u_p of the imposed displacements. The method of long linear runs
(shocks, service loads) and of a damping known per mode; its steps are products of n x n matrices in JAX, on any
device, whatever the size of the structure (the loads projected once: Phi^T of the load of each value of the
path; measured on a hex8 block of 27 720 free dofs, 30 modes and 2000 steps: 16 times faster than the full
analysis on the CPU, 6.6 s against 104 s, the modes the larger part; on the GPU the same time as the full one by
Jacobi: the decision). The same values, path (loads per instant or as functions of time), ``observe``, starts
and `TransientResult` as the full analysis: ``displacement`` T (Phi q + r(t)) + u_0, r(t) = [K^-1 - Phi
Lambda^-1 Phi^T] f(t) the static correction of the modes left out (``residual=True``, the default: the mode-
acceleration method, its quasi-static response exact; one factorization of K per analysis, its solves at the
instants only, the motion of q unchanged), ``velocity`` T Phi q' and ``acceleration`` T Phi q'' (without the
correction: its rate needs the rate of the path), ``reactions`` M a + K u + C v - f on the prescribed dofs of those
fields (the truncation in them), ``energy`` that of the modal coordinates (kinetic q'.q' / 2, strain q.Lambda q /
2, the work of Phi^T f, the dissipation of C_r: the same balance), ``state`` the nodal `TransientState` whose
history also holds ``"modes"`` ({"q", "v", "a", "forces", "applied"} and the signature of the basis,
{"eigenvalues", "sums"}, [n]): a restart on the same modes (the same structure, values and settings: Lanczos
starts from a fixed vector, its modes the same bit for bit) is exact. The starts: None (q0 = 0, q0' = Phi^T M v0
of the declared initial velocities), a `StaticResult` (q0 = Phi^T M u0_f: with the static correction its
displacement is exact), a `TransientState` of the same modes (exact: its modal state, taken when the signature of
its basis is that of the analysis, checked when it runs), another `TransientState` (other values, another mass or
method, or the full analysis) or ``{"displacement", "velocity"}`` projected (q0 = Phi^T M u0_f, q0' = Phi^T M v0_f,
said at INFO level). Generalized-alpha (its step a dense solve of n unknowns) or a solver of Diffrax on the
first-order form of the modes (2 n + 5 unknowns); the mass consistent unless ``mass="lumped"``. Refused, each with
what to do:
a contact (modal superposition is linear), central differences, a ``correction`` (a force of the nodal fields),
an imposed displacement on the path (a constant one, in ``values`` or declared, enters the load), a free structure
with ``residual=True`` (K singular: ``residual=False`` superposes its rigid modes), n >= the free dofs, a reduced
model and a `model.MatrixModel`. **The derivatives** in every value: E, nu, rho and the coordinates through the
modes (`linalg.eigen`: the derivative of each mode vector costs one bordered factorization of n_free + 1 unknowns
per pass, so that a gradient in E on 30 modes makes 30 of them; an output that reads only the frequencies makes
none), the dampings and zeta, the loads and the start, by the adjoint of ``derivatives``; repeated modes (a
symmetric structure) span the right subspace, the superposition stays right, the derivatives of their vectors do
not exist (the WARNING of `linalg.eigen`). On the GPU, the modes of the default (LOBPCG there) or of
``modal_settings(method="dense")``, and ``residual=False``, keep the analysis on the card; the static
correction factorizes K where its backend runs (cuDSS on the card when installed, else the host, with a WARNING).
A modal damping ratio that is not zero is refused by the analyses of every dof (this one without ``modes``, also
traced: checked when it runs; `harmonic_analysis`, `linearize`, `reduction.reduce`): it is no matrix of cells.

**The step.** Without contact the step of generalized-alpha is linear: (c_a M + c_v C + c_u K) du = r on the free
dofs, one solve per step (``iterations`` 1 per step), the held dofs put at their imposed values
(`analysis._transient_system`); the step matrix is factorized on the host once per step size
(``preconditioner="factorization"``, the CPU path: a path of evenly spaced instants factorizes once) or solved by
the conjugate gradient preconditioned by its diagonal (``"jacobi"``, pure JAX, the GPU path) or by the multigrid of
the step matrix (``"multigrid"``, its values made once per step size). With contact each step
is the equilibrium of `static_analysis` with the inertia and the damping of the step as an affine term (its Newton,
its friction and large sliding, its multipliers, to ``tol``, ``max_steps`` and ``contact_tol``), from the prediction
of the scheme; the contact forces are interpolated as the others (generalized-alpha takes (1 - alpha_f) F_n+1 +
alpha_f F_n, F_n in the state), the friction returns radially from the slips of the start of the step (with friction
in small sliding the Newton starts from the trial of the statics at the prediction, the pairs closed there taken
stuck). On the factorization, every linear solve of a step with contact (every method but the Lagrange
multipliers, with and without friction, small and large sliding) is Woodbury's exact solve on the dofs of the pairs
(the step matrix factorized once per step size, its columns S^-1 E kept within `static.WOODBURY_BYTES`, 256 MiB, for
a case, under ``jax.vmap`` each case its own; the tangent of the pairs read on the operator of each solve: one host
solve per linear solve, measured 5 host solves per step instead of 174 on the oracle's block sliding with friction);
with ``"jacobi"`` BiCGStab (the conjugate gradient without
friction nor large sliding) preconditioned by the block Jacobi of the step (the dofs of the pairs inverted exactly);
with ``"multigrid"`` or beyond the budgets (the INFO message says which) preconditioned by the step matrix. In large
sliding
the candidate facets are searched on the host at the start of each step; a slave that slides farther in a step than
the facets found around it raises (take more substeps). The default ``rho_inf=0.5`` keeps the contact forces clean
at large steps (measured on the block of the oracle: at 135 times the
explicit step 1 and 0.8 chatter, the normal force up to 20 to 29 times the weight, 0.5 holds it within 2 %). A step
of central differences is one evaluation of the forces, no solve with the lumped mass (``iterations`` 0): pure JAX,
and on the GPU a batch of cases under ``jax.vmap`` runs in parallel (measured at step 0: 0.65 us per case and step
from 256 cases of a block of 462 dofs, the beam of 1200 free dofs of the harness on the V100S: one case
0.088 ms per step, 256 cases 5.4 us per case and step). What does not change in time is computed once per analysis
(the lumped masses, and the loads and the imposed displacements when none of their values is on the path; the
stable step once per call). With contact the forces of the pairs are those of the step's displacements
and of the slips of its start, the radial return of the friction at its end;
in large sliding the candidate facets are searched on the host again only
when a slave node has moved relative to the master, at its contact point, by more than half the margin of the
search (the slide that its candidates cover: about the largest facet), one search every few hundred steps
(``lax.cond`` on ``equinox.internal.unvmap_any``: one decision for the cases of a ``jax.vmap``). With a drive
(``Setup.contact(..., drive=)``), in both schemes, each step moves the anchors of the slips of its start by the
matter of the master over the step, h (V_n + V_n+1) / 2 (the drive of the path at the two ends of the step: exact
for the linear interpolation of the path), and its friction is measured from there: a `StaticResult` start in
steady sliding is an equilibrium of the transient (its forces those of the statics, a0 = 0), and the energy counts
the friction against the matter and the work of the drive (``"drive"``). The penalty in
explicit needs a damping of the stiffness: without it the pairs that open and close within a step pump energy into
the vibrations (the energy balance drifts by the order of the kinetic energy, measured), and a WARNING gives beta =
2 / omega_max (``Setup.damping(stiffness=beta)``: the highest frequency damped critically, the rigid motion
not, the stable step times sqrt(2) - 1). A solver of Diffrax counts its accepted steps (``steps``), and no Newton
steps (``iterations`` 0; the root finds of Kvaerno are its own).

**The derivatives** in the values, the path, the coordinates (`Structure.with_nodes`), the start and the arrays
of the correction: by ``jax.grad`` with ``derivatives="reverse"``, ``jax.jvp`` and ``jax.jacfwd`` with
``"forward"``, both and the second derivatives (``jax.jacfwd(jax.grad(...))``) with ``"both"`` (Diffrax's
adjoints; the linear solves differentiate their linear equation, never the factorization). For gradients through
rollouts (learning a correction), windows of a few impacts, at most about 2 x 10^4 explicit steps or a few
hundred implicit ones, started from the states of a run and a loss sampled densely in them, through ``jax.vmap``
over windows (measured at steps 0 and G on the thrown block of the oracle with friction and an equinox MLP:
central differences over 1e4 steps within 4.4e-6 (E), 1.7e-10 (mu) and 1.4e-9 (the MLP) of central differences
of the analysis, generalized-alpha over 300 steps within 8.3e-6, 1.0e-8 and 4.2e-6; |theta dL/dtheta| / L of mu
11.2 to 12.3 from 1e3 to 1e5 explicit steps and 10 to 1000 implicit ones; E the poorest through impacts, its
effect that of the contact vibrations). The number of steps of central
differences and of an adaptive solver of Diffrax has no derivative (the stable step under
``jax.lax.stop_gradient``, the steps of Diffrax's controller): a central difference in E across a change of that
number is no derivative of the analysis.

**The energy** (`TransientResult.energy`): the balance kinetic + strain = start + external - damping - numerical
holds at every instant by construction; on a linear structure at rho_inf = 1 the numerical dissipation is zero
to round-off, below it measures what generalized-alpha takes from the modes it does not resolve; with central
differences it oscillates at second order in the step without drifting (their energy is conserved to that order);
with a solver of Diffrax, whose first-order form integrates the work and the dissipated energy with the motion, it
is the error of the solver.

For independent cases, ``jax.vmap(transient_analysis, in_axes=(None, 0, None))(structure, values, path)``: the
structure is an argument, shared. ``jax.vmap`` over windows maps the path and the start (``in_axes=(None, None, 0,
0)``); every case of generalized-alpha makes the same number of steps (central differences: the same when the
values that set the stable step are shared; else each case its own, the loop of the batch running until its
slowest case ends, the others making masked steps, and their saves falling at other turns of the loop). With
central differences, ``transient_settings(scheme="central-difference", substeps=k)``, k the steps per interval of
the stiffest case of the batch (that of the smallest stable step, ``transient_settings``: the stiffest materials,
the largest dampings and penalty; ``int(result.steps.max())`` of its analysis), gives every case k steps per
interval (on the V100S, the beam of 1200 dofs of the harness, the saves at the
same turn make a batch 5 to 10 % faster and none of its 9 % of masked steps is lost; at 256 and 1024 cases as
fast as the same loop written by hand under ``jax.vmap``). A design of experiments in time is ``doe.run`` of a
model that calls this analysis with ``observe`` (a point keeps its observations), ``derivatives="forward"`` for
its gradients and ``throw=False`` (a failed point keeps its NaN and its status, ``doe.run`` the integer code of
the status).

The internal forces of the blocks of a linear law (isotropic or orthotropic elasticity) are those of their cell
matrices K_e, computed once before the steps and taken as K_e u_e at each step (`model.Structure._cell_matrices`;
the gradient of the strain energy for the other laws, and for every block beyond 1 GiB of cell matrices: 4.6 kB
a hex8 cell, 28.8 kB a hex20), the results those of the energy to the round-off. A block of the isotropic law
keeps its K_e at E = 1 and E of each cell apart (K_e = E K_e(1), the forces E_c (K_e(1) u_e), Irons' bound of the
stable step (E_c / rho_c) lambda(K_e(1), M_e(1))), so
that under ``jax.vmap`` over E and rho a batch reads one K_e(1) at each step, the memory of one case, and the
eigenvalues of the cells are computed once (on the V100S, the beam of 1200 dofs with the floor of steps: 113 /
728 / 3657 us a step of 16 / 256 / 1024 cases before, 87 / 401 / 2035 after, 0.56 times the same loop written by
hand from 256 cases; 3456 -> 290 MiB of temporaries at 1024 cases).
Give in the batch only the values that vary: under ``jax.vmap`` over other values that enter K (nu, a thickness,
an orthotropic modulus, the coordinates), even given per case and constant, each case has its own K_e: a batch
of B cases takes B times their memory (``doe.run`` bounds B by its ``batch_size``), and the reverse mode a
cotangent of the same size. The forward mode (``derivatives="forward"`` or ``"both"``) keeps the gradient of the
energy: it would hold a tangent of K_e per direction.

## transient_settings

The settings of `transient_analysis`, checked before any array exists: ``transient_analysis(structure,
values, path, settings=transient_settings(...))``. ``transient_settings()`` gives the defaults:

* ``scheme="generalized-alpha"``: Chung and Hulbert's generalized-alpha, the forces interpolated (`SCHEMES`),
  implicit, unconditionally stable on a linear structure, of second order in
  u and v. The others (`analysis._explicit`):

  - ``"central-difference"``: central differences, explicit, the lumped mass by default and no linear solve
    (one evaluation of the forces per step), of second order without damping (first order in the damping, which
    takes the velocity of the half step). Their steps are automatic: in each interval of the path, the fewest
    uniform steps of at most the stable step, 0.9 times 2 / omega (sqrt(1 + xi^2) - xi), omega Irons' bound of the
    highest frequency (the largest of those of the cells, each with its mass: between 1 and 1.37 times the exact
    one, measured on quad4 to tet4; with contact, plus the springs of every pair closed and stuck, Weyl's bound at
    the largest penalty of the path: the step between 0.80 and 0.89 of the exact critical one, measured) and xi
    the ratio of Rayleigh's damping there, the largest of the dampings of the cells (on a path of evenly spaced
    instants, the same number in every interval, set by the longest), without gradient (``jax.lax.stop_gradient``:
    under ``jax.vmap`` over E or rho each case has its own number of steps, the batch lasts as long as its slowest
    case; ``substeps`` sets a floor, below). The linear cells only (hex8, tet4,
    quad4, tri3): the quadratic cells and the reduced integration are refused (deferred by the decision of 26/11).
    With contact, the penalty (friction, small and large sliding) on the lumped mass; a contact whose cells have
    no damping of the stiffness logs a WARNING that gives the beta of ``Setup.damping`` that damps the highest
    frequency.
  - the name of a solver of Diffrax of an ODE (``"Tsit5"``, ``"Dopri5"``, ``"Dopri8"``, ``"Heun"``, ``"Bosh3"``,
    ``"Kvaerno5"``, ``"ImplicitEuler"``, ``"Euler"``...), or in last resort an instance of
    ``diffrax.AbstractSolver`` (a Kvaerno with another root finder; not JSON-ready): it integrates the first-order
    form y = (u, v) of the structure, the correction evaluated at each of its stages. An adaptive solver takes its
    own steps (``diffrax.PIDController(rtol, atol)``, its error measured on u and v of the free dofs), clipped to
    fall on the instants of the path (``diffrax.ClipStepSizeController``), so that the saved states are those of
    steps; a solver of fixed steps (``"Euler"``) takes ``substeps`` per interval. On a structure an explicit one
    is limited by the stability of its highest mode (measured: on a hex8 beam 26 steps of Tsit5, six evaluations
    of the forces each, for 15 steps of central differences, one each), suited to small models; an implicit one
    (Kvaerno) solves its stages by a dense Newton, refused above 2000 unknowns of the first-order form (u and v on
    every dof) unless given an iterative root finder (``optimistix.Newton`` with a Krylov solver of lineax: then a
    WARNING says it is slow; the implicit scheme of structures is generalized-alpha). A system without history
    only: with contact, the frictionless penalty in small sliding (an energy; the other contacts are refused, with
    the advice of a structural scheme). A reduced model takes them too (`transient_analysis`, "A reduced
    model"). A load given as a function of time is seen at the stages of the solver only: a pulse shorter than a
    step can be stepped over unseen, the motion then zero and the status successful (measured: Kvaerno5 on
    example 03 reduced, 11 instants 5 ms apart, over its impact of 1 ms); put instants of the path within it (the
    steps fall on them), or give it by samples.

  A moving support (an imposed displacement on the path) given per instant, in explicit and with a solver of
  Diffrax, takes the lumped mass; given as a function of time (its acceleration exact), either mass.
* ``rho_inf=0.5``: the spectral radius at infinity of generalized-alpha, in [0, 1]: the modes that the steps do
  not resolve (omega h >> 1) lose 1 - rho_inf of their amplitude per step, those that they resolve keep theirs to
  second order in omega h. ``1.0`` is the trapezoidal rule (no numerical dissipation: the energy is conserved, the
  balance of `TransientResult.energy` exact); ``0.5`` is the default of the decision (the prototype of 26/11: with
  contact, 0.5 stays clean at 135 times the explicit step where 1 and 0.8 chatter). Another value is refused with
  the other schemes.
* ``substeps=1``: the steps in each interval of the path, uniform, an integer >= 1: exactly that many with
  generalized-alpha and the solvers of Diffrax of fixed steps, at least that many with central differences (task
  P6): n = max(substeps, the fewest of at most the stable step), so that a step is never above the stable one.
  The saved states are those of the ends of the intervals (the instants of the path), exact. The adaptive
  solvers choose their steps: another value is refused there. With central differences, a ``substeps`` at least
  the steps of the stiffest case of a batch gives every case of a ``jax.vmap`` (a design of experiments,
  ``doe.run``) the same steps: no case makes masked steps while the slowest finishes, and the saves fall at the
  same turn of the loop; the steps of a case still depend on its own values only (``jax.vmap`` equals the loop,
  whatever the batch). The stiffest case is that of the smallest stable step: each material at its stiffest (the
  largest E, the smallest rho, the largest nu >= 0), the largest dampings of Rayleigh (alpha and beta both lower
  the step) and, with contact, the largest penalty of the path; when unsure, the most over the corners of the
  design. Its steps per interval are the most ``steps`` of one analysis of it (``int(result.steps.max())``, the
  longest interval). The results with a floor differ from those of the default by the error of the scheme at
  the smaller step (a design is made again with the same settings).
* ``mass=None``: the mass of the scheme, consistent for generalized-alpha, lumped for central differences and the
  solvers of Diffrax (their first-order form inverts M at each evaluation: the consistent one by the conjugate
  gradient of the mass, to ``tol``, on every device); or ``"consistent"``, ``"lumped"`` (`MASSES`,
  `Structure.mass`). Central differences with contact take the lumped mass only (the bound of their stable step
  on the springs of the pairs).
* ``derivatives="reverse"``: the adjoint of Diffrax, `DERIVATIVES`: ``"reverse"`` (``jax.grad``, rollouts)
  ``diffrax.RecursiveCheckpointAdjoint(checkpoints)``, the memory of the gradient bounded by the checkpoints;
  ``"forward"`` (``jax.jvp``, ``jax.jacfwd``: the designs of experiments, ``doe.run(gradients=True)``, which
  refuses the reverse mode with a message; a direct ``jax.jacfwd`` of the reverse mode raises JAX's error, a
  custom_vjp under jvp) ``diffrax.ForwardMode``; ``"both"`` ``diffrax.DirectAdjoint``, slower, for second
  derivatives by ``jax.jacfwd(jax.grad(...))``: refused with central differences and the adaptive solvers of
  Diffrax, whose number of steps is not known before the solve (``DirectAdjoint`` needs it).
* ``checkpoints=None``: with ``derivatives="reverse"``, the number of states kept for the reverse mode:
  Diffrax's default, floor(sqrt(2 n)) for n steps (447 with central differences and the adaptive solvers of
  Diffrax, whose number of steps is not known before the solve: Diffrax's default for 1e5 steps), capped so that
  they hold at most `CHECKPOINT_BYTES` (1 GiB) (at least 1): each holds the state and the state of the solver,
  the cache of the step (with the factorization the step matrix and its pattern, about 25 times the state on a
  hex8 model); under ``jax.vmap`` the memory is that times the cases. An integer >= 1 forces it (more
  checkpoints: a faster gradient, more memory). Refused with the other derivatives.
* ``tol=1e-10``: the relative tolerance of the conjugate gradients (the consistent mass: the start, every step of
  central differences and every stage of a solver of Diffrax; every step with ``preconditioner="jacobi"`` or
  ``"multigrid"``), on
  their residual in the max norm, and with contact that of the Newton of each step of generalized-alpha (the
  equilibrium of `static_analysis`, its ``tol``), a number in (0, 1). With ``method="lagrange"`` it is relative to
  the forces of the step: the loads, the internal forces, the inertia of the motion in the step and the contact
  forces (not the inertia of the displacement since the start), the gap of a pair read as the force that it makes.
* ``rtol=None``, ``atol=None``: the tolerances of the steps of an adaptive solver of Diffrax (its
  ``PIDController``), relative and absolute on u and v of the free dofs (in the units of the model; on a reduced
  model on its coordinates q and q', in their units: those of the basis, not of a displacement; a basis
  orthonormal in M gives q the units of sqrt(mass) times a length, so that an ``atol`` meant in meters means
  nothing there: scale it by the coordinates, or let ``rtol`` lead); None: 1e-7 and 1e-9 (`_explicit.RTOL`,
  `_explicit.ATOL`; the same numbers on a reduced model, there in the units of q). A step below 1e-12 of the
  path stops the case (its status ``diffrax.RESULTS.dt_min_reached``). Refused with the other schemes.
* ``max_steps=50``: with contact, the Newton steps of the equilibrium of a step of generalized-alpha, its
  predictor and its rejected trials included (the updates of the multipliers of ``method="augmented"``, the steps
  of the semi-smooth Newton of ``"lagrange"``: those of `static_analysis`), an integer >= 1; without contact a step
  is linear (one solve).
* ``preconditioner="auto"``: the solve of each step, among `static.PRECONDITIONERS`: ``"factorization"`` (the
  step matrix c_a M + c_v C + c_u K factorized by ``backend`` once per step size, one solve per step: SuperLU on
  the host on the CPU, cuDSS on the card on the GPU when it is installed), ``"jacobi"`` (the conjugate gradient of
  the statics preconditioned by its diagonal, pure JAX; measured at step 0 on hex8 cantilevers of 9720 and 69 360
  dofs, 12 to 30 iterations at the critical step of central differences, about 90 at 10 times, 200 to 680 beyond
  100 times, those of the statics; on the GPU the factorization by cuDSS takes 2.1 ms a step of those cantilevers
  against 3.1 to 22 for Jacobi at 9720 dofs, 10 ms against 9.0 to 98 at 69 360, from 1 to 1000 critical steps),
  ``"multigrid"`` (the conjugate gradient preconditioned by the V-cycle of the multigrid of the step matrix, as
  `static_analysis`'s: its patterns built once per structure on the host, its values by a host callback once per
  step size, its cycles in JAX on the device of the computation; far fewer iterations than Jacobi at large
  steps), ``"auto"`` the factorization on the CPU, Jacobi on the GPU, also with cuDSS installed (the factorization
  by cuDSS is faster on the steps of the harness, 4.3 to 4.8 times without contact and 1.5 to 1.6 with a penalty
  contact, but the statics of the same harness lose 1.2 to 1.5 times by it, 17 to 18 in batches, and the batches and
  compact models of the transients are not measured; the device is
  JAX's, as for `static_analysis`: see the README, section "CPU or GPU"); with a contact of method ``"lagrange"``,
  the factorization (its bordered system, on the host by default: on the GPU with a WARNING), ``"jacobi"`` and
  ``"multigrid"`` refused.
  Generalized-alpha's: the other schemes solve no step matrix (another value refused).
* ``backend=None``: the sparse direct solver of the factorization (`linalg.backend_names`; None: that of
  `linalg.factorize`, on the CPU ``DYNA_JAX_SOLVER`` if set, else PARDISO when Intel MKL is installed and SuperLU
  without it or below `linalg.backends.SMALL` free dofs, on the GPU cuDSS when it is installed, the factors then on
  the card); refused with ``preconditioner="jacobi"`` or ``"multigrid"`` and the other schemes,
  and a backend of the GPU (``"cudss"``) on the CPU.
* ``contact_tol=1e-4``: with a contact of ``method="augmented"``, the multipliers of each time step are updated
  until the penetration of every closed pair (the elastic slip of every stuck one) is below this times the size of
  its slave facets (`static_analysis`'s ``contact_tol``), **and** its contact forces within this times the largest
  one of the step: a number in (0, 1). It bounds the error of each step, whatever the declared penalty and the
  step: the penalty is raised inside a step to the stiffness of the bodies there, their inertia included (the
  results, the state and the energy are those of the declared one). Its limits. In an impact the pairs may close and
  open at every step, and amplify any difference from a step to the next, whatever the method: at half of the
  explicit stable step the forces of the steps, not the rebound (take 1e-6 to follow them); at a tenth of it the
  rebound too, by a few % (``rho_inf=0`` damps it). A start that penetrates (a static at its own ``contact_tol``,
  data) is brought back to the surface in the first step, by a force that grows as 1 / dt^2: below the explicit
  stable step, give the static ``contact_tol=1e-8``. **Where relations tie slave nodes of the contact together**
  (a constraint, a bond, a connection: a rigid body on its feet), the step bounds the resistance of each group of
  them as a whole, its forces within a few times this tolerance (a rigid column on two feet 5 mm apart: 1.3e-4 to
  7.7e-4 of its weight from 1 ms to 1 us); below, where the round-off of the positions of a pair is above this
  tolerance, a WARNING says that the step cannot reach it, once per analysis, after the steps (by a host callback:
  it needs the CPU platform of JAX, none without it; the column: 5.8e-3 at 0.1 us; take ``"lagrange"``: 3.7e-4);
  with friction there the Newton of a step fails from 0.1 ms (said). Where the step does not bound them (the
  points of quadratic facets, a slave node tied to a master node, a group of more than 64 rows, a reduced model),
  a WARNING says it, the forces then off by a tenth of the largest one and more: give
  1e-8, or take ``method="lagrange"``. The round-off of each pair is that of its own kinematics: a body 1 km
  from the origin across the normal of its plane is as exact as at the origin; along the normal the data itself is
  rounded (a plane at y = 1 km moves by an ulp of 1 km in a step): give positions near the contact. A reduced
  model with friction may find no equilibrium at the default penalty, at 1e-8 above all (a failure, said): declare
  ``penalty=1``, the result is the same.
* ``throw=True``: a failed step (not finite: a correction that gives NaN; with contact, an equilibrium that fails: its
  message, that of `static_analysis` said of a time step) raises; with ``throw=False`` the analysis stops that case
  and gives its status (`TransientResult.status`), NaN after it, the other cases of a ``jax.vmap`` going on, also under ``jax.jacfwd`` and
  ``jax.grad``: the derivatives of a failed case are NaN or zero, those of the others theirs in the values of each case,
  whatever the loss reads of the failed one (its NaN instants, behind ``jnp.where(result.ok, ...)`` or ``jnp.nansum``
  too). A value shared by the batch (``in_axes=None``) sums the derivatives of its cases, NaN where the
  state or the loads of a failed case meet a matrix of the model (its rho or E): give it per case (``in_axes=0``, the
  value repeated) and sum the derivatives of the cases that succeeded (measured on a batch of three, two failed: d/dE_i
  NaN, NaN and 1.511824e-11, that of the sound case equal to its run alone). An equilibrium of ``"augmented"`` that
  fails on finite values (its Newton or its multipliers beyond ``max_steps``), or that a value makes NaN (a NaN
  friction), still raises in its adjoint under ``jax.grad``. The steps of a case whose loads or state are not finite
  solve the rest in its place, and what is computed or saved from its NaN state takes it at rest (lineax raises on a
  NaN, in its derivatives too); values that make the matrices not finite, a NaN modulus, raise at their factorization or
  the stable step. A limit of a solver raises whatever ``throw``: a conjugate gradient beyond 10 iterations per free dof
  (``preconditioner="jacobi"`` or ``"multigrid"``, the consistent mass), a free dof without lumped mass, a factorization
  of a singular step matrix (a free dof without mass nor stiffness), a cell without mass in central differences, a slave
  in large sliding stranded on an edge of its master (more substeps), and in central differences one that slid onto
  master nodes whose springs exceed what the stable step tolerates (closer instants); these two look at the cases that
  have not failed alone (a batch with a failed case gives a status per case).
* ``modes=None``: every free dof of the structure is integrated. An integer n >= 1:
  **the superposition of its n lowest modes**, computed by
  `modal_analysis` (its settings ``modal``) at the values of the analysis, in it (differentiable: below), M-
  normalized, u_f = Phi q: the analysis integrates q'' + C_r q' + Lambda q = Phi^T f(t), n equations (Lambda =
  diag(omega_j^2), C_r = Phi^T C Phi + diag(2 zeta omega_j), zeta the modal damping ratio of
  ``Setup.damping(..., ratio=)``; diagonal with one Rayleigh's damping of every cell, full but small with
  regions), dense, in JAX on the device of the computation, by generalized-alpha or a solver of Diffrax (central
  differences refused: the step of generalized-alpha on the modes is a dense solve of n unknowns, its stable
  step has no use), the loads, the named values, the path, ``observe`` and the result those of the full analysis
  (`transient_analysis`, "On the modes"). n < the free dofs (`modal_analysis`). The mass is that of ``mass``
  (consistent with every scheme when None: the first-order form inverts the identity of the modes);
  ``preconditioner`` stays ``"auto"`` (no step matrix of the structure is solved).
* ``residual=None`` (with ``modes``: True): the static correction of the modes left out (the mode-acceleration
  method), [K^-1 - Phi Lambda^-1 Phi^T] f(t) added to the displacements of the result, so that a quasi-static
  response is exact where the truncation misses it; one factorization of K per analysis (``backend``: its sparse
  solver, None the default of `linalg.factorize`), its solves at the instants of the path only (it does not
  change the motion of q). Not in the velocities and the accelerations (that needs the rate of the path), nor in
  the energy (that of the modes). True needs K invertible (a structure that its displacements hold); ``False``
  for a free structure, or to keep the whole analysis on the GPU without the host (``backend`` then refused).
  Refused without ``modes``.
* ``modal=None`` (with ``modes``: ``modal_settings()``): what `modal_settings` returns, the settings of the modes
  (by default Lanczos on the host on the CPU and LOBPCG in JAX on the GPU, ``method="dense"`` in JAX on the
  device up to `DENSE_LIMIT` free dofs); or the dict of its fields (``dataclasses.asdict(settings)``). The modes
  are normalized by the mass and real: another ``normalization`` or ``symmetric=False`` refused. Refused without
  ``modes``.

Raises ValueError (TypeError for a type that cannot be the setting). The settings that need the structure (the
device of ``"auto"``, the cells and the contacts of the explicit schemes) are left to `transient_analysis`.
Example of the modes::

    setup.damping(ratio=0.02)
    settings = transient_settings(modes=30, rho_inf=1.0)                 # 30 modes and their static correction
    fast = transient_settings(modes=30, residual=False, modal=modal_settings(method="dense"))   # all on the GPU

## TransientResult

The motion of a structure at the instants of the path (``path["time"]``, [n_t]); under ``jax.vmap`` every field with a
leading axis of cases.

* ``time``: [n_t], the instants
* ``displacement``, ``velocity``, ``acceleration``: [n_t, n_nodes, d], every dof: the held ones their imposed motion (u
  the path interpolated, v and a those of the scheme on that u; given as functions of time, u, v and a those of the
  functions, `reactions`); None with ``observe``
* ``reactions``: [n_t, n_nodes, d], the forces of the supports on the prescribed dofs and on the nodes held in a frame
  (``Setup.frame``), in global components, M a + K u + C v - f - c - f_c along what they hold (zero elsewhere; f_c the
  contact forces); of the order of the acceleration of the scheme (second order at rho_inf = 1, first order below: the
  acceleration of generalized-alpha is of second order at t + (alpha_m - alpha_f) h); with a moving support given per
  instant at rho_inf = 1, the accelerations of the held dofs (Newmark's relations on the sampled motion, the trapezoidal
  rule) keep an oscillation of period 2h that does not decay, and so do the reactions (off by 0.18 on a test beam,
  whatever the step) and with the consistent mass the accelerations of the free dofs, not their displacements: take
  rho_inf < 1 for them (at 0.5 they converge), or give the support as a function of time (below: 1.3e-3 at 1600 steps on
  that beam); with central differences and the solvers of Diffrax the accelerations of the held dofs on samples are zero
  (the path interpolated linearly), so that the reactions lack the inertia of the held masses, M u'' there (1.5e-2 of
  the reactions on a test beam), which a function of time gives them. A moving support given as a function of time: v
  and a of the held dofs those of the function (generalized-alpha: a at t + (alpha_m - alpha_f) h, the time where its
  accelerations are of second order); None with ``observe``
* ``contact``: the `model.ContactState` of the contacts at each instant ([n_t, ...] each: gaps, pressures, contact
  forces, the energy of their springs, tractions, slips, statuses (int32: 0, `model.OPEN`, at an instant not reached),
  normal and tangential forces of the pairs), computed at each saved instant from its displacements and the state of the
  equilibrium of its step, as ``StaticResult.contact`` (a slip is the plastic slip at the end of the step); None without
  contact, and with ``observe`` (its fields are those of observe)
* ``energy``: a dict of [n_t] (also with ``observe``): ``"kinetic"`` v . M v / 2 and ``"strain"`` W(u) (every dof; of a
  `model.MatrixModel` u . K u / 2, no energy when its K is not symmetric: the work of its antisymmetric part is then in
  ``"numerical"``), with contact ``"contact"`` the elastic energy of its springs (`model.ContactState.energy`),
  ``"external"`` the work of the applied forces since the start of the analysis (the loads, the correction and the
  supports: Delta u . (P_n + P_n+1) / 2 over each step), ``"damping"`` the energy dissipated by the damping (Delta u . C
  (v_n + v_n+1) / 2; with central differences Delta u . C v_n+1/2, the work of their damping force of the step), with
  contact ``"friction"`` the energy dissipated by the friction (the work of the tangential forces of the pairs on the
  increments of their plastic slips, against the matter of the master with a drive: |t . (s_n+1 - s_n - Delta D)|, Delta
  D the motion of the matter over the step), with a drive ``"drive"`` the work that the matter of the masters gives to
  the pairs (t . Delta D), and ``"numerical"`` the rest, the energy of the start plus the works minus the dissipated and
  the energy of the instant: the numerical dissipation of the scheme (zero to round-off on a linear structure at rho_inf
  = 1, positive and decreasing with the step below; with contact also what the springs of the pairs that close or open
  within a step gain or lose, and the work of a rigid master that the path moves or turns: the energy that its friction
  dissipates is in ``"friction"``)
* ``observed``: ``{name: [n_t, ...]}``, the choices of ``observe`` at each instant (an integer or a boolean in its dtype
  with ``throw=True``, as floats with ``throw=False``: ``observe`` below); None without
* ``iterations``: [n_t] int, the Newton steps between the previous instant and this one (0 at the start; 1 per step of
  generalized-alpha without contact, a linear solve; with contact those of the equilibrium of each step, its predictor
  included; 0 with central differences and the solvers of Diffrax)
* ``steps``: [n_t] int, the steps between the previous instant and this one (``substeps``; with central differences the
  most of ``substeps`` and those of the stable step; the accepted ones of an adaptive solver of Diffrax; 0 at the start)
* ``status``: ``diffrax.RESULTS``, ``diffrax.RESULTS.successful`` or the failure that stopped the case (with
  ``throw=False``; read it by ``result.ok`` and ``result.message`` below, without importing Diffrax); the fields NaN
  from the instant of the step that failed, ``iterations`` and ``steps`` 0 after it, and with ``observe`` the state NaN.
  With contact, the failure of the equilibrium of a step: ``nonfinite``, ``nonlinear_max_steps_reached`` (its Newton, or
  the multipliers of ``method="augmented"``, beyond ``max_steps``), ``max_steps_reached`` (a linear solve of the step
  beyond its iterations: the steps of the analysis never run out, Diffrax's ``max_steps`` is the number of steps of the
  path), ``breakdown``, ``stagnation`` (BiCGStab), ``internal_error`` (a pair of a contact of method ``"lagrange"`` held
  by the displacements)
* ``values``: the named values given (checked, float64), {} when none
* ``path``: the path given (checked, float64), ``"time"`` included
* ``state``: `TransientState` stacked per instant ([n_t, ...] each); with ``observe`` the state of the last instant
  alone (no leading axis): the start of the next window

Two properties read ``status``: ``ok``, whether the case succeeded (a boolean, one per case under
``jax.vmap``; always True with ``throw=True``, where a failure raises), and ``message``, the text of the status in the
terms of dyna_jax (`_STATUSES`: what failed and what to do).

## TransientState

The complete state of a transient analysis at an instant, what a restart needs (the y of its scheme):
`TransientResult.state`, stacked per instant; ``jax.tree.map(lambda a: a[k], result.state)`` is the state at the instant
k, which ``transient_analysis(structure, values, path, start=state)`` continues exactly, and from which
``static_analysis(structure, values, path, state)`` finds the equilibrium (the history of the contact kept).

* ``displacement``, ``velocity``, ``acceleration``: [n_nodes, d], every dof (the held ones: their imposed motion)
* ``forces``: [n_nodes, d], the forces without inertia F = K u + C v - f - c of the end of the step (generalized- alpha
  interpolates them)
* ``history``: a dict of floats: ``"applied"`` [n_nodes, d], the applied forces of the end of the step (loads,
  correction, supports); ``"energy"`` [3], the mechanical energy of the start of the analysis, the work of the applied
  forces and the energy dissipated by the damping since then ([4] with contact: and the energy dissipated by the
  friction; [5] with a drive: and the work of the drives); with a correction ``"correction"`` [n_nodes, d], the
  correction of the start of the next step; with contact ``"contact"``, the state of the contact at the start of the
  next step (per contact the plastic slips of the friction [p, d], in large sliding its contact points, the master facet
  of each an exact float, with the multipliers of the methods ``"augmented"`` and ``"lagrange"``: ``StaticResult.state``
  as floats), and ``"contact_step"``, that of the equilibrium of the step (its start with the multipliers of its
  solution: the `model.ContactState` of the instant is computed from it); with a drive (``Setup.contact(..., drive=)``)
  ``"contact_time"``, the instant of ``"contact"`` (where the anchors of the slips are; a restart takes it at its first
  instant, so that the times of a window may be relative to its start); with a rigid that turns under friction
  (``Setup.rigid(..., angle=)``) ``"contact_turn"`` [n, d, d], its rotation at the instant since its declared angle, one
  per such contact (a restart whose path begins at another angle says so: a WARNING). The candidate facets of large
  sliding are no state: a restart searches them again
* ``counts``: [2] (floats), the Newton steps and the steps since the start of the analysis

Of a reduced model (``transient_analysis(reduced, ...)``), the state of its unknowns: displacement, velocity,
acceleration and forces [m + n_lifts], the reduced coordinates q then the values of its imposed displacements; its
history has no ``"correction"`` and, with contact, ``"factorizations"`` [2] (the tangents inverted and updated by a
low-rank correction since the start, floats) and ``"rubbed"`` [2] (the friction dissipated and the work of the drives in
the last step).
