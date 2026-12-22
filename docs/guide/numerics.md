# Linear algebra, assembly, elements and integrators

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## reference_element

The reference element of a cell type: parent nodes, shape functions and quadrature rule. ``.dim`` tells a
solid (3) from a planar cell (2) and a segment (1).

Parameters
----------
cell_type : str
    hex8, hex20, tet4, tet10 (solids), quad4, quad8, tri3, tri6 (planar cells), line2, line3 (segments).
order : int, optional
    The number of Gauss-Legendre points per direction of a hexahedron, a quadrilateral or a segment. None: the
    full integration, 2 for hex8, quad4 and line2, 3 for hex20, quad8 and line3; 2 for hex20 and quad8 is their
    reduced rule (spurious zero-energy modes for an isolated cell), that of ``model.Setup.elements(...,
    integration="reduced")``, whose structure keeps the full rule for its mass. A triangle or a tetrahedron has
    one rule (tri3 3 points, tri6 7, tet4 4, tet10 14: see their modules) and takes no ``order``.

Another rule on the same element: ``dataclasses.replace(ref, points=..., weights=...)``.

## CentralDifference.step

Make a single step of the solver.

Each step is made over the specified interval $[t_0, t_1]$.

**Arguments:**

- `terms`: The PyTree of terms representing the vector fields and controls.
- `t0`: The start of the interval that the step is made over.
- `t1`: The end of the interval that the step is made over.
- `y0`: The current value of the solution at `t0`.
- `args`: Any extra arguments passed to the vector field.
- `solver_state`: Any evolving state for the solver itself, at `t0`.
- `made_jump`: Whether there was a discontinuity in the vector field at `t0`.
    Some solvers (notably FSAL Runge--Kutta solvers) usually assume that there
    are no jumps and for efficiency re-use information between steps; this
    indicates that a jump has just occurred and this assumption is not true.

**Returns:**

A tuple of several objects:

- The value of the solution at `t1`.
- A local error estimate made during the step. (Used by adaptive step size
    controllers to change the step size.) May be `None` if no estimate was
    made.
- Some dictionary of information that is passed to the solver's interpolation
    routine to calculate dense output. (Used with `SaveAt(ts=...)` or
    `SaveAt(dense=...)`.)
- The value of the solver state at `t1`.
- An integer (corresponding to `diffrax.RESULTS`) indicating whether the step
    happened successfully, or if (unusually) it failed for some reason.

## GeneralizedAlpha.step

Make a single step of the solver.

Each step is made over the specified interval $[t_0, t_1]$.

**Arguments:**

- `terms`: The PyTree of terms representing the vector fields and controls.
- `t0`: The start of the interval that the step is made over.
- `t1`: The end of the interval that the step is made over.
- `y0`: The current value of the solution at `t0`.
- `args`: Any extra arguments passed to the vector field.
- `solver_state`: Any evolving state for the solver itself, at `t0`.
- `made_jump`: Whether there was a discontinuity in the vector field at `t0`.
    Some solvers (notably FSAL Runge--Kutta solvers) usually assume that there
    are no jumps and for efficiency re-use information between steps; this
    indicates that a jump has just occurred and this assumption is not true.

**Returns:**

A tuple of several objects:

- The value of the solution at `t1`.
- A local error estimate made during the step. (Used by adaptive step size
    controllers to change the step size.) May be `None` if no estimate was
    made.
- Some dictionary of information that is passed to the solver's interpolation
    routine to calculate dense output. (Used with `SaveAt(ts=...)` or
    `SaveAt(dense=...)`.)
- The value of the solver state at `t1`.
- An integer (corresponding to `diffrax.RESULTS`) indicating whether the step
    happened successfully, or if (unusually) it failed for some reason.

## PathSteps.wrap

Remakes this step size controller, adding additional information.

Most step size controllers can't be used without first calling `wrap` to give
them the extra information they need.

**Arguments:**

- `direction`: Either 1 or -1, indicating whether the integration is going to
    be performed forwards-in-time or backwards-in-time respectively.

**Returns:**

A copy of the the step size controller, updated to reflect the additional
information.

## PathSteps.adapt_step_size

Determines whether to accept or reject the current step, and determines the
step size to use on the next step.

**Arguments:**

- `t0`: The start of the interval that the current step was just made over.
- `t1`: The end of the interval that the current step was just made over.
- `y0`: The value of the solution at `t0`.
- `y1_candidate`: The value of the solution at `t1`, as estimated by the main
    solver. Only a "candidate" as it is now up to the step size controller to
    accept or reject it.
- `args`: Any extra arguments passed to the vector field; as
    [`diffrax.diffeqsolve`][].
- `y_error`: An estimate of the local truncation error, as calculated by the
    main solver.
- `error_order`: The order of `y_error`. For an ODE this is typically equal to
    `solver.order()`; for an SDE this is typically equal to
    `solver.strong_order() + 0.5`.
- `controller_state`: Any evolving state for the step size controller itself,
    at `t0`.

**Returns:**

A tuple of several objects:

- A boolean indicating whether the step was accepted/rejected.
- The time at which the next step is to be started. (Typically equal to the
    argument `t1`, but not always -- if there was a vector field discontinuity
    there then it may be `nextafter(t1)` instead.)
- The time at which the next step is to finish.
- A boolean indicating whether a discontinuity in the vector field has just
    been passed. (Which for example some solvers use to recalculate their
    hidden state; in particular the FSAL property of some Runge--Kutta
    methods.)
- The value of the step size controller state at `t1`.
- An integer (corresponding to `diffrax.RESULTS`) indicating whether the step
    happened successfully, or if it failed for some reason. (e.g. hitting a
    minimum allowed step size in the solver.)

## factorize

Factorize A by a sparse direct solver (a batch of matrices under `jax.vmap`: one factorization each).

``backend``: a name of `backend_names`; None takes the default of the platform of the computation
(`_devices.platform`: that of A's values, else the default device): on the CPU, ``DYNA_JAX_SOLVER`` if it is set,
else PARDISO when Intel MKL is installed (``"pardiso"`` in `backend_names`) and SuperLU without it or below
`backends.SMALL` rows; on the GPU, cuDSS when it is installed (``"cudss"`` in `backend_names`), else the default
of the CPU, on the host. A backend
of the device refuses another platform (ValueError: ``backend='cudss'`` on the CPU), here on concrete values, when
the program runs under a transformation (tracers carry no device). Under ``jax.jit`` the platform of
``backend=None`` is that of the default device (`_devices.platform`): arrays committed to the CPU in a program
jitted while the default device is the GPU take cuDSS, refused when it runs; give ``backend="superlu"`` there,
or the default device of the arrays.

The values are float64 or complex128 (another type raises TypeError: "float64 or complex128"). A complex matrix
(K - omega^2 M + i omega C of `analysis.harmonic_analysis`) is factorized by a backend that takes complex values
(``"complex128"`` in its ``dtypes``: SuperLU); with ``backend=None`` where the default takes real values only
(PARDISO on the CPU, cuDSS on the GPU), by SuperLU on the host; a backend given that takes real values only
raises ValueError.

The values are passed with ``stop_gradient``: derivatives never go through the factorization,
they come from the linear equation in `Factorization.solve`. A dense array is factorized in JAX
(LU, ``backend`` ignored), float64 or complex128 too.

## log

Show the messages of dyna_jax, one short block per step of a computation.

Sets the logger ``dyna_jax`` only: the messages of JAX, of XLA and of the other libraries stay as they are, and the
root logger is left alone (so ``logging.basicConfig`` is not needed, and does not wake JAX up). Without a call, the
library writes nothing. A second call replaces the first (its ``every`` too).

Parameters
----------
level : ``"quiet"`` (the warnings and the errors alone), ``"normal"`` (the default: the journal, a line per
    step of a computation: the file read, the model, the contact, the analysis, its table while it runs, its
    end; lines of at most `WIDTH` columns), ``"detailed"`` (also the details: the solvers in full, the sparse
    factorizations and their cost, the cuDSS library, the backward errors of the modes, the stiffnesses of the
    pairs, the cards of a file that are not read), or ``"off"``: the state before the first call (nothing
    written, the logger as it was).
file : a path: the same lines are also written there (appended, UTF-8).
console : ``False`` writes no line to ``stream``, for ``file`` alone (refused without ``file``: nothing would show).
stream : where the lines go, ``sys.stderr`` by default (looked up at each call).
every : an integer N >= 1: while a static analysis (its increments) or a transient
    analysis (its time steps: generalized-alpha, central differences) runs, one line every N of them, the first,
    then the (1 + N)-th, the (1 + 2N)-th..., numbered from 1 in each analysis (a static of one increment: one
    line). A step that fails is always written, with its last residuals, at WARNING. Under ``jax.vmap``, one
    line per case, ``case i of n``; under ``jax.grad`` the lines of the forward pass alone (none again in the
    reverse one). Needs ``"normal"`` or ``"detailed"``. None (the default): the journal of ``"normal"`` and
    ``"detailed"``, a table while an analysis runs: in statics a row per Newton iteration (the
    predictor the first; a row per increment for the multipliers of ``"lagrange"`` and ``"augmented"``, large
    strains and a reduced model), its residual, its correction max|du| / max|u|, the statuses of
    the pairs and the time elapsed; in a transient a row where the time crosses each hundredth of its span (about
    100 rows, the first step too), its t, its step, its Newton iterations, the time elapsed and left; under
    ``jax.vmap`` one row for the batch, the case of the largest residual (the latest in time). Its warnings, once
    per cause and per analysis: a residual that grows over two iterations after the whole steps of the damped
    Newton, an increment near ``max_steps``, an increment or a step that does not converge
    (its last residual). With ``"quiet"`` or without a call, nothing of it is compiled. The journal follows the
    rule of `logging`: it is on where the level of the logger ``dyna_jax.analysis.steps`` lets its INFO through
    (``isEnabledFor(logging.INFO)``, that of ``dyna_jax`` inherited), whatever the handlers that would write it:
    the level decides, not the handler (a logger at INFO with no handler of its own compiles the rows too).
show : what the lines show, one or several of ``"iterations"`` (the Newton steps; in statics with a contact of
    method ``"augmented"``, also the updates of its multipliers), ``"residual"`` (the largest force out of balance
    on the free dofs, in force units: of the equilibrium of the increment, of the equation of the step of
    generalized-alpha; none in central differences, which solve nothing), ``"contact"`` (the largest
    penetration, ``max(0, -gap)``, and the pairs open, stuck and sliding of every contact, those of
    ``ContactState``), ``"energy"`` (statics: the strain energy, and the energy of the contact springs;
    transient: the kinetic, strain, contact and numerical energies of ``TransientResult.energy``). By default
    all but ``"energy"``; a column that an analysis has not (the contact of a structure without one) is left
    out. The columns are aligned, in the order of `SHOWN`.

The lines of dyna_jax do not go on to the handlers of the root logger while this is on (they would be written
twice). A handler put on ``dyna_jax`` itself (``the app``) is left as it is and receives the records of the
level chosen here; each line of ``every`` is a record of the logger ``dyna_jax.analysis.steps``, its values in
full precision in ``record.monitored`` (a dict).

``logging.basicConfig(level=logging.INFO)`` (or a handler of the application at INFO) shows the same records,
the journal's rows included, in its own format; at DEBUG, the details.

**When it is read.** ``every`` and ``show`` are read when an analysis is traced: a call of `static_analysis` or
`transient_analysis` from Python compiles again after a change of them (they are static arguments of its
compiled parts), but a function of yours under ``jax.jit`` keeps what it was traced with: call ``log`` before
tracing it, or trace it again: a new function under ``jax.jit`` (a new ``lambda`` or ``def``), or
``jax.clear_caches()``; a new ``jax.jit`` of the same function takes its trace from the cache of JAX, and writes
no line. Each line costs one round trip to the host (about 0.5 ms on a loaded CPU, 0.35 ms from the GPU, whatever
it shows) and its columns (on a reduced model, products by its dense matrices); the steps not written cost nothing
on the CPU (a ``lax.cond`` on the step), about 0.03 ms each in a transient on the GPU: take N so that N steps take
much longer than a line (its figures).

    dj.log("normal", every=10, show=["residual", "contact"])   # a line every 10 increments or steps
    result = dj.analysis.static_analysis(structure, None, {"press.y": -1e6 * t})

## CentralDifference

Central differences, half step, step, half step, an explicit solver of
Diffrax for a `SecondOrderSystem` (y a `SecondOrderState`, the term `TERM`): one `inverse_mass` per step, its
`step_solver` never called; the steps of `PathSteps` with ``dt`` below the critical step, which the caller
computes (above it the solve diverges)::

    diffrax.diffeqsolve(TERM, CentralDifference(), ts[0], ts[-1], None, y0, args=system,
                        stepsize_controller=PathSteps(ts, dt=0.9 * critical), saveat=diffrax.SaveAt(ts=ts),
                        max_steps=n)            # n at least the number of steps, sum of ceil(interval / dt)

The step:

    v_n+1/2 = v_n + h/2 a_n,  u_n+1 = advance(u_n, h v_n+1/2),  F_n+1 = F(t_n+1, u_n+1, v_n+1/2; h_n),
    a_n+1 = M^-1 (-F_n+1),    v_n+1 = v_n+1/2 + h/2 a_n+1,       h_n+1 = update

The damping takes v_n+1/2 (beta K included): the critical step is 2 / omega_max (sqrt(1 + xi^2) - xi), xi the
damping ratio of omega_max, and the scheme is of second order without damping, of first order in the damping
(measured on matrices, ``tests/test_schemes.py``). On the held dofs, u_n+1 = imposed(t_n+1) and v_n+1/2 =
(u_n+1 - u_n) / h (what the forces see), then v_n+1 = v_n+1/2 and a_n+1 = 0 there (`inverse_mass` is zero on
them); when the imposed motion is exact (the system's ``exact_motion``: a function of time), v_n+1 and a_n+1 there
are those of the motion at t_n+1 and the free accelerations take its inertia, a_n+1 = M^-1 (-F_n+1 - M a_h) + a_h
(a consistent mass couples them to it). A step whose state is not finite returns ``diffrax.RESULTS.nonfinite``:
Diffrax stops that case there. ``diffrax.BacksolveAdjoint`` is refused (ValueError).

## GeneralizedAlpha

Chung and Hulbert's generalized-alpha, the forces interpolated, a solver of
Diffrax for a `SecondOrderSystem`: y a `SecondOrderState`, the term `TERM`, the steps of `PathSteps`::

    diffrax.diffeqsolve(TERM, GeneralizedAlpha(0.5), ts[0], ts[-1], None, y0, args=system,
                        stepsize_controller=PathSteps(ts, substeps=4), saveat=diffrax.SaveAt(ts=ts),
                        max_steps=4 * (len(ts) - 1))

``rho_inf`` in [0, 1], a number (static: another value compiles again) or a JAX scalar (traced, differentiable);
out of [0, 1], a ValueError at the construction (a number, a concrete array), an error at the start of the solve
when it is traced (``eqx.error_if``). The step:

    (1 - alpha_m) M a_n+1 + alpha_m M a_n + (1 - alpha_f) F(t_n+1, u_n+1, v_n+1; h_n) + alpha_f F_n = 0

with F_n, the forces of the end of the previous step, in y. The predictor a_n+1 = a_n: u^ = advance(u_n, h v_n +
h^2/2 a_n), v^ = v_n + h a_n; the system's `step_solver` finds du with c_a = (1 - alpha_m) / (beta h^2), c_v = c_u
gamma / (beta h), c_u = 1 - alpha_f and b = M a_n + alpha_f F_n (the tangent c_a M + c_v C + c_u K); then Newmark's
relations on the whole vector, u_n+1 = advance(u^, du), v_n+1 = v^ + gamma du / (beta h), a_n+1 = a_n + du / (beta
h^2): v and a of the held dofs are those of Newmark on their imposed u; when the imposed motion is exact (the
system's ``exact_motion``: a function of time), its u and v at t_n+1 and its a at t_n+1 + (alpha_m - alpha_f) h
instead (`_exact`), the free rows taking their inertia and damping. The forces at the end of the step are
those of u_n+1 with the history of the start, the force that the update keeps (consistent with the radial return
of a friction). On a linear system F_n = F(u_n), the scheme of Chung and Hulbert itself: second order in u and v,
rho_inf (in [0, 1]) the spectral radius at infinity, rho_inf = 1 the trapezoidal rule (energy conserved); its
a_n is of second order at t_n + (alpha_m - alpha_f) h, of first order at t_n when rho_inf < 1 (measured on matrices,
``tests/test_schemes.py``). A Newton that fails returns its result: Diffrax stops that case with the status. The
cache of the next step is that of the system's `prepare`, or the one that the step returns (`StepSolution.cache`).
``diffrax.BacksolveAdjoint`` is refused (ValueError).

## PathSteps

In each interval [ts_k, ts_k+1], n_k uniform steps, ts_k + (ts_k+1 - ts_k) j / n_k,
and ts_k+1 exactly: n_k = ``substeps`` (an integer >= 1) when ``dt`` is None, or max(``substeps``, ceil((ts_k+1 -
ts_k) / dt (1 - 1e-12))) with a largest step ``dt`` (the stable step of central differences, which the caller
computes; traced: under ``jax.vmap`` each case its number of steps; the 1e-12 keeps a length of 1000 steps from
becoming 1001 by round-off): ``substeps`` a floor, never a step above ``dt`` (a floor at least the steps
of the stiffest case of a batch gives every case the same steps, so that none is masked). Every step is accepted
(no error estimate).

The solve runs from ``ts[0]`` to ``ts[-1]`` with ``dt0=None``; ``max_steps`` is at least the number of steps, the
sum of the n_k (``substeps * (len(ts) - 1)`` without ``dt``; ``RecursiveCheckpointAdjoint`` sizes its checkpoints
by it); ``diffrax.SaveAt(ts=ts)`` saves the states of the ends of the steps exactly (the interpolation of the
schemes is exact there, linear inside a step)::

    stepsize_controller=PathSteps(ts, substeps=4)           # GeneralizedAlpha: 4 steps per interval
    stepsize_controller=PathSteps(ts, dt=0.9 * critical)    # CentralDifference: steps of at most 0.9 critical

## SecondOrderState

y of the second-order schemes (`GeneralizedAlpha`, `CentralDifference`): what a restart must keep, floats only.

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

## SecondOrderSystem

The protocol of a second-order system, M a + F(t, u, v; h) = 0, that `GeneralizedAlpha` and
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
imposed motion is a function of time with exact derivatives
says so by `exact_motion` and gives them by `motion`:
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

## StepSolution

What `SecondOrderSystem.step_solver` returns: the solution of an implicit step of `GeneralizedAlpha` at t (the
private theta method of the first order takes it too, ``du`` then the correction of x).

``du``, ``forces`` and ``history`` are the step's (the scheme builds y of the end of the step from them), the other
fields tell the scheme and Diffrax how it went: ``iterations`` its Newton steps, ``result`` its status (a solution
that is not finite is the step's to say: `GeneralizedAlpha` does not check it). ``cache`` and ``reach`` may be left
out (None).

## Pardiso

Registered as ``"pardiso"`` when the library ``libmkl_rt`` is found (`_pardiso.find`: ``DYNA_JAX_MKL_RT``, the
``lib`` folder of the environment, the system), without loading it; it is loaded, and its interface checked, at
the first `get_backend` that names it or the first factorization. Each matrix is tested for symmetry
(`SYMMETRY`, `_asymmetry`): a symmetric one is factorized as symmetric indefinite (``mtype = -2``, LDL^T with
Bunch-Kaufman pivots: stiffnesses, ``K - sigma M``, the bordered systems of the mode derivatives), any other one as
unsymmetric (``mtype = 11``: friction, the bordered systems of Lagrange multipliers). A symmetric factorization
that perturbed pivots (below 1e-8 |A|: a saddle point with zero diagonal entries, a structure that is not held)
is made again as unsymmetric, whose weighted matching and scaling perturb only below 1e-13 |A|: the solution is
then that of A, not of a matrix perturbed at 1e-8.

The threads: MKL threads during PARDISO's calls (set for the calling thread only, then restored); None: the default,
``MKL_NUM_THREADS`` when it is set, else MKL's number of cores up to 8 (`_pardiso.THREADS`: more were no faster in
the measures). An integer >= 1. Factorizations that run at the same time (host callbacks of concurrent
computations) each take that many. Two factorizations and solves of the same matrix on the same number of threads
give the same bits (the solves are sequential, `_pardiso.SUBSTITUTIONS`). MKL starts its OpenMP with
``KMP_BLOCKTIME=0`` unless ``KMP_BLOCKTIME`` or ``OMP_WAIT_POLICY`` is set (the variable removed after): its threads
sleep after each call instead of spinning (`_pardiso.BLOCKTIME`).

The singularity: detect a matrix singular up to round-off, which PARDISO factorizes without an error (a structure
that is not held gives noise): as for SuperLU, a suspect factorization triggers three probes ``|A^-1 (A z) - z| /
|z|`` (`_probe`, one solve with three columns), `SingularMatrixError` above `PROBE_TOL`. Suspect: PARDISO perturbed
pivots (``iparm(14) > 0``: those below ``eps |A|`` after its scaling, 1e-13 for 11, replaced by that size; with -2,
at 1e-8, the matrix is factorized again by 11), or the ratio of the diagonal of its factors is below `PIVOT_RATIO`
(``pardiso_getdiag``; a structure that is not held may leave round-off pivots in 2 x 2 blocks of Bunch-Kaufman,
unperturbed: 2.2e-15 on the free beam of the tests). The probes are those of the equilibrated matrix (``_probe(...,
equilibrated=True)``): the 2 x 2 blocks of the regular bordered systems of the mode derivatives show a ratio near
1e-19 and their unscaled probe 6e-7, near `PROBE_TOL`; equilibrated, 4e-12. A regular matrix with a column of 1e-30
is solved exactly (to 2e-16) by PARDISO's scaling, where SuperLU's pivot ratio (9e-31) and its unscaled probe
declare it singular.

Example: ``dj.linalg.register_backend(dj.linalg.Pardiso(threads=4))``, then ``backend="pardiso"`` in
``static_analysis``, ``transient_settings``, ``modal_settings`` or ``linalg.factorize`` (or ``DYNA_JAX_SOLVER=
pardiso`` for the whole process).

## SuperLU

``permc_spec="MMD_AT_PLUS_A"`` orders on the pattern of A + A^T, the right model for finite element
matrices (symmetric pattern): on a brake tangent hytwin measured 1.75x less fill than COLAMD.

``factorize`` pivots by rows (partial pivoting, SuperLU's threshold 1). The library factorizes the matrices it
builds symmetric positive definite with the private ``_factorize_definite``: SuperLU's symmetric mode (the
ordering applied to rows and columns, pivots taken on the diagonal), the same fill, 9 to 13 times faster on gmsh
tetrahedra at one BLAS thread. Only with a symmetric
ordering (`SYMMETRIC_ORDERINGS`); with another ``permc_spec`` (``"COLAMD"``, which orders A^T A) it is
``factorize``.
