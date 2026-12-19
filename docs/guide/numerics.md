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
