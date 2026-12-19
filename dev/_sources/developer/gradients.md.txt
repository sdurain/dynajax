# Implementing gradients

Every public analysis of DynaJAX is differentiable with respect to its named values, to any order, in forward and
reverse mode, under `jax.vmap` and `jax.jit`. That property is not obtained by differentiating through the solvers: it
is designed, operation by operation, with a small number of mechanisms. A new operation uses one of them; it never
differentiates a solver's iterations.

## The rule: differentiate the equation, never the algorithm

An operation of a finite element code returns the solution $x$ of an equation $R(x, \theta) = 0$: a linear system, an
equilibrium, an eigenproblem, a time step. Its derivative follows from the equation (the implicit function theorem):

$$
\frac{\partial R}{\partial x}\,\dot x = -\frac{\partial R}{\partial\theta}\,\dot\theta
\qquad\text{(forward)},\qquad
\left(\frac{\partial R}{\partial x}\right)^{\mathsf T}\lambda = \bar x,\quad
\bar\theta = -\left(\frac{\partial R}{\partial\theta}\right)^{\mathsf T}\lambda
\qquad\text{(reverse)}.
$$

The derivative is then exact at the converged solution, costs one linear solve with the matrix the algorithm already
factorized, and does not depend on how many iterations the algorithm took, nor on its tolerances, restarts and line
searches (which JAX could not differentiate anyway when they run on the host).

## The mechanisms, and where they are used

```{list-table}
:header-rows: 1
:widths: 26 37 37

* - Mechanism
  - What it differentiates
  - Where
* - `jax.lax.custom_linear_solve`
  - a linear solve $A x = b$: tangent and adjoint by the same factors ($A^{\mathsf T}$ for the adjoint), derivative
    with respect to the values of $A$ by its `matvec`, which is the JAX product `A @ x`
  - `linalg/factorization.py` (sparse, host or device backends), `linalg/dense.py`, the harmonic solve of
    $Z(\omega)$ (`analysis/harmonic.py`)
* - `optx.ImplicitAdjoint` (optimistix)
  - the root of the static equilibrium found by Newton with the conjugate gradient of lineax; the same preconditioned
    CG solves the adjoint
  - `analysis/static.py` (without contact, contact by penalty and augmented Lagrangian, friction)
* - `jax.lax.custom_root`
  - a root whose tangent solve is a bordered system (Lagrange multipliers of contact)
  - `analysis/static.py`
* - `jax.custom_jvp` with an explicit rule
  - eigenpairs ($\dot\lambda = \phi^{\mathsf T}(\dot K - \lambda\dot M)\phi$, a bordered system per mode for
    $\dot\phi$), complex eigenpairs, roots solved densely
  - `linalg/eigen.py`, `linalg/eigen_complex.py`, `analysis/modal.py`, `analysis/_reduced.py`
* - Diffrax adjoints
  - the time loop: `RecursiveCheckpointAdjoint` (reverse, memory bounded by checkpoints), `ForwardMode`,
    `DirectAdjoint` (both, for higher orders), chosen by `transient_settings(derivatives=...)`
  - `analysis/transient.py`
* - host callbacks through `linalg._devices.callback`
  - nothing by themselves: a callback (SuperLU, PARDISO, ARPACK, the contact search) is only ever called inside one of
    the mechanisms above, which gives its derivative
  - `linalg/`, `model/contact.py`
```

**One derivative rule per mathematical object.** The eigenpairs of the symmetric problem have one rule
(`linalg/eigen.py`), shared by the Lanczos, LOBPCG and dense methods; the complex modes have one
(`linalg/eigen_complex.py`). A second rule for the same object is a bug waiting to diverge from the first.

## A host callback is never differentiated

JAX has no sparse direct solver on the CPU. The factorization runs on the host (SciPy's SuperLU, Intel's PARDISO),
is kept in a store (`linalg/factor_cache.py`), and JAX carries an integer handle. The solve is a
`custom_linear_solve` whose `matvec` is the JAX product `A @ x` and whose `solve` is the callback:

```text
jax.lax.custom_linear_solve(lambda x: A @ x, b, solve=<callback, trans "N">, transpose_solve=<callback, trans "T">)
```

JAX then derives the tangent (another solve with the same factors), the adjoint (the transposed solve), the derivative
with respect to the matrix values (through `matvec`), `jax.vmap` (a batch of right-hand sides or of factorizations)
and higher orders, from the linear equation alone. The matrix values never cross back to the host after the
factorization. The same holds for a backend registered by `register_backend` ({doc}`adding_a_solver`): it is
differentiated without a line of derivative code.

Every host callback goes through `linalg._devices.callback`, which raises a clear error at the trace when JAX has no
CPU platform, and which knows the device rule of {doc}`/user_guide/gpu`.

## What cannot be differentiated, and what the library does

* **Static inputs**: the mesh topology, the regions, the formulations, the laws, the contact pairs, the number of
  modes, the shapes of the values. They are Python objects of the setup; changing them builds the model again.
* **Non-smooth responses**: the status of a contact pair, the stick or slip of friction.
  The derivative is that of the current branch (the active set at the solution); it is exact away from a change of
  status and one-sided at it.
* **Repeated eigenvalues**: the eigenvector derivatives are undefined (any combination of the modes of a pair is a
  mode). The rule writes a `WARNING` when two computed eigenvalues are closer than `REPEATED_GAP` (relative $10^{-8}$,
  `linalg/eigen.py`); the eigenvalue derivatives are right only along perturbations that keep the symmetry, and the
  bordered system of a mode-shape derivative is singular there: with Lanczos it raises `SingularMatrixError` (whose
  message, written for a structure that is not held, misleads in this case), with the dense and LOBPCG methods it
  returns finite but meaningless values. A known limit, measured on 15 December 2026.

## Adding a differentiable operation: the checklist

1. Write the operation as the solution of an equation, and choose the mechanism above that differentiates it. If it
   needs a host computation, call it through `linalg._devices.callback` inside that mechanism.
2. Test `jax.jvp` and `jax.grad` against central finite differences with a step study (the step at which truncation
   and round-off balance), with the tolerance and the measured figure written in the test's docstring.
3. Test `jax.vmap` against a loop of single cases, `jax.jit` (a second call with new values compiles nothing:
   count the compilations), and `jax.eval_shape` and `repr` of the result (the review list of the repository).
4. If the operation has a non-smooth regime, test the derivative on each side and document the branch taken.
5. Run the GPU test (`tools/check.sh --gpu`): the same derivatives within the tolerances of the CPU.

The {doc}`/theory/differentiation` page gives the mathematics of each rule; {doc}`/api/transformations` lists, per
public entry, what is supported.
