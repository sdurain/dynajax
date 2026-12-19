# JAX transformations of the public entries

What each public operation supports under `jax.grad` (reverse mode), `jax.jvp` / `jax.jacfwd` (forward mode),
`jax.vmap`, `jax.jit` and higher derivatives, with respect to which inputs, and by which mechanism. The table comes from
an audit of the code and of its 291 test functions that call a derivative transformation (15 December 2026, commit
`a7687c4`), 236 of which remain since the nonlinear mechanics was archived (16 December 2026); each line is backed by
tests of the repository listed in {doc}`/verification/gradients`.

**yes\*** means yes, with the condition written in the last column. "Values" are the named values of the model,
`"<declaration>.<keyword>"`, scalars or fields per cell or per node.

## Model and linear algebra

| Operation | grad | jvp | vmap | jit | Higher order | With respect to | Mechanism, conditions |
|---|---|---|---|---|---|---|---|
| `Structure.stiffness`, `mass`, `damping`, `load` | yes | yes | yes | yes | any | every value of the model (moduli, densities, thicknesses, dampings, forces, pressures, gravity, imposed displacements); coordinates by `with_nodes` | plain automatic differentiation; a law is an energy, the stiffness its Hessian at the material point |
| `Structure.strain_energy`, `stress_state`, `contact_state` | yes | yes | yes | yes | any | the displacement, the values, the coordinates | plain automatic differentiation |
| `Structure.with_nodes` (shape derivatives) | yes | yes | yes | yes | any | the node coordinates | the geometry recomputed in JAX |
| `linalg.factorize(A).solve(b)` | yes | yes | yes (one host call per batch) | yes | any | the values of `A`, `b` | `jax.lax.custom_linear_solve`: the tangent and the adjoint are solves with the same factors |
| `reduction.reduce(basis, K)` or `reduce(basis, f)` | yes | yes | yes | yes | any | the basis, the matrix values, the load | a projection in JAX |
| `reduction.static_basis`, `concatenate_basis`, `reduce(basis, structure)`, `modal_analysis(cache=)` | no | no | no | no | - | - | host computations: they raise under a trace; build the basis once, outside the differentiated function |
| `exchange.read_deck`, `model.Mesh`, `Setup.build`, `dj.view` | no | no | no | no | - | - | host NumPy: topology, checks, rendering |

## Statics

| Operation | grad | jvp | vmap | jit | Higher order | With respect to | Mechanism, conditions |
|---|---|---|---|---|---|---|---|
| `static_analysis`, linear (one increment, load path, `start=`) | yes | yes | yes, `in_axes=(None, 0)` | yes | any | every value, the path, the coordinates, the start state | Newton of optimistix with `ImplicitAdjoint` |
| contact by penalty, frictionless | yes\* | yes\* | yes | yes | any, within one active set | moduli, penalty, gap, rigid position and radius, imposed displacements, coordinates | derivative of the active set at the solution, one-sided at a change of status |
| contact `method="augmented"` | yes\* | yes\* | yes | yes | reverse over reverse (static, no friction path) | as above | accurate to the `contact_tol` of the analysis: about $3\times10^{-5}$ at the default $10^{-4}$, $4\times10^{-12}$ at $10^{-10}$ |
| contact `method="lagrange"` | yes\* | yes\* | yes | yes | any | as above (the derivative in the penalty is exactly 0) | `jax.lax.custom_root` on the bordered system |
| Coulomb friction, drive, rigid that turns | yes\* | yes\* | yes | yes | forward over reverse; reverse over reverse fails along a path | friction coefficient, drive, rotation, moduli, path values | derivative at the final statuses |
| contact `sliding="large"` | yes\* | yes\* | yes | yes | first order tested | friction, moduli, the drag | host search without gradient; the contact point by an implicit rule |

## Modes, frequency responses, transients

| Operation | grad | jvp | vmap | jit | Higher order | With respect to | Mechanism, conditions |
|---|---|---|---|---|---|---|---|
| `modal_analysis`: eigenvalues and frequencies | yes | yes | yes (one host call per batch) | yes | second | every value of K and M, coordinates | $\dot\lambda = \phi^{\mathsf T}(\dot K - \lambda\dot M)\phi$; no solve when only eigenvalues are read |
| `modal_analysis`: mode shapes, simple eigenvalues | yes | yes | yes | yes | second | same | a bordered system per mode; one rule for the `lanczos`, `dense` and `lobpcg` methods |
| `modal_analysis` with repeated eigenvalues | eigenvalues: yes\* | yes\* | yes | yes | - | perturbations that keep the symmetry | `WARNING`; a mode-shape derivative raises `SingularMatrixError` with Lanczos and is meaningless with the dense and LOBPCG methods |
| complex modes (`C=`, `symmetric=False`) | yes | yes | yes | yes | second | K, C, M values (moduli, dampings, friction, drive, penalty through `linearize`) | one rule, both sides of the non-symmetric problem |
| `linearize` | yes | yes | yes | yes | not tested | moduli, density, penalty, friction, drive, dampings, coordinates | plain JAX, the contact statuses as data |
| `harmonic_analysis` (direct, or on modes) | yes | yes | yes | yes | any | every value, the frequencies, the modal damping ratio | `custom_linear_solve` of $Z(\omega) = K - \omega^2 M + i\omega C$ |
| `transient_analysis`, generalized-$\alpha$ | yes (`derivatives="reverse"`, default) | yes (`"forward"`) | yes | yes | `"both"` only | values, path, initial state, coordinates, parameters of a learned correction | Diffrax `RecursiveCheckpointAdjoint` (memory bounded by checkpoints); `jax.jacfwd` needs `"forward"` or `"both"` |
| `transient_analysis`, central differences | yes | yes (`"forward"`) | yes | yes | no | moduli, density, damping, loads, coordinates | refuses hex20 cells (its lumped mass) |
| `transient_analysis`, solvers of Diffrax | yes | yes | yes | yes | no for adaptive steps | values, path, start | adaptive step sizes carry no derivative |
| `transient_analysis` with contact | yes | yes | yes | yes | `"both"` (implicit) | friction, penalty, moduli, drive, gravity | the equilibrium of each step with its implicit adjoint, inside Diffrax's adjoint |
| analyses of a `reduction.ReducedModel` | yes | yes | yes | yes | second | its live values: loads, imposed displacements, friction, gap, penalty, drive, initial velocities | implicit rule with Woodbury inverses, pure JAX |
| `doe.run(..., gradients=True)` | no | yes (`jax.jacfwd`) | batches by `jit(vmap)` | yes | no | the parameters of the design | forward mode over the outputs |

## The rules behind the table

* **The structure is an argument, not a closure.** Write `jax.jit(f)(structure, values)` and
  `jax.vmap(static_analysis, in_axes=(None, 0))(structure, values)`: captured in a closure, the arrays of the
  structure become constants of the compiled program (one compilation per structure).
* **Static inputs**: the mesh, the regions, the formulations, the laws, the contact pairs, `total=`, the numbers of
  modes and of steps, the shapes of the values. A new value of the same shape never compiles again.
* **float64** is switched on by `import dyna_jax`; the values given to an analysis are converted to float64.
* **Second derivatives**: use forward over reverse, `jax.jacfwd(jax.grad(f))`; it works where reverse over reverse
  fails (friction along a path).
* **Host callbacks** (SuperLU, PARDISO, ARPACK, the contact search) run under `jit` and `vmap` (one host call per
  batch) and are never differentiated themselves: each one sits inside a mechanism that gives its derivative.

{doc}`/user_guide/differentiation` explains how to use these transformations, {doc}`/theory/differentiation` the
mathematics, {doc}`/developer/gradients` how to keep a new operation differentiable.
