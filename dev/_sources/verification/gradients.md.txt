# Verification of the gradients

A derivative computed by automatic differentiation is exact for the program that JAX differentiates
{footcite}`griewank2008`. Whether that program differentiates the right thing is a question of verification: DynaJAX
never differentiates its solvers through their iterations (the linear solves, the Newton loops, the eigensolvers and the
contact search carry derivative rules of their own: {doc}`/theory/differentiation`), and each rule must give the
derivative of the solution it returns. Three kinds of evidence check them.

## Three checks

**Finite differences, with their step.** The central difference
$D_s J = [J(\theta + s|\theta|) - J(\theta - s|\theta|)] / (2s|\theta|)$ has a truncation error of order $s^2$ and
a round-off error of order $\epsilon/s$, $\epsilon$ the relative accuracy with which $J$ is computed (the
tolerance of a Newton loop, of an eigensolver, of the multipliers of a contact). The two cross at
$s \approx \epsilon^{1/3}$: a finite difference checks a gradient to $\epsilon^{2/3}$ at best (the
finite-difference gaps measured by the tests of the table below lie between about $10^{-11}$ and $10^{-6}$). The
tests therefore tighten the tolerance of the analysis (`tol=1e-12`, `contact_tol=1e-10`) and state the step they
use; {doc}`/verification/checks/plot_03_gradient_checks` draws the error against the step for one derivative.

**Exact identities, without a step.** A response that is homogeneous in a parameter gives its derivative in closed
form: a static deflection under a load $P$ scales as $P/E$, so $E\,\partial w/\partial E = -w$ and
$P\,\partial w/\partial P = w$; a frequency scales as $\sqrt{E/\rho}$; a field of moduli $E_c$ per cell obeys
Euler's identity $\sum_c E_c\,\partial w/\partial E_c = -w$. With a penalty proportional to $E$, the normal force
of a contact at an imposed displacement $\delta$ obeys $E\,\partial P/\partial E = P$, and a homothety of the
model by $s$, $\delta$ with it, gives $s\,\partial P/\partial s + \delta\,\partial P/\partial \delta = P$ per
unit thickness, $2P$ in axisymmetry (`tests/test_contact.py::test_exact_identities`, to 1e-8). These identities
hold to round-off (the gradient script of this site prints its gaps) and check a gradient far better than a finite
difference can.

**Consistency between the modes of differentiation.** Forward and reverse mode (`jax.jvp` against `jax.grad`,
`jax.jacfwd` against `jax.jacrev`), the two second derivatives (forward over reverse against reverse over reverse),
`jax.vmap` against a loop, the GPU against the CPU: each pair goes through different code, and must agree to
round-off.

## Per analysis

The tests named below state their tolerance and their measured figure in their docstrings; "tolerance / measured"
quotes them. "(slow)" marks a test that only `tools/check.sh --full` runs. The figures were measured on the CPU of
the reference workstation when each test was written, between 14/11 and 15/12/2026 (the inventory of 15/12/2026 counted 291 test
functions that call a derivative transformation; 236 of them remain since the nonlinear mechanics was archived, on
16/12/2026).

| Analysis | Derivative rule | Tests | Tolerance / measured |
|---|---|---|---|
| Assembly: K, M, C, loads | plain JAX: K is the Hessian of the strain energy | `tests/test_assembly.py::test_stiffness_is_the_hessian_of_the_strain_energy_on_the_free_dofs`; `tests/test_cell_matrices.py::test_the_force_of_the_cell_matrices_is_the_gradient_of_the_energy`; `tests/test_pressure_gravity.py::test_grad_over_the_loads_equals_central_differences` | the force of the cell matrices against the gradient of the energy 1e-12 / 1.6e-16 to 4.3e-16; the loads: jacrev = jacfwd = central differences |
| Sparse solve `factorize(A).solve(b)` | `jax.lax.custom_linear_solve`, the factors reused, a transposed solve in reverse mode | `tests/test_sparse_solve.py::test_gradient_with_respect_to_values_and_rhs_matches_finite_differences`, `::test_second_order_hessian_vector_product`, `::test_the_derivatives_of_a_complex_solve` | 1e-7 (directional); 1e-6; 1e-6 / 3.8e-10, jvp = grad 1e-12 / 0 |
| `static_analysis`, linear | implicit function theorem on the Newton solution (`optx.ImplicitAdjoint`) | `tests/test_setup_values.py::test_grad_equals_central_differences_and_jacfwd_equals_jacrev`; `tests/test_static_analysis.py::test_the_reaction_derivatives_are_exact`; `tests/test_load_path.py::test_derivatives_through_the_path_equal_finite_differences` (slow) | FD 1e-5 / 4.2e-9, jacfwd = jacrev 1e-9 / 7.1e-12; exact to 1e-10; FD 1e-6, jacfwd = jacrev and the two second derivatives 1e-10 |
| Contact, penalty | the same implicit adjoint, within the set of closed pairs | `tests/test_contact.py::test_exact_identities`; `tests/test_contact_3d.py::test_derivatives_with_a_rigid_sphere_match_finite_differences` (slow) | identities 1e-8; 2e-8, jacfwd = jacrev 1e-9 / 4.5e-11 |
| Contact, augmented Lagrangian | implicit adjoint of the fixed point of the multipliers | `tests/test_contact_augmented.py::test_the_derivatives_against_finite_differences` (slow) | 1e-6 / 1.5e-9 to 5.7e-9, rev-over-rev 1e-5 / 1.3e-9, $E\,\partial N/\partial E = N$ 1e-8 / 7.5e-15 |
| Contact, Lagrange multipliers | `jax.lax.custom_root` on the bordered system | `tests/test_contact_lagrange.py::test_the_derivatives_against_finite_differences` (slow) | 1e-7 / 1.7e-9 to 4.0e-9, jacfwd = jacrev 1e-12 / 5e-16 |
| Contact with friction | damped Newton, the transposed tangent in reverse | `tests/test_contact_friction.py::test_the_derivatives_in_mu_against_finite_differences` (slow) | 1e-6 / 1.8e-9, $\partial(Q/P)/\partial\mu = 1$ in full sliding 1e-9 |
| `modal_analysis`, frequencies | $\mathrm d\lambda = \phi^{\mathsf T}(\mathrm d\mathbf K - \lambda\,\mathrm d\mathbf M)\phi$ | `tests/test_modal.py::test_eigenvalue_derivatives_are_exact_for_homogeneous_scaling`, `::test_second_derivative_of_an_eigenvalue`; `tests/test_modal_lobpcg.py::test_the_eigenvalue_derivatives_are_exact_for_homogeneous_scaling` | 1e-10; 1e-6 of the largest; 1e-9 / 3.4e-11 |
| `modal_analysis`, modes | a bordered system per mode | `tests/test_modal.py::test_eigenvector_derivatives_match_finite_differences_in_both_modes`; `tests/test_modal_lobpcg.py::test_the_eigenvector_derivatives_match_finite_differences_in_both_modes` | FD 1e-6, reverse = forward 1e-10; 1e-6 / 2.5e-7 |
| Complex modes | $\mathrm d\lambda = -\psi^{\mathsf T}\,\mathrm d\mathbf T\,\phi$, one bordered factorization per mode | `tests/test_complex_modes.py::test_eigenvalue_derivatives_against_finite_differences`, `::test_mode_derivatives_against_finite_differences` | 1e-6 / 7.8e-8, grad = jvp 1e-12 / 2.8e-14; 1e-5 / 7.0e-7 |
| `harmonic_analysis` | `custom_linear_solve` of the complex $\mathbf Z(\omega)$ | `tests/test_harmonic.py::test_the_gradient_in_a_value_equals_central_differences`, `::test_the_gradient_in_the_frequency_and_a_path_value_and_the_second_derivative`, `::test_the_gradient_in_the_damping_off_resonance` | 1e-6 / 5.3e-8 to 1.0e-7, jvp 1e-12 / 1.4e-13; second 1e-5 / 1.7e-8; damping against NumPy's derivative of the solve 1e-9 / 1.1e-12 |
| `transient_analysis`, generalized-alpha | Diffrax's adjoints (`derivatives="reverse"`, `"forward"`, `"both"`) | `tests/test_schemes.py::test_gradients_and_forward_mode`; `tests/test_transient_analysis.py::test_the_derivatives_forward_and_both` (slow) | 1e-7 / 5.3e-11, jvp 1e-12 / 1.2e-16; 1e-6 / 3e-11, second 1e-6 / 5e-8 |
| `transient_analysis`, central differences | the same; the stable step without derivative | `tests/test_cell_matrices.py::test_the_gradients_through_central_differences`; `tests/test_transient_explicit.py::test_the_derivatives_and_a_batch_of_stable_steps` (slow) | 1e-6 / 3.8e-10; 1e-6 / 1e-10 |
| Transient with contact | the implicit adjoint of each step inside Diffrax's | `tests/test_transient_contact.py::test_the_derivatives_through_the_friction` (slow); `tests/test_transient_batches.py::test_the_gradients_through_impacts_and_friction_in_explicit` (slow) | 1e-6 / 4e-11; $\mu$ 1e-8 / 1.7e-10, $E$ 1e-4 / 4.4e-6 through impacts |
| `linearize` (complex eigenvalue analysis) | pure JAX at fixed contact statuses | `tests/test_linearized.py::test_the_derivatives_against_finite_differences` | 1e-8 / 8e-11 (penalty), 6e-10 (Lagrange) |
| Reduced models | `custom_jvp` with Woodbury inverses | `tests/test_reduced_model.py::test_the_derivatives_and_batches_in_the_friction_and_the_gap` | against the full model 1e-8 / 1.0e-11, second derivative 1e-6 / 2.1e-12 |
| `doe.run(gradients=True)` | `jax.jacfwd` of the model | `tests/test_doe.py::test_gradients_follow_the_exact_scaling` | 1e-7 ($f$ in $\sqrt{E/\rho}$, $u$ in $1/E$) |
| Shape (`Structure.with_nodes`) | the geometry recomputed in JAX | `tests/test_assembly.py::test_shape_derivative_through_with_nodes`; `tests/test_frames.py::test_the_derivative_with_respect_to_the_shape` | $\mathrm du/\mathrm ds = u$ for a stretched bar; 1e-6 / 5.2e-11 |
| Shells, beams | plain JAX through the energies | `tests/test_shells.py::test_the_batches_and_the_derivatives`; `tests/test_beams_trusses.py::test_the_derivatives_of_the_deflection_in_the_section_the_modulus_and_the_length` | $\mathrm dw/\mathrm dt = -3w/t$ 1e-4 / 3.3e-5; 1e-10 / 6.7e-16 |

## What the checks do not cover, and the limits they found

:::{admonition} Differentiability
:class: dj-differentiable

* **Repeated eigenvalues.** The eigenvalues of a pair are differentiable along perturbations that keep the
  symmetry, their sum always; the modes of a pair are not. DynaJAX warns when it differentiates them; with the
  default Lanczos method a mode derivative then fails (the bordered system is singular). A square section has
  pairs of bending modes: the gradient script of this site uses a rectangular one.
* **Contact.** The derivative is that of the final set of closed (and stuck) pairs: one-sided where a pair opens or
  starts to slide. A finite difference that changes the set checks nothing; the tests keep both ends of the
  difference in one set.
* **Tolerances of the analysis.** The augmented Lagrangian converges its multipliers to `contact_tol` (1e-4 by
  default): its derivatives are those of that converged state, so that a derivative study tightens it (the tests
  take 1e-9 or 1e-10) or takes `method="lagrange"`.
* **Second derivatives.** Forward over reverse (`jax.jacfwd(jax.grad(f))`, `jax.hessian`) is the safe recipe;
  reverse over reverse fails along a load path with friction (penalty, augmented).
  A transient needs `derivatives="both"` for any second derivative and `derivatives="forward"` for `jax.jvp`.
* **Step counts.** The number of steps of central differences and the steps of the adaptive solvers of Diffrax
  carry no derivative: a finite difference across a change of that number is not a derivative of the analysis.
:::

## Run at each build

{doc}`/verification/checks/plot_03_gradient_checks` differentiates the static, modal (frequencies and a mode),
transient, harmonic and contact analyses of small models in their material, load, damping, frequency and penalty
values, compares every gradient with its central difference and with the exact identities, prints the table of
the gaps and asserts each below its tolerance, and draws the error of a finite difference against its step.

```{footbibliography}
```
