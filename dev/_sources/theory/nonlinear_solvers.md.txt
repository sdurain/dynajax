# Solvers of the static equilibrium

A static analysis solves the equilibrium of a discretized structure: one increment from rest or from another
analysis, or a load path. This page gives the equations, the Newton methods that contact and friction call for, their
scaling and stopping tests, and how the solution is differentiated. The linear solves are in {doc}`linear_algebra`,
the contact laws in {doc}`contact`, the materials in {doc}`constitutive_laws`; the notation is that of
{ref}`th-notation`.

(th-ns-equilibrium)=
## The static equilibrium

**Physical problem.** A body $\Omega$ held on $\Gamma_u$ by prescribed displacements (and possibly by linear
relations between dofs), loaded by forces, pressures and gravity, in contact with rigid or deformable bodies, at
rest: find the displacement at which the internal forces balance the external and contact forces.

**Hypotheses.** Quasi-static loading (no inertia); the body is held by its prescribed dofs, so that the stiffness on
the free dofs is invertible (a structure that is not held fails with a singular stiffness); small strains and linear
elastic laws.

**Governing equations and weak form.** The principle of virtual work: for every kinematically admissible virtual
displacement $\delta\boldsymbol u$ (zero on $\Gamma_u$),

$$
\int_\Omega \boldsymbol\sigma(\boldsymbol u) : \nabla\delta\boldsymbol u \,\mathrm d\Omega
= \int_\Omega \boldsymbol b\cdot\delta\boldsymbol u \,\mathrm d\Omega
+ \int_{\Gamma_t} \bar{\boldsymbol t}\cdot\delta\boldsymbol u \,\mathrm d\Gamma
+ \delta W_c(\boldsymbol u),
$$ (eq-ns-virtual-work)

$\delta W_c$ the virtual work of the contact forces; without friction, the stationarity of
$\Pi(\boldsymbol u) = \int_\Omega\psi\,\mathrm d\Omega - W_{\text{ext}} + E_c$.

**Discretization.** The unknowns are the free dofs $\mathbf u_f$; the prescribed dofs carry the imposed field
$\mathbf u_p$ (the *lifting*). With linear relations the free unknowns are the independent dofs $\mathbf q$ and
$\mathbf u = \mathbf T\mathbf q + \mathbf u_0$ ({doc}`finite_elements`). The residual on the free dofs is

$$
\mathbf r(\mathbf u_f;\boldsymbol\theta) = \mathbf K\,\mathbf u_f + \mathbf r_{\text{imp}} - \mathbf f
+ \nabla E_c(\mathbf u_f) = \mathbf 0,
$$ (eq-ns-residual)

with $\mathbf K$ the assembled stiffness on the free dofs, $\mathbf r_{\text{imp}}$ the coupling of the free dofs to the
imposed ones (the gradient of the strain energy at the imposed field alone), $\mathbf f$ the loads of the
declarations and $E_c$ the penalty energy of the contacts (absent without contact). With Coulomb's friction or large
sliding, $\nabla E_c$ is replaced by minus the contact forces of the pairs, which derive from no energy. The Jacobian $\mathbf J_r = \partial\mathbf r/\partial\mathbf u_f$ is
never assembled when there is a contact: it is applied by `jax.linearize`, one sparse product plus the contact term.

Without contact the equilibrium is linear and the Newton below converges in its first step;
with a frictionless penalty contact it is piecewise linear, one linear system per set of closed pairs.

(th-ns-scales)=
## Scaling and convergence tests

The Newton solver of optimistix stops when the last step and the residual are both small component by component,
with one absolute tolerance applied to the unknown and to the residual. The problem is therefore solved in scaled
variables,

$$
\mathbf y = \mathbf u_f / u_{\text{ref}}, \qquad \hat{\mathbf r}(\mathbf y) = \mathbf r(u_{\text{ref}}\mathbf y) /
f_{\text{ref}},
$$ (eq-ns-scaled)

where $u_{\text{ref}}$ is `STEP_FACTOR` times the largest displacement of the linear predictor (imposed displacements
included; on a path, the running maximum over the increments, so that the unit never shrinks), and $f_{\text{ref}}$
the largest force of the increment: of its loads (the coupling to the imposed displacements and the contact forces
included) and of the internal forces of the predictor on every dof. A floor protects the residual test from
round-off: in a model with rotations (thin shells, slender beams), $f_{\text{ref}} \ge (\mathrm{FLOOR}/\mathrm{tol})
\max|\mathbf K||\mathbf u_1|$ with $\mathbf u_1$ the predictor.

The equilibrium is accepted when

$$
\max_i |r_i| \le \mathrm{tol}\, f_{\text{ref}}
\quad\text{and}\quad
\max_i |\Delta u_{f,i}| \le \mathrm{tol}\,(u_{\text{ref}} + |u_{f,i}|)\ \text{(optimistix's test, componentwise)},
$$ (eq-ns-stop)

that is a residual below `tol` relative to the largest force and a last step below `STEP_FACTOR` x `tol` relative to
the largest displacement: the round-off of the displacements is about the condition number of $\mathbf K$ times that
of the residual, hence the looser step test.

**Constants of the static Newton (`dyna_jax/analysis/static.py`)**

| Constant | Value | Role |
|---|---|---|
| `tol` (keyword) | $10^{-10}$ | tolerance of the residual relative to the largest force |
| `max_steps` (keyword) | 50 | Newton steps per increment |
| `STEP_FACTOR` | 100 | the step test is `STEP_FACTOR * tol` relative to the largest displacement |
| `CG_FRACTION` | 0.1 | relative tolerance of each inner Krylov solve, as a fraction of `tol` |
| `FLOOR` | $10^3\varepsilon_{\text{mach}}$ | round-off level of a residual relative to $\|\mathbf J\|\|\mathbf z\|$ |
| `WHOLE_STEPS` | 5 | whole Newton steps before backtracking (damped Newton) |
| `TRIAL_PASSES` | 2 | linear solves of the stuck-trial predictor with friction |
| backtracking | factor 0.5, slope 0.1 | Armijo's rule on $\tfrac12\|\hat{\mathbf r}\|^2$ ({eq}`eq-ns-armijo`) |

(th-ns-newton)=
## Newton's method with full steps

**Where it applies.** The symmetric case: no contact, or a contact whose forces derive from an energy (frictionless
penalty in small sliding). The Jacobian is then symmetric positive semi-definite
(the Hessian of a convex energy on the free dofs), and it is declared so to optimistix (`tags` symmetric and positive
semi-definite), which lets the inner solver be a conjugate gradient.

**Algorithm** (`optx.root_find` with `optx.Newton(rtol=tol, atol=tol)`):

1. Predictor: $\mathbf y_0$ from one linear solve with the tangent at the start of the increment (below).
2. For $k = 0, 1, \dots$: solve $\hat{\mathbf J}(\mathbf y_k)\,\Delta\mathbf y = -\hat{\mathbf r}(\mathbf y_k)$ by the
   preconditioned conjugate gradient to the relative tolerance `CG_FRACTION * tol`; update $\mathbf y_{k+1} = \mathbf
   y_k + \Delta\mathbf y$ (a **full step**, no line search).
3. Stop when {eq}`eq-ns-stop` holds, or after `max_steps` steps (the analysis then raises, or returns its status).

**Inner solves: an inexact Newton.** Each step is solved by a Krylov method to a relative tolerance, which makes the
method an inexact Newton {footcite}`dembo1982`: quadratic convergence is kept while the forcing term (here
`CG_FRACTION * tol`) is small compared with the residual. The preconditioner (`preconditioner=`, one of
{py:data}`~dyna_jax.analysis.PRECONDITIONERS`) is the factorization of $\mathbf K$ (the default on the CPU), its
diagonal (Jacobi, the default on the GPU) or one V-cycle of smoothed-aggregation multigrid; $\mathbf K$, $|\mathbf K|$
and the preconditioner are built once per analysis on values without gradient. Without contact and with linear laws
the preconditioner is $\mathbf K^{-1}$ itself, so that every linear solve is exact: one host solve checked by its
residual and refined if needed. The solvers, their stopping rules and their limits are those of {doc}`linear_algebra`.

**Properties.** For a symmetric positive definite Jacobian, Newton's method converges quadratically from a start close
enough to the root. With a frictionless penalty contact the residual is piecewise linear (the penalty energy is convex
and $C^1$, its Hessian jumps where a pair opens or closes), and full steps act as a semi-smooth Newton on the set of
closed pairs {footcite}`qi1993`. No line search is used in this case.

(th-ns-damped)=
## The damped Newton of non-symmetric tangents

**Where it applies.** Every contact whose forces derive from no energy: Coulomb friction and large sliding (forces
along a smoothed normal). The tangent is not symmetric, and whole Newton steps may cycle between stuck and sliding
pairs.

**Algorithm** (`_DampedNewton`, an `optx.AbstractRootFinder` that wraps optimistix's Gauss-Newton loop with a Newton
descent and the search `_WholeThenArmijo`):

1. Predictor (the stuck trial, below).
2. Newton step $\Delta\mathbf y$ solved by the BiCGStab wrapper (or Woodbury's exact solve, {doc}`linear_algebra`).
3. The first `WHOLE_STEPS` steps are taken whole when their residual is finite; afterwards the step length
   $\alpha\in\{1, \tfrac12, \tfrac14, \dots\}$ is the first that satisfies Armijo's rule {footcite}`armijo1966` on the
   merit $\phi(\mathbf y) = \tfrac12|\hat{\mathbf r}(\mathbf y)|^2$, whose slope along a Newton step is
   $-|\hat{\mathbf r}|^2$:

   $$
   \phi(\mathbf y_k + \alpha\Delta\mathbf y) \le \phi(\mathbf y_k) - 0.1\,\alpha\,|\hat{\mathbf r}(\mathbf y_k)|^2 .
   $$ (eq-ns-armijo)

4. Stop on the test {eq}`eq-ns-stop` applied after an accepted step; the steps counted include the rejected trials.

Being declared a root finder (not a least-squares solver), the method keeps the residual $\hat{\mathbf r}$ as its
problem, so that the implicit adjoint solves with $\mathbf J_r$, not with $\mathbf J_r^{\mathsf T}\mathbf J_r$. The
backtracking cannot cycle; whole steps settle the active set fast when they do not cycle; the hybrid takes the best of
both (measured on a block pressed and dragged on a rigid line, `_WholeThenArmijo` in `dyna_jax/analysis/static.py`). The
same pattern of whole steps followed by halvings on the merit serves the semi-smooth Newton of the Lagrange multipliers
({doc}`contact`).

(th-ns-predictor)=
## Predictors

* **Linear predictor.** The first Newton step is the solve with the tangent at the start of the increment (the rest,
  or the previous equilibrium on a path). It also sets the scales {eq}`eq-ns-scaled`.
* **Stuck trial** (friction). At rest every pair is open, so the tangent at the start sees no contact. The predictor
  is the root of the *trial* forces: the pairs closed or touching taken stuck (the elastic trial of the radial return
  of {doc}`contact`), solved `TRIAL_PASSES` times, the closed pairs of each pass those of the root of the previous one.

(th-ns-implicit)=
## Implicit differentiation of the equilibrium

The equilibrium $\mathbf u_f(\boldsymbol\theta)$ is defined by $\mathbf r(\mathbf u_f(\boldsymbol\theta);
\boldsymbol\theta) = \mathbf 0$. Where $\mathbf J_r$ is invertible, the implicit function theorem gives its tangent and,
by transposition, its adjoint {footcite}`griewank2008,blondel2022`:

$$
\dot{\mathbf u}_f = -\mathbf J_r^{-1}\,\frac{\partial\mathbf r}{\partial\boldsymbol\theta}\,\dot{\boldsymbol\theta},
\qquad
\bar{\boldsymbol\theta} = -\Big(\frac{\partial\mathbf r}{\partial\boldsymbol\theta}\Big)^{\mathsf T}\boldsymbol\lambda,
\quad \mathbf J_r^{\mathsf T}\boldsymbol\lambda = \bar{\mathbf u}_f .
$$ (eq-ns-ift)

:::{admonition} Differentiability
:class: dj-differentiable
The root of each increment is differentiated by `optx.ImplicitAdjoint`, with **the same preconditioned linear solver
as the Newton steps** (CG, BiCGStab with the transposed operator, or Woodbury's exact solve): one linear solve per
tangent or per cotangent, whatever the number of Newton iterations, which are **never differentiated**. The
derivative is that of the converged root; its accuracy is that of `tol`. With contact it is the derivative of the
final active set: a pair exactly at $g = 0$ counts as open, a pair exactly on Coulomb's disc as sliding (the
derivative is one-sided at such a kink). Second derivatives follow by differentiating {eq}`eq-ns-ift` again; forward
over reverse (`jax.jacfwd(jax.grad(f))`, `jax.hessian`) works everywhere, reverse over reverse fails along a load path
with friction (penalty or augmented), in JAX's partial evaluation of the `scan`.
:::

(th-ns-path)=
## Load paths and history

A `path` is a dict of named values with a leading axis of increments. The increments are a `jax.lax.scan` whose body
is the equilibrium of one increment under `jax.checkpoint`; its carry is (free displacements, contact state, largest
displacement so far). Each increment starts from the equilibrium of the previous one, the first from rest. The
history (friction slips, large-sliding contact points, augmented multipliers) enters the
residual of the next increment **through the arguments of the root find**, never through its start alone, so that the
implicit adjoint {eq}`eq-ns-ift` differentiates it: the reverse pass goes through the whole path, each root by the
implicit function theorem and each update of the history by automatic differentiation. The values that enter
$\mathbf K$ (moduli, Poisson's ratios, element values) are refused on a path: $\mathbf K$, $|\mathbf K|$ and the
factorization are built once outside the `scan`, so that neither the store of factorizations nor the reverse memory
grows with the increments.

(th-ns-start)=
## A static analysis from a state

The fourth positional argument `start` (a `StaticResult`, or a `TransientState` of one instant) replaces the rest by
what an increment leaves to the next (`dyna_jax/analysis/_static_start.py`): its displacements (the start of the Newton,
without gradient), its history (contact slips, large-sliding contact points, rigid orientation, multipliers), **with**
gradient, and its unit of displacement. A path in two parts is the path in one piece, to round-off. Velocities,
accelerations and forces of a transient state are not read.

(th-ns-mechanisms)=
## Summary of the derivative mechanisms

| Where | Mechanism |
|---|---|
| Newton with penalty contact, friction, Woodbury | `optx.ImplicitAdjoint(linear_solver=` the same wrapper `)` |
| Augmented Lagrangian multipliers ({doc}`contact`) | `optx.fixed_point` with `optx.ImplicitAdjoint` (CG or BiCGStab at `MULTIPLIER_FRACTION` x `tol`) |
| Lagrange multipliers ({doc}`contact`) | `jax.lax.custom_root` on the bordered matrix (its transpose in reverse mode) |
| Reduced model ({doc}`reduction`) | `jax.custom_jvp` + `custom_linear_solve` with Woodbury's push-through inverse |
| Every linear solve ({doc}`linear_algebra`) | `custom_linear_solve`: the backend is never differentiated |
| Load path | `lax.scan` of `jax.checkpoint` bodies |

(th-ns-limits)=
## Limits

* The structure must be held by its prescribed dofs: a stiffness singular on the free dofs fails, and says so.
* Preconditioned by Jacobi or by the multigrid, a Krylov solve of an ill-conditioned model may not reach its
  tolerance: the message says to take `"factorization"` or to raise `tol`. With rotations the round-off of the
  displacements grows with $(L/t)^2$ and the number of cells: on thin, finely meshed strips ($L/t \ge 2000$) the step
  test may not pass, give `tol=1e-8` there (module docstring of `dyna_jax/analysis/static.py`).
* Derivatives at a change of the active set are one-sided; reverse over reverse fails along a path with friction
  (take forward over reverse).

## Implementation and examples

* Files: `dyna_jax/analysis/static.py` (residual, scales, `_DampedNewton`, `_WholeThenArmijo`, `_balanced`,
  `_semismooth`), `dyna_jax/analysis/_static_start.py`.
* Public entry: {py:func}`~dyna_jax.analysis.static_analysis` (`tol`, `max_steps`, `preconditioner`, `backend`,
  `contact_tol`), its result {py:class}`~dyna_jax.analysis.StaticResult`,
  {py:data}`~dyna_jax.analysis.PRECONDITIONERS`.
* Examples: {doc}`/learn/plot_07_static_analysis`, {doc}`/learn/plot_11_sensitivity_analysis`,
  {doc}`/user_guide/static`, {doc}`/user_guide/assembly_and_solvers`, {doc}`/examples/04_contact_hertz`.

```{footbibliography}
```
