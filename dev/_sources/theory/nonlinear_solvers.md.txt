# Static equilibrium

A static analysis finds the displacement at which the internal forces balance the loads and the contact forces. Without
contact this is one linear system. With contact the equations are nonlinear, and Newton's method solves them. This page
gives the residual, the iterations, the stopping test and the load paths. The linear systems are in
{doc}`linear_algebra`, the contact forces in {doc}`contact`, the symbols in {ref}`th-notation`.

(th-ns-equilibrium)=
## The equation

**Hypotheses.** The loads are slow enough to neglect the inertia. The supports stop every rigid motion. The strains are
small and the materials linear.

**Formulation.** On the free dofs, the residual is

$$
\mathbf r(\mathbf u_f;\boldsymbol\theta) = \K\,\mathbf u_f + \mathbf r_{\text{imp}} - \mathbf f
- \mathbf f_c(\mathbf u_f) = \mathbf 0 .
$$ (eq-ns-residual)

$\mathbf r_{\text{imp}} = \K_{fp}\mathbf u_p$ comes from the prescribed displacements ({eq}`eq-fe-lifting`). With
linear relations the same equation holds for the retained dofs $\mathbf q$ ({eq}`eq-fe-relations-projected`). The
contact forces $\mathbf f_c$ are the only nonlinear term. Without friction and in small sliding they derive from an
energy, $\mathbf f_c = -\nabla E_c$, and the equilibrium is the minimum of the total energy. With friction, or with
large sliding, no energy exists and the tangent $\mathbf J_r = \partial\mathbf r/\partial\mathbf u_f$ is not
symmetric.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.static_analysis`. It takes a {py:class}`~dyna_jax.model.Structure`, a
{py:class}`~dyna_jax.reduction.ReducedModel` ({doc}`reduction`), or a {py:class}`~dyna_jax.model.MatrixModel`, which has
no contact. Guide: {doc}`/analyses/static`.
:::

(th-ns-newton)=
## Newton's method

**Formulation.** Each iteration replaces the residual by its tangent and solves a linear system:

$$
\mathbf J_r(\mathbf u^{(k)})\,\Delta\mathbf u = -\mathbf r(\mathbf u^{(k)}),\qquad
\mathbf u^{(k+1)} = \mathbf u^{(k)} + \alpha\,\Delta\mathbf u .
$$ (eq-ns-newton)

**Algorithm without friction** ($\alpha = 1$):

1. solve once with the stiffness at the start of the increment: this is the predictor $\mathbf u^{(0)}$;
2. solve {eq}`eq-ns-newton`: exactly by Woodbury's formula when $\K$ is factorized (the default on the CPU) and the
   contact dofs are few ({ref}`th-la-woodbury`), by the preconditioned conjugate gradient otherwise;
3. stop when the test {eq}`eq-ns-stop` holds; after `max_steps` iterations the analysis raises an error.

With a frictionless penalty the residual is linear by pieces: each set of closed pairs has its own tangent. The
iterations look for the right set, and the solution is exact once it is found {footcite}`qi1993`. The problem is convex,
and full steps are enough. Without contact, the predictor is already the solution.

With a penalty or the augmented Lagrangian, $\mathbf J_r$ is not assembled. The solver needs only its product with a
vector: the product by $\K$ plus the contact terms, which JAX gives (`jax.linearize`). The preconditioner decides the
rest:

* `"factorization"`, the default on the CPU: $\K$ is factorized once and serves all the iterations. Up to 1024 contact
  dofs, within the other limits given in {ref}`th-la-woodbury`, Woodbury's formula makes each solve exact. Beyond, the
  factors precondition the Krylov solver.
* `"jacobi"`, the default on the GPU: the diagonal of $\K$, by blocks on the contact dofs ({ref}`th-la-krylov`).

With a Krylov solver the inner systems are solved to a tolerance: this is an *inexact* Newton method
{footcite}`dembo1982`. The Lagrange multipliers assemble and factorize a bordered matrix at each iteration
({ref}`th-ct-solvers`).

(th-ns-damped)=
### With friction or large sliding

Full steps may cycle between sticking and sliding. Three things change:

1. **Predictor.** At rest every pair is open, and the tangent does not see the contact. The predictor takes the closed
   pairs as sticking, and solves twice: the second solve uses the closed pairs of the first.
2. **Linear solver.** The tangent is not symmetric. Woodbury's formula still gives the exact solution; where a Krylov
   solver is needed, BiCGStab replaces the conjugate gradient.
3. **Step length.** The first 5 steps are full. After that, $\alpha$ is the first of $1, \tfrac12, \tfrac14, \dots$ that
   decreases the residual enough (Armijo's rule {footcite}`armijo1966`), with $\phi(\mathbf u) = \tfrac12
   |\hat{\mathbf r}(\mathbf u)|^2$:

$$
\phi(\mathbf u^{(k)} + \alpha\Delta\mathbf u) \le \phi(\mathbf u^{(k)}) - 0.1\,\alpha\,
|\hat{\mathbf r}(\mathbf u^{(k)})|^2 .
$$ (eq-ns-armijo)

The augmented Lagrangian and the Lagrange multipliers add their own unknowns to this scheme: {ref}`th-ct-solvers`.

(th-ns-scales)=
## Stopping test

**Formulation.** Forces and displacements have different units and sizes. The problem is solved in scaled variables,
$\mathbf y = \mathbf u_f/u_{\text{ref}}$ and $\hat{\mathbf r} = \mathbf r/f_{\text{ref}}$. The iterations stop when the
residual and the last step are both small, component by component:

$$
\max_i |r_i| \le \mathrm{tol}\, f_{\text{ref}}
\quad\text{and}\quad
|\Delta u_i| \le \mathrm{tol}\,(u_{\text{ref}} + |u_i|)\ \text{ for every } i .
$$ (eq-ns-stop)

* $f_{\text{ref}}$ is the largest force of the increment: loads, prescribed displacements, contact, and internal forces
  of the predictor. With beams or shells it is also at least the round-off of $\K\mathbf u$, divided by `tol`.
* $u_{\text{ref}}$ is 100 times the largest displacement of the predictor, or of the increments already done. The step
  test is looser than the force test, because the round-off of a displacement is amplified by the condition number of
  $\K$.

The default is `tol=1e-10`, with at most `max_steps=50` iterations per increment. The inner linear systems are solved to
$0.1\,\mathrm{tol}$.

**Limits.** On very thin shells and slender beams the round-off alone may exceed the test, and `tol=1e-8` is then the
right setting. With the Jacobi or the multigrid preconditioner, the linear solver may fail to converge on a badly
conditioned model: the message says to take `preconditioner="factorization"`.

:::{admonition} In DynaJAX
:class: tip
`tol=`, `max_steps=`, `preconditioner=` and `backend=` of {py:func}`~dyna_jax.analysis.static_analysis`; `contact_tol=`
for the gap of the augmented Lagrangian.
:::

(th-ns-path)=
## Load paths

**Formulation.** Friction depends on the history: the final state of a press followed by a drag is not that of both
loads at once. A path gives the values at the increments $1, \dots, m$, and each increment solves

$$
\mathbf r(\mathbf u_n;\ \boldsymbol\theta_n,\ \mathbf s_{n-1}) = \mathbf 0,\qquad
\mathbf s_n = \mathbf S(\mathbf u_n;\ \boldsymbol\theta_n,\ \mathbf s_{n-1}),
$$ (eq-ns-path)

where $\mathbf s_n$ is the state of the contact: friction slips, contact points of large sliding, multipliers. Each
increment starts from the previous equilibrium, and the first one from rest.

**Algorithm.** One `jax.lax.scan` over the increments. $\K$ and its factorization are computed once, before the path.
The values that change $\K$, like a modulus, are therefore refused on a path.

**Limits.** The friction is that of a succession of equilibria: no speed and no inertia. Only a contact with
`drive=` takes the friction of a steady sliding, in the direction given ({ref}`th-ct-steady`). The result depends on the
increments when the direction of sliding changes between them.

(th-ns-start)=
### Starting from a state

`start=` continues an earlier analysis. It brings the displacements, the state $\mathbf s$ of the contact and the scale
$u_{\text{ref}}$. A path cut in two parts gives the result of the whole path, to round-off. The velocities of a
transient state are not read.

:::{admonition} In DynaJAX
:class: tip
`path={"<name>": values}` and `start=` of {py:func}`~dyna_jax.analysis.static_analysis`. `start` is a
{py:class}`~dyna_jax.analysis.StaticResult` or a {py:class}`~dyna_jax.analysis.TransientState`.
:::

(th-ns-implicit)=
## Derivatives

The equilibrium is differentiated as an equation, not as a sequence of iterations. One linear solve with
$\mathbf J_r^{\mathsf T}$ at the solution gives the gradient with respect to every parameter ({eq}`eq-ad-ift`). Along a
path, the gradient goes back through the increments, one solve each. The derivative is that of the final set of closed,
sticking and sliding pairs. Proofs and details: {ref}`th-ad-implicit` and {ref}`th-ad-nonsmooth`.

(th-ns-limits)=
## Limits

* Static equilibria of linear materials in small displacements, with or without contact: no buckling, no plasticity.
* A structure that is not held fails: its stiffness is singular ({ref}`th-la-singular`).

```{footbibliography}
```
