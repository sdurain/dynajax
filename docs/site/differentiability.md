# Differentiability

Every analysis of DynaJAX is a JAX function of the numbers of the model. `jax.grad` gives the derivative of any
result with respect to any of them: a modulus, a density, a load, a friction coefficient, a field with one value per
cell, the coordinates of the nodes.

A finite element model answers "what happens?". Its derivative answers "what should change?". It is what an optimizer
needs to fit a model to a test, to choose a thickness, or to train a neural network placed before the simulation. By
finite differences, the gradient with respect to 10 000 moduli costs 10 000 analyses. By the adjoint method below, it
costs about one more linear solve.

## How it works

The parameters are written $\boldsymbol\theta$, the result $\mathbf u$ and the scalar objective $J(\mathbf u,
\boldsymbol\theta)$. DynaJAX never differentiates the iterations of a solver. It differentiates the **equation** that
the solver has solved. The solver can then be any code, on the CPU or on the GPU, and the derivative is that of the
discrete model, to the tolerance of the solve. The proofs are in {doc}`/theory/differentiation`.

### Linear solve

For $\K(\boldsymbol\theta)\,\mathbf u = \mathbf f(\boldsymbol\theta)$, the reverse mode solves one **adjoint** system,
with the factors already computed, then reads every derivative from its solution:

$$
\K^{\mathsf T}\boldsymbol\lambda = \frac{\partial J}{\partial\mathbf u},\qquad
\frac{\dd J}{\dd\theta_i} = \frac{\partial J}{\partial\theta_i}
+ \boldsymbol\lambda^{\mathsf T}\left(\frac{\partial\mathbf f}{\partial\theta_i}
- \frac{\partial\K}{\partial\theta_i}\,\mathbf u\right).
$$

### Nonlinear equilibrium

Contact and friction make the equilibrium nonlinear: $\mathbf r(\mathbf u, \boldsymbol\theta) = \mathbf 0$, solved by
Newton's method. By the implicit function theorem, only the tangent at the solution matters, whatever the number of
iterations:

$$
\left(\frac{\partial\mathbf r}{\partial\mathbf u}\right)^{\mathsf T}\boldsymbol\lambda =
\frac{\partial J}{\partial\mathbf u},\qquad
\frac{\dd J}{\dd\theta_i} = \frac{\partial J}{\partial\theta_i}
- \boldsymbol\lambda^{\mathsf T}\frac{\partial\mathbf r}{\partial\theta_i}.
$$

### Modes

For a simple eigenvalue of $\K\boldsymbol\varphi = \lambda\M\boldsymbol\varphi$, with
$\boldsymbol\varphi^{\mathsf T}\M\boldsymbol\varphi = 1$, the derivative needs no linear solve at all:

$$
\dd\lambda = \boldsymbol\varphi^{\mathsf T}(\dd\K - \lambda\,\dd\M)\,\boldsymbol\varphi .
$$

The derivative of the mode itself takes one more linear system per mode. Complex modes follow the same pattern, with
their left modes.

### Transient

Each time step is an equation $\mathbf g_n(\mathbf y_{n+1}, \mathbf y_n, \boldsymbol\theta) = \mathbf 0$ on the state
$\mathbf y = (\mathbf u, \mathbf v, \mathbf a, \dots)$. The adjoint runs through the steps backwards, from the last one:

$$
\begin{gathered}
\left(\frac{\partial\mathbf g_n}{\partial\mathbf y_{n+1}}\right)^{\mathsf T}\boldsymbol\mu_n =
\bar{\mathbf y}_{n+1}, \\[4pt]
\bar{\mathbf y}_n = \frac{\partial J}{\partial\mathbf y_n}
- \left(\frac{\partial\mathbf g_n}{\partial\mathbf y_n}\right)^{\mathsf T}\boldsymbol\mu_n, \\[4pt]
\frac{\dd J}{\dd\boldsymbol\theta} = \frac{\partial J}{\partial\boldsymbol\theta}
- \sum_n\left(\frac{\partial\mathbf g_n}{\partial\boldsymbol\theta}\right)^{\mathsf T}\boldsymbol\mu_n .
\end{gathered}
$$

The states are needed in reverse order. They are recomputed from a few checkpoints: the memory grows only as the
square root of the number of steps, up to 1 GiB by default. `transient_settings(derivatives=...)` chooses the
direction: `"reverse"` (the default) for `jax.grad`, `"forward"` for `jax.jvp` and `jax.jacfwd`, `"both"` for second
derivatives.

### Contact

A contact force is a function of the displacement, so the rule of the nonlinear equilibrium applies. The law has kinks:
a pair opens or closes, sticks or slides. The derivative is that of the **final status of each pair**. It is exact as
long as a small change of the parameter changes no status.

## What can be differentiated

| Result | `jax.grad` | `jax.jvp` | Second order | With respect to |
|---|---|---|---|---|
| {py:meth}`~dyna_jax.model.Structure.stiffness`, `mass`, `damping`, `load`, `stress_state` | yes | yes | yes | every value, the coordinates |
| {py:func}`~dyna_jax.linalg.factorize`, then `solve` | yes | yes | yes | the matrix and the right-hand side |
| {py:func}`~dyna_jax.analysis.static_analysis` | yes | yes | yes | every value, the load path, the coordinates |
| the same with contact and friction | yes, at fixed statuses | yes, at fixed statuses | `jax.jacfwd(jax.grad(f))` | also friction, penalty, gap, drive |
| {py:func}`~dyna_jax.analysis.modal_analysis`, frequencies | simple eigenvalues | simple eigenvalues | yes | every value of K and M, the coordinates |
| the same, modes | simple eigenvalues | simple eigenvalues | yes | the same |
| the same, complex modes | simple eigenvalues | simple eigenvalues | `jax.jacfwd(jax.grad(f))` | K, C and M, friction through {py:func}`~dyna_jax.analysis.linearize` |
| {py:func}`~dyna_jax.analysis.harmonic_analysis` | yes | yes | `jax.jacfwd(jax.grad(f))` | every value, the frequencies |
| {py:func}`~dyna_jax.analysis.transient_analysis`, implicit | `"reverse"` | `"forward"` | `"both"` | every value, the path, the start |
| the same, central differences or an adaptive Diffrax solver | `"reverse"` | `"forward"` | no | the same |
| a {py:class}`~dyna_jax.reduction.ReducedModel` | yes | yes | yes | its loads, friction, gaps, penalties |

What has no derivative:

| Step | What to do |
|---|---|
| the mesh, the regions, the choice of a law or of a formulation, `Setup.build` | build another model |
| the number of modes, of steps or of iterations | they are settings, fixed before the computation |
| {py:func}`~dyna_jax.reduction.static_basis`, {py:func}`~dyna_jax.reduction.concatenate_basis`, {py:func}`~dyna_jax.reduction.homotopy_basis`, `reduce` of a structure | project a differentiable matrix: `reduce(basis, structure.stiffness(values))` |
| the modes of a repeated eigenvalue (a square section, a disc), and each of its frequencies taken alone | differentiate a quantity that does not depend on the basis of the pair, as the sum of its two eigenvalues |
| the instant where a contact changes its status | the derivative is one-sided there |

## Example: find a field of moduli

A thin plate is clamped on its left side and pulled on its right side. Somewhere in it the material is softer. The
displacement is measured at every node, with 0.2 % of noise. Where is the soft spot?

The unknowns are the moduli of the 450 cells. The objective is the misfit to the measurement, plus a small penalty on
the jumps between neighbouring cells, which keeps the noise out of the field:

$$
J(\mathbf p) = \sum_a\frac{|\mathbf u_a(\mathbf E) - \mathbf u_a^{\text{meas}}|^2}{u_{\max}^2}
+ \alpha\sum_{(c,c')}(p_c - p_{c'})^2,\qquad E_c = E_0\,e^{p_c}.
$$

The exponential keeps every modulus positive. First the model, and the measurement made from a known field:

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import dyna_jax as dj

nx, ny = 30, 15                                            # a plate of 2 m x 1 m
X, Y = np.meshgrid(np.linspace(0, 2, nx + 1), np.linspace(0, 1, ny + 1))
nodes = np.stack([X.ravel(), Y.ravel()], axis=1)
first = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
cells = np.stack([first, first + 1, first + nx + 2, first + nx + 1], axis=1)
mesh = dj.model.Mesh(nodes, {"quad4": cells}).with_sets(node_sets={
    "left": np.flatnonzero(nodes[:, 0] == 0),
    "right": np.flatnonzero(nodes[:, 0] == 2)})

setup = dj.model.Setup(mesh)
setup.elements("plate", formulation="plane_stress", thickness=0.01)
setup.material("sheet", E=70e9, nu=0.33)
setup.displacement("clamp", nodes="left", x=0.0, y=0.0)
setup.force("pull", nodes="right", x=1e5, y=-2e4, total=True)
structure = setup.build()


def displacement(E):                                       # E: one modulus per cell
    result = dj.analysis.static_analysis(structure, {"sheet.E": E})
    return result.displacement


centre = nodes[cells].mean(axis=1)
distance2 = ((centre - np.array([1.1, 0.5])) ** 2).sum(axis=1)
E_true = 70e9 * (1 - 0.6 * np.exp(-distance2 / 0.06))      # the soft spot
exact = displacement(E_true)
largest = jnp.abs(exact).max()
noise = np.random.default_rng(0).normal(size=nodes.shape)
measured = exact + 2e-3 * largest * noise
```

Then the objective and its gradient, given to a standard optimizer of SciPy:

```python
@jax.jit
@jax.value_and_grad
def objective(p):
    misfit = (displacement(70e9 * jnp.exp(p)) - measured) / largest
    field = p.reshape(ny, nx)
    jumps = (jnp.sum(jnp.diff(field, axis=0) ** 2)
             + jnp.sum(jnp.diff(field, axis=1) ** 2))
    return jnp.sum(misfit ** 2) + 1e-4 * jumps


found = minimize(objective, np.zeros(nx * ny), jac=True, method="L-BFGS-B",
                 options={"maxiter": 300})
E_found = 70e9 * np.exp(found.x)
error = np.abs(E_found / E_true - 1).mean()
print(f"{found.nfev} evaluations, mean error of the moduli {error:.1%}")
assert error < 0.06                                        # measured 4.1 %
```

```{image} /_static/theory/identified-field-light.png
:class: only-light
:alt: The moduli of the plate: the true field, the identified one, and the gradient of the objective at the start.
```

```{image} /_static/theory/identified-field-dark.png
:class: only-dark
:alt: The moduli of the plate: the true field, the identified one, and the gradient of the objective at the start.
```

The optimizer finds the soft spot in less than 150 evaluations. Each one is an analysis and its gradient: one
factorization and three solves for 450 derivatives. The figure also shows the gradient at the first iteration, when
every modulus is 70 GPa. It is positive almost everywhere: the model is too stiff. It is largest near the clamp, where
the modulus weighs most on the displacement, and it does not show the spot yet. The optimizer finds the place by
combining the gradients of its iterations.

## Many cases at once: `jax.vmap`

`jax.vmap` turns a function of one case into a function of a batch, and composes with `jax.grad`. The structure is
shared, only the values change:

```python
def stretch(structure, values):
    result = dj.analysis.static_analysis(structure, values)
    return result.displacement[:, 0].max()


moduli = jnp.array([60e9, 70e9, 80e9])
batch = jax.vmap(stretch, in_axes=(None, 0))(structure, {"sheet.E": moduli})
slopes = jax.vmap(lambda E: jax.grad(stretch, 1)(structure, {"sheet.E": E}))(moduli)
# linear elasticity: the displacement is proportional to 1/E, so du/dE = -u/E
assert np.allclose(slopes["sheet.E"], -batch / moduli, rtol=1e-6)
```

{py:func}`~dyna_jax.doe.run` does the same by batches for a design of experiments, with the results in memory or on
disk ({doc}`/analyses/design_of_experiments`).

## Good practice

* **Which mode?** One output and many parameters: `jax.grad`. Many outputs and a few parameters: `jax.jacfwd`. Second
  derivatives: `jax.jacfwd(jax.grad(f))`.
* **Pass the structure as an argument**, `f(structure, values)`. Captured by a compiled function, its arrays become
  constants, and each structure compiles again.
* **Write the objective with `jax.numpy`.** `np.asarray` and `float()` fail on a traced value. An `if` on it fails under
  `jax.jit` and `jax.vmap`.
* **Tighten the tolerance, not the step.** The derivative is as accurate as the solve: `tol=` of the analyses, and
  `contact_tol=` with the augmented Lagrangian.
* **Check a gradient** with an identity when there is one (above, $\dd u/\dd E = -u/E$). Otherwise use a central
  difference with a relative step near $10^{-3}$, whose two ends keep the same contact statuses.
  {doc}`/verification/gradients` has such checks for every analysis.
* **Normalize sensitivities** before you compare them: $\theta\,(\partial J/\partial\theta)/J$ has no unit.
