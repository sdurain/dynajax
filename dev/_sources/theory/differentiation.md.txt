# Differentiation

This page proves the derivative rules of DynaJAX and gives their conditions. {doc}`/differentiability` is the
introduction: why, what, and an example. The support of each function under each transformation is in
{doc}`/api/transformations`. The symbols are in {ref}`th-notation`: $\boldsymbol\theta$ are the values, $J$ a scalar
objective, $\dot{(\cdot)}$ a tangent and $\bar{(\cdot)}$ a cotangent.

(th-ad-principles)=
## Principles

**Discretize, then differentiate.** The derivative is that of the discrete equations, the ones that the program solves.
It is what a finite difference of the program converges to {footcite}`griewank2008`.

**The equation, not the algorithm.** A solution is defined by its equation. How the solver found it has no influence on
how it changes. A linear system, a nonlinear equilibrium, an eigenvalue and a time step each have one rule. The
iterations, the factorizations and the preconditioners carry no derivative, and may run outside JAX.

**The values vary, the model does not.** The mesh, the regions, the laws and the pairs of the contact are fixed when the
model is built. The numbers of the declarations vary, and the coordinates of the nodes.

(th-ad-modes)=
## Forward and reverse modes

A program computes $\mathbf y = \mathbf F(\boldsymbol\theta)$, of derivative matrix $\mathbf F'$. The two modes multiply
this matrix by a vector, from the right or from the left {footcite}`griewank2008,bradbury2018`:

$$
\dot{\mathbf y} = \mathbf F'\,\dot{\boldsymbol\theta}\quad\text{(forward, \texttt{jax.jvp})},\qquad
\bar{\boldsymbol\theta} = \mathbf F'^{\mathsf T}\,\bar{\mathbf y}\quad\text{(reverse, \texttt{jax.grad})} .
$$ (eq-ad-modes)

One forward pass gives the derivative of every output with respect to one parameter. One reverse pass gives the
derivative of one output with respect to every parameter. With one objective and many parameters, take the reverse
mode; with few parameters and many outputs, `jax.jacfwd`.

(th-ad-linear)=
## Linear systems

**Formulation.** $\mathbf A(\boldsymbol\theta)\,\mathbf x = \mathbf b(\boldsymbol\theta)$.

**Forward.** Differentiate both sides, $\dot{\mathbf A}\mathbf x + \mathbf A\dot{\mathbf x} = \dot{\mathbf b}$, then
solve.

**Reverse.** The change of the objective is $\dd J = \bar{\mathbf x}^{\mathsf T}\dot{\mathbf x} = \bar{\mathbf
x}^{\mathsf T}\mathbf A^{-1}(\dot{\mathbf b} - \dot{\mathbf A}\mathbf x)$. Let $\boldsymbol\lambda$ be the solution of
the adjoint system $\mathbf A^{\mathsf T}\boldsymbol\lambda = \bar{\mathbf x}$. Then $\dd J =
\boldsymbol\lambda^{\mathsf T} \dot{\mathbf b} - \boldsymbol\lambda^{\mathsf T}\dot{\mathbf A}\mathbf x$, and the
cotangents are read term by term:

$$
\dot{\mathbf x} = \mathbf A^{-1}\left(\dot{\mathbf b} - \dot{\mathbf A}\,\mathbf x\right),\qquad
\mathbf A^{\mathsf T}\boldsymbol\lambda = \bar{\mathbf x},\quad \bar{\mathbf b} = \boldsymbol\lambda,\quad
\bar A_{ij} = -\lambda_i\,x_j .
$$ (eq-ad-linear)

Only the stored entries of $\mathbf A$ need $\bar A_{ij}$. In structural terms, $\boldsymbol\lambda$ is the displacement
of the same structure under the virtual load $\partial J/\partial\mathbf u$: when $J$ is the displacement of one point,
the virtual load is a unit force at this point.

**Algorithm.** `jax.lax.custom_linear_solve` receives the product with $\mathbf A$, written in JAX, and the two solves,
with $\mathbf A$ and $\mathbf A^{\mathsf T}$, on the same factors. JAX derives {eq}`eq-ad-linear` from them, and the
higher orders by applying it again.

**Complex systems.** JAX transposes without conjugating: the adjoint uses $\mathbf A^{\mathsf T}$, not $\mathbf
A^{\mathsf H}$.

(th-ad-implicit)=
## Nonlinear equilibria

**Formulation.** $\mathbf r(\mathbf u, \boldsymbol\theta) = \mathbf 0$, with a regular tangent $\mathbf J_r =
\partial\mathbf r/\partial\mathbf u$ at the solution. The implicit function theorem says that $\mathbf u$ is then a
differentiable function of $\boldsymbol\theta$. Differentiating the equation gives $\mathbf J_r\dot{\mathbf u} +
(\partial\mathbf r/\partial\boldsymbol\theta)\,\dot{\boldsymbol\theta} = \mathbf 0$: this is a linear system, and the
rules above apply {footcite}`blondel2022`:

$$
\dot{\mathbf u} = -\mathbf J_r^{-1}\frac{\partial\mathbf r}{\partial\boldsymbol\theta}\,\dot{\boldsymbol\theta},\qquad
\mathbf J_r^{\mathsf T}\boldsymbol\lambda = \bar{\mathbf u},\quad
\bar{\boldsymbol\theta} = -\left(\frac{\partial\mathbf r}{\partial\boldsymbol\theta}\right)^{\mathsf T}
\boldsymbol\lambda .
$$ (eq-ad-ift)

One linear solve per derivative, whatever the number of Newton iterations.

```{list-table} How each solver applies the rule
:header-rows: 1
:widths: 34 30 36

* - Solver
  - Equation differentiated
  - Linear solve
* - Newton: no contact, penalty, friction
  - the equilibrium
  - the solver of the Newton steps: exact, conjugate gradient or BiCGStab
* - Lagrange multipliers
  - the system {eq}`eq-ct-bordered`
  - its factorization, transposed in reverse
* - augmented Lagrangian
  - the fixed point of the multipliers
  - conjugate gradient or BiCGStab; each product solves a linear system of the equilibrium
* - reduced model
  - {eq}`eq-rd-rows`
  - a small dense inverse
```

**Accuracy.** The rule is exact at the exact solution. At a solution found to a tolerance, the derivative has an error
of about this tolerance. It matters most for the augmented Lagrangian: take `contact_tol=1e-9`, or
`method="lagrange"`.

(th-ad-paths)=
### Load paths

Each increment depends on the state $\mathbf s_{n-1}$ left by the previous one ({eq}`eq-ns-path`). The state is an
argument of the equation, so {eq}`eq-ad-ift` also gives its cotangent $\bar{\mathbf s}_{n-1}$, which the reverse mode
carries back to the previous increment. The increments are solved again during the reverse pass, so that the memory
stays small.

(th-ad-eigen)=
## Eigenvalues and modes

**Real eigenvalues.** Differentiate $\K\boldsymbol\varphi = \lambda\M\boldsymbol\varphi$:

$$
(\K - \lambda\M)\,\dd\boldsymbol\varphi + (\dd\K - \lambda\,\dd\M - \dd\lambda\,\M)\,\boldsymbol\varphi = \mathbf 0 .
$$ (eq-ad-eigen-differential)

Multiply on the left by $\boldsymbol\varphi^{\mathsf T}$. The first term vanishes, because $\K$ and $\M$ are symmetric
and $(\K - \lambda\M)\boldsymbol\varphi = \mathbf 0$. With $\boldsymbol\varphi^{\mathsf T}\M\boldsymbol\varphi = 1$,
what remains is $\dd\lambda = \boldsymbol\varphi^{\mathsf T}(\dd\K - \lambda\,\dd\M)\boldsymbol\varphi$
{footcite}`fox1968`. No system is solved.

**Real modes.** {eq}`eq-ad-eigen-differential` cannot be solved alone, since $\K - \lambda\M$ is singular along
$\boldsymbol\varphi$. The derivative of the normalization gives the missing equation {footcite}`nelson1976`:

$$
\begin{gathered}
\begin{bmatrix}\K - \lambda\M & \M\boldsymbol\varphi\\ \boldsymbol\varphi^{\mathsf T}\M & 0\end{bmatrix}
\begin{bmatrix}\dd\boldsymbol\varphi\\ \eta\end{bmatrix}
=
\begin{bmatrix}-(\dd\K - \lambda\,\dd\M - \dd\lambda\,\M)\,\boldsymbol\varphi\\
-\tfrac12\,\boldsymbol\varphi^{\mathsf T}\dd\M\,\boldsymbol\varphi\end{bmatrix} , \\[4pt]
\eta = 0 .
\end{gathered}
$$ (eq-ep-bordered)

The bordered matrix is regular when $\lambda$ is simple. Lanczos factorizes it on the CPU, one per mode; the dense
method does it in JAX; LOBPCG solves the same equations by a conjugate gradient, on the vectors orthogonal to the
modes already computed. These systems are not built when only the eigenvalues are used.

**Complex modes** {footcite}`andrew1993`. With $\mathbf T(\lambda) = \lambda^2\M + \lambda\C + \K$, $\mathbf T' =
2\lambda\M + \C$, and $\dd\mathbf T = \lambda^2\dd\M + \lambda\,\dd\C + \dd\K$, the same steps with the left mode
$\boldsymbol\psi$, normalized by $\boldsymbol\psi^{\mathsf T}\mathbf T'\boldsymbol\varphi = 1$, give

$$
\begin{gathered}
\dd\lambda = -\boldsymbol\psi^{\mathsf T}\dd\mathbf T\,\boldsymbol\varphi, \\[4pt]
\begin{bmatrix}\mathbf T(\lambda) & \mathbf T'\boldsymbol\varphi\\ \mathbf e_p^{\mathsf T} & 0\end{bmatrix}
\begin{bmatrix}\dd\boldsymbol\varphi\\ \dd\lambda\end{bmatrix} =
\begin{bmatrix}-\dd\mathbf T\,\boldsymbol\varphi\\ 0\end{bmatrix} ,
\end{gathered}
$$ (eq-ep-complex-derivative)

where $\mathbf e_p$ keeps the component $p$ of the mode, the largest, equal to 1. The transposed matrix gives the
derivative of the left mode. The normalization of the result is applied afterwards.

**Repeated eigenvalues.** When two eigenvalues are equal, any combination of their modes is a mode. The bordered
matrix is singular, and the derivative of the modes does not exist, nor that of each eigenvalue alone; their sum has
one. When a derivative is taken, DynaJAX emits a `RuntimeWarning` if two computed eigenvalues are closer than
$10^{-8}$, in relative value. With Lanczos, the derivative of *any* mode of the analysis then raises
{py:class}`~dyna_jax.linalg.SingularMatrixError`; the dense method and LOBPCG return numbers that mean nothing. Take a
quantity that does not depend on the choice of the modes, like the sum of the two eigenvalues, or break the symmetry.

(th-ad-transient)=
## Time integration

**Formulation.** Each step solves $\mathbf g_n(\mathbf y_{n+1}, \mathbf y_n, \boldsymbol\theta) = \mathbf 0$, with
$\mathbf y = (\mathbf u, \mathbf v, \mathbf a, \dots)$. It is an equation, so {eq}`eq-ad-ift` applies with the
parameters $(\mathbf y_n, \boldsymbol\theta)$. From the last step to the first {footcite}`giles2008`:

$$
\begin{gathered}
\left(\frac{\partial\mathbf g_n}{\partial\mathbf y_{n+1}}\right)^{\mathsf T}\boldsymbol\mu_n
= \bar{\mathbf y}_{n+1}, \\[4pt]
\bar{\mathbf y}_n = \frac{\partial J}{\partial\mathbf y_n}
- \left(\frac{\partial\mathbf g_n}{\partial\mathbf y_n}\right)^{\mathsf T}\boldsymbol\mu_n, \\[4pt]
\bar{\boldsymbol\theta} = \frac{\partial J}{\partial\boldsymbol\theta}
- \sum_n\left(\frac{\partial\mathbf g_n}{\partial\boldsymbol\theta}\right)^{\mathsf T}\boldsymbol\mu_n .
\end{gathered}
$$ (eq-ad-transient)

**Algorithm.** The reverse pass needs the states in reverse order. Diffrax {footcite}`kidger2021` keeps a few of them,
the *checkpoints*, and computes the others again.

```{list-table}
:header-rows: 1
:widths: 20 36 44

* - `derivatives=`
  - Use
  - Memory
* - `"reverse"` (default)
  - `jax.grad`
  - $\lfloor\sqrt{2n}\rfloor$ checkpoints for $n$ steps, 447 when $n$ is not known before; at most 1 GiB
* - `"forward"`
  - `jax.jvp`, `jax.jacfwd`, `doe.run(gradients=True)`
  - that of the analysis, for each parameter
* - `"both"`
  - second derivatives, `jax.jacfwd(jax.grad(f))`
  - every step; refused for the central differences and the adaptive solvers
```

`checkpoints=` sets another number: fewer checkpoints take less memory and more time.

**Limits.** The sizes and the number of the steps have no derivative. In a chaotic motion, with many impacts, the
gradient of the computed trajectory is exact but grows with the length of the window.

The harmonic analysis works frequency by frequency: in reverse, each frequency is factorized again rather than kept.

(th-ad-nonsmooth)=
## Contact and other kinks

A contact force is continuous, but its slope jumps when a pair opens, closes, or starts to slide. Let $\mathcal A$ be
the states of the pairs at the solution. The derivative returned is

$$
\frac{\partial\mathbf u}{\partial\boldsymbol\theta} = -\mathbf J_{\mathcal A}^{-1}\,
\frac{\partial\mathbf r_{\mathcal A}}{\partial\boldsymbol\theta} ,
$$ (eq-ad-active-set)

the derivative of the problem with these states fixed. It is exact as long as a small change of $\boldsymbol\theta$
does not change $\mathcal A$. At a change, it is the derivative of one side: a pair exactly at $g = 0$ counts as open,
a pair exactly at Coulomb's limit as sliding.

**Contact points.** In large sliding, the closest point $\boldsymbol\xi$ is itself the
solution of an equation, the stationarity of {eq}`eq-ct-closest-point`. With $\boldsymbol\rho(\boldsymbol\xi,
\boldsymbol x) = \mathbf 0$ this equation and $\mathbf H = \partial\boldsymbol\rho/\partial\boldsymbol\xi$:

$$
\dd\boldsymbol\xi = -\mathbf H^{-1}\,\frac{\partial\boldsymbol\rho}{\partial\boldsymbol x}\,\dd\boldsymbol x .
$$ (eq-ct-projection)

On an edge of the facet, only the direction of the edge is free.

**Other kinks.** The principal stresses have no derivative where two of them are equal. The stress of von Mises has one
everywhere, except at a purely hydrostatic stress, where DynaJAX returns a finite value.

(th-ad-shape)=
## Shape derivatives

`structure.with_nodes(X)` is the same model on other coordinates $\mathbf X$, with the same cells. The gradients of
the shape functions, the volumes, the loads and the gaps are computed again in JAX, so that any result is
differentiable with respect to $\mathbf X$.

**Limits.** The contact pairs keep the facets and the points found at the build. Coordinates that would change the
coefficients of a connection, of a bond or of a cylindrical frame are refused. Inside `jax.grad` they cannot be
checked: a WARNING says that the coefficients stay those of the build. A gap given by `gap=` does not depend on the
shape. The gradient is per node: in a shape optimization, move the nodes by a few smooth parameters, or the mesh
folds.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Structure.with_nodes`.
:::

(th-ad-static)=
## Reduced models

The basis is computed outside JAX. {py:func}`~dyna_jax.reduction.static_basis`,
{py:func}`~dyna_jax.reduction.concatenate_basis`, {py:func}`~dyna_jax.reduction.homotopy_basis` and `reduce` of a
structure raise an error inside `jax.grad`, `jax.vmap` and `jax.jit`. The analyses of a reduced model are
differentiable with respect to its live values ({ref}`th-rd-static`).

(th-ad-second)=
## Second derivatives

The rules above are JAX functions, so they can be differentiated again. Take the forward mode over the reverse mode,
`jax.jacfwd(jax.grad(f))`, which is also what `jax.hessian` does. A transient analysis needs `derivatives="both"`. The
reverse mode over the reverse mode fails on a load path with friction, except with the Lagrange multipliers.

(th-ad-verification)=
## Checking a gradient

**Finite differences.** The central difference of step $h$ has two errors, one that decreases with $h$ and one that
increases:

$$
\left|\frac{J(\theta + h) - J(\theta - h)}{2h} - J'(\theta)\right| \lesssim \frac{h^2}{6}|J'''| +
\frac{\varepsilon\,|J|}{h} .
$$ (eq-ad-fd)

$\varepsilon$ is the relative error of $J$: that of the solver, not only the round-off. With the default tolerances, a
relative step of $10^{-3}$ is a good start. No step gives more than about six digits, so a difference at this level
does not mean that the gradient is wrong. With contact, both ends must have the same states of the pairs.

**Exact identities.** Some derivatives are known without any computation, from the units. In a linear structure under
given forces, with one modulus $E_c$ and one density $\rho_c$ per cell, a quantity $J$ proportional to the
displacement and a frequency $f$ satisfy

$$
\sum_c E_c\frac{\partial J}{\partial E_c} = -J,\qquad
\sum_c E_c\frac{\partial f}{\partial E_c} = \frac f2,\qquad
\sum_c \rho_c\frac{\partial f}{\partial\rho_c} = -\frac f2 .
$$ (eq-ad-euler)

They hold to the tolerance of the solver. The first one fails as soon as a factor is missing in the objective.

**Forward against reverse.** For any direction $\dot{\boldsymbol\theta}$, `jax.jvp` and the product of `jax.grad` with
$\dot{\boldsymbol\theta}$ must agree.

The checks of the library are in {doc}`/verification/gradients`.

(th-ad-sensitivity)=
## Normalized sensitivities

To compare parameters of different units, use $(\theta_i/J)\,\partial J/\partial\theta_i$: the
change of $J$ in percent for a change of $\theta_i$ of one percent. For a field, divide the gradient of each cell by
its volume before drawing it, or the large cells look more important than they are.

```{footbibliography}
```
