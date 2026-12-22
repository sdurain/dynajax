# Theory

This page summarizes what DynaJAX computes: the mechanical problem, the finite element method, the types of analysis,
contact, model reduction and the linear solvers. Each section gives the equation, the functions that solve it, and a
link to the page with the full formulation, the algorithm and its limits. The symbols are in the last section.

## Mechanics

```{image} /_static/theory/continuum-light.png
:class: only-light
:alt: A body held on one part of its boundary and loaded on another, and its mesh with one cell and one node marked.
```

```{image} /_static/theory/continuum-dark.png
:class: only-dark
:alt: A body held on one part of its boundary and loaded on another, and its mesh with one cell and one node marked.
```

### Kinematics

A body $\Omega$ moves by the displacement field $\boldsymbol u$. Displacements and rotations are small, so the strain
is the symmetric part of the gradient, and the equilibrium is written on the initial geometry:

$$
\boldsymbol\varepsilon = \tfrac12\left(\nabla\boldsymbol u + \nabla\boldsymbol u^{\mathsf T}\right).
$$

### Balance of momentum

The stress $\boldsymbol\sigma$ balances the body force $\boldsymbol b$ and the inertia. The displacement is prescribed
on $\Gamma_u$, the traction on $\Gamma_t$:

$$
\operatorname{div}\boldsymbol\sigma + \boldsymbol b = \rho\,\ddot{\boldsymbol u}\ \text{ in }\Omega,\qquad
\boldsymbol u = \bar{\boldsymbol u}\ \text{ on }\Gamma_u,\qquad
\boldsymbol\sigma\boldsymbol n = \bar{\boldsymbol t}\ \text{ on }\Gamma_t .
$$

### Materials

A material is an energy density $\psi(\boldsymbol\varepsilon)$. Its gradient is the stress, its second derivative the
tangent. For an isotropic material, with Lamé's constants $\lambda$ and $\mu$:

$$
\psi = \tfrac{\lambda}{2}\operatorname{tr}(\boldsymbol\varepsilon)^2
+ \mu\,\boldsymbol\varepsilon:\boldsymbol\varepsilon,\qquad
\boldsymbol\sigma = \frac{\partial\psi}{\partial\boldsymbol\varepsilon}
= \lambda\operatorname{tr}(\boldsymbol\varepsilon)\,\boldsymbol I + 2\mu\,\boldsymbol\varepsilon .
$$

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.material` declares the law: `law="isotropic_elastic"` (the default) or
`"orthotropic_elastic"`. A new law is one function, the energy: JAX computes the stress and the tangent.
Details: {doc}`constitutive_laws`.
:::

## Finite elements

### Weak form

Multiply the balance by a virtual displacement $\delta\boldsymbol u$, zero on $\Gamma_u$, and integrate by parts. The
second derivatives disappear, and the traction enters by itself:

$$
\int_\Omega\rho\,\ddot{\boldsymbol u}\cdot\delta\boldsymbol u\,\dd V
+ \int_\Omega\boldsymbol\sigma:\delta\boldsymbol\varepsilon\,\dd V
= \int_\Omega\boldsymbol b\cdot\delta\boldsymbol u\,\dd V
+ \int_{\Gamma_t}\bar{\boldsymbol t}\cdot\delta\boldsymbol u\,\dd S .
$$

### Shape functions and quadrature

The body is cut into cells. In each cell, the displacement and the position are interpolated from the nodes by the same
shape functions $N_a$, written on a reference cell of coordinates $\boldsymbol\xi$. Integrals become weighted sums over
the quadrature points $\boldsymbol\xi_q$:

$$
\begin{gathered}
\boldsymbol u = \sum_a N_a(\boldsymbol\xi)\,\mathbf u_a, \\[4pt]
\boldsymbol x = \sum_a N_a(\boldsymbol\xi)\,\boldsymbol x_a, \\[4pt]
\int_{\Omega_e} f\,\dd V \approx \sum_q w_q\,\det\mathbf J_q\,f(\boldsymbol\xi_q), \\[4pt]
\mathbf J = \frac{\partial\boldsymbol x}{\partial\boldsymbol\xi}.
\end{gathered}
$$

```{image} /_static/theory/shape-functions-light.png
:class: only-light
:alt: Shape functions of the quad4 and the quad8 on their parent square, with the nodes and the quadrature points.
```

```{image} /_static/theory/shape-functions-dark.png
:class: only-dark
:alt: Shape functions of the quad4 and the quad8 on their parent square, with the nodes and the quadrature points.
```

Each function is 1 at its own node (circled) and 0 at the others.

### Element matrices and assembly

Each cell gives a stiffness and a mass, computed from the tangent $\mathbb C$ at its points:

$$
\begin{gathered}
(K_e)_{ai,bk} = \sum_q w_q\det\mathbf J_q\,\frac{\partial N_a}{\partial x_j}\,\mathbb C_{ijkl}\,
\frac{\partial N_b}{\partial x_l}, \\[4pt]
(M_e)_{ai,bk} = \sum_q w_q\det\mathbf J_q\,\rho\,N_a N_b\,\delta_{ik} .
\end{gathered}
$$

They are added at the degrees of freedom (dofs) of their nodes. The result is a system of ordinary differential
equations, with sparse matrices:

$$
\M\,\ddot{\mathbf u} + \C\,\dot{\mathbf u} + \K\,\mathbf u = \mathbf f(t) + \mathbf f_c(\mathbf u).
$$

$\C$ is the damping and $\mathbf f_c$ the contact forces, when there are any.

### Boundary conditions

A prescribed displacement is eliminated: the dof leaves the unknowns, and its value moves to the right-hand side. With
$f$ the free dofs and $p$ the prescribed ones:

$$
\K_{ff}\,\mathbf u_f = \mathbf f_f - \K_{fp}\,\mathbf u_p,\qquad
\mathbf R_p = \K_{pf}\,\mathbf u_f + \K_{pp}\,\mathbf u_p - \mathbf f_p .
$$

$\mathbf R_p$ are the reactions. Linear relations between dofs (rigid parts, bonded surfaces, inclined supports) are
eliminated in the same way.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.elements` chooses the formulation of the cells,
{py:meth}`~dyna_jax.model.Setup.displacement`, {py:meth}`~dyna_jax.model.Setup.force` and
{py:meth}`~dyna_jax.model.Setup.pressure` the conditions. `Setup.build()` gives a
{py:class}`~dyna_jax.model.Structure`, whose `stiffness()`, `mass()`, `damping()` and `load()` are the matrices above.
Details: {doc}`finite_elements`, and {doc}`structural_elements` for beams, shells, springs and point masses.
:::

(th-analyses)=
## Types of analysis

```{list-table}
:header-rows: 1
:widths: 20 44 36

* - Analysis
  - Equation solved
  - Function
* - {doc}`Static </analyses/static>`
  - $\K\mathbf u = \mathbf f + \mathbf f_c(\mathbf u)$
  - {py:func}`~dyna_jax.analysis.static_analysis`
* - {doc}`Modal </analyses/modal>`
  - $\K\boldsymbol\varphi = \lambda\,\M\boldsymbol\varphi$
  - {py:func}`~dyna_jax.analysis.modal_analysis`
* - {doc}`Complex modes </analyses/complex_modes>`
  - $(\lambda^2\M + \lambda\C + \K)\,\boldsymbol\varphi = \mathbf 0$
  - {py:func}`~dyna_jax.analysis.modal_analysis` with `C=`, after {py:func}`~dyna_jax.analysis.linearize` with
    contact
* - {doc}`Harmonic </analyses/harmonic>`
  - $(\K - \omega^2\M + \mathrm i\omega\C)\,\hat{\mathbf u} = \hat{\mathbf f}$
  - {py:func}`~dyna_jax.analysis.harmonic_analysis`
* - {doc}`Transient </analyses/transient>`
  - $\M\ddot{\mathbf u} + \C\dot{\mathbf u} + \K\mathbf u = \mathbf f(t) + \mathbf f_c(\mathbf u)$
  - {py:func}`~dyna_jax.analysis.transient_analysis`
```

### Static

The inertia is neglected. Without contact the system is linear, and one solve gives the answer. With contact, Newton's
method solves a sequence of linear systems with the tangent $\mathbf J_r$ of the residual $\mathbf r$:

$$
\mathbf J_r(\mathbf u^{(k)})\,\Delta\mathbf u = -\mathbf r(\mathbf u^{(k)}),\qquad
\mathbf u^{(k+1)} = \mathbf u^{(k)} + \alpha\,\Delta\mathbf u .
$$

A load path applies the loads in increments, each one started from the previous equilibrium. Friction needs it, because
it depends on the history. Details: {doc}`nonlinear_solvers`.

### Modal

The free vibrations $\boldsymbol\varphi\cos\omega t$ are the eigenpairs of $\K$ and $\M$, with $\lambda = \omega^2$ and
the frequency $f = \omega/2\pi$. The modes are orthogonal, and normalized by the mass:
$\boldsymbol\varphi_i^{\mathsf T}\M\boldsymbol\varphi_j = \delta_{ij}$.

With damping, or with the friction of a sliding contact, the eigenvalues are complex. The real part of $\lambda$ is
the growth rate: the motion is unstable when it is positive. This is how brake squeal is predicted. Details:
{doc}`eigenproblems`.

### Harmonic

Under a load of circular frequency $\omega$, the steady response has the same frequency, with an amplitude and a phase:
$\mathbf u(t) = \operatorname{Re}(\hat{\mathbf u}\,e^{\mathrm i\omega t})$. Each frequency is one complex linear solve
(`method="direct"`). The response can also be written on a few modes (`method="modal"`). Details:
{doc}`frequency_response`.

### Transient

The equation of motion is integrated step by step. The default scheme is generalized-alpha: implicit, of second order,
and stable for any step on a linear model. Its parameter $\rho_\infty$ sets how strongly it damps the modes that the
step does not resolve. Central differences are explicit: each step is cheap, but the step must stay below
$2/\omega_{\max}$. Details: {doc}`time_integration`.

:::{admonition} In DynaJAX
:class: tip
Each analysis is a function `analysis(structure, values, ...)`. Its options are keywords, or the result of
{py:func}`~dyna_jax.analysis.modal_settings`, {py:func}`~dyna_jax.analysis.harmonic_settings` or
{py:func}`~dyna_jax.analysis.transient_settings`.
:::

## Contact and friction

The gap $g$ between two surfaces cannot be negative, the pressure $p_N$ can only push, and one of the two is zero:

$$
g\ge 0,\qquad p_N\ge 0,\qquad p_N\,g = 0,\qquad |\boldsymbol t_T|\le\mu\,p_N .
$$

The last condition is Coulomb's friction: below the limit the surfaces stick, at the limit they slide. The default
method, the penalty, replaces the exact condition by a stiff spring that acts only when the gap closes,
$N = k\,\langle -g\rangle$. The augmented Lagrangian brings $g$ to zero within a
tolerance, the Lagrange multipliers to round-off.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.contact` takes `method="penalty"`, `"augmented"` or `"lagrange"`, `friction=`, and
`sliding="small"` or `"large"`. {py:meth}`~dyna_jax.model.Setup.rigid` declares a rigid plane, sphere or cylinder.
Details: {doc}`contact`.
:::

## Model reduction

A response is often a combination of a few shapes $\mathbf B$: free modes, and static shapes under the loads and the
contact forces. Writing $\mathbf u = \mathbf B\mathbf q$ and projecting the equations replaces the $n$ dofs by the $m$
coordinates $\mathbf q$:

$$
\K_r = \mathbf B^{\mathsf T}\K\mathbf B,\qquad \M_r = \mathbf B^{\mathsf T}\M\mathbf B,\qquad
\mathbf f_r = \mathbf B^{\mathsf T}\mathbf f .
$$

The contact stays nonlinear: its forces are computed on the pairs, and projected.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.reduction.static_basis` and {py:func}`~dyna_jax.reduction.concatenate_basis` build the basis,
{py:func}`~dyna_jax.reduction.reduce` projects. The static and transient analyses take the
{py:class}`~dyna_jax.reduction.ReducedModel` in place of the structure. Details: {doc}`reduction`.
:::

(th-defaults)=
## Linear solvers

Every analysis ends in linear systems $\mathbf A\mathbf x = \mathbf b$. A **direct** solver factorizes the matrix once,
then solves for each right-hand side. An **iterative** solver needs only products $\mathbf A\mathbf x$, and a
preconditioner that approximates $\mathbf A^{-1}$. The default depends on the device and on the size of the system:

```{list-table}
:header-rows: 1
:widths: 30 36 34

* - System
  - On the CPU
  - On the GPU
* - Static, implicit transient
  - sparse factorization: SuperLU below 1000 rows; above, PARDISO if Intel MKL is installed, else SuperLU
  - conjugate gradient with the diagonal of the matrix (Jacobi), at every size
* - Real modes
  - Lanczos with a sparse factorization
  - LOBPCG, an iterative method
* - Complex modes
  - Arnoldi with a sparse factorization
  - dense eigensolver up to 3000 free dofs; above, Arnoldi on the CPU
* - Harmonic, each frequency
  - complex sparse factorization by SuperLU
  - dense factorization up to 6000 free dofs; above, SuperLU on the CPU
* - Dense matrices (a reduced model)
  - dense factorization in JAX
  - dense factorization in JAX
```

With friction or large sliding the matrix is not symmetric: the iterative solver is then BiCGStab.

:::{admonition} In DynaJAX
:class: tip
`preconditioner="factorization"`, `"jacobi"` or `"multigrid"` replaces the default of the static and transient
analyses, and `backend="superlu"`, `"pardiso"` or `"cudss"` the direct solver.
{py:func}`~dyna_jax.linalg.factorize` gives the same solver for your own matrices. Details: {doc}`linear_algebra`.
:::

## Derivatives

Every result above is differentiable with respect to the numbers of the model: one adjoint solve gives the gradient
with respect to all of them. {doc}`/differentiability` explains how, with an example. The proofs are in
{doc}`differentiation`, and the cost functions of model updating in {doc}`inverse_problems`.

(th-notation)=
## Notation

These symbols hold on every page of the theory. Tensors of the continuum are in italic bold ($\boldsymbol\sigma$),
vectors and matrices of the discrete problem in upright bold ($\mathbf u$, $\K$). Repeated indices are summed.

```{list-table}
:header-rows: 1
:widths: 30 70

* - Symbol
  - Meaning
* - $\boldsymbol u$, $\boldsymbol\varepsilon$, $\boldsymbol\sigma$
  - displacement field, strain and stress tensors (3 x 3, also for planar models)
* - $\psi$, $\mathbb C$
  - strain-energy density, its tangent $\partial^2\psi/\partial\boldsymbol\varepsilon^2$
* - $E$, $\nu$, $\rho$, $\lambda$, $\mu$
  - Young's modulus, Poisson's ratio, density, Lamé's constants $\lambda = E\nu/((1+\nu)(1-2\nu))$ and
    $\mu = E/(2(1+\nu))$
* - $\boldsymbol n$, $\bar{\boldsymbol t}$, $\boldsymbol b$, $p$
  - outward normal, prescribed traction, body force, pressure (positive into the material)
* - $N_a$, $\boldsymbol\xi$, $w_q$, $\mathbf J_q$
  - shape function of node $a$, parent coordinates, weight and Jacobian of the quadrature point $q$; $\dd V_q =
    w_q\det\mathbf J_q$
* - $\mathbf u$, $\mathbf v$, $\mathbf a$
  - nodal displacements, velocities, accelerations; $\mathbf u_f$ the free dofs, $\mathbf u_p$ the prescribed ones
* - $\mathbf T$, $\mathbf q$, $\mathbf u_0$
  - linear relations, $\mathbf u = \mathbf T\mathbf q + \mathbf u_0$ ($\mathbf q$ also: the reduced coordinates)
* - $\K$, $\M$, $\C$
  - stiffness, mass and damping matrices, on the free dofs
* - $\mathbf f$, $\mathbf f_{\text{int}}$, $\mathbf f_c$
  - external, internal and contact forces
* - $\mathbf r$, $\mathbf J_r$
  - residual of an equilibrium, its tangent $\partial\mathbf r/\partial\mathbf u_f$
* - $t$, $h$, $t_n$
  - time, time step, instant number $n$
* - $\lambda_i = \omega_i^2$, $\boldsymbol\varphi_i$, $f_i$
  - eigenvalue, mode and frequency; $\boldsymbol\Phi$ the matrix of the modes, $\boldsymbol\Lambda =
    \operatorname{diag}(\lambda_i)$
* - $\zeta$, $\alpha$, $\beta$
  - damping ratio, Rayleigh's coefficients of the mass and of the stiffness
* - $g$, $N$, $\boldsymbol t$, $k$, $\mu$
  - gap (positive open), normal force (positive in compression) and tangential force of a contact pair, stiffness of
    the pair, friction coefficient
* - $\boldsymbol\theta$, $J$
  - the values of the model, a scalar quantity of interest
* - $\dot{(\cdot)}$, $\bar{(\cdot)}$
  - in the sections on derivatives: a tangent (forward mode, `jax.jvp`) and a cotangent (reverse mode, `jax.grad`)
```

The same letter can mean two things ($\lambda$, $\mu$): the page says which. The numbers of a model are its named values
({doc}`/models/index`). DynaJAX has no units. It computes in the consistent system of your data, for instance metre,
kilogram, second, or millimetre, tonne, second. Everything is computed in double precision.

```{toctree}
:maxdepth: 1
:hidden:

finite_elements
structural_elements
constitutive_laws
nonlinear_solvers
linear_algebra
eigenproblems
time_integration
frequency_response
contact
reduction
differentiation
inverse_problems
bibliography
```
