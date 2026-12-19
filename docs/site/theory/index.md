# Theory manual

This manual states the mathematics of every numerical method that DynaJAX implements, as it is implemented: the
equations solved, the discretization, the algorithm, its properties, the way its derivative is obtained, and its
limits. It is written for readers who know continuum mechanics and the finite element method at the level of a
master's course, and who want to know exactly what the code computes before they trust a gradient through it.
The textbooks it leans on are those of Hughes, Bathe, Zienkiewicz and Belytschko
{footcite}`hughes2000,bathe2014,zienkiewicz2013,belytschko2014`.

Two rules shape the manual.

* **Only what exists.** A method that DynaJAX does not implement is not described, not even as an alternative; a
  limit of the implementation is stated as a limit. Each section names the file that implements the method and its
  public entry, so that a statement can be checked against the code.
* **Every number of a model is a variable.** DynaJAX is written in JAX {footcite}`bradbury2018`: each analysis is a
  function of the *named values* of the model (moduli, densities, thicknesses, loads, penalties, friction
  coefficients, node coordinates), and its derivative with respect to any of them is part of the method. Each
  section therefore ends its algorithm with the *differentiation strategy*: which equation the derivative solves, and
  what is never differentiated.

## How a page is organized

Each method is presented in the same order:

1. the **physical problem** and its **hypotheses**;
2. the **governing equations** and their **weak form**;
3. the **discretization** (interpolation, quadrature, assembly);
4. the **algorithm**, in numbered steps or pseudo-code, with the constants of the code in a table;
5. the **mathematical properties** (symmetry, definiteness, order of accuracy, stability, energy) and the
   **convergence conditions**;
6. the **differentiation strategy**, in an admonition like this one:

   :::{admonition} Differentiability
   :class: dj-differentiable
   What is differentiated, by which rule, with respect to which values, and where the derivative is not defined.
   :::

7. the **limits** of the implementation;
8. the **references** (at the foot of the page) and the links to the **implementation** (a file of the repository,
   written as text, e.g. `dyna_jax/integrators/_schemes.py`, and the public entry as a link to the API reference) and
   to the **examples**.

The derivations are not repeated from page to page: a page refers to the equation of another one by its number.

(th-notation)=
## Notation

The notation below holds on every page. Matrices and vectors of the discrete problem are upright bold
($\mathbf K$, $\mathbf u$), tensors of the continuum italic bold ($\boldsymbol\sigma$, $\boldsymbol F$), fourth-order
tensors blackboard bold ($\mathbb C$). Index notation sums over repeated indices.

### Continuum

```{list-table}
:header-rows: 1
:widths: 22 78

* - Symbol
  - Meaning
* - $\Omega$
  - the body; $\Gamma_u$ and $\Gamma_t$ the parts of its boundary where the displacement and the traction are
    prescribed
* - $\boldsymbol x$, $\boldsymbol X$
  - current and initial coordinates; $\boldsymbol u = \boldsymbol x - \boldsymbol X$ the displacement field
* - $\boldsymbol\varepsilon = \operatorname{sym}\nabla\boldsymbol u$
  - the strain tensor; $\boldsymbol\sigma$ the stress
* - $\psi(\boldsymbol\varepsilon;\boldsymbol\theta)$
  - the strain-energy density of a law (per unit volume); $\boldsymbol\sigma = \partial\psi/\partial
    \boldsymbol\varepsilon$ and $\mathbb C = \partial^2\psi/\partial\boldsymbol\varepsilon^2$ the tangent
* - $\lambda$, $\mu$
  - Lamé's constants, $\lambda = E\nu/((1+\nu)(1-2\nu))$, $\mu = E/(2(1+\nu))$; $E$ Young's modulus, $\nu$
    Poisson's ratio, $\rho$ the density
* - $\bar{\boldsymbol t}$, $\boldsymbol b$
  - prescribed traction and body force per unit volume; $p$ a pressure, $\boldsymbol g$ the gravity
* - $\boldsymbol n$
  - the unit outward normal (of a body, of a facet, of a master surface in contact)
```

The strain and the stress are 3 x 3 tensors throughout: the planar hypotheses complete a 2D displacement gradient to
3 x 3 so that the same 3D law serves (see {doc}`finite_elements`). Voigt vectors appear only for the generalized
strains of beams and shells ({doc}`structural_elements`), where they are defined.

### Discrete problem

```{list-table}
:header-rows: 1
:widths: 22 78

* - Symbol
  - Meaning
* - $N_a(\boldsymbol\xi)$
  - shape function of node $a$ on the reference element of parent coordinates $\boldsymbol\xi$; $\mathbf J_q =
    \partial\boldsymbol x/\partial\boldsymbol\xi$ at the quadrature point $q$ of weight $w_q$, $\mathrm dV_q = w_q\det
    \mathbf J_q$
* - $\mathbf u\in\mathbb R^{n}$
  - nodal displacements (and rotations) of every degree of freedom (dof), node-major; $\mathbf u_f$ the free dofs,
    $\mathbf u_p$ the prescribed ones; with linear relations $\mathbf u = \mathbf T\mathbf q + \mathbf u_0$
* - $\mathbf K$, $\mathbf M$, $\mathbf C$
  - stiffness, mass and damping matrices (on the free dofs unless written otherwise); $\mathbf K_T$ a tangent
    stiffness
* - $\mathbf f$, $\mathbf f_{\text{int}}(\mathbf u)$
  - external and internal nodal forces; $\mathbf f_c$ the contact forces
* - $\mathbf r(\mathbf u_f;\boldsymbol\theta)$
  - the residual of an equilibrium, $\mathbf r = \mathbf f_{\text{int}} - \mathbf f - \mathbf f_c$ restricted to the
    free dofs; $\mathbf J_r = \partial\mathbf r/\partial\mathbf u_f$ its Jacobian (the tangent operator)
* - $\boldsymbol\theta$
  - the **named values** of the model, each a JAX leaf called `"<declaration>.<keyword>"` (`"steel.E"`,
    `"tip.z"`, `"touch.friction"`): a scalar, or a field of one value per cell or per node
* - $t$, $h$
  - time and time step; $\mathbf u_n$, $\mathbf v_n$, $\mathbf a_n$ displacement, velocity and acceleration at $t_n$
* - $\lambda_i = \omega_i^2$, $\boldsymbol\varphi_i$
  - eigenvalue and mode of $\mathbf K\boldsymbol\varphi = \lambda\mathbf M\boldsymbol\varphi$; $\boldsymbol\Phi$
    the matrix of modes, $\boldsymbol\Lambda = \operatorname{diag}(\lambda_i)$; $f_i = \omega_i/2\pi$ the frequency
* - $\omega$
  - a circular frequency (harmonic response, $\mathbf Z(\omega) = \mathbf K - \omega^2\mathbf M + \mathrm i\omega
    \mathbf C$)
* - $g$, $\kappa$, $k$
  - contact gap (positive open), penalty per unit area $\kappa = cE/h$, stiffness of a pair $k = \kappa w$
    ({doc}`contact`)
* - $\mathcal J(\mathbf u,\boldsymbol\theta)$
  - a quantity of interest (a deflection, a frequency, a misfit), differentiated with respect to $\boldsymbol\theta$
```

The symbol $\lambda$ is used for Lamé's constant, an eigenvalue and a contact multiplier: each page
says which one it means, and the subscripts ($\lambda_i$, $\lambda_N$) keep them apart.

### Derivatives

For a function $y = F(x)$, $\dot x$ is a **tangent** (forward mode, `jax.jvp`: $\dot y = F'(x)\,\dot x$) and $\bar y$ a
**cotangent** (reverse mode, `jax.vjp`, `jax.grad`: $\bar x = F'(x)^{\mathsf T}\bar y$) {footcite}`griewank2008`. A
derivative "by the implicit function theorem" is that of the solution $x(\theta)$ of an equation $R(x,\theta)=0$:
$\dot x = -(\partial_x R)^{-1}\partial_\theta R\,\dot\theta$, never the derivative of the iterations that found it
({doc}`differentiation`).

### Units and signs

DynaJAX has no units: it computes in the consistent system of the model (SI, or mm-t-s). The gap of a contact is
positive when open; a pressure is positive when it pushes against the outward normal of the surface it loads; forces
are positive along the global axes; the harmonic convention is $e^{+\mathrm i\omega t}$. Everything is in float64
(`jax_enable_x64` is switched on when `dyna_jax` is imported).

(th-map)=
## Map of the methods

```{list-table}
:header-rows: 1
:widths: 28 16 32 24

* - Method
  - Page
  - Implementation
  - Public entry
* - Weak form, isoparametric elements, quadrature, assembly
  - {doc}`finite_elements`
  - `dyna_jax/elements/reference.py`, `solid.py`, `dyna_jax/assembly/`, `dyna_jax/linalg/sparse.py`
  - {py:class}`~dyna_jax.model.Setup`, {py:class}`~dyna_jax.model.Structure`
* - Planar hypotheses, B-bar, reduced integration, mass lumping, loads, stress recovery
  - {doc}`finite_elements`
  - `dyna_jax/elements/solid.py`, `surface.py`, `dyna_jax/model/structure.py`, `stress.py`
  - {py:meth}`~dyna_jax.model.Setup.elements`, {py:meth}`~dyna_jax.model.Structure.stress_state`
* - Dirichlet conditions, linear relations, connections, bonds, local frames
  - {doc}`finite_elements`
  - `dyna_jax/assembly/dofs.py`, `dyna_jax/model/_connections.py`, `_bond.py`, `_frames.py`
  - {py:meth}`~dyna_jax.model.Setup.constraint`, {py:meth}`~dyna_jax.model.Setup.connection`,
    {py:meth}`~dyna_jax.model.Setup.bond`
* - Trusses, Timoshenko beams, MITC4, DSG3 and curved shells, springs, point masses
  - {doc}`structural_elements`
  - `dyna_jax/elements/beam.py`, `shell.py`, `discrete.py`
  - {py:meth}`~dyna_jax.model.Setup.elements`
* - Isotropic and orthotropic elastic laws
  - {doc}`constitutive_laws`
  - `dyna_jax/elements/materials.py`
  - {py:meth}`~dyna_jax.model.Setup.material`
* - Newton-Krylov equilibrium, damped Newton, load paths
  - {doc}`nonlinear_solvers`
  - `dyna_jax/analysis/static.py`, `_static_start.py`
  - {py:func}`~dyna_jax.analysis.static_analysis`
* - Sparse storage, direct solves, Krylov wrappers, multigrid, Woodbury
  - {doc}`linear_algebra`
  - `dyna_jax/linalg/`
  - {py:func}`~dyna_jax.linalg.factorize`
* - Real modes (Lanczos, dense, LOBPCG), complex modes, linearization, CEA
  - {doc}`eigenproblems`
  - `dyna_jax/linalg/eigen.py`, `eigen_complex.py`, `_lobpcg.py`, `dyna_jax/analysis/linearized.py`
  - {py:func}`~dyna_jax.analysis.modal_analysis`, {py:func}`~dyna_jax.analysis.linearize`
* - Generalized-alpha, central differences, Diffrax solvers, modal transient
  - {doc}`time_integration`
  - `dyna_jax/integrators/_schemes.py`, `dyna_jax/analysis/transient.py`, `_explicit.py`, `_transient_system.py`
  - {py:func}`~dyna_jax.analysis.transient_analysis`
* - Harmonic response, direct and on the modes
  - {doc}`frequency_response`
  - `dyna_jax/analysis/harmonic.py`, `_modal_basis.py`
  - {py:func}`~dyna_jax.analysis.harmonic_analysis`
* - Penalty, Coulomb friction, augmented Lagrangian, Lagrange multipliers, large sliding
  - {doc}`contact`
  - `dyna_jax/elements/contact.py`, `dyna_jax/model/contact.py`, `dyna_jax/analysis/static.py`
  - {py:meth}`~dyna_jax.model.Setup.contact`, {py:meth}`~dyna_jax.model.Setup.rigid`
* - Static and constraint modes, concatenation, reduced models
  - {doc}`reduction`
  - `dyna_jax/reduction/`, `dyna_jax/analysis/_reduced.py`
  - {py:func}`~dyna_jax.reduction.static_basis`, {py:func}`~dyna_jax.reduction.reduce`
* - Linear-solve rule, implicit differentiation, eigen rules, adjoints in time
  - {doc}`differentiation`
  - `dyna_jax/linalg/factorization.py`, `eigen.py`, `dyna_jax/analysis/static.py`, `transient.py`
  - {doc}`/api/transformations`
* - Constitutive relation error, modified CRE, neural field of moduli, designs of experiments
  - {doc}`inverse_problems`
  - `dyna_jax/doe/`
  - {py:func}`~dyna_jax.doe.lhs`, {py:func}`~dyna_jax.doe.run`
```

## Where to go next

The {doc}`/user_guide/index` shows how each method is called and set; the {doc}`/learn/index` builds the finite
element method step by step in runnable chapters; the {doc}`/verification/index` gathers the comparisons with closed
forms, benchmarks and other codes that back the statements of this manual.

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

```{footbibliography}
```
