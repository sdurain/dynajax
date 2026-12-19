# Constitutive laws

A constitutive law of DynaJAX is a **scalar strain-energy density** $\psi(\boldsymbol\varepsilon;\boldsymbol\theta)$,
a function of the strain tensor and of the parameters of the law. The stress is its gradient and the tangent its
Hessian, both obtained by automatic differentiation at the material point. This page gives each law as it is coded,
its stresses and tangents, and the plane-stress condensation. The element matrices that use the tangent are in
{doc}`finite_elements`; the notation is that of {ref}`th-notation`.

(th-cl-energies)=
## Laws as energies

**Physical problem.** An elastic material stores the work done on it in a potential: its stress derives from an
energy density, and its tangent is the second derivative of that energy {footcite}`timoshenko1970`.

**What the code does.** Every law has the signature `psi(eps, *parameters)` (`dyna_jax/elements/materials.py`), with
`eps` the symmetric 3 x 3 strain tensor $\boldsymbol\varepsilon$. With $\mathbf G = \nabla\boldsymbol u$ the
displacement gradient at a quadrature point,

$$
\boldsymbol\sigma = \frac{\partial\psi}{\partial\boldsymbol\varepsilon}\bigg|_{\boldsymbol\varepsilon =
\operatorname{sym}\mathbf G},
\qquad
\mathbb C_{ijkl} = \frac{\partial^2\,\psi(\operatorname{sym}\mathbf G)}{\partial G_{ij}\,\partial G_{kl}},
$$ (eq-cl-tangent)

the first by `jax.grad`, the second by `jax.hessian` of $\mathbf G\mapsto\psi(\operatorname{sym}\mathbf G)$
(`material_tangent` in `dyna_jax/elements/solid.py`). Differentiating with respect to $\mathbf G$ rather than
$\boldsymbol\varepsilon$ gives the tangent with its minor symmetries already applied, ready for the contraction with
the shape-function gradients of {doc}`finite_elements`. Automatic differentiation is applied **at the material point
only**: the element stiffness is an explicit sum over the quadrature points, never the Hessian of a whole cell
energy, which would cost a dense Hessian per cell.

Consequences that hold for every law:

* the tangent is **symmetric** (major symmetry), being a Hessian; the stiffness of a cell equals the Hessian of its
  energy $W_e = \sum_q \psi(\boldsymbol\varepsilon_q)\,\mathrm dV_q$ in its nodal displacements;
* adding a law means adding a function: no tangent is written by hand.

A material is declared by {py:meth}`~dyna_jax.model.Setup.material` (`law=`, `rho=` and the parameters of the law as
keywords); each parameter becomes a named value `"<material>.<parameter>"`, a scalar or a field per cell.

```{list-table} The laws of Setup.material(law=...) and the modulus each gives to the contact penalty $\kappa = cE/h$
:header-rows: 1
:widths: 24 46 30

* - `law=`
  - Parameters
  - Modulus of the contact scale
* - `"isotropic_elastic"` (default)
  - `E`, `nu`
  - $E$
* - `"orthotropic_elastic"`
  - `Ex`, `Ey`, `Ez`, `nu_xy`, `nu_yz`, `nu_xz`, `G_xy`, `G_yz`, `G_xz`
  - mean of $E_x, E_y, E_z$
```

:::{admonition} Differentiability
:class: dj-differentiable
A law is plain JAX: the stress, the tangent, and every quantity built on them are differentiable in the strain and in
every parameter, to any order, by `jax.grad`, `jax.jvp` and their compositions; no law carries a custom rule.
:::

(th-cl-isotropic)=
## Isotropic linear elasticity

**Hypotheses.** Small strains, isotropy, linear response. **Energy, stress, tangent:**

$$
\psi = \frac\lambda2(\operatorname{tr}\boldsymbol\varepsilon)^2 + \mu\,\boldsymbol\varepsilon:\boldsymbol\varepsilon,
\qquad
\boldsymbol\sigma = \lambda\operatorname{tr}\boldsymbol\varepsilon\,\boldsymbol I + 2\mu\boldsymbol\varepsilon,
\qquad
\mathbb C_{ijkl} = \lambda\,\delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk}),
$$ (eq-cl-isotropic)

with Lamé's constants of {ref}`th-notation`. The tangent is positive definite when $E > 0$ and $-1 < \nu < 1/2$.
The law is **homogeneous of degree one in $E$**: $\psi(\boldsymbol\varepsilon; E, \nu) = E\,\psi(\boldsymbol
\varepsilon; 1, \nu)$, so that a cell stiffness is $\mathbf K_e(E) = E\,\mathbf K_e(1)$ under every hypothesis; the
library uses it to share one unit stiffness among the cases of a `jax.vmap` over $E$ ({doc}`finite_elements`). It is
one of the two **linear laws**, whose internal force in a transient is $\mathbf K_e\mathbf u_e$ from cell matrices
computed once rather than the gradient of the energy at every step.

(th-cl-orthotropic)=
## Orthotropic linear elasticity

**Hypotheses.** Small strains, three orthogonal planes of symmetry aligned with **the axes of the material**: the
global axes $x, y, z$, or those of a frame named by the assignment (`Setup.assign(..., frame=)`). With
$\mathbf Q$ the matrix whose rows are the material axes in global components (the `axes` of
{py:meth}`~dyna_jax.model.Setup.frame`; for a cylindrical frame, radial, hoop and axial at each point of the rule),
the law below is applied to $\boldsymbol\varepsilon_m = \mathbf Q\boldsymbol\varepsilon\mathbf Q^{\mathsf T}$ and
its stress turned back, $\boldsymbol\sigma = \mathbf Q^{\mathsf T}\boldsymbol\sigma_m\mathbf Q$: the energy is
the same in both axes. In the material axes, with $\mathbf e = (\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz})$ and
the engineering shears $\gamma_{ij} = 2\varepsilon_{ij}$, the law is coded as

$$
\psi = \tfrac12\,\mathbf e^{\mathsf T}\mathbf S^{-1}\mathbf e + 2\left(G_{xy}\varepsilon_{xy}^2 + G_{yz}
\varepsilon_{yz}^2 + G_{xz}\varepsilon_{xz}^2\right),
\qquad
\mathbf S = \begin{bmatrix}
1/E_x & -\nu_{xy}/E_x & -\nu_{xz}/E_x\\
-\nu_{xy}/E_x & 1/E_y & -\nu_{yz}/E_y\\
-\nu_{xz}/E_x & -\nu_{yz}/E_y & 1/E_z
\end{bmatrix},
$$ (eq-cl-orthotropic)

so that $\sigma_{ij} = G_{ij}\gamma_{ij}$ for $i\ne j$ and no normal strain couples with a shear strain.

**The Poisson convention is that of the strains**: $\nu_{ij} = -\varepsilon_j/\varepsilon_i$ under a stress
$\sigma_i$ alone, $i$ the loaded axis. The other ratio of a pair follows from the symmetry of $\mathbf S$,
$\nu_{ji} = \nu_{ij}E_j/E_i$. Data given in the other convention, $p_{ij} = -\varepsilon_i/\varepsilon_j$ under
$\sigma_j$, convert by $\nu_{ij} = p_{ij}E_i/E_j$; the docstring of `orthotropic_elastic` lists how Ansys (`PRXY`
against `NUXY`) and Abaqus constants map on this convention.

**Positive definiteness** is checked when the material is declared (Sylvester's criterion on $\mathbf S$ scaled to a
unit diagonal): positive moduli, $1 - \nu_{xy}\nu_{yx} > 0$, $1 - \nu_{yz}\nu_{zy} > 0$, $1 - \nu_{xz}\nu_{zx} > 0$
and

$$
1 - \nu_{xy}\nu_{yx} - \nu_{yz}\nu_{zy} - \nu_{xz}\nu_{zx} - 2\,\nu_{yx}\nu_{zy}\nu_{xz} > 0 .
$$ (eq-cl-sylvester)

With $E_x = E_y = E_z$, equal ratios and $G = E/(2(1+\nu))$ the law is the isotropic one. It is refused in
axisymmetry (the third axis there is the hoop direction, not $z$) and in shells.

(th-cl-plane-stress)=
## Plane stress

In a planar model under `formulation="plane_stress"` the normal $z$ carries no stress, $\sigma_{zz} = 0$
({doc}`finite_elements`). `plane_stress(density)` turns any law into its plane-stress form by eliminating
$\varepsilon_{zz}$ from

$$
\frac{\partial\psi}{\partial\varepsilon_{zz}}(\boldsymbol\varepsilon) = 0 .
$$ (eq-cl-plane-stress)

The energy of a linear law is quadratic in $\varepsilon_{zz}$, so **one Newton step from $\varepsilon_{zz} = 0$** is
exact: $\varepsilon_{zz} = -\psi'(0)/\psi''(0)$, derivatives in $\varepsilon_{zz}$. The resulting tangent is the Schur
complement of the $zz$ entry, $\mathbb C^{ps}_{ab} = \mathbb C_{ab} - \mathbb C_{a,zz}\mathbb C_{zz,b}/\mathbb
C_{zz,zz}$, which gives the classical $E/(1-\nu^2)$ of the isotropic law; the factor $E$ survives the condensation,
so homogeneity in $E$ is kept.

## Limits

* Two laws, both linear and elastic: the isotropic and the orthotropic one.
* The orthotropic law is refused in shells, and in axisymmetry without a frame of the material (a cylindrical one:
  radius, hoop, axis).

## Implementation and examples

* Laws: `dyna_jax/elements/materials.py` (`isotropic_elastic`, `orthotropic_elastic`, `plane_stress`, the
  registries `_LINEAR`, `_SCALES`, `_MODULI`, `_ANISOTROPIC`, `_REFUSALS`); tangent at the point: `material_tangent` in
  `dyna_jax/elements/solid.py`; declaration and checks: `dyna_jax/model/setup.py`.
* Public entries: {py:meth}`~dyna_jax.model.Setup.material`, {py:meth}`~dyna_jax.model.Setup.assign`, the module
  page `dyna_jax.elements.materials` of the API ({py:func}`~dyna_jax.elements.materials.isotropic_elastic`,
  {py:func}`~dyna_jax.elements.materials.orthotropic_elastic`, {py:func}`~dyna_jax.elements.materials.plane_stress`).
* Examples: {doc}`/learn/plot_04_materials_as_energies`, {doc}`/user_guide/materials`,
  {doc}`/developer/adding_a_law`, {doc}`/examples/02_static_beam_3d`.

```{footbibliography}
```
