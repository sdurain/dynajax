# Materials

A material of DynaJAX is a strain-energy density $\psi(\boldsymbol\varepsilon;\boldsymbol\theta)$, a scalar function of
the strain and of the parameters $\boldsymbol\theta$ of the law. This page gives the two laws, isotropic and
orthotropic, and the plane-stress condition. The element matrices that use them are in
{ref}`th-fe-element-matrices`, the symbols in {ref}`th-notation`.

(th-cl-energies)=
## Laws as energies

**Formulation.** An elastic material stores the work done on it. The stress is the first derivative of the stored
energy, and the tangent the second {footcite}`timoshenko1970`. With $\mathbf G = \nabla\boldsymbol u$:

$$
\boldsymbol\sigma = \frac{\partial\psi}{\partial\boldsymbol\varepsilon}\bigg|_{\boldsymbol\varepsilon =
\operatorname{sym}\mathbf G},
\qquad
\mathbb C_{ijkl} = \frac{\partial^2\,\psi(\operatorname{sym}\mathbf G)}{\partial G_{ij}\,\partial G_{kl}} .
$$ (eq-cl-tangent)

The tangent is symmetric, because it is a second derivative. Differentiating with respect to the gradient $\mathbf G$,
and not to the six components of the strain, gives the right shear terms: with the six components, each shear would
count twice.

**Algorithm.** `jax.grad` gives the stress at each quadrature point. `jax.hessian` gives the tangent, once per cell
because the laws are linear, or once per point when the axes of the material turn. Nothing is written by hand, so a
new law is one new function `psi(eps, *parameters)`.

```{list-table}
:header-rows: 1
:widths: 28 46 26

* - `law=`
  - Parameters
  - Section
* - `"isotropic_elastic"` (default)
  - `E`, `nu`
  - {ref}`th-cl-isotropic`
* - `"orthotropic_elastic"`
  - `Ex`, `Ey`, `Ez`, `nu_xy`, `nu_yz`, `nu_xz`, `G_xy`, `G_yz`, `G_xz`
  - {ref}`th-cl-orthotropic`
```

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.material` (`law=`, `rho=` and the parameters). Each parameter is a named value
`"<material>.<parameter>"`, one number or one per cell. {py:meth}`~dyna_jax.model.Setup.assign` gives the material to
cells. Guide: {doc}`/materials/index`; write your own law: {doc}`/developer/adding_a_law`.
:::

(th-cl-isotropic)=
## Isotropic elasticity

**Hypotheses.** Small strains, linear response, the same in every direction.

**Formulation.**

$$
\begin{gathered}
\psi = \frac\lambda2(\operatorname{tr}\boldsymbol\varepsilon)^2
+ \mu\,\boldsymbol\varepsilon:\boldsymbol\varepsilon, \\[4pt]
\boldsymbol\sigma = \lambda\operatorname{tr}(\boldsymbol\varepsilon)\,\boldsymbol I
+ 2\mu\,\boldsymbol\varepsilon, \\[4pt]
\mathbb C_{ijkl} = \lambda\,\delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk}),
\end{gathered}
$$ (eq-cl-isotropic)

$$
\lambda = \frac{E\nu}{(1+\nu)(1-2\nu)},\qquad \mu = \frac{E}{2(1+\nu)} .
$$ (eq-cl-lame)

**Limits.** $E > 0$ and $-1 < \nu < \tfrac12$: DynaJAX does not check them. When $\nu\to\tfrac12$ the material becomes
incompressible, $\lambda$ goes to infinity, and the linear cells lock ({ref}`th-fe-bbar`).

:::{admonition} In DynaJAX
:class: tip
`law="isotropic_elastic"`: {py:func}`~dyna_jax.elements.materials.isotropic_elastic`. Guide:
{doc}`/materials/isotropic`.
:::

(th-cl-orthotropic)=
## Orthotropic elasticity

**Hypotheses.** Small strains, linear response, three orthogonal planes of symmetry: a composite ply, a rolled sheet,
wood.

**Formulation.** The law is written in the axes of the material. With $\mathbf e = (\varepsilon_{xx}, \varepsilon_{yy},
\varepsilon_{zz})$:

$$
\begin{gathered}
\psi = \tfrac12\,\mathbf e^{\mathsf T}\mathbf S^{-1}\mathbf e + 2\left(G_{xy}\varepsilon_{xy}^2 + G_{yz}
\varepsilon_{yz}^2 + G_{xz}\varepsilon_{xz}^2\right), \\[4pt]
\mathbf S = \begin{bmatrix}
1/E_x & -\nu_{xy}/E_x & -\nu_{xz}/E_x\\
-\nu_{xy}/E_x & 1/E_y & -\nu_{yz}/E_y\\
-\nu_{xz}/E_x & -\nu_{yz}/E_y & 1/E_z
\end{bmatrix} .
\end{gathered}
$$ (eq-cl-orthotropic)

The shear stress is $\sigma_{ij} = G_{ij}\gamma_{ij}$, with the engineering shear $\gamma_{ij} = 2\varepsilon_{ij}$.

**Convention of Poisson's ratios.** $\nu_{ij} = -\varepsilon_j/\varepsilon_i$ when the material is pulled along $i$. The
first index is the loaded axis. The other ratio of the pair is not a parameter: the symmetry of $\mathbf S$ gives
$\nu_{ji} = \nu_{ij}E_j/E_i$. Read the convention of your data first: exchanging the two ratios is a frequent mistake.

**Axes of the material.** By default they are the global axes. With a frame, let $\mathbf Q$ be the matrix whose rows
are the material axes. The strain is turned into these axes, and the stress is turned back:

$$
\boldsymbol\varepsilon_m = \mathbf Q\,\boldsymbol\varepsilon\,\mathbf Q^{\mathsf T},\qquad
\boldsymbol\sigma = \mathbf Q^{\mathsf T}\boldsymbol\sigma_m\,\mathbf Q .
$$ (eq-cl-axes)

For a cylindrical frame the axes are radial, hoop and axial, computed at each quadrature point.

**Limits.** The energy must be positive, which {py:meth}`~dyna_jax.model.Setup.material` checks: positive moduli,
$\nu_{ij}\nu_{ji} < 1$ for the three pairs, and

$$
1 - \nu_{xy}\nu_{yx} - \nu_{yz}\nu_{zy} - \nu_{xz}\nu_{zx} - 2\,\nu_{yx}\nu_{zy}\nu_{xz} > 0 .
$$ (eq-cl-sylvester)

The law is refused in trusses, beams and shells, and in axisymmetry without a frame: the third axis there is the hoop
direction, not $z$. The frame is cylindrical, or rectangular in the plane of the model.

:::{admonition} In DynaJAX
:class: tip
`law="orthotropic_elastic"`: {py:func}`~dyna_jax.elements.materials.orthotropic_elastic`. The axes are those of a
{py:meth}`~dyna_jax.model.Setup.frame` named by `Setup.assign(..., frame=)`, and
`stress_state(u, frame="material")` gives the stresses in these axes. Guide: {doc}`/materials/orthotropic`.
:::

(th-cl-plane-stress)=
## Plane stress

**Formulation.** In a thin sheet $\sigma_{zz} = 0$. The strain $\varepsilon_{zz}$ is not free: it is the solution of

$$
\frac{\partial\psi}{\partial\varepsilon_{zz}}(\boldsymbol\varepsilon) = 0 .
$$ (eq-cl-plane-stress)

**Algorithm.** The energy of a linear law is quadratic in $\varepsilon_{zz}$, so one Newton step from
$\varepsilon_{zz} = 0$ is exact: this is {eq}`eq-fe-plane-stress`. Replacing $\varepsilon_{zz}$ in $\psi$ gives the
energy of the sheet. Its tangent is

$$
\mathbb C^{ps}_{ijkl} = \mathbb C_{ijkl} - \frac{\mathbb C_{ijzz}\,\mathbb C_{zzkl}}{\mathbb C_{zzzz}} .
$$ (eq-cl-condensed)

For the isotropic law $\mathbb C^{ps}_{xxxx} = E/(1-\nu^2)$, the usual modulus of plates.

:::{admonition} In DynaJAX
:class: tip
`formulation="plane_stress"` of {py:meth}`~dyna_jax.model.Setup.elements`.
{py:func}`~dyna_jax.elements.materials.plane_stress` applies the condition to any energy quadratic in
$\varepsilon_{zz}$.
:::

## Derivatives

A law is a plain JAX function. The stress, the tangent and the matrices are differentiable with respect to the strain
and to every parameter, to any order, without a special rule.

## Limits

* Two laws, both linear and elastic.
* Small strains.

```{footbibliography}
```
