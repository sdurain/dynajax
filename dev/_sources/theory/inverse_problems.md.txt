# Inverse problems

An inverse problem looks for the parameters $\boldsymbol\theta$ of a model from measurements: a modulus, a field of
moduli, a friction coefficient, a damping. DynaJAX gives the model and its exact gradient ({doc}`/differentiability`).
The objective and the optimizer are yours: a few lines of JAX, and SciPy or Optax. This page gives the usual objectives
and their properties, then the designs of experiments, which DynaJAX provides. The symbols are in {ref}`th-notation`.

(th-ip-femu)=
## Model updating by least squares

**Formulation.** The model predicts $\mathbf y(\boldsymbol\theta)$, the test gives $\mathbf d$, with a standard
deviation $s_i$ for each measurement. The objective is the weighted misfit {footcite}`friswell1995`:

$$
J(\boldsymbol\theta) = \tfrac12\,\boldsymbol\rho^{\mathsf T}\boldsymbol\rho,\qquad
\rho_i(\boldsymbol\theta) = \frac{y_i(\boldsymbol\theta) - d_i}{s_i} .
$$ (eq-ip-femu)

The weights matter: without them, a frequency in hertz hides a displacement in metres. Take the logarithms of the moduli
and of the densities as unknowns: they have no unit, and the parameters stay positive.

**Algorithm, few parameters.** Let $\mathbf S = \partial\boldsymbol\rho/\partial\boldsymbol\theta$, computed by
`jax.jacfwd`. The method of Gauss and Newton solves a linear least-squares problem at each step
{footcite}`nocedal2006`:

$$
\mathbf S^{\mathsf T}\mathbf S\,\Delta\boldsymbol\theta = -\mathbf S^{\mathsf T}\boldsymbol\rho .
$$ (eq-ip-gauss-newton)

**Algorithm, many parameters.** For a field of moduli, take the gradient of $J$ by `jax.grad`, at the cost of one
adjoint solve, and the method L-BFGS-B {footcite}`liu1989`. {doc}`/differentiability` gives a complete example.

(th-ip-uncertainty)=
### Uncertainty of the result

When the measurement errors are independent and of standard deviation $s_i$, the covariance of the parameters is, to
first order,

$$
\operatorname{cov}(\boldsymbol\theta) \approx (\mathbf S^{\mathsf T}\mathbf S)^{-1} ,
$$ (eq-ip-covariance)

and $2J$ at the solution is close to the number of measurements minus the number of parameters. Much more means that the
model cannot explain the test, or that $s_i$ is too small.

If $\mathbf S^{\mathsf T}\mathbf S$ is almost singular, the measurements do not determine the parameters. For
instance, at a given Poisson's ratio, the frequencies of a structure of one material depend on $E/\rho$ alone: they
cannot give both. A static deflection separates them.

(th-ip-regularization)=
### Regularization

A field has more unknowns than the test can fix, and the noise fills the gap. A term $\alpha R(\boldsymbol\theta)$ is
added to $J$, for instance the jumps between neighbouring cells. The weight $\alpha$ is a compromise: Morozov's
principle {footcite}`morozov1966` takes the largest one for which the misfit is at the level of the noise.

(th-ip-cre)=
## Constitutive relation error

**Hypotheses.** Linear statics, known loads, and a displacement $\mathbf u_m$ measured everywhere.

**Formulation.** The constitutive relation error trusts the equilibrium and the measured displacement, and puts all the
doubt on the material {footcite}`ladeveze1983,ladeveze2005`. For a stress $\hat{\boldsymbol\sigma}$ in equilibrium with
the loads and a displacement $\hat{\boldsymbol u}$ that respects the supports:

$$
e^2 = \tfrac12\int_\Omega\left(\hat{\boldsymbol\sigma} -
\mathbb C:\boldsymbol\varepsilon(\hat{\boldsymbol u})\right):\mathbb C^{-1}:\left(\hat{\boldsymbol\sigma} -
\mathbb C:\boldsymbol\varepsilon(\hat{\boldsymbol u})\right)\dd V .
$$ (eq-ip-cre)

It is zero only for the exact solution. It is also the sum of the energies of the errors of the two fields
{footcite}`prager1947`:

$$
e^2 = \tfrac12\|\hat{\boldsymbol u} - \boldsymbol u_{\text{ex}}\|^2_{\mathbb C}
+ \tfrac12\|\hat{\boldsymbol\sigma} - \boldsymbol\sigma_{\text{ex}}\|^2_{\mathbb C^{-1}} .
$$ (eq-ip-prager-synge)

With $\hat{\boldsymbol u}$ the measurement, the smallest value over the discrete stresses is
{footcite}`ladeveze1994,ladeveze1999`

$$
J(\mathbf E) = \tfrac12(\mathbf u_m - \mathbf v)^{\mathsf T}\K(\mathbf E)\,(\mathbf u_m - \mathbf v),\qquad
\K(\mathbf E)\,\mathbf v = \mathbf f ,
$$ (eq-ip-cre-discrete)

with one modulus $E_c$ per cell. It is a misfit too, but measured by the energy instead of the distance.

**Properties.**

* It is **convex** in the moduli, unlike the least squares. Developing it, $J = \tfrac12\mathbf u_m^{\mathsf T}\K\mathbf
  u_m - \mathbf f^{\mathsf T}\mathbf u_m + \tfrac12\mathbf f^{\mathsf T}\K^{-1}\mathbf f$: the first term is linear in
  $\mathbf E$, the second constant, and the third convex. Every local minimum is a global one.
* Its gradient has a closed form. With $W_c$ the strain energy of the cell $c$:

$$
\frac{\partial J}{\partial E_c} = \frac{W_c(\mathbf u_m) - W_c(\mathbf v)}{E_c} .
$$ (eq-ip-cre-gradient)

* The energy of $\mathbf u_m - \mathbf v$, cell by cell, is a map of the modelling error: it shows where the model is
  wrong before any updating {footcite}`florentin2010`.

**Limits.** The strain energy of the measurement amplifies its noise: the moduli are then biased.

(th-ip-mcre)=
## Modified constitutive relation error

**Formulation.** The displacement is no longer trusted exactly. It becomes an unknown $\mathbf u$, close to the
measurement {footcite}`feissel2007,benazzouna2015`:

$$
J(\mathbf E) = \min_{\mathbf u}\ \tfrac12(\mathbf u - \mathbf v)^{\mathsf T}\K(\mathbf E)\,(\mathbf u
- \mathbf v) + \tfrac{\kappa}{2}\,(\mathbf u - \mathbf u_m)^{\mathsf T}\mathbf W\,(\mathbf u - \mathbf u_m) ,
$$ (eq-ip-mcre)

with $\mathbf W$ a mass matrix of unit density. The minimum over $\mathbf u$ is one more linear system:

$$
(\K + \kappa\mathbf W)\,\mathbf u = \mathbf f + \kappa\mathbf W\mathbf u_m .
$$ (eq-ip-mcre-field)

The length $\ell = \sqrt{E/\kappa}$ sets the scale of the filter: $\mathbf u$ follows the measurement above $\ell$ and
the model below. When $\kappa\to\infty$ it is the plain constitutive relation error.

**Dynamics.** A measured mode $(\omega, \boldsymbol\varphi)$ enters as the static load $\mathbf f = \omega^2\M
\boldsymbol\varphi$, when the mass is known. Other forms, in frequency and in time, are in
{footcite}`banerjee2013,feissel2007`.

(th-ip-neural)=
## A field given by a neural network

**Formulation.** Instead of one modulus per cell, a small network $\mathcal N_w$ of weights $w$ gives the modulus from
the position:

$$
E(\boldsymbol x) = E_0\,\exp\big(\mathcal N_w(\boldsymbol\gamma(\boldsymbol x))\big),\qquad
\boldsymbol\gamma(\boldsymbol x) = \big(\sin k\pi x_i,\ \cos k\pi x_i\big)_{k,i} .
$$ (eq-ip-neural)

The unknowns are the weights, and `jax.grad` goes through the simulation and the network together. The field is smooth
without a regularization term, and does not depend on the mesh. The sines and cosines let the network represent sharper
variations {footcite}`rahaman2019,tancik2020`.

**Limits.** The objective is no longer convex: try several initial weights. Their spread also gives an idea of the
uncertainty {footcite}`lakshminarayanan2017`, and `jax.vmap` runs them together.

(th-ip-doe)=
## Designs of experiments

**Formulation.** A design is a set of $n$ points in the space of the parameters. Each parameter has a law, and a number
$u\in[0, 1]$ becomes a value by the inverse of its distribution function:

```{list-table}
:header-rows: 1
:widths: 34 66

* - Law
  - Value
* - {py:class}`~dyna_jax.doe.Uniform` `(low, high)`
  - $x = l + (h - l)\,u$
* - {py:class}`~dyna_jax.doe.Normal` `(mean, std)`
  - $x = m + s\,\Phi^{-1}(u)$, with $\Phi$ the distribution of the standard normal law
* - {py:class}`~dyna_jax.doe.LogNormal` `(mean, std)`
  - $x = \exp(a + b\,\Phi^{-1}(u))$, $b^2 = \ln(1 + (s/m)^2)$, $a = \ln m - b^2/2$: $m$ and $s$ are those of $x$
```

**Latin hypercube.** The interval $[0, 1]$ of each parameter is cut into $n$ equal parts, and each part receives exactly
one point. With $\pi_j$ a random permutation of $0, \dots, n-1$ and $U_{ij}$ uniform in $[0, 1]$:

$$
u_{ij} = \frac{\pi_j(i) + U_{ij}}{n} .
$$ (eq-ip-lhs)

With `candidates=` larger than 1, several designs are drawn, and the one whose closest points are the farthest apart is
kept.

**Evaluation.** The model is compiled once, and mapped over the points by `jax.vmap`, in batches. With `gradients=True`
the derivatives of the outputs are computed in forward mode.

**Limits.** It is a sampling. No surrogate model is built.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.doe.lhs` draws, {py:func}`~dyna_jax.doe.run` computes, {py:class}`~dyna_jax.doe.Select` chooses the
outputs. Guide: {doc}`/analyses/design_of_experiments`.
:::

```{footbibliography}
```
