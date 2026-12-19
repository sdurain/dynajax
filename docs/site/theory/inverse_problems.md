# Inverse problems and designs of experiments

An inverse problem seeks the parameters $\boldsymbol\theta$ of a model (a field of moduli, a friction coefficient, a
damping) from measurements. DynaJAX supplies the forward model and its exact derivatives ({doc}`differentiation`);
the cost functions, regularizations and optimizers are written by the user on top of the public entries. This page
gives the methods the repository implements in its examples: **finite-element model updating** (FEMU) by least
squares, the **constitutive relation error** (CRE, *erreur en relation de comportement*) and its **modified** form for
noisy data, a **neural field** of moduli identified by the modified CRE, and the **designs of experiments** of
`dyna_jax.doe`. The notation is that of {ref}`th-notation`.

(th-ip-femu)=
## Model updating by least squares (FEMU)

**Problem.** A displacement field $\mathbf u_m$ is measured on the free dofs under known loads $\mathbf f$; the model
predicts $\mathbf v(\boldsymbol\theta)$, $\mathbf K(\boldsymbol\theta)\mathbf v = \mathbf f$. The output-error
functional is

$$
J(\boldsymbol\theta) = \tfrac12\|\mathbf v(\boldsymbol\theta) - \mathbf u_m\|^2_{L^2} = \tfrac12(\mathbf v - \mathbf
u_m)^{\mathsf T}\mathbf W(\mathbf v - \mathbf u_m),
$$ (eq-ip-femu)

$\mathbf W$ a discrete $L^2$ norm (in the examples the lumped mass divided by the density: the nodal volumes)
{footcite}`friswell1995`. Its gradient is one adjoint solve, $\mathbf K\boldsymbol\lambda = \mathbf W(\mathbf v -
\mathbf u_m)$, $\partial J/\partial\theta_c = -\boldsymbol\lambda^{\mathsf T}(\partial\mathbf K/\partial\theta_c)
\mathbf v$, which `jax.grad` produces from the linear-solve rule {eq}`eq-ad-linear` whatever the number of parameters.
$J$ is not convex in the moduli in general.

(th-ip-cre)=
## The constitutive relation error

**Physical idea.** The equations of linear elasticity split into the kinematic admissibility (KA: compatibility and
the imposed displacements), the static admissibility (SA: equilibrium with the loads) and the constitutive relation
$\boldsymbol\sigma = \mathbb C(\boldsymbol\theta):\boldsymbol\varepsilon(\mathbf u)$. The CRE keeps KA and SA exact and
measures the violation of the constitutive relation {footcite}`ladeveze1983,ladeveze2005`: for $\hat{\mathbf u}$ KA and
$\hat{\boldsymbol\sigma}$ SA,

$$
e^2(\hat{\mathbf u}, \hat{\boldsymbol\sigma}; \boldsymbol\theta) = \tfrac12\int_\Omega\left(\hat{\boldsymbol\sigma} -
\mathbb C:\boldsymbol\varepsilon(\hat{\mathbf u})\right):\mathbb C^{-1}:\left(\hat{\boldsymbol\sigma} -
\mathbb C:\boldsymbol\varepsilon(\hat{\mathbf u})\right)\mathrm d\Omega .
$$ (eq-ip-cre)

**Properties.** $e^2\ge 0$, and $e^2 = 0$ only at the exact solution. The **Prager-Synge** identity
{footcite}`prager1947` splits it into the energy errors of both fields,

$$
e^2 = \tfrac12\|\hat{\mathbf u} - \mathbf u_{\text{ex}}\|_E^2 + \tfrac12\|\hat{\boldsymbol\sigma} -
\boldsymbol\sigma_{\text{ex}}\|_{\mathbb C^{-1}}^2 ,
$$ (eq-ip-prager-synge)

and $e^2 = \Pi(\hat{\mathbf u}) + \Pi^*(\hat{\boldsymbol\sigma})$ is the **duality gap** between the potential and the
complementary energies.

**For updating** {footcite}`ladeveze1994,ladeveze1999,florentin2010`, take $\hat{\mathbf u} = \mathbf u_m$ (the measured
field, KA) and minimize $e^2$ over the SA stresses: the minimizer is $\hat{\boldsymbol\sigma} = \mathbb C:
\boldsymbol\varepsilon(\mathbf v)$ with $\mathbf v$ the model solution under the same loads. After discretization,

$$
\mathrm{CRE}(\boldsymbol\theta) = \tfrac12(\mathbf u_m - \mathbf v)^{\mathsf T}\mathbf K(\boldsymbol\theta)(\mathbf u_m
- \mathbf v),\qquad \mathbf K(\boldsymbol\theta)\mathbf v = \mathbf f,
$$ (eq-ip-cre-discrete)

which equals $\Pi(\mathbf u_m) - \Pi(\mathbf v)$, $\Pi(\mathbf u) = \tfrac12\mathbf u^{\mathsf T}\mathbf K\mathbf u -
\mathbf f^{\mathsf T}\mathbf u$. Its value is the sum over the cells of the strain energy of $\mathbf u_m - \mathbf v$,
$\sum_c W_c(\mathbf u_m - \mathbf v)$: the **map of the error**, which locates a defect before any updating.

**Convexity.** Writing $\mathrm{CRE}(\mathbf E) = \tfrac12\mathbf u_m^{\mathsf T}\mathbf K(\mathbf E)\mathbf u_m -
\mathbf f^{\mathsf T}\mathbf u_m + \tfrac12\mathbf f^{\mathsf T}\mathbf K(\mathbf E)^{-1}\mathbf f$ for a field of
moduli $\mathbf E$ (one per cell): $\mathbf K$ is linear in $\mathbf E$ and $\mathbf X\mapsto\mathbf f^{\mathsf
T}\mathbf X^{-1}\mathbf f$ is convex on symmetric positive definite matrices, so the **CRE is convex in the moduli**
when the full field is measured and the loads are known, unlike {eq}`eq-ip-femu`.

**Gradient.** By the envelope theorem (the minimization over the SA fields) and Euler's identity for an energy linear
in $E_c$,

$$
\frac{\partial\,\mathrm{CRE}}{\partial E_c} = \frac{W_c(\mathbf u_m) - W_c(\mathbf v)}{E_c},\qquad
W_c = E_c\frac{\partial W}{\partial E_c},
$$ (eq-ip-cre-gradient)

which `jax.value_and_grad` through {py:meth}`~dyna_jax.model.Structure.stiffness`,
{py:func}`~dyna_jax.linalg.factorize` and the products reproduces (one adjoint solve on the same factors; a
notebook of the development checks it against this closed form to $7.7\times10^{-12}$).

**Algorithm (from that notebook, not part of this release).**

1. Build the structure with a field of moduli, one per cell; read $\mathbf u_m$ on the free dofs.
2. Scale the unknowns, $x_c = E_c/E_0\in[0.05, 5]$, and the cost by its initial value.
3. Minimize by L-BFGS-B {footcite}`liu1989,nocedal2006` (SciPy), the cost and its gradient from one `jax.jit` of
   `jax.value_and_grad` (one factorization and two solves per evaluation).

In that notebook (decision above, measurement simulated on a mesh twice finer, so without inverse crime), the CRE
reached its floor in about 30 iterations, the FEMU of {eq}`eq-ip-femu` in 150 to 200, with mean errors of 1.14 % and
1.02 % of $E_0$ on 800 moduli.

(th-ip-mcre)=
## The modified constitutive relation error

With noisy data the measured field is not trusted exactly: the **modified** CRE {footcite}`feissel2007,benazzouna2015`
relaxes $\hat{\mathbf u} = \mathbf u_m$ into a penalty on the misfit,

$$
\mathrm{mCRE}(\mathbf E) = \min_{\mathbf u}\ \tfrac12(\mathbf u - \mathbf v)^{\mathsf T}\mathbf K(\mathbf E)(\mathbf u
- \mathbf v) + \tfrac{\kappa}{2}\|\mathbf u - \mathbf u_m\|^2_{L^2},\qquad
(\mathbf K(\mathbf E) + \kappa\mathbf W)\,\mathbf u = \mathbf f + \kappa\mathbf W\mathbf u_m ,
$$ (eq-ip-mcre)

a screened elasticity of length $\ell = \sqrt{E_0/\kappa}$: the field $\mathbf u$ follows the data on scales larger
than $\ell$ and the model below. Each evaluation takes two factorizations ($\mathbf K$ and $\mathbf K + \kappa\mathbf
W$), and JAX differentiates through both solves. Morozov's discrepancy principle {footcite}`morozov1966` (choose
$\kappa$ so that the misfit equals the noise level) is the classical choice of $\kappa$; the notebook states it and
sweeps $\ell$ instead. On 32 zones with 0.2 % noise it reported 5.04 % error with the mCRE at $\ell = 10$ mm against
31.4 % with the plain CRE, biased by the noise.

**Dynamics.** Measured modes enter as static loads, $\mathbf f_k = \omega_k^2\mathbf M\boldsymbol\varphi_k$ scaled so
that $\omega_k^2\boldsymbol\varphi_k^{\mathsf T}\mathbf M\boldsymbol\varphi_k = 1$ (the kinetic relation trusted):
the CRE of each mode is then {eq}`eq-ip-cre-discrete` and their sum is minimized. The frequency-domain and transient
forms of the CRE {footcite}`banerjee2013,feissel2007` are not built.

(th-ip-neural)=
## A neural field of moduli

A second notebook of the development (not part of this release either) identifies three materials, where they are
and their moduli, from two noisy load cases, with the mCRE {eq}`eq-ip-mcre` summed over the cases
($\kappa = E_{\text{ref}}/\ell^2$, $\mathbf W$ the nodal volumes). Three parametrizations of the field are compared:

```{list-table}
:header-rows: 1
:widths: 28 52 20

* - Parametrization
  - Field
  - Parameters
* - one modulus per cell
  - $E_c = E_{\text{ref}}\,e^{p_c}$
  - 800
* - a coordinate network
  - $E(\boldsymbol x) = E_{\text{ref}}\exp(\mathcal N_\theta(\gamma(\boldsymbol x)))$, Fourier features
    $\gamma = (\sin k\pi x, \cos k\pi x, \sin k\pi y, \cos k\pi y)_{k=1..4}$, two tanh layers of 32
  - 1 633
* - three materials
  - $E(\boldsymbol x) = \sum_k w_k(\boldsymbol x)E_k$, softmax weights from a network, learned $E_k$, an entropy
    penalty of weight 0.01 on the weights
  - 1 702
```

The Fourier features counter the spectral bias of networks towards smooth functions {footcite}`rahaman2019,tancik2020`.
The training is Adam {footcite}`kingma2015` (optax) with a cosine decay from 0.01, 800 steps in one `jax.lax.scan`
under `jax.jit`, the moduli learning faster than the network weights (`optax.multi_transform`). A campaign of virtual
tests runs as one `jax.vmap` of the whole training: an ensemble whose spread maps the uncertainty
{footcite}`lakshminarayanan2017`. The network makes the cost **non-convex** (a local minimum appears on one test), and
a stiff insert where the bending strain vanishes is weakly determined. For the three-material network, the notebook
measured an mCRE at the noise level
(0.0699 J), 1.9 % mean error and 99.4 % of the cells in the right material.

(th-ip-doe)=
## Designs of experiments

`dyna_jax.doe` evaluates a model on many parameter points, with or without derivatives.

**Laws** map a column of the unit hypercube to physical values by their inverse distribution function, in JAX
(differentiable in the parameters of the law): {py:class}`~dyna_jax.doe.Uniform` $x = l + (h - l)u$ (a plain tuple
`(low, high)` means a uniform law); {py:class}`~dyna_jax.doe.Normal` $x = m + s\,\Phi^{-1}(u)$;
{py:class}`~dyna_jax.doe.LogNormal` given by the mean $m$ and standard deviation $s$ of $X$ itself,
$\sigma^2 = \ln(1 + (s/m)^2)$, $\mu = \ln m - \sigma^2/2$, $x = \exp(\mu + \sigma\Phi^{-1}(u))$.

**Latin hypercube** ({py:func}`~dyna_jax.doe.lhs`, `space, n_samples, key=0, candidates=1`): column $j$ of the unit
design is $(\pi_j(i) + U_{ij})/n$, $\pi_j$ a random permutation and $U_{ij}$ a uniform jitter, so that each of the $n$
strata of each variable holds exactly one point. With `candidates > 1`, that many designs are drawn and the
**maximin** one is kept: the largest smallest Euclidean distance between its points in the unit hypercube (not
computed above 4096 points).

**Evaluation** ({py:func}`~dyna_jax.doe.run`, `model, design, outputs=None, gradients=False, batch_size=16, ...`): one
`jax.jit(jax.vmap(point))` compiled once and evaluated by batches (the last one padded), the host callbacks receiving a
whole batch; the results are sized by `jax.eval_shape` before computing, and `store=` writes them batch by batch to
memory-mapped files that an interrupted run resumes. `gradients=True` adds the derivatives of every real output in the
design parameters by `jax.jacfwd`: a transient model then needs `transient_settings(derivatives="forward")`
({ref}`th-ad-transient`). {py:class}`~dyna_jax.doe.Select` chooses the outputs (nodes, components, reductions).

:::{admonition} Differentiability
:class: dj-differentiable
The costs of this page are compositions of differentiable entries: the stiffness assembled from a field of moduli,
the factorization and its solves ({eq}`eq-ad-linear`), the modes ({doc}`eigenproblems`). The gradient of the CRE, the
mCRE or a FEMU misfit in $n$ moduli costs one or two adjoint solves on the factors of the forward pass, whatever $n$;
a network of the field is differentiated through the same chain by `jax.grad`, and an ensemble of trainings maps by
`jax.vmap`. `doe.run(gradients=True)` is forward mode only.
:::

## Limits

* Nothing of this page beyond `dyna_jax.doe` is a library entry: CRE, mCRE, FEMU and the neural field are written in
  those notebooks with public entries, SciPy and optax.
* The CRE as built needs a full-field measurement with known loads; sparse sensors would need an observation operator
  in the mCRE, not built. The dynamic CRE with its kinetic term, harmonic data, Morozov's choice of $\kappa$ and the
  Hessian for uncertainty quantification are not built.
* The neural parametrization makes the identification non-convex.
* A design of experiments is a sampling: it carries no surrogate model.

## Implementation and examples

* Files: `dyna_jax/doe/distributions.py`, `dyna_jax/doe/lhs.py`, `dyna_jax/doe/evaluate.py`; the two notebooks of this
  page are not part of this release.
* Public entries: {py:meth}`~dyna_jax.model.Structure.stiffness`, {py:func}`~dyna_jax.linalg.factorize`,
  {py:func}`~dyna_jax.analysis.modal_analysis`, {py:func}`~dyna_jax.doe.lhs`, {py:func}`~dyna_jax.doe.run`,
  {py:class}`~dyna_jax.doe.Design`, {py:class}`~dyna_jax.doe.Select`.
* Examples: {doc}`/learn/plot_12_first_inverse_problem`, {doc}`/user_guide/design_of_experiments`.

```{footbibliography}
```
