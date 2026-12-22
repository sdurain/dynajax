# Modes

This page gives the two eigenproblems of DynaJAX and their algorithms. The *real modes* are the free vibrations of an
undamped structure. The *complex modes* take the damping into account, or the friction of a sliding contact, and say
whether an equilibrium is stable. The symbols are in {ref}`th-notation`. The shift of the solvers is written $\sigma_s$
to avoid a clash with the stress.

(th-ep-real)=
## Real modes

**Hypotheses.** Small vibrations without damping. $\K$ is symmetric and positive semi-definite, $\M$ symmetric and
positive definite.

**Formulation.** A free vibration $\mathbf u(t) = \boldsymbol\varphi\cos(\omega t)$ of $\M\ddot{\mathbf u} +
\K\mathbf u = \mathbf 0$ satisfies

$$
\K\boldsymbol\varphi_i = \lambda_i\M\boldsymbol\varphi_i,\qquad \lambda_i = \omega_i^2,\qquad
f_i = \frac{\omega_i}{2\pi},\qquad
\boldsymbol\varphi_i^{\mathsf T}\M\boldsymbol\varphi_j = \delta_{ij} .
$$ (eq-ep-real)

The modes are orthogonal for $\M$ and for $\K$. Their amplitude is free: the last equation fixes it
(`normalization="mass"`). With `normalization="max"` the component of largest magnitude is 1 or -1.

Each eigenvalue is a stationary value of the Rayleigh quotient {footcite}`rayleigh1877,geradin2015`

$$
R(\mathbf v) = \frac{\mathbf v^{\mathsf T}\K\mathbf v}{\mathbf v^{\mathsf T}\M\mathbf v} .
$$ (eq-ep-rayleigh)

With the consistent mass and a full quadrature, the computed frequencies converge from above when the mesh is refined.

**Rigid modes.** A body that is not held has six modes at zero frequency (three in plane). Round-off gives them
small eigenvalues, positive or negative. Compare them to `spectrum_scale` of the result, the largest $K_{ii}/M_{ii}$,
and not to the first elastic frequency.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.modal_analysis` takes $\K$, $\M$ and the number of modes: the matrices of
{py:meth}`~dyna_jax.model.Structure.stiffness` and {py:meth}`~dyna_jax.model.Structure.mass`, or your own. Guide:
{doc}`/analyses/modal`.
:::

(th-ep-methods)=
## Algorithms for real modes

`method=` of {py:func}`~dyna_jax.analysis.modal_settings` chooses among three algorithms.

```{list-table}
:header-rows: 1
:widths: 16 34 24 26

* - `method=`
  - Modes found
  - Runs on
  - Default for
* - `"lanczos"`
  - the closest to the shift
  - the CPU
  - sparse matrices on the CPU
* - `"lobpcg"`
  - the lowest
  - the CPU or the GPU
  - sparse matrices on the GPU
* - `"dense"`
  - the closest to the shift
  - the CPU or the GPU
  - dense matrices, as those of a reduced model
```

(th-ep-lanczos)=
### Lanczos with shift-invert

**Algorithm.** The iterative methods find the largest eigenvalues first, and the modes wanted are the lowest. The
problem is therefore inverted about a shift $\sigma_s$ {footcite}`ericsson1980`:

$$
(\K - \sigma_s\M)^{-1}\M\,\boldsymbol\varphi = \vartheta\,\boldsymbol\varphi,\qquad
\vartheta = \frac{1}{\lambda - \sigma_s} .
$$ (eq-ep-shift-invert)

The eigenvalues closest to $\sigma_s$ become the largest $\vartheta$. Lanczos's method with implicit restarts, from
ARPACK {footcite}`lehoucq1998,sorensen1992`, needs one sparse factorization of $\K - \sigma_s\M$, then one solve per
iteration.

**Default shift.** It is small, negative, and scaled to the problem:

$$
\sigma_s = -10^{-8}\,\max_i\frac{K_{ii}}{M_{ii}} .
$$ (eq-ep-shift)

$\K - \sigma_s\M$ is then positive definite, even when the body is free. To find the modes around a frequency $f$, give
`sigma=(2*pi*f)**2`.

(th-ep-lobpcg)=
### LOBPCG

**Algorithm.** LOBPCG minimizes the Rayleigh quotient on a block of vectors {footcite}`knyazev2001`. It needs products
with $\K$ and $\M$ but no factorization, so it suits the GPU. The block $\mathbf X$ holds the $k$ modes asked and at
least 4 more, to converge faster. Each iteration:

1. computes the residuals $\mathbf R = \K\mathbf X - \M\mathbf X\operatorname{diag}(\boldsymbol\vartheta)$;
2. preconditions them by the diagonal, $\mathbf W = \operatorname{diag}(\K - \sigma_s\M)^{-1}\mathbf R$;
3. makes $[\mathbf W, \mathbf P]$ orthogonal to $\mathbf X$ and orthonormal for $\M$, where $\mathbf P$ holds the
   previous directions {footcite}`hetmaniuk2006,stathopoulos2002,duersch2018`;
4. solves the small dense problem projected on $[\mathbf X, \mathbf W, \mathbf P]$ and keeps the lowest vectors.

A mode has converged when $\|\mathbf r_i\| \le \mathrm{tol}\,|\vartheta_i|\,\|\M\mathbf x_i\|$, with
`tol=1e-10` by default, or when its residual is at the level of round-off (the rigid modes).

**Limits.** It gives the lowest modes only: `sigma=` is refused. The diagonal is a weak preconditioner, so the number of
iterations grows when the mesh is refined. Beyond 2000 iterations it raises an error.

(th-ep-dense)=
### Dense method

**Algorithm.** With the factorization of Cholesky $\M = \mathbf L\mathbf L^{\mathsf T}$, the problem becomes a standard
symmetric one:

$$
\left(\mathbf L^{-1}\K\mathbf L^{-\mathsf T}\right)\mathbf y = \lambda\,\mathbf y,\qquad
\boldsymbol\varphi = \mathbf L^{-\mathsf T}\mathbf y .
$$ (eq-ep-dense)

All the eigenvalues are computed, then the $k$ closest to the shift are kept. The cost grows as $n^3$: sparse matrices
are accepted up to 6000 free dofs.

(th-ep-complex)=
## Complex modes

**Hypotheses.** Any real $\K$, $\C$ and $\M$, with $\M$ invertible. The matrices need not be symmetric: the friction
of a sliding contact and the rotating frame make them so.

**Formulation.** The motions $\mathbf u = \boldsymbol\varphi\,e^{\lambda t}$ of $\M\ddot{\mathbf u} +
\C\dot{\mathbf u} + \K\mathbf u = \mathbf 0$ solve the quadratic eigenproblem {footcite}`tisseur2001`

$$
\mathbf T(\lambda)\,\boldsymbol\varphi = (\lambda^2\M + \lambda\C + \K)\,\boldsymbol\varphi = \mathbf 0,\qquad
\boldsymbol\psi^{\mathsf T}\mathbf T(\lambda) = \mathbf 0 .
$$ (eq-ep-quadratic)

$\boldsymbol\varphi$ is the right mode and $\boldsymbol\psi$ the left one. The eigenvalue gives the frequency and the
growth of the motion:

$$
\lambda = \sigma + \mathrm i\,\omega_d,\qquad f = \frac{\omega_d}{2\pi},\qquad
\zeta = -\frac{\operatorname{Re}\lambda}{|\lambda|} .
$$ (eq-ep-growth)

When $\operatorname{Re}\lambda < 0$ the motion decays. When $\operatorname{Re}\lambda > 0$ it grows: the equilibrium is
unstable. Eigenvalues come in conjugate pairs, and the analysis returns one of each pair.

```{list-table}
:header-rows: 1
:widths: 18 44 38

* - `method=`
  - Algorithm
  - Default for
* - `"arnoldi"`
  - {ref}`th-ep-arnoldi`
  - sparse matrices on the CPU, and on the GPU above 3000 free dofs
* - `"dense"`
  - {ref}`th-ep-complex-dense`
  - dense matrices, and sparse ones on the GPU up to 3000 free dofs
* - `"homotopy"`
  - {ref}`th-ep-homotopy`
  - never: an approximation, on request
```

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.modal_analysis` with `C=`, and `modal_settings(symmetric=False)` when a matrix is not
symmetric. `eigenvalues` holds $\lambda$ in 1/s, `left_modes` the left modes. Guide: {doc}`/analyses/complex_modes`.
:::

(th-ep-arnoldi)=
### Arnoldi with shift-invert

**Algorithm.** With $\mathbf z = (\mathbf x, \mu\mathbf x)$, $\mu = \lambda/w_0$ and $w_0 = \sqrt{\max|K_{ii}|/\max
|M_{ii}|}$ to balance the two blocks, the quadratic problem becomes linear, of size $2n$:

$$
\begin{gathered}
\mathbf A\mathbf z = \mu\,\mathbf B\mathbf z, \\[4pt]
\mathbf A = \begin{bmatrix}\mathbf 0 & \mathbf I\\ -\K & -w_0\C\end{bmatrix}, \\[4pt]
\mathbf B = \begin{bmatrix}\mathbf I & \mathbf 0\\ \mathbf 0 & w_0^2\M\end{bmatrix} .
\end{gathered}
$$ (eq-ep-state)

The method of Arnoldi, from ARPACK, is applied to $(\mathbf A - \tau\mathbf B)^{-1}\mathbf B$ with $\tau =
\sigma_s/w_0$. The blocks are eliminated by hand, so that the only matrix to factorize is

$$
\mathbf P(\sigma_s) = \K + \sigma_s\C + \sigma_s^2\M ,
$$ (eq-ep-dynamic-shift)

of size $n$. With `symmetric=False`, the left modes come from the transposed problem, with the transposed solves of
the same factors. Otherwise they are the right ones, up to a factor.

**Shift.** It is in 1/s here, since $\lambda$ is. The default finds the lowest $|\lambda|$. `sigma=2j*pi*f` finds the
modes around the frequency $f$.

**Limits.** With a damping $\beta\K$, the modes above $\omega = 2/\beta$ become pairs of real roots, many of them near
$-1/\beta$. The convergence is slow when they are close to the shift: a complex shift avoids them.

(th-ep-complex-dense)=
### Dense state matrix

**Algorithm.** The state matrix $\begin{bmatrix}\mathbf 0 & \mathbf I\\ -\M^{-1}\K & -\M^{-1}\C\end{bmatrix}$, scaled
by $w_0$, is given to a dense eigensolver, which returns all its $2n$ eigenvalues. With `symmetric=True` (the
default), the Cholesky factor of $\M$ replaces its inverse, and the left modes are the right ones up to a factor.
Otherwise the left modes are $\M^{-\mathsf T}$ times the second half of the rows of the inverse of the matrix of the
right ones.

(th-ep-homotopy)=
### Homotopy

This method is an approximation for many analyses of the same model, for instance a sweep of the friction coefficient.
It solves one real problem, then small dense ones {footcite}`sadet2021,he1999`.

**Formulation.** The matrices are split into a symmetric *nominal* problem $(\K_0, \M_0)$ and a perturbation, with a
parameter $\varepsilon$ that goes from 0 to 1: $\K = \K_0 + \varepsilon\K_A$, $\M = \M_0 + \varepsilon\M_A$, $\C =
\varepsilon\C_A$. Each complex mode is a series in $\varepsilon$ that starts from a real mode:

$$
\lambda = \sum_n \varepsilon^n\lambda_n,\qquad
\boldsymbol\varphi = \sum_n \varepsilon^n\boldsymbol\varphi_n,\qquad
\lambda_0 = \mathrm i\omega,\qquad \K_0\boldsymbol\varphi_0 = \omega^2\M_0\boldsymbol\varphi_0 .
$$ (eq-ep-series)

The order $n$ of {eq}`eq-ep-quadratic` gives the term $n$ from the previous ones:

$$
(\K_0 + \lambda_0^2\M_0)\,\boldsymbol\varphi_n = -2\lambda_0\lambda_n\M_0\boldsymbol\varphi_0 - \mathbf G_n,\qquad
\lambda_n = -\frac{\boldsymbol\varphi_0^{\mathsf T}\mathbf G_n}{2\lambda_0} .
$$ (eq-ep-homotopy)

$\mathbf G_n$ gathers the terms already known. With $q_j = \sum_{a=0}^{j}\lambda_a\lambda_{j-a}$:

$$
\begin{aligned}
\mathbf G_n ={}& \K_A\boldsymbol\varphi_{n-1} + \C_A\sum_{j=0}^{n-1}\lambda_j\boldsymbol\varphi_{n-1-j}\\
&+ \M_A\sum_{c=0}^{n-1} q_{n-1-c}\boldsymbol\varphi_c\\
&+ \M_0\Big(\sum_{c=1}^{n-1} q_{n-c}\boldsymbol\varphi_c + (q_n - 2\lambda_0\lambda_n)\boldsymbol\varphi_0\Big) .
\end{aligned}
$$ (eq-ep-homotopy-terms)

**Algorithm.**

1. Compute the `real_modes` lowest real modes of the nominal problem.
2. For each mode asked, compute its terms up to `homotopy_order`, for the problem and, when it is not symmetric, for its
   transpose. The singular
   systems are solved on the real modes, with a static correction {footcite}`wang1991`.
3. Gather the real modes and the real and imaginary parts of the terms in a basis, orthonormal for $\M_0$.
4. Project the three matrices on the basis, and solve the small problem by the dense method.

The series is therefore never summed: it only builds a basis, and the projected problem finds the eigenvalues.

**Limits.** The accuracy depends on `homotopy_order` (3 by default) and `real_modes` (twice the number of modes by
default). The log gives the change of the growth rates between the last two orders, and a WARNING when it is above 5
%. Give as `nominal=` the sliding tangent *without* its friction, `linearize(..., friction=False)`. The default, the
symmetric part of the tangent with friction, is not a good start, and it is refused when it has a negative eigenvalue.

:::{admonition} In DynaJAX
:class: tip
`modal_settings(method="homotopy", homotopy_order=, real_modes=, symmetric=False)` and `nominal=(K0, M0)` of
{py:func}`~dyna_jax.analysis.modal_analysis`. {py:func}`~dyna_jax.reduction.homotopy_basis` returns the basis itself:
give it to `linearize(..., basis=)`. For each new friction coefficient the static equilibrium and the tangent are
still those of the full model, but the eigenproblem is small and dense. A basis is valid while the pairs keep the
states it was built with.
:::

(th-ep-linearize)=
## Stability of a sliding equilibrium

**Physical problem.** A pad is pressed on a disc that turns. The sliding may be unstable although nothing excites it:
two modes merge into one that grows and one that decays. This is the mode coupling behind brake squeal
{footcite}`kinkaid2003,ouyang2005`.

**Formulation.** The motion is $\mathbf u = \mathbf u_0 + \delta\mathbf u$, with $\mathbf u_0$ a static equilibrium. For
a small $\delta\mathbf u$:

$$
\M_T\,\delta\ddot{\mathbf u} + \C_T\,\delta\dot{\mathbf u} + \K_T\,\delta\mathbf u = \mathbf 0,\qquad
\K_T = \K + \mathbf G^{\mathsf T}\operatorname{diag}(\mathbf S_i)\,\mathbf G .
$$ (eq-ep-linearized)

$\mathbf G$ gives the relative motion of the two sides of each contact pair, and $\mathbf S_i$ is the stiffness of the
pair $i$ in its state at the equilibrium. With $k$ the penalty, $\boldsymbol n$ the normal, and $\boldsymbol s$ the unit
direction of the sliding velocity of the master:

$$
\mathbf S =
\begin{cases}
\mathbf 0 & \text{open}\\
k\,\boldsymbol n\boldsymbol n^{\mathsf T} & \text{frictionless}\\
k\,\boldsymbol I & \text{sticking}\\
k\,\boldsymbol n\boldsymbol n^{\mathsf T} + \mu k\,\boldsymbol s\boldsymbol n^{\mathsf T} & \text{sliding} .
\end{cases}
$$ (eq-ep-pair-stiffness)

The last term makes $\K_T$ non-symmetric: a change of pressure changes the tangential force, but the opposite is not
true. The eigenvalues of $(\K_T, \C_T, \M_T)$ with a positive real part are the unstable modes. This is the *complex
eigenvalue analysis* (CEA).

**Exact contact.** With `method="lagrange"` or `"augmented"` the closed pairs keep a zero gap. Their constraints are
eliminated by two projections, $\mathbf P_T$ for the motions and $\mathbf P_W$ for the equations, which differ because
of the friction:

$$
\K_T = \mathbf P_W^{\mathsf T}\K\,\mathbf P_T + s\,m_0\,\mathbf E_W\mathbf E_T^{\mathsf T},\qquad
\M_T = \mathbf P_W^{\mathsf T}\M\,\mathbf P_T + m_0\,\mathbf E_W\mathbf E_T^{\mathsf T},\qquad
\C_T = \mathbf P_W^{\mathsf T}\C\,\mathbf P_T .
$$ (eq-ep-bonded)

The terms with $\mathbf E_T$ and $\mathbf E_W$, the unit columns of the eliminated dofs, keep the size of the
matrices. They add artificial modes far above the physical ones, of eigenvalue $s \approx 10^3\max_i K_{ii}/M_{ii}$;
$m_0$ is about the largest $M_{ii}$. Both maxima are smooth ones, slightly larger, so that they have a derivative. If
the model also has contacts by penalty, their stiffness is added to $\K$ first.

**Friction damping** (`slip_damping=True`). When the direction of sliding turns, the friction force turns with it. For
a drive velocity $\boldsymbol V$ in the tangent plane of projector $\mathbf P = \boldsymbol I - \boldsymbol n
\boldsymbol n^{\mathsf T}$, a pair of normal force $N$ adds the damping

$$
\mathbf C_i = \frac{\mu N}{|\mathbf P\boldsymbol V|}\left(\mathbf P - \boldsymbol s\boldsymbol s^{\mathsf T}\right) .
$$ (eq-ep-slip-damping)

It acts across the sliding direction only: it is zero in plane. The classical analysis leaves it out, and this is the
default. The formula holds at low frequency, when $\omega\,\mu N/(k|\mathbf P\boldsymbol V|)\ll1$.

**Limits.**

* Small sliding and linear facets, against a meshed or a rigid master. Large sliding, quadratic facets, models with
  rotations, the rotating frame, and contact nodes that belong to a linear relation are refused.
* The states of the pairs are those of the equilibrium. The analysis says that a small motion grows, not how far: the
  amplitude needs a transient analysis.
* A pair that slides without a drive is taken as sticking.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.linearize`, then {py:func}`~dyna_jax.analysis.modal_analysis` with
`modal_settings(symmetric=False)`. The drive is the keyword `drive=` of {py:meth}`~dyna_jax.model.Setup.contact`
({ref}`th-ct-steady`). Guide: {doc}`/analyses/complex_modes`.
:::

(th-ep-mac)=
## Comparing modes: MAC

**Formulation.** The modal assurance criterion measures how parallel two shapes are {footcite}`allemang1982`:

$$
\operatorname{MAC}_{ij} = \frac{|\mathbf a_i^{\mathsf H}\mathbf b_j|^2}
{(\mathbf a_i^{\mathsf H}\mathbf a_i)\,(\mathbf b_j^{\mathsf H}\mathbf b_j)}\in[0, 1] .
$$ (eq-ep-mac)

It is 1 when the two shapes are proportional, whatever their amplitude and phase. It pairs the modes of two models, or
of a model and a test, when their order changes.

**Limits.** It ignores the mass: two different modes of one structure may have a MAC that is not zero.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.mac`; {py:func}`~dyna_jax.view.mac_figure` draws it.
:::

(th-ep-derivative)=
## Derivatives

The derivative of an eigenvalue needs only its mode. For real modes normalized by the mass, and for complex modes with
$\boldsymbol\psi^{\mathsf T}\mathbf T'(\lambda)\boldsymbol\varphi = 1$:

$$
\dd\lambda = \boldsymbol\varphi^{\mathsf T}(\dd\K - \lambda\,\dd\M)\,\boldsymbol\varphi,\qquad
\dd\lambda = -\boldsymbol\psi^{\mathsf T}(\lambda^2\,\dd\M + \lambda\,\dd\C + \dd\K)\,\boldsymbol\varphi .
$$ (eq-ep-dlambda)

The gradient of a frequency or of a growth rate therefore costs no additional solve. The derivative of a mode needs one
more system per mode. Both proofs are in {ref}`th-ad-eigen`.

**Limits.** The formulas need distinct eigenvalues. Two frequencies are equal when the model has a symmetry, as a square
section: the modes are then not unique, and their derivative does not exist. The sum of the equal eigenvalues stays
differentiable. At the onset of an instability by mode coupling two complex eigenvalues merge, and
$\dd\lambda$ goes to infinity.

## Limits

* The number of modes is asked, not a frequency band.
* ARPACK may miss one copy of an eigenvalue that is exactly repeated.
* Rigid modes have $f = 0$: differentiate the eigenvalue, not the frequency, because the square root has no derivative
  at zero.

```{footbibliography}
```
