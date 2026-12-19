# Eigenproblems

Two eigenproblems appear in DynaJAX: the **free vibrations** of a structure (a real symmetric generalized problem),
and its **complex modes** when damping or a non-symmetric tangent couples the modes (a quadratic eigenproblem). Each
has several forward solvers and **one derivative rule**, written once for all of them. This page also gives the linearized system about a static
equilibrium with contact and the complex eigenvalue analysis (CEA) built on it. The notation is that of
{ref}`th-notation`; to avoid the clash with the stress, the shift of the solvers is written $\sigma_s$ (the keyword
`sigma` of {py:func}`~dyna_jax.analysis.modal_settings`).

(th-ep-real)=
## Free vibrations: the real generalized problem

**Physical problem and hypotheses.** Small undamped vibrations $\mathbf u(t) = \boldsymbol\varphi\,e^{\mathrm i\omega
t}$ of the semi-discrete equation $\mathbf M\ddot{\mathbf u} + \mathbf K\mathbf u = \mathbf 0$ on the free dofs
({doc}`finite_elements`), with $\mathbf K$ symmetric positive semi-definite (rigid-body modes allowed) and
$\mathbf M$ symmetric positive definite:

$$
\mathbf K\boldsymbol\varphi_i = \lambda_i\mathbf M\boldsymbol\varphi_i,\qquad \lambda_i = \omega_i^2,\qquad
\boldsymbol\varphi_i^{\mathsf T}\mathbf M\boldsymbol\varphi_j = \delta_{ij} .
$$ (eq-ep-real)

**Variational form.** The eigenpairs are the stationary points of the Rayleigh quotient
$R(\mathbf v) = \mathbf v^{\mathsf T}\mathbf K\mathbf v/\mathbf v^{\mathsf T}\mathbf M\mathbf v$
{footcite}`rayleigh1877,geradin2015`, the discrete counterpart of the stationarity of $\int_\Omega
\boldsymbol\varepsilon(\boldsymbol v):\mathbb C:\boldsymbol\varepsilon(\boldsymbol v)\,\mathrm dV - \omega^2\int_\Omega
\rho\,\boldsymbol v\cdot\boldsymbol v\,\mathrm dV$; the eigenvalues of the consistent mass converge from above, those
of a lumped mass usually from below.

{py:func}`~dyna_jax.analysis.modal_analysis` (`K, M, n_modes, *, C=None, settings=..., cache=None`) returns the
`n_modes` pairs and the frequencies $f_i = \sqrt{\max(\lambda_i, 0)}/2\pi$ (round-off negatives of rigid modes clamped;
differentiate the eigenvalues, not the frequencies, of a free structure: the square root has no derivative at zero).

(th-ep-methods)=
### Three forward methods

```{list-table} The forward methods of modal_settings(method=...)
:header-rows: 1
:widths: 14 52 14 20

* - Method
  - Algorithm
  - Where
  - Default when
* - `"lanczos"`
  - implicitly restarted Lanczos of ARPACK {footcite}`lehoucq1998,sorensen1992` in **shift-invert** mode
    {footcite}`ericsson1980`, `which="LM"` on $(\mathbf K - \sigma_s\mathbf M)^{-1}\mathbf M$, the operator one sparse
    factorization of $\mathbf K - \sigma_s\mathbf M$ by the backend of every other solve ({doc}`linear_algebra`),
    a fixed start vector
  - host callback
  - sparse matrices on the CPU
* - `"dense"`
  - Cholesky $\mathbf M = \mathbf L\mathbf L^{\mathsf T}$, `eigh` of the symmetrized $\mathbf L^{-1}\mathbf K
    \mathbf L^{-\mathsf T}$, $\boldsymbol\varphi = \mathbf L^{-\mathsf T}\mathbf y$; the $k$ closest to $\sigma_s$
  - JAX, any device
  - dense matrices (a reduced model); sparse ones up to `DENSE_LIMIT` = 6000 free dofs
* - `"lobpcg"`
  - LOBPCG {footcite}`knyazev2001` in JAX, Jacobi preconditioner of $\mathbf K - \sigma_s\mathbf M$, the $k$ lowest
  - JAX, device of the arrays
  - sparse matrices on the GPU
```

The names are those of {py:data}`~dyna_jax.analysis.METHODS`. Lanczos and the dense method return the $k$ pairs
closest to the shift, LOBPCG the $k$ lowest: they coincide when
$\mathbf K$ is semi-definite (the default shift lies below the spectrum); on an indefinite $\mathbf K$ they differ.

**Default shift scaled to the problem.**

$$
s = \max_{i:\,M_{ii} > 0}\frac{K_{ii}}{M_{ii}}\quad(\texttt{spectrum\_scale}),\qquad
\sigma_s = -\texttt{SHIFT\_FRACTION}\cdot s,\qquad \texttt{SHIFT\_FRACTION} = 10^{-8} .
$$ (eq-ep-shift)

$s$ is a Rayleigh quotient of one dof, hence at most $\lambda_{\max}$ and of its order; $\mathbf K - \sigma_s\mathbf M$
is then positive definite for a free structure with a condition number about $1/\texttt{SHIFT\_FRACTION}$, and its
factorization takes the symmetric-definite path of the backends. A fixed shift ($\sigma_s = -1$) leaves a condition
number near $\lambda_{\max}$ and was replaced for that reason.

**Normalizations** ({py:data}`~dyna_jax.analysis.NORMALIZATIONS`): `"mass"`, $\boldsymbol\varphi^{\mathsf T}\mathbf M
\boldsymbol\varphi = 1$ (default); `"max"`, the largest $|\varphi_j| = 1$. **Sign rule:** the first component larger
than $10^{-6}$ times the largest is positive.

(th-ep-lobpcg)=
### LOBPCG in JAX

The block $\mathbf X$ holds $m = k + \max(4, \lceil 0.2k\rceil)$ columns (`GUARD_MIN`, `GUARD_FRACTION`; the guard
vectors need not converge), started from a seeded Gaussian block made $\mathbf M$-orthonormal. Each iteration of a
`lax.while_loop` of fixed shapes (so that `jit` and `vmap` apply):

1. residuals $\mathbf R = \mathbf K\mathbf X - \mathbf M\mathbf X\operatorname{diag}(\boldsymbol\theta)$ and the
   convergence tests;
2. preconditioned residuals $\mathbf W = \mathbf T\mathbf R$, $\mathbf T = \operatorname{diag}(\mathbf K -
   \sigma_s\mathbf M)^{-1}$; converged columns of $\mathbf W$ and of the search directions $\mathbf P$ are masked
   (soft locking);
3. $\mathbf Y = [\mathbf W, \mathbf P]$ made $\mathbf M$-orthogonal to $\mathbf X$ {footcite}`hetmaniuk2006`, then
   $\mathbf M$-orthonormal by **SVQB applied twice** {footcite}`stathopoulos2002,duersch2018`: $\mathbf G =
   \mathbf Y^{\mathsf T}\mathbf M\mathbf Y$, $\mathbf D = \operatorname{diag}(\mathbf G)^{-1/2}$, $\mathbf D\mathbf G
   \mathbf D = \mathbf U\boldsymbol\Lambda\mathbf U^{\mathsf T}$, columns with $\Lambda < \texttt{DROP}\max\Lambda$
   masked ($\texttt{DROP} = 10^3\epsilon$), $\mathbf Y\leftarrow\mathbf Y\mathbf D\mathbf U\boldsymbol\Lambda^{-1/2}$;
4. Rayleigh-Ritz on $\mathbf S = [\mathbf X, \mathbf Y]$: the $m$ lowest pairs of $\mathbf S^{\mathsf T}\mathbf K
   \mathbf S$ (`eigh`), masked columns pushed above every Ritz value;
5. new directions $\mathbf P$ from the coefficients of $\mathbf Y$ made orthogonal to those of $\mathbf X$
   {footcite}`hetmaniuk2006`.

**Convergence** of pair $i$: relative residual $\|\mathbf r_i\|/(|\theta_i|\,\|\mathbf M\mathbf x_i\|) \le$ `tol`
(default `LOBPCG_TOL` = $10^{-10}$), or backward error $\|\mathbf r_i\|/((\|\mathbf K\|_1 + |\theta_i|\|\mathbf M\|_1)
\|\mathbf x_i\|) \le 10^3\epsilon$ (which passes the rigid modes, $\theta = 0$); re-checked after the loop; at most
`LOBPCG_ITERATIONS` = 2000 iterations; a block not converged raises when its results are read (a host callback), and
the matrices it cannot take are reported as faults (`FAULTS`: not finite, massless, preconditioner, broken). The Jacobi
preconditioner does not remove the growth of the condition number with the mesh: the iterations grow with it.

(th-ep-derivative)=
### The derivative rule of real eigenpairs

For a **simple** eigenvalue and $\mathbf M$-normalized modes, differentiating {eq}`eq-ep-real` and the normalization
gives {footcite}`fox1968,nelson1976`

$$
\mathrm d\lambda_i = \boldsymbol\varphi_i^{\mathsf T}(\mathrm d\mathbf K - \lambda_i\,\mathrm d\mathbf M)
\boldsymbol\varphi_i ,
$$ (eq-ep-dlambda)

$$
\begin{bmatrix}\mathbf K - \lambda_i\mathbf M & \mathbf M\boldsymbol\varphi_i\\ \boldsymbol\varphi_i^{\mathsf T}
\mathbf M & 0\end{bmatrix}
\begin{bmatrix}\mathrm d\boldsymbol\varphi_i\\ \mu\end{bmatrix}
=
\begin{bmatrix}-(\mathrm d\mathbf K - \lambda_i\,\mathrm d\mathbf M - \mathrm d\lambda_i\,\mathbf M)
\boldsymbol\varphi_i\\ -\tfrac12\,\boldsymbol\varphi_i^{\mathsf T}\mathrm d\mathbf M\,\boldsymbol\varphi_i
\end{bmatrix},\qquad \mu = 0 .
$$ (eq-ep-bordered)

The first row is the derivative of {eq}`eq-ep-real`, the second the derivative of the mass normalization. The
bordered matrix is regular when $\lambda_i$ is simple: $\mathbf K - \lambda_i\mathbf M$ is singular exactly along
$\boldsymbol\varphi_i$, which the border removes. This is the direct (algebraic) form of Nelson's method; both give
the same derivative.

**Algorithm.** `_eigenpairs` is a `jax.custom_jvp` whose forward pass is any of the three methods and whose JVP is
{eq}`eq-ep-dlambda`-{eq}`eq-ep-bordered`, transposed by JAX for the reverse mode and differentiated again for second
derivatives. The bordered systems are solved by

* `"lanczos"`: a sparse factorization of size $n + 1$ per mode on the host (a bordered pattern of $\mathbf K$);
* `"dense"`: a dense LU of size $n + 1$ per mode in JAX, one mode at a time;
* `"lobpcg"`: no factorization. The derivative is split on the $k$ computed modes $\boldsymbol\Phi$,
  $\mathrm d\boldsymbol\varphi_i = \sum_j a_j\boldsymbol\varphi_j + \mathbf w_i$,
  $a_j = \boldsymbol\varphi_j^{\mathsf T}\mathbf b_i/(\lambda_j - \lambda_i)$ for $j\ne i$ ($\mathbf b_i$ the
  right-hand side of {eq}`eq-ep-bordered`, $a_i$ from the normalization row), and with
  $\mathbf P = \mathbf I - \boldsymbol\Phi\boldsymbol\Phi^{\mathsf T}\mathbf M$
  $$
  \left(\mathbf P^{\mathsf T}(\mathbf K - \lambda_i\mathbf M)\mathbf P
  + \mathbf M\boldsymbol\Phi\boldsymbol\Phi^{\mathsf T}\mathbf M\right)\mathbf w_i = \mathbf P^{\mathsf T}\mathbf b_i ,
  $$ (eq-ep-deflated)
  symmetric positive definite on the $\mathbf M$-complement of $\boldsymbol\Phi$, solved by a deflated conjugate
  gradient to `TANGENT_TOL` = $10^{-12}$ with its true residual checked. Its convergence depends on the gap
  $\lambda_{k+1} - \lambda_i$ to the first mode not computed: when it does not converge the solve raises and says to
  ask for more modes or to take `"lanczos"` on the CPU.

The factorization of a bordered system is made **inside** the solve of a `jax.lax.custom_linear_solve`, so that JAX
removes it when only eigenvalues or frequencies reach the output: **a frequency gradient factorizes nothing beyond the
forward pass**.

:::{admonition} Differentiability
:class: dj-differentiable
Eigenvalues, frequencies and mass-normalized modes are differentiable in every value that enters $\mathbf K$ and
$\mathbf M$ (moduli, densities, thicknesses, fields per cell, coordinates through
{py:meth}`~dyna_jax.model.Structure.with_nodes`), in forward and reverse mode and to second order, by the one rule
{eq}`eq-ep-dlambda`-{eq}`eq-ep-bordered`; ARPACK, LAPACK and LOBPCG are never differentiated. `normalization="max"`
has its own rule, undefined where two components tie for the largest (it warns). **Repeated eigenvalues**: when two
computed eigenvalues are closer than `REPEATED_GAP` = $10^{-8}$ (relative), a differentiated call warns that the
eigenvector derivatives are undefined (a plain call is silent). The eigenvalue derivatives stay right along
perturbations that keep the symmetry that makes them repeated, and their sum over the cluster always. The mode
derivatives do not: in the documentation audit of 2026-12-15 (the square cantilever of the getting-started guide),
`"lanczos"` raised `SingularMatrixError` for a mode derivative as soon as the computed modes held the pair, even for
a simple mode beside it (its bordered systems are solved together, and its message blames the boundary conditions),
while `"dense"` and `"lobpcg"` returned finite but meaningless numbers with the warning. Differentiate modes only on
models whose computed eigenvalues are simple (a rectangular section rather than a square one).
:::

(th-ep-complex)=
## Complex modes: the quadratic eigenproblem

**Physical problem.** Damping that is not proportional, or a non-symmetric tangent (a sliding contact with friction),
couples the real modes: the free motions $\mathbf u = \boldsymbol\varphi\,e^{\lambda t}$ of $\mathbf M\ddot{\mathbf u}
+ \mathbf C\dot{\mathbf u} + \mathbf K\mathbf u = \mathbf 0$ solve {footcite}`tisseur2001`

$$
\mathbf T(\lambda)\boldsymbol\varphi = (\lambda^2\mathbf M + \lambda\mathbf C + \mathbf K)\boldsymbol\varphi =
\mathbf 0,\qquad \boldsymbol\psi^{\mathsf T}\mathbf T(\lambda) = \mathbf 0,
$$ (eq-ep-quadratic)

with right modes $\boldsymbol\varphi$ and left modes $\boldsymbol\psi$; $\operatorname{Re}\lambda$ is a growth rate
(1/s, the motion is unstable when it is positive) and $\operatorname{Im}\lambda$ a circular frequency. Called by
{py:func}`~dyna_jax.analysis.modal_analysis` with `C=` or `modal_settings(symmetric=False)`, for any real
$\mathbf K$, $\mathbf C$, $\mathbf M$ with $\mathbf M$ invertible ({py:data}`~dyna_jax.analysis.COMPLEX_METHODS`).

**Arnoldi in shift-invert on the state form** (`"arnoldi"`, the default of sparse matrices on the CPU). With
$w_0 = \sqrt{\max|K_{ii}|/\max|M_{ii}|}$ to balance the two blocks, $\mathbf z = (\mathbf x, \mu\mathbf x)$ and
$\mu = \lambda/w_0$,

$$
\mathbf A\mathbf z = \mu\mathbf B\mathbf z,\qquad
\mathbf A = \begin{bmatrix}\mathbf 0 & \mathbf I\\ -\mathbf K & -w_0\mathbf C\end{bmatrix},\qquad
\mathbf B = \begin{bmatrix}\mathbf I & \mathbf 0\\ \mathbf 0 & w_0^2\mathbf M\end{bmatrix} .
$$ (eq-ep-state)

The shift-invert operator $(\mathbf A - \tau\mathbf B)^{-1}\mathbf B$, $\tau = \sigma_s/w_0$, needs **one** solve by
$\mathbf P(\sigma_s) = \mathbf K + \sigma_s\mathbf C + \sigma_s^2\mathbf M$, of size $n$ (not $2n$): for $(\mathbf x,
\mathbf y)$, $\mathbf w_1 = -\mathbf P(\sigma_s)^{-1}w_0\left(w_0\mathbf M\mathbf y + (\mathbf C + \sigma_s\mathbf M)
\mathbf x\right)$ and $\mathbf w_2 = \mathbf x + \tau\mathbf w_1$; an Arnoldi eigenvalue $\vartheta$ gives
$\lambda = \sigma_s + w_0/\vartheta$. ARPACK (`eigs`, `which="LM"`) is asked $\min(2k+4, 2n-2)$ values;
$\mathbf P(\sigma_s)$ is factorized once (complex SuperLU when the shift is complex). For `symmetric=False` a second
Arnoldi run on $(\mathbf K^{\mathsf T}, \mathbf C^{\mathsf T}, \mathbf M^{\mathsf T})$, by the **transposed solves of
the same factors**, gives the left modes, and the two spectra are paired by an assignment, refused beyond a mismatch
of `MATCH_GAP` = $10^{-6}$. The default shift is $\sigma_s = -\sqrt{\texttt{SHIFT\_FRACTION}\cdot s}$ (the lowest
$|\lambda|$); a complex shift $2\pi\mathrm i f$ targets a frequency band.

**Dense method** (`"dense"`, the default of dense matrices and on the GPU up to 3000 free dofs): the standard state
matrix $\begin{bmatrix}\mathbf 0 & \mathbf I\\ -\tilde{\mathbf K} & -\tilde{\mathbf C}\end{bmatrix}$ with
$\tilde{\mathbf K} = \mathbf L^{-1}\mathbf K\mathbf L^{-\mathsf T}/w_0^2$, $\tilde{\mathbf C} = \mathbf L^{-1}\mathbf C
\mathbf L^{-\mathsf T}/w_0$ (Cholesky of $\mathbf M$) when symmetric, $\mathbf M^{-1}\mathbf K/w_0^2$ and
$\mathbf M^{-1}\mathbf C/w_0$ (LU of $\mathbf M$) otherwise; `jax.lax.linalg.eig` gives the right vectors, the left
ones come from the rows of $\mathbf V^{-1}$.

**Selection and normalization.** The $k$ eigenvalues with $\operatorname{Im}\lambda \ge 0$ (one per conjugate pair;
real roots once, when $|\operatorname{Im}\lambda|\le 10^{-8}$ of the scale) closest to the shift, sorted by
imaginary then real part. $\boldsymbol\varphi$ is normalized by its pivot (the first component within $10^{-12}$ of
the largest modulus set to 1), $\boldsymbol\psi$ by $\boldsymbol\psi^{\mathsf T}\mathbf T'(\lambda)\boldsymbol\varphi =
1$, $\mathbf T' = 2\lambda\mathbf M + \mathbf C$; then `"mass"` scales $\boldsymbol\varphi$ to
$\boldsymbol\varphi^{\mathsf H}\mathbf M_s\boldsymbol\varphi = 1$, $\mathbf M_s = (\mathbf M +
\mathbf M^{\mathsf T})/2$, pivot real positive (in JAX, so that its derivative is JAX's).

**Derivative rule** {footcite}`andrew1993` (`_complex_eigen_jvp`, the same for the three methods, simple eigenvalue),
$\mathrm d\mathbf T = \mathrm d\mathbf K + \lambda\,\mathrm d\mathbf C + \lambda^2\,\mathrm d\mathbf M$,
$\mathbf e_p$ the pivot:

$$
\mathrm d\lambda = -\boldsymbol\psi^{\mathsf T}\mathrm d\mathbf T\,\boldsymbol\varphi,\qquad
\mathbf R\begin{bmatrix}\mathrm d\boldsymbol\varphi\\ \mathrm d\lambda\end{bmatrix} =
\begin{bmatrix}-\mathrm d\mathbf T\,\boldsymbol\varphi\\ 0\end{bmatrix},\qquad
\mathbf R = \begin{bmatrix}\mathbf T(\lambda) & \mathbf T'\boldsymbol\varphi\\ \mathbf e_p^{\mathsf T} & 0\end{bmatrix},
$$ (eq-ep-complex-derivative)

and the left mode from the transposed system $\mathbf R^{\mathsf T}[\mathrm d\boldsymbol\psi;\, m] =
[-\mathrm d\mathbf T^{\mathsf T}\boldsymbol\psi - \mathrm d\lambda\,\mathbf T'^{\mathsf T}\boldsymbol\psi;\
-\boldsymbol\psi^{\mathsf T}(\mathrm d\mathbf T'\boldsymbol\varphi + \mathbf T'\mathrm d\boldsymbol\varphi)]$,
$\mathrm d\mathbf T' = \mathrm d\mathbf C + 2\,\mathrm d\lambda\,\mathbf M + 2\lambda\,\mathrm d\mathbf M$, $m = 0$.
One factorization of $\mathbf R$ (complex, size $n + 1$) per mode serves both sides; none is made when only
eigenvalues are used.

**Homotopy perturbation** (`"homotopy"`, only when asked: an approximation; `linalg/_homotopy.py`)
{footcite}`sadet2021,he1999`. The problem is split about a symmetric **nominal** problem $(\mathbf K_0, \mathbf M_0)$,
given by `modal_analysis(..., nominal=(K0, M0))` (the tangent without friction, `linearize(..., friction=False)`;
without it the symmetric parts): $\mathbf K = \mathbf K_0 + \varepsilon\mathbf K_A$, $\mathbf M = \mathbf M_0 +
\varepsilon\mathbf M_A$, $\mathbf C = \varepsilon\mathbf C_A$, and each eigenpair is a series about a real mode,
$s = \sum_n \varepsilon^n s_n$, $\boldsymbol\psi = \sum_n \varepsilon^n\boldsymbol\psi_n$, $s_0 = \mathrm i\omega$,
$\boldsymbol\psi_0 = \boldsymbol\phi$ ($\mathbf K_0\boldsymbol\phi = \omega^2\mathbf M_0\boldsymbol\phi$). With
$q_j = \sum_a s_a s_{j-a}$, the order $n$ of {eq}`eq-ep-quadratic` reads

$$
(\mathbf K_0 + s_0^2\mathbf M_0)\boldsymbol\psi_n = -2 s_0 s_n\mathbf M_0\boldsymbol\psi_0 - \mathbf G_n,\qquad
s_n = -\frac{\boldsymbol\psi_0^{\mathsf T}\mathbf G_n}{2 s_0},
$$ (eq-ep-homotopy)

$\mathbf G_n = \mathbf K_A\boldsymbol\psi_{n-1} + \mathbf C_A\sum_j s_j\boldsymbol\psi_{n-1-j} + \mathbf M_A
\sum_c q_{n-1-c}\boldsymbol\psi_c + \mathbf M_0\big(\sum_{c\ge1} q_{n-c}\boldsymbol\psi_c + (q_n - 2 s_0 s_n)
\boldsymbol\psi_0\big)$. The singular system is solved by Wang's modal method with a static correction
{footcite}`wang1991`, $\mathbf P = \mathbf K_0 - \tau\mathbf M_0$ factorized once ($\tau$ = $-10^{-2}$ times the
lowest elastic $\omega^2$). The basis holds the `real_modes` lowest real modes and, for each of the $k$ modes asked and
each order up to `homotopy_order`, the real and imaginary parts of its perturbed vector, of the problem and of its
transpose (the left modes); it is made $\mathbf M_0$-orthonormal by blocks, a dependent column set aside. The
projected problem $\mathbf T^{\mathsf T}(\mathbf K, \mathbf M, \mathbf C)\mathbf T$ is solved by the dense method, and
its modes lifted. The INFO lines give the change of the growth rates from the order $d-1$ to $d$ (a WARNING above
5 %, the criterion of the paper) and the backward errors of both sides; a nominal with a negative eigenvalue (the
symmetric part of a tangent with friction) is refused. Measured on the small brake of `meshes/brake.py` (744 dofs,
20 modes, 40 real modes): $|\Delta\lambda|/|\lambda|$ $4.9\times10^{-4}$, $2.2\times10^{-5}$, $1.3\times10^{-8}$ at the orders 0, 1, 3
(`tests/test_homotopy.py`, measured on 16 December 2026).

**Refusals and limits.** A non-simple eigenvalue is refused when $|\boldsymbol\psi^{\mathsf T}\mathbf T'
\boldsymbol\varphi| < 10^{-12}\|\boldsymbol\psi\|\|\mathbf T'\boldsymbol\varphi\|$ (`SIMPLE_RATIO`), and the defective
double root $\lambda = 0$ of an undamped free body (split by round-off into $\pm\delta$) by `SPLIT_RATIO`. At a
coalescence of two modes (an exceptional point, the onset of flutter) $\mathrm d\lambda\to\infty$. With stiffness
damping $\beta\mathbf K$, every mode above $\omega = 2/\beta$ has a real root near $-1/\beta$: Arnoldi converges
slowly when $-1/\beta$ lies in the searched band, and a complex shift is the remedy.

(th-ep-linearize)=
## Linearization about an equilibrium and complex eigenvalue analysis

**Physical problem.** A structure in frictional contact, pressed and sliding steadily (a brake pad on a turning
disc), can lose stability by mode coupling: the friction makes the tangent non-symmetric, and a pair of modes may
merge into one growing and one decaying mode (squeal) {footcite}`kinkaid2003,ouyang2005`.

**Linearized system.** {py:func}`~dyna_jax.analysis.linearize` (`structure, start, values=None, *, lumped=False,
slip_damping=False, friction=True`) writes the motion $\mathbf u = \mathbf u_0 + \delta\mathbf u$ about the static
result `start` as $\mathbf M_T\delta\ddot{\mathbf u} + \mathbf C_T\delta\dot{\mathbf u} + \mathbf K_T\delta\mathbf u =
\mathbf 0$ on the free dofs. Without contact $\mathbf K_T = \mathbf K$, $\mathbf M_T =
\mathbf M$, $\mathbf C_T = \mathbf C$. With penalty contact (small sliding, linear facets),

$$
\mathbf K_T = \mathbf K - \mathbf G^{\mathsf T}\operatorname{blockdiag}(\mathbf D_i)\,\mathbf G,\qquad
\mathbf D_i = \frac{\partial\mathbf F_i}{\partial\mathbf r_i},
$$ (eq-ep-linearized)

$\mathbf G$ the rows of the relative motions $\mathbf r_i$ of the pairs and $\mathbf D_i$ read from the pair law of
{doc}`contact` by automatic differentiation (no hand-written tangent), at the statuses of `start`. The pair stiffness
$-\mathbf D_i$ is zero for an open pair, $k\boldsymbol n\boldsymbol n^{\mathsf T}$ for a closed frictionless one,
$k\mathbf I$ for a stuck one, and, in steady sliding under a drive of velocity $\boldsymbol V$,
$k\boldsymbol n\boldsymbol n^{\mathsf T} + \mu k\,\boldsymbol s\boldsymbol n^{\mathsf T}$ with $\boldsymbol s =
\mathbf P\boldsymbol V/|\mathbf P\boldsymbol V|$, $\mathbf P = \mathbf I - \boldsymbol n\boldsymbol n^{\mathsf T}$:
**non-symmetric**, the source of the coupling. A pair that slides without drive at the end of a quasi-static
increment is linearized stuck.

**Bonded contacts.** For methods `"lagrange"` and `"augmented"` the closed pairs are bonded (normal only when
frictionless or sliding, all directions when stuck): the constraint rows $\mathbf c$ and the force directions
$\mathbf b$ come from the same pair tangent ($-\mathbf D/k = \mathbf b\mathbf c^{\mathsf T}$, $\mathbf b = \boldsymbol n
+ \mu\boldsymbol s$ in steady sliding), and they are eliminated by fixed-size projectors on the kernels, $\mathbf P_T$
on the right ($\mathbf C\mathbf u = \mathbf 0$) and $\mathbf P_W$ on the left
($\mathbf P_W^{\mathsf T}\mathbf B^{\mathsf T} = \mathbf 0$), a Petrov-Galerkin projection:

$$
\mathbf K_T = \mathbf P_W^{\mathsf T}(\mathbf K + \mathbf K_{\text{pen}})\mathbf P_T + s\,m_0\,\mathbf E_W\mathbf
E_T^{\mathsf T},\qquad \mathbf M_T = \mathbf P_W^{\mathsf T}\mathbf M\mathbf P_T + m_0\,\mathbf E_W\mathbf E_T^{\mathsf
T},\qquad \mathbf C_T = \mathbf P_W^{\mathsf T}\mathbf C\mathbf P_T ,
$$ (eq-ep-bonded)

$\mathbf E_T$, $\mathbf E_W$ the unit columns of the eliminated dofs (one slave dof per bonded row, chosen at run time
in a fixed pattern). The pencil is then block diagonal: the physical problem projected by Petrov-Galerkin on the
kernels of the constraint and force rows and, apart, **spurious modes** of eigenvalue $s$ = `SPURIOUS` ($10^3$) times
the largest $K_{ii}/M_{ii}$ (a smooth 16-norm over the dofs rather than a max, which is not differentiable
where two dofs tie), at least 30 times the highest physical frequency, of mass $m_0$ (the largest $M_{ii}$). The
physical eigenvalues are exactly those of the bonded problem, the limit of the penalty as $k\to\infty$ (tested).
Without a drive $\mathbf P_W = \mathbf P_T$ and the pencil is symmetric; in steady sliding $\mathbf K_T$ **and**
$\mathbf M_T$ are not.

**CEA.** The complex modes of $(\mathbf K_T, \mathbf C_T, \mathbf M_T)$ by {eq}`eq-ep-quadratic` with
`symmetric=False`; a mode is unstable when $\operatorname{Re}\lambda > 0$. The friction force on a slave node is
$+\mu N\,\mathbf P\boldsymbol V/|\mathbf P\boldsymbol V|$, $\boldsymbol V$ the material velocity of the master.

**Slip damping** (`slip_damping=True`; the default `False` keeps the classical CEA). A pair sliding under a drive
also resists a change of its slip direction, with the damping matrix read from the pair law as $\partial\mathbf F/
\partial\boldsymbol V$,

$$
\mathbf C_i = \frac{\mu N_i}{|\mathbf P\boldsymbol V_i|}\left(\mathbf P_i - \boldsymbol s_i\boldsymbol s_i^{\mathsf
T}\right),\qquad \mathbf C_T = \mathbf C + \mathbf G^{\mathsf T}\operatorname{blockdiag}(\mathbf C_i)\,\mathbf G ,
$$ (eq-ep-slip-damping)

symmetric, of rank $d - 2$ (zero in plane); valid while $\omega\tau\ll 1$, $\tau = \mu N/(k|\mathbf P\boldsymbol V|)$
(the tangential penalty in series with this dashpot, a Maxwell element).

:::{admonition} Differentiability
:class: dj-differentiable
$\mathbf K_T$, $\mathbf M_T$, $\mathbf C_T$ are built in JAX from the static result, with its **statuses as data**:
they are differentiable in the moduli, densities, penalty, friction coefficient, drive, rigid values, dampings and
coordinates, and the complex modes then take the rule {eq}`eq-ep-complex-derivative` (a CEA growth rate
$\operatorname{Re}\lambda$ differentiated in $\mu$ by `jax.grad`). A pair that opens or starts to stick changes the
statuses: the linearization jumps there, and its derivative is that of the statuses of `start`.
:::

## Limits

* Eigenvector derivatives need simple eigenvalues (above); ARPACK may miss copies of exactly repeated eigenvalues.
  No frequency band and no Sturm count of the modes are offered for the free vibrations.
* LOBPCG: no shift (the lowest modes), $3m < n$; its iterations grow with the mesh under the Jacobi preconditioner.
* Complex modes: simple eigenvalues only; the dense state form up to 3000 free dofs on the GPU, Arnoldi on the host
  beyond. The homotopy is an approximation in one pass: no adaptive loop adds real modes or orders, its INFO lines
  say when to raise them.
* {py:func}`~dyna_jax.analysis.linearize` refuses large sliding, contacts against a rigid body or on quadratic facets
  (it takes pairs of linear facets in small sliding), rotational dofs, and a `MatrixModel` (already linear). A
  reduced model is linearized on its coordinates. The steady sliding is of fixed direction, as in the classical CEA:
  without `slip_damping` the damping across the sliding is omitted.

## Implementation and examples

* Files: `dyna_jax/linalg/eigen.py` (`_eigenpairs`, `_eigenpairs_jvp`, the three forward methods),
  `dyna_jax/linalg/_lobpcg.py`, `dyna_jax/linalg/eigen_complex.py` (`_complex_eigen`,
  `_complex_eigen_jvp`), `dyna_jax/linalg/_homotopy.py`, `dyna_jax/analysis/modal.py`,
  `dyna_jax/analysis/linearized.py`, `dyna_jax/model/contact.py` (`_pair_tangent`, `_pair_damping`).
* Public entries: {py:func}`~dyna_jax.analysis.modal_analysis`, {py:func}`~dyna_jax.analysis.modal_settings`,
  {py:class}`~dyna_jax.analysis.ModalResult`, {py:func}`~dyna_jax.analysis.linearize`,
  {py:class}`~dyna_jax.analysis.LinearizedSystem`.
* Examples: {doc}`/learn/plot_08_modal_analysis`, {doc}`/learn/plot_11_sensitivity_analysis`,
  {doc}`/user_guide/dynamics`, {doc}`/examples/01_modal_plate`, {doc}`/verification/gradients`,
  {doc}`/examples/CEA_homotopique` (the homotopy on the coarse brake of section 4 of Sadet et al., 2021).

```{footbibliography}
```
