# Time integration

A transient analysis follows the motion of a structure under loads and supports that vary in time. DynaJAX has one
entry for it, {py:func}`~dyna_jax.analysis.transient_analysis`, set by
{py:func}`~dyna_jax.analysis.transient_settings`; the scheme is a keyword, ``scheme=``, whose values are the two
structural schemes of {py:data}`~dyna_jax.analysis.SCHEMES` or the name of a solver of Diffrax
{footcite}`kidger2021`:

| `scheme=` | Kind | What it integrates |
|---|---|---|
| `"generalized-alpha"` (default) | implicit, second order | $\mathbf M\mathbf a+\mathbf F=\mathbf 0$, Chung-Hulbert |
| `"central-difference"` | explicit, second order | the same, lumped mass, automatic stable step |
| a Diffrax solver (`"Tsit5"`...) | Runge-Kutta | $\mathbf u'=\mathbf v$, $\mathbf v'=\mathbf M^{-1}(-\mathbf F)$ |

The design rule of the implementation is that each
structural scheme is a `diffrax.AbstractSolver` that makes **one step**: Diffrax owns the time loop, the saved
instants, the adjoints of the reverse mode, the statuses of failure and the restart. The same schemes integrate a
{py:class}`~dyna_jax.model.Structure`, a {py:class}`~dyna_jax.reduction.ReducedModel` ({doc}`reduction`), a
{py:class}`~dyna_jax.model.MatrixModel`, and a structure on its modes (`transient_settings(modes=n)`).

(th-ti-semidiscrete)=
## The semi-discrete equation

**Physical problem.** A body $\Omega$ of density $\rho$ moves under body forces $\boldsymbol b(t)$, tractions
$\bar{\boldsymbol t}(t)$ on $\Gamma_t$ and displacements $\bar{\boldsymbol u}(t)$ imposed on $\Gamma_u$, from given
initial displacement and velocity. **Hypotheses**: small strains; viscous damping of Rayleigh's type; contact forces
given by a law of the pairs ({doc}`contact`).

**Governing equations and weak form.** $\rho\ddot{\boldsymbol u} - \operatorname{div}\boldsymbol\sigma =
\boldsymbol b$ in $\Omega$; for every admissible variation $\delta\boldsymbol u$ (zero on $\Gamma_u$),

$$
\int_\Omega \rho\,\ddot{\boldsymbol u}\cdot\delta\boldsymbol u\,\mathrm dV
+ \int_\Omega \boldsymbol\sigma:\boldsymbol\varepsilon(\delta\boldsymbol u)\,\mathrm dV
= \int_\Omega \boldsymbol b\cdot\delta\boldsymbol u\,\mathrm dV + \int_{\Gamma_t}\bar{\boldsymbol t}\cdot
\delta\boldsymbol u\,\mathrm dS .
$$ (eq-ti-weak)

**Discretization.** The finite elements of {doc}`finite_elements` turn {eq}`eq-ti-weak` into the system that every
scheme integrates (`dyna_jax/analysis/_transient_system.py`):

$$
\mathbf M\,\mathbf a + \mathbf F(t,\mathbf u,\mathbf v;\mathbf h) = \mathbf 0,\qquad
\mathbf F = \mathbf f_{\text{int}}(\mathbf u) + \mathbf C\mathbf v - \mathbf f(t) - \mathbf c(\mathbf h)
- \mathbf f_c(t,\mathbf u;\mathbf h),
$$ (eq-ti-semidiscrete)

written on **every** dof, free and held, cell by cell and without an assembled matrix:

* $\mathbf f_{\text{int}}$ is $\mathbf K_e\mathbf u_e$ of cell matrices computed once for the linear laws (isotropic
  and orthotropic elasticity; an isotropic block stores $\mathbf K_e = E_c\,\mathbf K_e(1)$), and the gradient of the
  strain energy for every other law (laws are energies, {doc}`constitutive_laws`);
* $\mathbf C = \sum_c(\alpha_c\mathbf M_c + \beta_c\mathbf K_c)$ is Rayleigh's damping {footcite}`rayleigh1877` per
  cell, $\alpha_c$ the structure-wide `mass` of {py:meth}`~dyna_jax.model.Setup.damping` plus the `damping_mass` of the
  component of the cell ({py:meth}`~dyna_jax.model.Setup.assign`), likewise $\beta_c$; a mode of circular frequency
  $\omega$ has the damping ratio $\xi(\omega) = \alpha/(2\omega) + \beta\omega/2$;
* $\mathbf f(t)$ are the loads of the declarations at the values of the path at $t$, $\mathbf c$ a learned
  correction (the `correction=` argument, evaluated at the end of each step and carried as history), $\mathbf f_c$
  the contact forces of the same hook as the statics, given the contact history $\mathbf h$ of the start of the
  step.

The **mass** is consistent or lumped ({py:meth}`~dyna_jax.model.Structure.mass`, {py:data}`~dyna_jax.analysis.MASSES`):
`mass=None` takes the consistent mass for generalized-alpha and the lumped mass for central differences and the
Diffrax solvers. Where $\mathbf M^{-1}$ is needed (the initial acceleration, the explicit steps, the first-order form)
the lumped mass is inverted on its diagonal, the consistent one by a conjugate gradient preconditioned by its
diagonal, to `tol`: it is never factorized. The held dofs follow their imposed motion; their rows of
{eq}`eq-ti-semidiscrete` give the reactions.

(th-ti-galpha)=
## Generalized-alpha (implicit)

**Purpose.** An implicit scheme of second order, unconditionally stable on linear systems, whose numerical
dissipation removes the modes that the step does not resolve and keeps the resolved ones, controlled by one
parameter, the spectral radius at infinite step $\rho_\infty\in[0,1]$ {footcite}`chung1993`. It contains Newmark's
average-acceleration rule {footcite}`newmark1959` ($\rho_\infty = 1$) and is close to the HHT-$\alpha$ method
{footcite}`hilber1977`.

**Parameters** (`_coefficients`, `dyna_jax/integrators/_schemes.py`), those of Chung and Hulbert:

$$
\alpha_m = \frac{2\rho_\infty - 1}{\rho_\infty + 1},\qquad \alpha_f = \frac{\rho_\infty}{\rho_\infty + 1},\qquad
\gamma = \tfrac12 - \alpha_m + \alpha_f,\qquad \beta = \tfrac14\,(1 - \alpha_m + \alpha_f)^2 .
$$ (eq-ti-galpha-parameters)

| $\rho_\infty$ | $\alpha_m$ | $\alpha_f$ | $\gamma$ | $\beta$ | $c_u = 1-\alpha_f$ | $c_a h^2$ | $c_v h$ |
|---|---|---|---|---|---|---|---|
| 0 | $-1$ | $0$ | $3/2$ | $1$ | $1$ | $2$ | $3/2$ |
| 0.5 (default) | $0$ | $1/3$ | $5/6$ | $4/9$ | $2/3$ | $9/4$ | $5/4$ |
| 0.8 | $1/3$ | $4/9$ | $11/18$ | $25/81$ | $5/9$ | $54/25$ | $11/10$ |
| 1 | $1/2$ | $1/2$ | $1/2$ | $1/4$ | $1/2$ | $2$ | $1$ |

The parameters of {eq}`eq-ti-galpha-parameters` and the coefficients of the step equation {eq}`eq-ti-galpha-step`,
exact.

**Balance in the "forces interpolated" form** (not the $\alpha$-point form; `_GeneralizedAlpha`): with
$\mathbf F_{n+1} = \mathbf F(t_{n+1},\mathbf u_{n+1},\mathbf v_{n+1};\mathbf h_n)$ and $\mathbf F_n$, the forces at the
end of the previous step, stored in the state,

$$
(1-\alpha_m)\,\mathbf M\mathbf a_{n+1} + \alpha_m\,\mathbf M\mathbf a_n + (1-\alpha_f)\,\mathbf F_{n+1}
+ \alpha_f\,\mathbf F_n = \mathbf 0 .
$$ (eq-ti-galpha-balance)

On a linear system $\mathbf F_n = \mathbf K\mathbf u_n + \mathbf C\mathbf v_n - \mathbf f_n$ and
{eq}`eq-ti-galpha-balance` is Chung and Hulbert's scheme itself. Storing $\mathbf F_n$ rather than re-evaluating it
interpolates the contact and friction forces like the others, and the forces of the end of a step are those of
$\mathbf u_{n+1}$ with the history of its start, the force that the radial return of friction keeps.

**Algorithm** (one step of size $h$ from $(\mathbf u_n,\mathbf v_n,\mathbf a_n,\mathbf F_n)$):

1. Predict with $\mathbf a^\ast = \mathbf a_n$: $\hat{\mathbf u} = \mathbf u_n + h\mathbf v_n + \tfrac{h^2}{2}
   \mathbf a_n$, $\hat{\mathbf v} = \mathbf v_n + h\mathbf a_n$.
2. Solve for the correction $\Delta\mathbf u$ on the free rows (the held rows take the imposed motion minus the
   prediction):

   $$
   c_a\,\mathbf M\,\Delta\mathbf u + c_u\,\mathbf F\!\left(t_{n+1},\hat{\mathbf u}+\Delta\mathbf u,
   \hat{\mathbf v}+\tfrac{c_v}{c_u}\Delta\mathbf u;\mathbf h_n\right) + \mathbf b = \mathbf 0,\quad
   c_a = \frac{1-\alpha_m}{\beta h^2},\ c_u = 1-\alpha_f,\ c_v = c_u\frac{\gamma}{\beta h},\
   \mathbf b = \mathbf M\mathbf a_n + \alpha_f\mathbf F_n ,
   $$ (eq-ti-galpha-step)

   whose tangent is the **step matrix** $\mathbf S = c_a\mathbf M + c_v\mathbf C + c_u\mathbf K_T$.
3. Update by Newmark's relations on the whole vector: $\mathbf u_{n+1} = \hat{\mathbf u} + \Delta\mathbf u$,
   $\mathbf v_{n+1} = \hat{\mathbf v} + \frac{\gamma}{\beta h}\Delta\mathbf u$, $\mathbf a_{n+1} = \mathbf a_n +
   \frac{1}{\beta h^2}\Delta\mathbf u$; store $\mathbf F_{n+1}$ and the history of the end of the step.

**Mathematical properties.** With {eq}`eq-ti-galpha-parameters`, the scheme is second order in $\mathbf u$ and
$\mathbf v$ ($\gamma = \tfrac12 - \alpha_m + \alpha_f$), unconditionally stable on a linear undamped system
($\alpha_m\le\alpha_f\le\tfrac12$ and $\beta\ge\tfrac14 + \tfrac12(\alpha_f-\alpha_m)$ hold for every
$\rho_\infty\in[0,1]$), and the spectral radius of its amplification matrix tends to $\rho_\infty$ as $\omega h\to
\infty$: an unresolved mode loses the fraction $1-\rho_\infty$ of its amplitude per step, a resolved one keeps it to
second order in $\omega h$ {footcite}`chung1993,hughes2000`. $\rho_\infty = 1$ is the trapezoidal rule, which conserves
the energy of a linear system exactly. The accelerations $\mathbf a_n$ are of second order at the instant
$t_n + (\alpha_m - \alpha_f)h$ and of first order at $t_n$ when $\rho_\infty<1$; the reactions inherit that order.
These properties are measured on matrices in `tests/test_schemes.py`. On a nonlinear system (contact) the
trapezoidal rule no longer conserves energy and unresolved modes can grow {footcite}`simotarnow1992,kuhl1999`.

**The default $\rho_\infty = 0.5$** was chosen by measurement with contact. On the oracle's block on an incline
(friction 0.3), at 135 times the explicit critical step, $\rho_\infty = 1$ and $0.8$ chatter, every pair opening at
some step and the normal force reaching 28.7 and 19.9 times the weight, while $0.5$ keeps it within 2 % of the weight
(measured on 26 and 27 November 2026). Another `rho_inf` is refused by the other schemes.

**Linear steps** (no contact, small strains): {eq}`eq-ti-galpha-step` is linear, one solve per step, by the
`preconditioner` of the statics ({doc}`linear_algebra`): `"factorization"` factorizes $\mathbf S$ once per step size
and reuses it while $(c_a, c_v, c_u)$ agree to `SAME_STEP` = $10^{-8}$ relative (`dyna_jax/integrators/_system.py`);
`"jacobi"` runs a conjugate gradient preconditioned by $\operatorname{diag}\mathbf S$ in pure JAX; `"multigrid"` a
conjugate gradient preconditioned by a V-cycle of smoothed aggregation rebuilt once per step size; `"auto"` is the
factorization on the CPU and Jacobi on the GPU.

**Steps with contact.** Divided by $c_u$, {eq}`eq-ti-galpha-step` is the equilibrium of a static increment with an
affine term,

$$
\mathbf K\mathbf u + \mathbf A(\mathbf u - \hat{\mathbf u}) + \mathbf C\hat{\mathbf v} - \mathbf f - \mathbf c
- \mathbf f_c(\mathbf u) + \mathbf b/c_u = \mathbf 0,\qquad \mathbf A = (c_a\mathbf M + c_v\mathbf C)/c_u ,
$$ (eq-ti-contact-step)

solved by the machinery of the static analysis from the prediction ({doc}`nonlinear_solvers`, {doc}`contact`): every
contact method, Coulomb's friction, small and large sliding, with the static predictor (the stuck trial in small
sliding, the tangent at $\hat{\mathbf u}$ in large sliding), the tolerances `tol`, `max_steps=50` and
`contact_tol=1e-4` of {py:func}`~dyna_jax.analysis.transient_settings`, and, for every method but the Lagrange
multipliers, the exact Woodbury solve on the contact dofs with $\mathbf B = \mathbf S/c_u$, whose columns
$\mathbf Z = c_u\mathbf S^{-1}\mathbf E$ are kept in the cache per step size ({doc}`linear_algebra`). A free body is
allowed: the mass holds it.

**Convergence conditions.** A linear step converges when its solve does; a nonlinear one when its Newton meets `tol`
within `max_steps`. A failed step returns its Diffrax status: with `throw=True` (default) the analysis raises, with
`throw=False` the case stops with its status ({py:class}`~dyna_jax.analysis.TransientResult`).

(th-ti-central)=
## Central differences (explicit)

**Scheme** (`_CentralDifference`, half step, step, half step):

$$
\mathbf v_{n+1/2} = \mathbf v_n + \tfrac h2\mathbf a_n,\quad
\mathbf u_{n+1} = \mathbf u_n + h\,\mathbf v_{n+1/2},\quad
\mathbf a_{n+1} = \mathbf M^{-1}\big(-\mathbf F(t_{n+1},\mathbf u_{n+1},\mathbf v_{n+1/2};\mathbf h_n)\big),\quad
\mathbf v_{n+1} = \mathbf v_{n+1/2} + \tfrac h2\mathbf a_{n+1}.
$$ (eq-ti-central)

The damping takes $\mathbf v_{n+1/2}$: the scheme is second order without damping and first order in the damping. On
the held dofs $\mathbf u_{n+1}$ is the imposed value, $\mathbf v_{n+1/2} = (\mathbf u_{n+1}-\mathbf u_n)/h$ and
$\mathbf a_{n+1} = \mathbf 0$ (for a motion given as a function of time, the exact velocity and acceleration, the free
rows taking its inertia). With the lumped mass a step makes no linear solve. A non-finite state stops the case with
`diffrax.RESULTS.nonfinite`.

**Stable step** (`_stable_step`, `dyna_jax/analysis/_explicit.py`). The critical step of {eq}`eq-ti-central` for a mode
of circular frequency $\omega$ and damping ratio $\xi$ is $\frac{2}{\omega}(\sqrt{1+\xi^2}-\xi)$
{footcite}`belytschko2014`; it decreases with $\omega$ and $\xi$. DynaJAX bounds the highest frequency from above and
takes

$$
h = 0.9\,\frac{2}{\omega}\left(\sqrt{1+\xi^2}-\xi\right),\qquad
\omega^2 = \underbrace{\max_e\lambda_{\max}(\mathbf K_e,\mathbf M_e)}_{\text{Irons}}
+ \underbrace{\max_i\sum_j\big|\mathbf M^{-1/2}\mathbf K_s\mathbf M^{-1/2}\big|_{ij}}_{\text{Weyl, Gershgorin}},
\qquad \xi = \max_{\text{dampings}}\Big(\frac{\alpha}{2\omega}+\frac{\beta\omega}{2}\Big).
$$ (eq-ti-stable-step)

* **Irons' bound** {footcite}`hughes2000`: the highest eigenvalue of an assembly is below the highest eigenvalue of
  its cells, each with its own mass. It is computed per cell, in chunks of 256 cells: on the CPU by LAPACK's
  tridiagonal reduction and a bisection on the Sturm count (64 bisections) {footcite}`wilkinson1965,demmel1997`,
  elsewhere by `eigvalsh`; an isotropic block takes $(E_c/\rho_c)\,\lambda_{\max}(\mathbf K_e(1),\mathbf M_e(1))$,
  computed once for a batch over $E$ and $\rho$; a truss adds its exact $4E/(\rho L^2)$ on its lumped mass.
* **Weyl's term** of the springs: for symmetric matrices $\lambda_{\max}(\mathbf A+\mathbf B)\le\lambda_{\max}
  (\mathbf A)+\lambda_{\max}(\mathbf B)$, and Gershgorin's largest row sum bounds the term of the discrete springs and
  of the **contact springs**, $\mathbf K_s = \sum_{\text{pairs}} k\,\mathbf B^{\mathsf T}\mathbf B$ with $\mathbf B =
  (\mathbf I, -N_a\mathbf I)$, every pair taken closed and stuck, normal and tangential, at the largest penalty of the
  path, on the lumped mass (computed as $\max_i z_i(|\mathbf K_s|\mathbf z)_i$, $\mathbf z = \mathbf M^{-1/2}
  \mathbf 1$).
* **Stability argument** (docstring of `_stable_step`): the scheme is stable when $\mathbf M - \tfrac h2\mathbf C
  - \tfrac{h^2}{4}(\mathbf K + \mathbf K_c)$ is positive definite; with $\mathbf K_e\le I\,\mathbf M_e$ on each cell
  ($I$ Irons' bound) and $\mathbf K_c\le W\mathbf M$ ($W$ Weyl's term), that matrix is at least
  $\sum_e(1 - h\alpha_e/2 - h\beta_e I/2 - h^2(I+W)/4)\,\mathbf M_e$, positive for the step of
  {eq}`eq-ti-stable-step` at the largest damping ratio.

| Constant | Value | Meaning |
|---|---|---|
| `SAFETY` | 0.9 | the step is 0.9 times the bound of the critical step |
| `BISECTIONS` | 64 | bisections of the Sturm count of a cell's largest eigenvalue (CPU) |
| `LINEAR` | hex8, tet4, quad4, tri3 | the cells accepted (their lumped mass is the row sums of the consistent one) |
| `MARGIN` | 0.5 | large sliding: a slave is searched again past half the margin of its last search |

**Steps per interval.** In each interval $[t_k, t_{k+1}]$ of the path the scheme takes $n_k = \max(\texttt{substeps},
\lceil (t_{k+1}-t_k)/h\,(1-10^{-12})\rceil)$ uniform steps (`_PathSteps`): `substeps` is a floor, never a step above
the stable one. Under `jax.vmap` each case has its own number of steps unless the floor is that of the stiffest case.

**Large sliding.** The bound uses the pairing of the build; each step checks the springs of the current pairing
against the room the step leaves, $(4 - 2\alpha h)/(h(h+2\beta))$ minus Irons' bound (`_room`), and raises beyond.
The candidate facets are searched again only when a slave has moved relative to the master by more than `MARGIN`
times the margin of the search (the **margin search**, one decision for all the cases of a `vmap`).

**Contact without stiffness damping** logs a WARNING that suggests $\beta = 2/\omega_{\max}$, which damps the highest
mode critically and multiplies the step by $\sqrt2 - 1$.

**Limits.** Linear cells only (quadratic cells and reduced integration refused); beams (their rotary inertia gives
a minute step), shells, the augmented Lagrangian, Lagrange multipliers and the consistent mass with contact are
refused, and so is `derivatives="both"`.

(th-ti-diffrax)=
## Diffrax solvers on the first-order form

A scheme given by the name of a Diffrax class or as an instance integrates the first-order form (`_FirstOrder`,
`dyna_jax/analysis/_explicit.py`) with the state $\mathbf y = (\mathbf u, \mathbf v, \mathbf e, \text{counts})$:

$$
\mathbf u' = \mathbf v,\qquad \mathbf v' = \mathbf M^{-1}\big(-\mathbf F(t,\mathbf u,\mathbf v)\big),\qquad
\mathbf e' = \big(0,\ \mathbf P\cdot\mathbf v,\ \mathbf C\mathbf v\cdot\mathbf v\big),
$$ (eq-ti-first-order)

$\mathbf P$ the applied forces (loads, correction, supports), so that $\mathbf e$ integrates the work and the damping
dissipation for the energy balance; the held dofs follow their motion (their velocity by `jax.jvp` of the linear
interpolation of the path, or of the function of time). An adaptive solver (Tsit5 {footcite}`tsitouras2011`, Dopri5
{footcite}`dormand1980`, Kvaerno5 {footcite}`kvaerno2004`...) takes `diffrax.PIDController(rtol, atol)` whose norm is
the root mean square of the errors of $\mathbf u$ and $\mathbf v$ on the free dofs, clipped to the instants of the
path, with $\texttt{rtol}, \texttt{atol} = 10^{-7}, 10^{-9}$ by default and a smallest step of $10^{-12}$ of the span
(below it, the status `dt_min_reached`); a fixed-step solver takes `substeps` steps per interval
{footcite}`hairer1993`. An implicit Diffrax solver with its dense Newton is refused above `DENSE_LIMIT` = 2000 unknowns
of $\mathbf y$; it is allowed, with a WARNING, when its root finder is `optimistix.Newton` with a Krylov solver of
lineax. A support moving along samples takes the lumped mass there. These solvers take only
systems without history: no contact, or the frictionless penalty in small sliding (an energy). An explicit one is
limited by the stability of the highest mode of a full model, and a load pulse shorter than a step can be missed.

## Start, restart and imposed motion

**Start** (`start=`, positional): `None` (rest, or the declared {py:meth}`~dyna_jax.model.Setup.initial_velocity`),
a {py:class}`~dyna_jax.analysis.StaticResult` (a preload, with its contact state), a
{py:class}`~dyna_jax.analysis.TransientState` (an exact restart: $\mathbf u$, $\mathbf v$, $\mathbf a$,
$\mathbf F_n$, history) or a mapping of displacement and velocity. The initial acceleration solves
$\mathbf M\mathbf a_0 = -\mathbf F(t_0,\mathbf u_0,\mathbf v_0)$ on the free dofs.

**Imposed motion.** Values of the path given per instant are interpolated linearly in time
(`diffrax.LinearInterpolation`). Loads and imposed displacements may also be functions of time: their velocity and
acceleration are then exact, by `jax.jvp` of `jax.jvp`.
Generalized-alpha then holds $\mathbf u$ and $\mathbf v$ of the motion at $t_{n+1}$ and its acceleration at
$t_{n+1} + (\alpha_m-\alpha_f)h$, the instant at which the accelerations of the scheme are of second order, its
inertia added to $\mathbf b$. A support moving along samples at $\rho_\infty = 1$ keeps an oscillation of period $2h$
in the accelerations and reactions (Newmark's relations on samples).

**Energy balance** (`TransientResult.energy`): per step, the work of the applied forces $W \mathrel{+}= \Delta\mathbf
u\cdot(\mathbf P_n + \mathbf P_{n+1})/2$, the damping dissipation $D \mathrel{+}= \Delta\mathbf u\cdot\mathbf C
(\mathbf v_n + \mathbf v_{n+1})/2$ (central differences: $\Delta\mathbf u\cdot\mathbf C\mathbf v_{n+1/2}$), with contact
the friction dissipation and the work of a drive; the `"numerical"` energy is $E_0 + W - D - (T + U)$ (minus the
contact springs and the friction, plus the drive), $T = \tfrac12\mathbf v\cdot\mathbf M\mathbf v$, $U$ the strain
energy. It is zero to round-off for a linear structure at $\rho_\infty = 1$, and measures the numerical dissipation of
the scheme otherwise.

(th-ti-modes)=
## Transient on the modes

With `transient_settings(modes=n)`, a structure is integrated on its $n$ lowest modes, computed inside the analysis by
{py:func}`~dyna_jax.analysis.modal_analysis` at its values ($\boldsymbol\Phi^{\mathsf T}\mathbf M\boldsymbol\Phi =
\mathbf I$, $\boldsymbol\Phi^{\mathsf T}\mathbf K\boldsymbol\Phi = \boldsymbol\Lambda$;
`dyna_jax/analysis/_modal_basis.py`):

$$
\ddot{\mathbf q} + \mathbf C_r\dot{\mathbf q} + \boldsymbol\Lambda\mathbf q = \boldsymbol\Phi^{\mathsf T}\mathbf f(t),
\qquad \mathbf C_r = \boldsymbol\Phi^{\mathsf T}\mathbf C\boldsymbol\Phi + \operatorname{diag}(2\zeta\omega_j),
\qquad \mathbf u_f = \boldsymbol\Phi\mathbf q + \big[\mathbf K^{-1} - \boldsymbol\Phi\boldsymbol\Lambda^{-1}
\boldsymbol\Phi^{\mathsf T}\big]\mathbf f(t),
$$ (eq-ti-modal)

$\zeta$ the modal ratio of `Setup.damping(ratio=)`, which the analyses of every dof refuse (it is no matrix of
cells). The bracket is the **mode-acceleration static
correction** of the modes left out {footcite}`geradin2015,craig2006` (`residual=True` by default; $\mathbf K$
factorized once, solved at the saved instants only, not in $\mathbf v$, $\mathbf a$ nor the energy). The loads are
projected once by `jax.vjp`. The modal system is integrated as a dense matrix model by generalized-alpha or a Diffrax
solver (central differences refused). Refused: contact, a correction, an imposed displacement on the path, large
strains, $n$ at least the number of free dofs, `residual=True` on a free structure.

## Reduced models and matrix models

A {py:class}`~dyna_jax.reduction.ReducedModel` is integrated by the same schemes on its coordinates and the values of
its liftings, each implicit step an equation on the rows of its contact pairs; central differences take a step
computed on the reduced matrices themselves (no cell bound), $h = 0.9\cdot 4/(c + \sqrt{c^2+4\omega^2})$ with
$\omega^2 = \lambda_{\max}(\mathbf K_r + \mathbf W^{\mathsf T}k\mathbf W,\mathbf M_r)$ and
$c = \lambda_{\max}(\mathbf C_r,\mathbf M_r)$ ({doc}`reduction`). A
{py:class}`~dyna_jax.model.MatrixModel` integrates $\mathbf M\mathbf a + \mathbf C\mathbf v + \mathbf K\mathbf u =
\sum_i s_i(t)\mathbf f_i + \mathbf c$ without held dofs, generalized-alpha factorizing $\mathbf S$ once per step size;
central differences are refused there.

:::{admonition} Differentiability
:class: dj-differentiable
The time loop is differentiated by Diffrax's adjoints, chosen by `transient_settings(derivatives=)`
({py:data}`~dyna_jax.analysis.DERIVATIVES`):

* `"reverse"` (default, `jax.grad`): `diffrax.RecursiveCheckpointAdjoint(checkpoints)`, by default
  $\lfloor\sqrt{2n}\rfloor$ checkpoints for $n$ steps known before the solve, 447 when they are not (central
  differences, adaptive solvers), capped so that they hold at most `CHECKPOINT_BYTES` = $2^{30}$ bytes of state and
  solver state;
* `"forward"` (`jax.jvp`, `jax.jacfwd`, `doe.run(gradients=True)`): `diffrax.ForwardMode`; a `jax.jacfwd` of the
  default reverse mode raises JAX's error (a custom VJP under a JVP);
* `"both"`: `diffrax.DirectAdjoint`, for second derivatives by `jax.jacfwd(jax.grad(...))`; refused with central
  differences and adaptive solvers, whose number of steps is unknown before the solve;
* `diffrax.BacksolveAdjoint` is refused: the structural schemes have no adjoint equation of their own (their state
  holds the forces of the step and the history).

Inside a step, the step matrix is factorized without gradient and each solve is a `jax.lax.custom_linear_solve`
({doc}`linear_algebra`); a step with contact is a static equilibrium differentiated implicitly inside the checkpointed
adjoint ({doc}`differentiation`). The stable step of central differences and the step sizes of adaptive solvers are
under `stop_gradient`: the number of steps has no derivative, and a finite difference across a change of that number
is not a derivative of the analysis. Through impacts and friction the gradient is that of the discrete trajectory; the
advice is windows of a few impacts (at most about $2\times10^4$
explicit or a few hundred implicit steps), mapped with `jax.vmap`.
:::

## Limits

* Generalized-alpha takes fixed steps per interval: it has no error estimator and no adaptive step.
* Central differences: linear cells and the penalty only for contact, lumped mass with contact, reactions of first
  order on a support moving along samples; a stiffness damping is advised with contact.
* Diffrax solvers: no contact history; implicit ones with a dense Newton up to 2000 unknowns of the first-order form.
* Beyond the budgets of the exact contact solve (`WOODBURY_DOFS` = 1024 contact dofs, `WOODBURY_BYTES` = $2^{28}$
  bytes of $\mathbf Z$), the contact steps fall back to Krylov solves preconditioned by $\mathbf S$ alone, with many
  more host solves per step.

## Implementation and examples

* Entry and settings: `dyna_jax/analysis/transient.py` ({py:func}`~dyna_jax.analysis.transient_analysis`,
  {py:func}`~dyna_jax.analysis.transient_settings`, {py:class}`~dyna_jax.analysis.TransientSettings`,
  {py:class}`~dyna_jax.analysis.TransientResult`, {py:class}`~dyna_jax.analysis.TransientState`).
* Schemes: `dyna_jax/integrators/_schemes.py` (`_coefficients`, `_GeneralizedAlpha`, `_CentralDifference`,
  `_PathSteps`); private protocol of the systems: `dyna_jax/integrators/_system.py`.
* The structure as a system and its energy balance: `dyna_jax/analysis/_transient_system.py`; central differences,
  stable step and first-order form: `dyna_jax/analysis/_explicit.py`; modes: `dyna_jax/analysis/_modal_basis.py`;
  reduced and matrix models: `dyna_jax/analysis/_reduced.py`, `dyna_jax/analysis/_matrices.py`.
* Examples: {doc}`/learn/plot_09_structural_dynamics`, {doc}`/user_guide/dynamics`,
  {doc}`/examples/CEA_temporal_comparaison`; verification against the NAFEMS forced-vibration benchmark 21T in
  {doc}`/verification/verification`.

```{footbibliography}
```
