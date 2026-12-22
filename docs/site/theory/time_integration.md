# Transient dynamics

A transient analysis follows the motion of a structure under loads, supports and contacts that change in time. This page
gives the equation of motion, the three families of schemes, the start, the energy balance and the analysis on a few
modes. The contact forces are in {doc}`contact`, the symbols in {ref}`th-notation`.

(th-ti-semidiscrete)=
## The equation of motion

**Hypotheses.** Small strains, linear materials, viscous damping ({ref}`th-fe-damping`), contact forces given by the
law of the pairs.

**Formulation.** On all the dofs:

$$
\M\,\mathbf a + \mathbf F(t,\mathbf u,\mathbf v;\mathbf s) = \mathbf 0,\qquad
\mathbf F = \mathbf f_{\text{int}}(\mathbf u) + \C\mathbf v - \mathbf f(t) - \mathbf f_c(t,\mathbf u;\mathbf s) .
$$ (eq-ti-semidiscrete)

$\mathbf s$ is the state of the contact at the start of the step: friction slips, contact points, multipliers. The rows
of the held dofs give the reactions, inertia included.

```{list-table}
:header-rows: 1
:widths: 30 22 48

* - `scheme=`
  - Kind
  - When to take it
* - `"generalized-alpha"` (default)
  - implicit
  - most structural problems: the step is chosen for the accuracy of the motion
* - `"central-difference"`
  - explicit
  - impacts and waves, on linear cells: the step is imposed by the smallest cell
* - a Diffrax name, `"Tsit5"`, `"Kvaerno5"`...
  - Runge-Kutta
  - small models, or a step adapted to a tolerance
```

**Step size.** For the implicit scheme, 20 to 40 steps per period of the highest frequency of interest are a usual
choice. The test is to halve the step and compare.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.transient_analysis` with `path={"time": ...}`. `scheme=` and the options below are keywords
of {py:func}`~dyna_jax.analysis.transient_settings`. `substeps=` adds steps between two instants of the path.
`correction=`, a keyword of `transient_analysis` itself, adds a force of your own, for instance a learned model. The two
structural schemes hold it constant through each step, and a solver of Diffrax evaluates it at each stage. It is refused
with `modes=` and on a reduced model. Guide: {doc}`/analyses/transient`.
:::

(th-ti-galpha)=
## Generalized-alpha

**Formulation.** This implicit scheme of Chung and Hulbert {footcite}`chung1993` writes the balance between two
instants. The inertia and the other forces are weighted differently:

$$
\begin{aligned}
&(1-\alpha_m)\,\M\mathbf a_{n+1} + \alpha_m\,\M\mathbf a_n\\
&\quad + (1-\alpha_f)\,\mathbf F_{n+1} + \alpha_f\,\mathbf F_n = \mathbf 0 ,
\end{aligned}
$$ (eq-ti-galpha-balance)

with Newmark's relations {footcite}`newmark1959` between displacement, velocity and acceleration:

$$
\begin{gathered}
\mathbf u_{n+1} = \mathbf u_n + h\mathbf v_n
+ h^2\left[(\tfrac12-\beta)\mathbf a_n + \beta\,\mathbf a_{n+1}\right], \\[4pt]
\mathbf v_{n+1} = \mathbf v_n + h\left[(1-\gamma)\mathbf a_n + \gamma\,\mathbf a_{n+1}\right] .
\end{gathered}
$$ (eq-ti-newmark)

One parameter, $\rho_\infty\in[0, 1]$, gives the four coefficients:

$$
\begin{gathered}
\alpha_m = \frac{2\rho_\infty - 1}{\rho_\infty + 1}, \\[4pt]
\alpha_f = \frac{\rho_\infty}{\rho_\infty + 1}, \\[4pt]
\gamma = \tfrac12 - \alpha_m + \alpha_f, \\[4pt]
\beta = \tfrac14\,(1 - \alpha_m + \alpha_f)^2 .
\end{gathered}
$$ (eq-ti-galpha-parameters)

**Numerical damping.** A mesh has modes of high frequency that the step cannot follow, and that mean nothing
physically. $\rho_\infty$ is the factor by which each step multiplies their amplitude, in the limit of a very high
frequency. The modes that the step resolves are almost untouched:

```{image} /_static/theory/spectral-radius-light.png
:class: only-light
:alt: Spectral radius of generalized-alpha against the step divided by the period, for three values of rho infinity.
```

```{image} /_static/theory/spectral-radius-dark.png
:class: only-dark
:alt: Spectral radius of generalized-alpha against the step divided by the period, for three values of rho infinity.
```

* $\rho_\infty = 1$ is the trapezoidal rule: no numerical damping, and the energy of a linear structure is conserved.
* $\rho_\infty = 0.5$ is the default. It damps the noise that the opening and closing of contacts creates.
* $\rho_\infty = 0$ removes an unresolved mode in three steps.

Do not confuse it with the physical damping $\C$: the numerical damping vanishes when the step decreases.

(th-ti-step)=
### One step

**Algorithm**, from $(\mathbf u_n,\mathbf v_n,\mathbf a_n,\mathbf F_n)$:

1. Predict: $\hat{\mathbf u} = \mathbf u_n + h\mathbf v_n + \tfrac{h^2}{2}\mathbf a_n$ and $\hat{\mathbf v} =
   \mathbf v_n + h\mathbf a_n$.
2. Solve for the correction $\Delta\mathbf u$ on the free dofs:

$$
c_a\,\M\,\Delta\mathbf u + c_u\,\mathbf F\!\left(t_{n+1},\ \hat{\mathbf u}+\Delta\mathbf u,\
\hat{\mathbf v}+\tfrac{c_v}{c_u}\Delta\mathbf u;\ \mathbf s_n\right) + \M\mathbf a_n + \alpha_f\mathbf F_n = \mathbf 0,
$$ (eq-ti-galpha-step)

$$
c_a = \frac{1-\alpha_m}{\beta h^2},\qquad c_u = 1-\alpha_f,\qquad c_v = c_u\frac{\gamma}{\beta h} .
$$ (eq-ti-galpha-coefficients)

3. Update: $\mathbf u_{n+1} = \hat{\mathbf u} + \Delta\mathbf u$, $\mathbf v_{n+1} = \hat{\mathbf v} +
   \frac{\gamma}{\beta h}\Delta\mathbf u$, $\mathbf a_{n+1} = \mathbf a_n + \frac{1}{\beta h^2}\Delta\mathbf u$.

On a linear structure, step 2 is one linear system with the *step matrix*

$$
\mathbf S = c_a\M + c_v\C + c_u\K ,
$$ (eq-ti-step-matrix)

the same at every step of one size: a direct solver factorizes it once per step size. With contact, step 2 is a static
equilibrium in which $\mathbf S/c_u$ replaces $\K$. It is solved by the Newton method of {doc}`nonlinear_solvers`, and
the factorization of $\mathbf S$ is kept ({ref}`th-la-woodbury`). A free body is allowed: the mass holds it.

**Properties.** On a linear structure the scheme is of second order in $h$ for $\mathbf u$ and $\mathbf v$, and stable
for every step {footcite}`chung1993,hughes2000`. When $\rho_\infty<1$ the accelerations and the reactions are of first
order at the instants $t_n$.

**Limits.** With contact, stability is not guaranteed: with $\rho_\infty = 1$ the energy may grow at each impact
{footcite}`simotarnow1992,kuhl1999`. The step is fixed inside an interval of the path, without an error estimate.

:::{admonition} In DynaJAX
:class: tip
`rho_inf=`, `substeps=`, `preconditioner=`, `tol=`, `max_steps=`. The scheme is
{py:class}`~dyna_jax.integrators.GeneralizedAlpha`, a Diffrax solver that you can also apply to your own
{py:class}`~dyna_jax.integrators.SecondOrderSystem`.
:::

(th-ti-central)=
## Central differences

**Formulation.** This explicit scheme needs no linear solve: with the lumped mass, the acceleration is a division.

$$
\begin{aligned}
\mathbf v_{n+\frac12} &= \mathbf v_n + \tfrac h2\mathbf a_n, &
\mathbf u_{n+1} &= \mathbf u_n + h\,\mathbf v_{n+\frac12},\\
\mathbf a_{n+1} &= -\M^{-1}\,\mathbf F(t_{n+1},\mathbf u_{n+1},\mathbf v_{n+\frac12};\mathbf s_n), &
\mathbf v_{n+1} &= \mathbf v_{n+\frac12} + \tfrac h2\mathbf a_{n+1} .
\end{aligned}
$$ (eq-ti-central)

It is of second order without damping. The damping takes the velocity of the half step, which is of first order.

(th-ti-stable-step)=
### Stable step

The scheme diverges when the step exceeds a limit set by the highest frequency $\omega_{\max}$ and its
damping ratio $\xi$ {footcite}`belytschko2014`. DynaJAX takes 90 % of this limit:

$$
h = 0.9\,\frac{2}{\omega_{\max}}\left(\sqrt{1+\xi^2}-\xi\right) .
$$ (eq-ti-stable-step)

Computing $\omega_{\max}$ of the whole model would be slow. It is replaced by a bound from above:

$$
\omega_{\max}^2 \le \max_e\lambda_{\max}(\K_e,\M_e) + \max_i\sum_j\left|\M^{-1/2}\K_s\M^{-1/2}\right|_{ij} .
$$ (eq-ti-frequency-bound)

* The first term is the bound of Irons {footcite}`hughes2000`: no mode of the assembly is above the highest mode of its
  cells taken alone.
* The second term bounds the springs of the model and of the contacts ($\K_s$), with every pair closed and sticking.

The limit is about the time that a wave takes to cross the smallest cell. One small cell therefore slows down the whole
analysis. `substeps=` can only reduce the step.

**Damping the contact.** Without any damping, a pair that closes excites the highest modes, and the analysis logs a
WARNING. A stiffness damping $\beta = 2/\omega_{\max}$ damps them, at the price of a step about 2.4 times smaller.

**Limits.** Linear cells only: hex8, tet4, quad4, tri3, and trusses. Contact by penalty only, with the lumped mass.
Beams, shells, quadratic cells, the reduced integration, the augmented Lagrangian, the Lagrange multipliers and the
rotating frame are refused.

:::{admonition} In DynaJAX
:class: tip
`scheme="central-difference"`, `mass="lumped"` (the default of this scheme and of the solvers of Diffrax). The scheme is
{py:class}`~dyna_jax.integrators.CentralDifference`.
:::

(th-ti-diffrax)=
## Solvers of Diffrax

**Formulation.** The solvers of the Diffrax library {footcite}`kidger2021` integrate a system of first order. The
unknown is the pair of the displacement and of the velocity:

$$
\frac{\dd}{\dd t}\begin{bmatrix}\mathbf u\\ \mathbf v\end{bmatrix} =
\begin{bmatrix}\mathbf v\\ -\M^{-1}\mathbf F(t,\mathbf u,\mathbf v)\end{bmatrix} .
$$ (eq-ti-first-order)

**Algorithm.** The adaptive solvers, for instance `"Tsit5"` {footcite}`tsitouras2011`, `"Dopri5"`
{footcite}`dormand1980` or the implicit `"Kvaerno5"` {footcite}`kvaerno2004`, choose each step from an estimate of its
error {footcite}`hairer1993`: it must stay below `rtol` and `atol`, $10^{-7}$ and $10^{-9}$ by default, on the free
dofs. The solvers of fixed step take `substeps` steps per interval.

**Limits.**

* An explicit solver is limited by the highest mode, like the central differences.
* An implicit solver with a dense Newton matrix is refused above 2000 unknowns of the first-order system, about
  1000 dofs.
* Contact: only the frictionless penalty in small sliding, which has no history.
* An adaptive step may jump over a load pulse shorter than itself.

:::{admonition} In DynaJAX
:class: tip
`scheme="Tsit5"`, or an instance of a Diffrax solver; `rtol=`, `atol=`.
:::

(th-ti-start)=
## Start and imposed motions

**Start.** The initial state is the rest, the velocities of {py:meth}`~dyna_jax.model.Setup.initial_velocity`, a static
result (a preload, with its contact state), or the last state of a transient analysis (an exact restart). The first
acceleration balances the equation:

$$
\M\,\mathbf a_0 = -\mathbf F(t_0,\mathbf u_0,\mathbf v_0) .
$$ (eq-ti-start)

A load applied suddenly to a structure at rest gives up to twice its static displacement:
$u(t) = u_{\text{st}}\,(1 - \cos\omega t)$ for one undamped mode. Start from a static result when the load is already
there.

**Imposed motions.** The values of the path are interpolated linearly between its instants. A load or a displacement
may also be a function of time: its velocity and its acceleration are then exact, by `jax.jvp`.

**Limits.** With $\rho_\infty = 1$ and a support that follows samples, the accelerations and the reactions oscillate at
every step: give a function of time, or take $\rho_\infty<1$.

:::{admonition} In DynaJAX
:class: tip
`start=` of {py:func}`~dyna_jax.analysis.transient_analysis`: a {py:class}`~dyna_jax.analysis.StaticResult`, a
{py:class}`~dyna_jax.analysis.TransientState` (`result.state`), or `{"displacement": ..., "velocity": ...}`.
Guides: {doc}`/analyses/transient`, {doc}`/models/supports_and_loads`.
:::

(th-ti-energy)=
## Energy balance

**Formulation.** With $T = \tfrac12\mathbf v^{\mathsf T}\M\mathbf v$ the kinetic energy, $U$ the strain energy, $W$ the
work of the applied forces and $D$ the energy lost by damping, the work and the losses are added step by step:

$$
W_{n+1} = W_n + \Delta\mathbf u^{\mathsf T}\,\frac{\mathbf P_n + \mathbf P_{n+1}}{2},\qquad
D_{n+1} = D_n + \Delta\mathbf u^{\mathsf T}\C\,\frac{\mathbf v_n + \mathbf v_{n+1}}{2} ,
$$ (eq-ti-energy-work)

$$
E_{\text{num}} = E_0 + W - D - (T + U) .
$$ (eq-ti-energy)

$\mathbf P$ gathers the loads and the reactions, and $E_0$ is the initial energy. With contact, the energy of the
contact springs, the energy lost by friction and the work of a drive complete the balance. With the central
differences, the velocity of the half step $\mathbf v_{n+\frac12}$ replaces the mean in $D$. $E_{\text{num}}$ is what
the scheme lost. It is zero to round-off for a linear structure with $\rho_\infty = 1$. If it is not small, compared
with the work, the step is too large.

:::{admonition} In DynaJAX
:class: tip
`energy` of {py:class}`~dyna_jax.analysis.TransientResult`; the residue $E_{\text{num}}$ is `energy["numerical"]`.
:::

(th-ti-modes)=
## Transient analysis on modes

**Hypotheses.** A linear structure without contact, whose motion needs only its $m$ lowest modes.

**Formulation.** With $\boldsymbol\Phi$ these modes, normalized by the mass, and $\mathbf u_f\approx\boldsymbol\Phi
\mathbf q$:

$$
\ddot{\mathbf q} + \C_r\dot{\mathbf q} + \boldsymbol\Lambda\mathbf q = \boldsymbol\Phi^{\mathsf T}\mathbf f(t),
\qquad \C_r = \boldsymbol\Phi^{\mathsf T}\C\,\boldsymbol\Phi + \operatorname{diag}(2\zeta\omega_j) ,
$$ (eq-ti-modal)

$$
\mathbf u_f = \boldsymbol\Phi\mathbf q + \left[\K^{-1} - \boldsymbol\Phi\boldsymbol\Lambda^{-1}
\boldsymbol\Phi^{\mathsf T}\right]\mathbf f(t) .
$$ (eq-ti-static-correction)

$\zeta$ is the modal ratio of {py:meth}`~dyna_jax.model.Setup.damping`. The bracket is the *static correction*: the
modes left out follow the load without inertia {footcite}`geradin2015,craig2006`. It corrects the displacements, not
the velocities.

**Algorithm.** The modes are computed inside the analysis, then generalized-alpha or a Diffrax solver integrates the $m$
equations.

**Limits.** Contact, displacements imposed on the path, `correction=` and the central differences are refused. The
static correction needs a structure that is held. The highest mode kept should be at 1.5 to 2 times the highest
frequency of the load.

:::{admonition} In DynaJAX
:class: tip
`modes=`, `residual=` (the static correction, `True` by default) and `modal=` of
{py:func}`~dyna_jax.analysis.transient_settings`.
:::

(th-ti-reduced)=
## Reduced models and your own matrices

The same schemes integrate a {py:class}`~dyna_jax.reduction.ReducedModel` on its coordinates, with its contacts
({doc}`reduction`), and a {py:class}`~dyna_jax.model.MatrixModel`

$$
\M\mathbf a + \C\mathbf v + \K\mathbf u = \sum_i s_i(t)\,\mathbf f_i
$$ (eq-ti-matrix-model)

made of your own matrices. On a reduced model the central differences use the exact highest frequency of the small
matrices. They are refused on a matrix model. Guide: {doc}`/models/matrix_models`.

## Derivatives

Diffrax differentiates the loop: the reverse mode goes back through the steps from saved states, and each step is
differentiated as an equation. `derivatives=` chooses the mode: `"reverse"` for `jax.grad`, `"forward"` for `jax.jvp`,
`"both"` for second derivatives. The adjoint recurrence and its memory are in {ref}`th-ad-transient`.

**Limits.** The number of steps has no derivative. Through many impacts the gradient of the computed motion exists,
but it may be very large and of little use: take short windows, with a few impacts in each.

## Limits

* Small displacements; no buckling and no large rotation.
* With contact the energy is not conserved exactly: read the energy balance.

```{footbibliography}
```
