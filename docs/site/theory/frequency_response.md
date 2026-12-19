# Frequency response

The steady response of a linear structure to harmonic loads, frequency by frequency, by a direct solve of the dynamic
stiffness (`method="direct"`) or by modal superposition with a static correction (`method="modal"`). The entry is
{py:func}`~dyna_jax.analysis.harmonic_analysis` (`structure, values, path, *, inputs=None, settings=None,
observe=None`), its settings {py:func}`~dyna_jax.analysis.harmonic_settings`. The notation is that of
{ref}`th-notation`.

(th-fr-problem)=
## Physical problem and hypotheses

A linear structure (small strains, no contact, linear laws), damped by Rayleigh's damping by region, is loaded by
forces, pressures, accelerations and imposed displacements that vary as $A\cos(\omega t + \phi)$, $\omega = 2\pi f$.
In the convention $e^{+\mathrm i\omega t}$ {footcite}`geradin2015`, each load is the complex amplitude
$A\,e^{\mathrm i\phi}$ (the phase `"<declaration>.phase"`, radians, a named value) and the steady response
$\mathbf u(t) = \operatorname{Re}(\hat{\mathbf u}\,e^{\mathrm i\omega t})$ solves, from the semi-discrete equation
$\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K\mathbf u = \mathbf f(t)$ of {doc}`finite_elements`,

$$
\mathbf Z(\omega)\,\hat{\mathbf u} = \hat{\mathbf f}(\omega),\qquad
\mathbf Z(\omega) = \mathbf K - \omega^2\mathbf M + \mathrm i\omega\,\mathbf C .
$$ (eq-fr-dynamic-stiffness)

$\mathbf Z$ is **complex symmetric** ($\mathbf Z^{\mathsf T} = \mathbf Z$), not Hermitian. The transient that starts
from rest converges to this steady state as the damping erases the free motion.

(th-fr-direct)=
## The direct method

**Base excitation.** Split into free (f) and prescribed (p) dofs, with $\hat{\mathbf u}_p(\omega)$ the complex
amplitudes of the imposed displacements,

$$
\mathbf Z_{ff}\,\hat{\mathbf u}_f = \hat{\mathbf f}_f(\omega) - \mathbf Z_{fp}\,\hat{\mathbf u}_p(\omega),\qquad
\hat{\mathbf R}_p = \mathbf Z_{pf}\hat{\mathbf u}_f + \mathbf Z_{pp}\hat{\mathbf u}_p - \hat{\mathbf f}_p(\omega),
$$ (eq-fr-base)

the **dynamic lifting** $\mathbf Z_{fp}\hat{\mathbf u}_p$ applied without assembling $\mathbf Z_{fp}$ (the inertia
$-\omega^2\mathbf M$, the internal force and the damping force $\mathrm i\omega\mathbf C$ of the imposed motion, on its
real and imaginary parts), and $\hat{\mathbf R}_p$ the reactions. With linear relations $\mathbf u = \mathbf T\mathbf
q + \mathbf u_0$, the system is $\mathbf T^{\mathsf T}\mathbf Z\mathbf T$ with right-hand side $\mathbf T^{\mathsf T}
(\hat{\mathbf f} - \mathbf Z\mathbf u_0)$ ({ref}`th-fe-relations`).

**Outputs** ({py:class}`~dyna_jax.analysis.HarmonicResult`): the complex displacement $\hat{\mathbf u}$, the velocity
$\mathrm i\omega\hat{\mathbf u}$ and the acceleration $-\omega^2\hat{\mathbf u}$, the reactions. A unit load gives the
**receptance**, the **mobility** and the **accelerance** of every dof {footcite}`ewins2000`. With `inputs=` (a tuple of
load declarations), each is applied alone and the result gains an axis of the inputs: the **transfer matrix**, one
factorization per frequency for all its right-hand sides.

**Algorithm.**

1. Assemble $\mathbf K$, $\mathbf M$ (consistent or `mass="lumped"`), $\mathbf C$ once, on the pattern of the
   structure; read the frequencies of `path["frequency"]` (Hz, any order) and the loads that change with them
   (other keys of `path`, with a leading axis of frequencies).
2. For each batch of `chunk` frequencies, by `jax.lax.map`: form $\mathbf Z(\omega)$ on the same sparse pattern, its
   right-hand sides {eq}`eq-fr-base`, factorize and solve
   ({py:data}`~dyna_jax.analysis.HARMONIC_SOLVERS`):
   * `"factorization"`: a sparse complex LU (SuperLU in complex128, partial pivoting) on the host, one per frequency;
     PARDISO and cuDSS factorize real matrices only and are refused;
   * `"dense"`: the dense complex LU of JAX (`jax.scipy.linalg.lu_factor`) on the device, up to
     {py:data}`~dyna_jax.analysis.DENSE_LIMIT` = 6000 free dofs;
   * `"auto"`: the factorization on the CPU; on the GPU the dense LU up to the limit, the host factorization beyond
     (a WARNING: $\mathbf Z$ crosses to the host at every frequency).
3. Keep the fields, or only the outputs chosen by `observe` (the fields of a frequency then never leave the loop).

The default `chunk` is 1 with the factorization (one factorization alive at a time) and, with the dense LU, the
largest batch whose matrices hold in $2^{30}$ bytes ($16\,\mathrm{chunk}\,n^2\le 2^{30}$).

(th-fr-modal)=
## The modal method with static correction

With $\boldsymbol\Phi$ the $m$ lowest modes on the free dofs ($\boldsymbol\Phi^{\mathsf T}\mathbf M\boldsymbol\Phi =
\mathbf I$, $\boldsymbol\Lambda = \operatorname{diag}(\omega_j^2)$, computed inside the analysis by
{py:func}`~dyna_jax.analysis.modal_analysis`) and $\hat{\mathbf u}_f = \boldsymbol\Phi\hat{\mathbf q} + $ a correction
{footcite}`geradin2015,craig2006`:

$$
\left(\boldsymbol\Lambda - \omega^2\mathbf I + \mathrm i\omega\,\mathbf C_r\right)\hat{\mathbf q} =
\boldsymbol\Phi^{\mathsf T}\hat{\mathbf g},\qquad
\mathbf C_r = \boldsymbol\Phi^{\mathsf T}\mathbf C\boldsymbol\Phi + \operatorname{diag}(2\zeta\omega_j),\qquad
\hat{\mathbf u}_f = \boldsymbol\Phi\hat{\mathbf q} + \left[\mathbf K^{-1} - \boldsymbol\Phi\boldsymbol\Lambda^{-1}
\boldsymbol\Phi^{\mathsf T}\right]\hat{\mathbf g} .
$$ (eq-fr-modal)

* $\zeta$ is a **modal damping ratio** (`Setup.damping(..., ratio=)`), which damps the modes only; it is refused by
  the direct method.
* The bracket is the **static correction** of the modes left out (the mode-acceleration method, `residual=True` by
  default): exact below the first mode left out where the truncation misses its quasi-static contribution. It needs
  $\mathbf K$ invertible (a held structure) and factorizes $\mathbf K$ once per analysis; `residual=False`
  factorizes nothing.
* When $\mathbf C_r$ is diagonal (one Rayleigh damping on every cell: $\alpha\mathbf I + \beta\boldsymbol\Lambda$, plus
  $\zeta$) each frequency is a division per mode; with damping by region, a dense complex $m\times m$ solve per
  frequency. The frequency loop is dense JAX, without host callback: the way of the GPU.
* **Base excitation in relative motion**: $\hat{\mathbf u}_f = \mathbf u_{qs} + \hat{\mathbf w}$, $\mathbf u_{qs} =
  -\mathbf K_{ff}^{-1}\mathbf K_{fp}\hat{\mathbf u}_p$ the quasi-static motion and $\hat{\mathbf w}$ the modal response
  to $\hat{\mathbf g} = \hat{\mathbf f}_f + \omega^2[\mathbf M(\mathbf u_{qs} + \hat{\mathbf u}_p)]_f - \mathrm i\omega
  [\mathbf C(\mathbf u_{qs} + \hat{\mathbf u}_p)]_f$, exact with all the modes since $[\mathbf K(\mathbf u_{qs} +
  \hat{\mathbf u}_p)]_f = \mathbf 0$.
* **Truncation**: the modes should reach 1.5 to 2 times the highest frequency of the path; above the last mode the
  modal response is wrong (an INFO message gives the last mode).

The same modal basis and static residual serve the transient on the modes ({ref}`th-ti-modes`).

(th-fr-properties)=
## Mathematical properties

* $\mathbf Z(\omega)$ is singular at an undamped resonance ($\omega^2$ an eigenvalue of $(\mathbf K, \mathbf M)$ and
  $\mathbf C\boldsymbol\varphi = \mathbf 0$) and, for a free body, at $f = 0$: the factorization then raises
  {py:class}`~dyna_jax.linalg.SingularMatrixError`. With damping it is regular for $\omega > 0$, but nearly singular
  close to a lightly damped resonance.
* Each frequency is independent: the cost is linear in their number, and frequencies can be mapped with `jax.vmap`
  of the values over a shared path (`in_axes=(None, 0, None)`).
* The modal response {eq}`eq-fr-modal` with all the modes equals the direct one: with 215 of 216 modes and a load
  orthogonal to the last mode, within $1.1\times10^{-11}$ of `method="direct"` at a tolerance $5\times10^{-11}$.

:::{admonition} Differentiability
:class: dj-differentiable
The response is differentiable in every value (moduli, densities, dampings, amplitudes, phases, path values), in the
frequencies and in the coordinates, forward and reverse, to any order. Each solve is a `custom_linear_solve` whose
reverse mode solves with $\mathbf Z^{\mathsf T}$ on the same factors (never $\mathbf Z^{\mathsf H}$, since JAX
transposes without conjugating: {ref}`th-ad-linear`). Each frequency runs under `jax.checkpoint`, so that the reverse
pass factorizes it again rather than keep every factorization: two factorizations and two solves per frequency in
reverse, one and two in forward. On the modes, the moduli enter through the eigenvalue rule (one bordered
factorization per mode), the ratios $\zeta$ and the Rayleigh coefficients directly; an output of the modal
coordinates alone factorizes no bordered system.
:::

## Limits

* Linear analysis only: contact is refused (the forced response about a prestressed contact state is not offered), as
  are a reduced model and a material without density.
* No hysteretic (structural) damping $\mathbf K(1 + \mathrm i\eta)$, no viscoelastic law, no random vibration.
* Complex factorizations go to SuperLU on the host (the real-only PARDISO and cuDSS do not take them); the dense LU of
  the GPU is limited to 6000 free dofs.
* With a factorization, a `chunk` larger than the store of factorizations ({py:data}`~dyna_jax.linalg.STORE`) is
  refused, and a store too small for a batch raises {py:class}`~dyna_jax.linalg.FactorizationEvictedError`.

## Implementation and examples

* Files: `dyna_jax/analysis/harmonic.py` (the analysis, `_dynamic` lifting, the frequency loop),
  `dyna_jax/analysis/_modal_basis.py` (modal basis and static residual, shared with the modal transient),
  `dyna_jax/linalg/factorization.py`, `dyna_jax/linalg/dense.py`.
* Public entries: {py:func}`~dyna_jax.analysis.harmonic_analysis`, {py:func}`~dyna_jax.analysis.harmonic_settings`,
  {py:class}`~dyna_jax.analysis.HarmonicResult`, {py:data}`~dyna_jax.analysis.HARMONIC_METHODS`,
  {py:data}`~dyna_jax.analysis.HARMONIC_SOLVERS`, {py:meth}`~dyna_jax.model.Setup.damping`.
* Examples: {doc}`/user_guide/dynamics`, {doc}`/learn/plot_09_structural_dynamics`,
  {doc}`/examples/03_harmonic_beam_1d`.

```{footbibliography}
```
