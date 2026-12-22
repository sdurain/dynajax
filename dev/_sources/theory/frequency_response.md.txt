# Harmonic response

A harmonic analysis gives the steady motion of a linear structure under loads that vary as a cosine, one frequency at a
time. This page gives the equation, the direct and the modal methods, and the operating shapes extracted from a
transient. The symbols are in {ref}`th-notation`.

(th-fr-problem)=
## The equation

**Hypotheses.** A linear structure without contact. All the loads have the same circular frequency $\omega = 2\pi f$.
The transient part of the motion has vanished, thanks to the damping.

**Formulation.** A load $A\cos(\omega t + \phi)$ is the real part of $A\,e^{\mathrm i\phi}e^{\mathrm i\omega t}$. The
response is $\mathbf u(t) = \operatorname{Re}(\hat{\mathbf u}\,e^{\mathrm i\omega t})$, and the equation of motion
becomes {footcite}`geradin2015`

$$
\mathbf Z(\omega)\,\hat{\mathbf u} = \hat{\mathbf f},\qquad
\mathbf Z(\omega) = \K - \omega^2\M + \mathrm i\omega\,\C .
$$ (eq-fr-dynamic-stiffness)

$\mathbf Z$ is the *dynamic stiffness*. The modulus of $\hat u$ is the amplitude and its argument the phase. The
velocity is $\mathrm i\omega\hat{\mathbf u}$ and the acceleration $-\omega^2\hat{\mathbf u}$. Under a unit load, the
three are the receptance, the mobility and the accelerance of modal testing {footcite}`ewins2000`.

(th-fr-properties)=
### Resonance

For one mode of damping ratio $\zeta$, the amplitude at resonance is about $1/(2\zeta)$ times the static one, and the
peak has the width $2\zeta f$ at half of its power. The steps in frequency must be smaller than this width. Without
damping, $\mathbf Z$ is singular at a resonance, and the response there has no meaning. The direct method raises an
error when the frequency is the natural one to round-off. Close to it, and with the modal method, the result is only a
very large number.

(th-fr-direct)=
## Direct method

**Formulation.** The prescribed motions $\hat{\mathbf u}_p$, for instance a shaken base, load the free dofs:

$$
\mathbf Z_{ff}\,\hat{\mathbf u}_f = \hat{\mathbf f}_f - \mathbf Z_{fp}\,\hat{\mathbf u}_p,\qquad
\hat{\mathbf R}_p = \mathbf Z_{pf}\hat{\mathbf u}_f + \mathbf Z_{pp}\hat{\mathbf u}_p - \hat{\mathbf f}_p .
$$ (eq-fr-base)

**Algorithm.** $\K$, $\M$ and $\C$ are assembled once. Then, for each frequency, $\mathbf Z$ is formed on the same
pattern, factorized and solved. $\mathbf Z$ is complex and symmetric, but not Hermitian: the factorization is an LU.
With `inputs=`, each load is applied alone, and one factorization serves all of them: the result is the matrix of the
transfer functions.

**Limits.** The cost is one complex factorization per frequency. On the CPU only SuperLU factorizes complex matrices. On
the GPU the factorization is dense, up to 6000 free dofs; above, SuperLU runs on the CPU and the analysis logs a
WARNING.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.harmonic_analysis` with `path={"frequency": f}`. `solver=`, `mass=` and `chunk=` (the
frequencies solved together) are keywords of {py:func}`~dyna_jax.analysis.harmonic_settings`. The phase of a load is
`phase=` of its declaration. Guide: {doc}`/analyses/harmonic`.
:::

(th-fr-modal)=
## Modal method

**Formulation.** The response is written on the $m$ lowest modes $\boldsymbol\Phi$, normalized by the mass
{footcite}`geradin2015,craig2006`:

$$
\left(\boldsymbol\Lambda - \omega^2\mathbf I + \mathrm i\omega\,\C_r\right)\hat{\mathbf q} =
\boldsymbol\Phi^{\mathsf T}\hat{\mathbf f}_f,\qquad
\hat{\mathbf u}_f = \boldsymbol\Phi\hat{\mathbf q} + \left[\K^{-1} - \boldsymbol\Phi\boldsymbol\Lambda^{-1}
\boldsymbol\Phi^{\mathsf T}\right]\hat{\mathbf f}_f ,
$$ (eq-fr-modal)

with $\C_r$ as in {eq}`eq-ti-modal`. The bracket is the static correction: the modes left out answer without inertia.

With the same Rayleigh damping everywhere, $\C_r$ is diagonal and each frequency costs one division per mode. With a
damping that changes from one material to another, each frequency is a small dense system.

**Shaken base.** The motion is split into the static motion $\mathbf u_{qs} = -\K_{ff}^{-1}\K_{fp}\hat{\mathbf u}_p$,
which follows the base, and a relative motion on the modes. With $\hat{\mathbf u}_b = (\mathbf u_{qs}, \hat{\mathbf
u}_p)$ the static motion on all the dofs, the load of the relative motion is

$$
\hat{\mathbf g} = \hat{\mathbf f}_f + \omega^2\left[\M\hat{\mathbf u}_b\right]_f
- \mathrm i\omega\left[\C\hat{\mathbf u}_b\right]_f .
$$ (eq-fr-relative)

**Limits.** The modes should reach 1.5 to 2 times the highest frequency: near and above the last mode, the response is
wrong. The static correction needs a structure that is held.

:::{admonition} In DynaJAX
:class: tip
`harmonic_settings(method="modal", modes=m)`, with `residual=` for the static correction (`True` by default) and
`modal=` for the settings of the modes. Only this method takes the modal ratio `ratio=` of
{py:meth}`~dyna_jax.model.Setup.damping`.
:::

(th-fr-ods)=
## Operating shapes

**Formulation.** An operating shape is the motion of the structure at one frequency of a transient result. It answers
the question: how does the structure move at the frequency that the spectrum shows? The displacement $\mathbf u(t)$ at
instants of step $h$ is weighted by the window of Hann between $t_s$ and $t_e$, and transformed. Its mean
$\bar{\mathbf u}$, with the same weights, is removed first:

$$
w_k = \sin^2\!\left(\pi\,\frac{t_k - t_s}{t_e - t_s}\right),\qquad
\hat{\mathbf u}(f) = \frac{2}{\sum_k w_k}\sum_k w_k\,\bigl(\mathbf u(t_k) - \bar{\mathbf u}\bigr)\,
e^{-2\pi\mathrm i f (t_k - t_0)} .
$$ (eq-fr-ods)

$t_0$ is the first instant of the result, and $n_t$ counts all its instants, not only those of the window.

**Algorithm.** The frequencies are the multiples of $1/(n_t h)$. The power is summed over the free dofs. The peaks are
its local maxima, the largest first. The window also makes small maxima around a large peak, its side lobes: they are
not counted. The complex shape $\hat{\mathbf u}(f)$ holds the amplitude and the phase of each dof.

**Limits.** An operating shape is not a mode: it mixes all the modes that answer at this frequency, and it depends on
the load. A peak between two frequencies of the grid loses up to 15 % of its amplitude when the window covers the whole
result. The loss is smaller with a window shorter than the result. The
instants must be equally spaced.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.operating_shapes`, with `window=`, `band=` and `count=`. {py:func}`~dyna_jax.analysis.mac`
compares the shapes with the modes ({ref}`th-ep-mac`). Guide: {doc}`/analyses/transient`.
:::

## Derivatives

The response is differentiable with respect to every value, the frequencies included, in both modes and to any order.
The adjoint solves with $\mathbf Z^{\mathsf T}$, with the same kind of factors ({ref}`th-ad-linear`). The reverse mode
computes them a second time at each frequency, so that it does not keep them all in memory.

## Limits

* Contact, reduced models, matrix models and the rotating frame are refused. For a contact, linearize first
  ({ref}`th-ep-linearize`), or use a transient analysis.
* No hysteretic damping, no random vibration.

```{footbibliography}
```
