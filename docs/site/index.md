---
html_theme.sidebar_secondary.remove: true
---

# DynaJAX

:::::{container} dj-hero

<p class="dj-hero-title">Finite-element structural dynamics you can differentiate.</p>

<p class="dj-hero-lead">DynaJAX computes the statics, the modes and the vibrations of a structure in JAX, contact and
friction included, and gives their exact gradients with respect to the model. On the CPU or the GPU.</p>

:::{div} dj-actions
```{button-ref} getting_started
:color: primary
Get started
```
```{button-ref} examples/index
:color: primary
:outline:
Browse the examples
```
:::

:::{div} dj-install
```bash
git clone https://github.com/sdurain/dynajax.git
cd dynajax
pip install -e ".[readers,view]"
```

Python 3.11 or later; the extras and the GPU: {doc}`installation`.
:::

::::{grid} 1 1 3 3
:gutter: 4
:class-container: dj-strip

:::{grid-item}
```{image} _static/hero-mode.png
:alt: The fifth mode shape of a swept wing
```
**A mode of a wing**, 33.1 Hz

`modal_analysis(K, M, 8)`
:::

:::{grid-item}
```{image} _static/hero-response.png
:alt: The amplitude of the tip of the wing against the frequency of the force
```
**The response of its tip** to a harmonic force

`harmonic_analysis(wing, ...)`
:::

:::{grid-item}
```{image} _static/hero-gradient.png
:alt: The gradient of the frequency with respect to the thickness of each element of the wing
```
**Where to thicken it**: orange raises that frequency, purple lowers it

`jax.grad(frequency)(thickness)`
:::
::::
:::::

## Highlights

- **Differentiable**: exact gradients of statics, modes, transients and contact with respect to every value of the
  model, by `jax.grad` ({doc}`differentiability`).
- **Contact, friction and squeal**: penalty, augmented Lagrangian or multipliers, Coulomb friction, and the complex
  modes of a sliding contact ({doc}`models/contact`).
- **Reduced models**: modal and static bases whose analyses keep the loads and the contacts live
  ({doc}`models/reduced_models`).
- **CPU and GPU**: the same code on both, batches by `jax.vmap`, sparse direct and iterative solvers
  ({doc}`solvers/devices`).
- **Verified**: closed forms, NAFEMS benchmarks, other codes and finite differences, with their tolerances
  ({doc}`verification/index`).

```{toctree}
:hidden:
:maxdepth: 2

About <self>
Installation <installation>
Getting Started <getting_started>
Differentiability <differentiability>
Examples <examples/index>
Theory <theory/index>
Performance <performance>
Verification <verification/index>
Models <models/index>
Analyses <analyses/index>
Materials <materials/index>
Elements <elements/index>
Mesh <mesh/index>
Solvers <solvers/index>
API <api/index>
Development <developer/index>
```
