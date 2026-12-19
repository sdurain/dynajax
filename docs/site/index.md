---
html_theme.sidebar_secondary.remove: true
---

# DynaJAX

:::::{container} dj-hero

<p class="dj-hero-title">Finite-element structural dynamics you can differentiate.</p>

<p class="dj-hero-lead">DynaJAX computes the statics, the modes and the vibrations of a structure in JAX, contact and
friction included, and gives their exact gradients with respect to the model. On the CPU or the GPU.</p>

:::{div} dj-actions
```{button-ref} getting_started/index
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
git clone https://github.com/sdurain/dynajax.git && cd dynajax
pip install -e ".[readers,view]"
```

Python 3.11 or later; the extras and the GPU: {doc}`getting_started/installation`.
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

## A model, its response and its gradient

A beam read from a gmsh mesh, its statics and modes, the derivative of its deflection with respect to Young's
modulus, and a batch of three moduli in one compilation (this exact code runs in the test suite):

```{code-block} python
:class: dj-landing-code

import jax
import jax.numpy as jnp
import dyna_jax as dj

deck = dj.exchange.read_deck("examples/geom_basic/beam_3d.msh", units="m")
mesh = dj.model.Mesh.from_deck(deck)          # its physical groups become sets
tip = mesh.node_sets["tip"]

setup = dj.model.Setup(mesh)                  # the model, one declaration per line
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)
structure = setup.build()

modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 4)
print(modes.frequencies)                      # 84.9, 84.9, 509.8, 509.8 Hz


def deflection(E):                            # every number is a named value
    result = dj.analysis.static_analysis(structure, {"steel.E": E})
    return -result.displacement[tip, 2].mean()


w = deflection(210e9)                         # 1.84e-4 m
dw = jax.grad(deflection)(210e9)              # -8.75e-16 m/Pa, that is -w / E
batch = jax.vmap(deflection)(jnp.array([150e9, 210e9, 300e9]))
print(batch)                                  # 2.57e-4, 1.84e-4, 1.29e-4 m
```

## What it does

::::{grid} 1 2 2 4
:gutter: 4

:::{grid-item}
:class: dj-feature-cell dj-d-cell

Differentiable through the solvers <span class="dj-d">∂</span>

Exact derivatives of statics, eigenvalues, transients and contact with respect to every named value of the model,
fields included (piecewise where a contact changes status): {doc}`gradients <howto/gradient>`,
{doc}`batches <howto/many_designs>`.
:::

:::{grid-item}
:class: dj-feature-cell

Contact, friction, squeal

Penalty, augmented Lagrangian and multipliers, Coulomb friction, rotating discs, and the
{doc}`complex eigenvalue analysis <howto/brake_squeal>` of a brake.
:::

:::{grid-item}
:class: dj-feature-cell

Reduced models

Modal and static bases, reduced statics, CEA and transients that stay
{doc}`differentiable in the loads and the contact <howto/reduced_model>`.
:::

:::{grid-item}
:class: dj-feature-cell

Verified

Closed forms, NAFEMS benchmarks, cross-code comparisons and gradient checks, with their tolerances and measured
times: {doc}`verification/index`.
:::
::::

## Examples

::::{grid} 2 2 3 3
:gutter: 3
:class-container: dj-highlights

:::{grid-item}
```{image} examples/images/01_modal_plate_06.png
:alt: A mode of a plate
:target: examples/01_modal_plate.html
```
{doc}`Modal analysis of a plate <examples/01_modal_plate>`
:::

:::{grid-item}
```{image} examples/images/02_static_beam_3d_02.png
:alt: The deflection of a beam
:target: examples/02_static_beam_3d.html
```
{doc}`Statics of a beam in 3D <examples/02_static_beam_3d>`
:::

:::{grid-item}
```{image} examples/images/03_harmonic_beam_1d_03.png
:alt: The frequency response of a beam
:target: examples/03_harmonic_beam_1d.html
```
{doc}`Harmonic response of a beam <examples/03_harmonic_beam_1d>`
:::

:::{grid-item}
```{image} examples/images/04_contact_hertz_02.png
:alt: Contact pressure of a cylinder against Hertz
:target: examples/04_contact_hertz.html
```
{doc}`Contact against Hertz <examples/04_contact_hertz>`
:::

:::{grid-item}
```{image} examples/images/CEA_homotopique_01.png
:alt: The finite element model of a disc brake
:target: examples/CEA_homotopique.html
```
{doc}`Complex eigenvalues of a disc brake <examples/CEA_homotopique>`
:::

:::{grid-item}
```{image} examples/images/CEA_temporal_comparaison_03.png
:alt: The unstable mode of a pin-on-disc
:target: examples/CEA_temporal_comparaison.html
```
{doc}`Squeal of a pin-on-disc, in frequency and in time <examples/CEA_temporal_comparaison>`
:::
::::

Six Jupyter notebooks of the repository, each with its text, its code and its figures: {doc}`examples/index`.

## Who it is for

- **Vibration engineers and researchers**: modes, harmonic and transient responses, contact, friction-induced
  vibration and reduced models on one model.
- **Model updating and identification**: the exact gradient of any response with respect to moduli, densities,
  friction, loads, or a field of them.
- **Machine learning with physics in the loop**: a solver that `jax.grad`, `jax.vmap` and `jax.jit` go through.

## Where to go

::::{grid} 1 2 2 3
:gutter: 3
:class-container: dj-paths

:::{grid-item-card} Get started
:link: getting_started/index
:link-type: doc

Install, then a first model, a first gradient, in three short pages.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

DynaJAX 101: the finite element method and the library, in twelve chapters.
:::

:::{grid-item-card} How-to guides
:link: howto/index
:link-type: doc

One task a page: read a mesh, a gradient, modes and FRF, contact, squeal, a reduced model, the GPU.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc

Six notebooks explained step by step: four analyses against their closed forms, two brakes that squeal.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

The API, the options of each analysis with their defaults and limits, a glossary.
:::

:::{grid-item-card} Background
:link: background/index
:link-type: doc

Why a differentiable solver, the theory manual, and how each result was verified.
:::
::::

## What DynaJAX computes

```{list-table}
:header-rows: 1
:class: dj-table

* - Analysis
  - Entry
  - Differentiable with respect to the model values
* - Static equilibrium (linear, load paths, contact and friction)
  - {py:func}`dj.analysis.static_analysis <dyna_jax.analysis.static_analysis>`
  - <span class="dj-d">∂</span> yes (implicit function theorem on the equilibrium)
* - Real and complex modes
  - {py:func}`dj.analysis.modal_analysis <dyna_jax.analysis.modal_analysis>`
  - <span class="dj-d">∂</span> yes (one derivative rule per eigenproblem; distinct eigenvalues for the mode shapes)
* - Transient response (implicit and explicit schemes, Diffrax)
  - {py:func}`dj.analysis.transient_analysis <dyna_jax.analysis.transient_analysis>`
  - <span class="dj-d">∂</span> yes (through the time loop)
* - Harmonic response
  - {py:func}`dj.analysis.harmonic_analysis <dyna_jax.analysis.harmonic_analysis>`
  - <span class="dj-d">∂</span> yes
* - Model order reduction
  - {py:func}`dj.reduction.reduce <dyna_jax.reduction.reduce>`
  - <span class="dj-d">∂</span> the projection and the analyses of a reduced model; not the building of the basis
```

```{toctree}
:hidden:
:maxdepth: 2

getting_started/index
tutorials/index
howto/index
examples/index
reference/index
background/index
developer/index
```
