# Examples

Six complete studies, from a plate whose frequencies are known in closed form to the squeal of a brake. Each page is a
Jupyter notebook of the repository (`examples/`), run as it stands: its text, its code, what it prints and draws.

## Basic examples

One analysis each, on a small mesh, compared with its closed form; each runs in less than 20 s on a CPU.

::::{grid} 1 2 2 2
:gutter: 3
:class-container: dj-examples

:::{grid-item-card} Modal analysis of a plate
:link: 01_modal_plate
:link-type: doc
:img-top: images/01_modal_plate_06.png

A simply supported steel plate in shell elements: its first eight frequencies against Kirchhoff's, its mode shapes.
:::

:::{grid-item-card} Statics of a beam in 3D elements
:link: 02_static_beam_3d
:link-type: doc
:img-top: images/02_static_beam_3d_02.png

A cantilever in hexahedra under a tip load: deflection and bending stress against Timoshenko's beam, and the effect of
the integration rule.
:::

:::{grid-item-card} Harmonic response of a beam in 1D elements
:link: 03_harmonic_beam_1d
:link-type: doc
:img-top: images/03_harmonic_beam_1d_03.png

The frequency response of a clamped-free beam, undamped against the exact receptance, then damped.
:::

:::{grid-item-card} Contact against Hertz
:link: 04_contact_hertz
:link-type: doc
:img-top: images/04_contact_hertz_02.png

A cylinder pressed on a rigid plane: penalty, Lagrange multipliers and augmented Lagrangian against Hertz's pressure.
:::
::::

## Use cases: friction-induced vibration

Two brakes that squeal, from the mesh to the unstable mode; minutes to tens of minutes, the second on a GPU.

::::{grid} 1 2 2 2
:gutter: 3
:class-container: dj-examples

:::{grid-item-card} Complex eigenvalues of a disc brake
:link: CEA_homotopique
:link-type: doc
:img-top: images/CEA_homotopique_04.png

The brake of Sadet et al. over 21 friction coefficients: the full model against two reduced models built once, one of
them enriched by homotopy.
:::

:::{grid-item-card} Squeal of a pin-on-disc, in frequency and in time
:link: CEA_temporal_comparaison
:link-type: doc
:img-top: images/CEA_temporal_comparaison_03.png

A bench with the measured topography of its contact: the unstable mode of the linearized model, then the growth of the
vibration computed in time by a reduced model.
:::
::::

## Running them

| Folder of `examples/` | What it holds |
|---|---|
| `basic_examples/`, `geom_basic/` | the notebooks 01 to 04, and their meshes: the `.geo` of gmsh and its `.msh` |
| `usecase/`, `geom_usecase/` | the two brakes, and their meshes: `.msh`, with a `README.md` of their groups |

In the environment of {doc}`/getting_started/installation`, add the extras of the notebooks and register a kernel:

```bash
python -m pip install -e ".[notebooks,readers,view]"
python -m ipykernel install --user --name dyna-jax
```

Open a notebook with the kernel `dyna-jax` and run it from its own folder, where its relative paths start. Its caches
and figures go to `results/` beside it. The use cases take the GPU when JAX sees one
(`XLA_PYTHON_CLIENT_PREALLOCATE=false` leaves the rest of the card to other programs).

**With your own mesh.** Every notebook reads its model the same way: a gmsh file
({py:func}`dj.exchange.read_deck <dyna_jax.exchange.read_deck>`), `Mesh.from_deck`, then a
{py:class}`~dyna_jax.model.Setup` on the named groups of the file. The `.geo` files are parametrized:
`gmsh beam_3d.geo -3 -format msh41 -o beam_3d.msh` meshes the beam again. See {doc}`/howto/read_a_model`.

```{toctree}
:hidden:
:maxdepth: 1

01_modal_plate
02_static_beam_3d
03_harmonic_beam_1d
04_contact_hertz
CEA_homotopique
CEA_temporal_comparaison
```
