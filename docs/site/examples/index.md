# Examples

Six Jupyter notebooks of the repository, shown with what they print and draw. The basic examples take less than 20 s
each on a CPU and are compared with a closed form; the use cases take minutes to tens of minutes, the second on a GPU.

<!-- cards: tools/site/examples.py -->
## Basic examples

::::{grid} 1 2 2 2
:gutter: 3
:class-container: dj-examples

:::{grid-item-card} Modes of a plate
:link: 01_modal_plate
:link-type: doc
:img-top: images/01_modal_plate_thumb.png
:img-alt: Modes of a plate

modal analysis, shells, Kirchhoff's frequencies
:::

:::{grid-item-card} Bending of a 3D beam
:link: 02_static_beam_3d
:link-type: doc
:img-top: images/02_static_beam_3d_thumb.png
:img-alt: Bending of a 3D beam

statics, hexahedra, stresses, Timoshenko's beam
:::

:::{grid-item-card} Harmonic response of a beam
:link: 03_harmonic_beam_1d
:link-type: doc
:img-top: images/03_harmonic_beam_1d_thumb.png
:img-alt: Harmonic response of a beam

harmonic analysis, beam elements, damping
:::

:::{grid-item-card} Hertz's contact
:link: 04_contact_hertz
:link-type: doc
:img-top: images/04_contact_hertz_thumb.png
:img-alt: Hertz's contact

contact, plane strain, penalty, multipliers, augmented Lagrangian
:::
::::

## Use cases

::::{grid} 1 2 2 2
:gutter: 3
:class-container: dj-examples

:::{grid-item-card} Squeal of a disc brake
:link: CEA_homotopique
:link-type: doc
:img-top: images/CEA_homotopique_thumb.png
:img-alt: Squeal of a disc brake

complex modes, friction, reduced models, homotopy
:::

:::{grid-item-card} Squeal of a pin-on-disc
:link: CEA_temporal_comparaison
:link-type: doc
:img-top: images/CEA_temporal_comparaison_thumb.png
:img-alt: Squeal of a pin-on-disc

complex modes, transient analysis, reduced model, GPU
:::
::::

```{toctree}
:hidden:
:maxdepth: 1

Modes of a plate <01_modal_plate>
Bending of a 3D beam <02_static_beam_3d>
Harmonic response of a beam <03_harmonic_beam_1d>
Hertz's contact <04_contact_hertz>
Squeal of a disc brake <CEA_homotopique>
Squeal of a pin-on-disc <CEA_temporal_comparaison>
```
<!-- end of the cards -->

## Running them

| Folder of `examples/` | What it holds |
|---|---|
| `basic_examples/`, `geom_basic/` | the notebooks 01 to 04, and their meshes: the `.geo` of gmsh and its `.msh` |
| `usecase/`, `geom_usecase/` | the two brakes, and their meshes: `.msh`, with a `README.md` of their groups |

In the environment of {doc}`/installation`, add the extras of the notebooks and register a kernel:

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
`gmsh beam_3d.geo -3 -format msh41 -o beam_3d.msh` meshes the beam again. See {doc}`/mesh/files`.
