# Results and viewer

The results of an analysis are arrays, described on the page of each one ({doc}`/analyses/index`). This page gives the
stresses that follow from a displacement, the figures and films of the viewer, and the files for ParaView.

## Stresses

$$ \varepsilon = \tfrac12 (\nabla u + \nabla u^T), \qquad \sigma = \mathbb C : \varepsilon, $$

at the integration points, then extrapolated to the nodes of each cell and averaged over the cells that share a node.
The theory: [the stresses at the nodes](#th-fe-stress-recovery).

`structure.stress_state(u, values=None, frame=None)` returns a {py:class}`~dyna_jax.model.StressState`:

| Field | Content |
|---|---|
| `stress`, `strain` | at the nodes `[n_nodes, 3, 3]` |
| `point_stress`, `point_strain` | at the integration points, one array per type of cell `[n_cells, n_points, 3, 3]`; three layers for a shell |
| `resultants` | the forces and moments of the springs, trusses, beams and shells, one array per type of cell |

The components are along the global axes, or along those of the material with `frame="material"`. In
`dj.elements.materials`, `von_mises(stress)` and `principal(stress)` reduce a tensor
([their formulas](#th-fe-invariants)).

```python
import numpy as np

import dyna_jax as dj

corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
mesh = dj.model.Mesh(corners, {"hex8": np.arange(8)[None]}, node_sets={
    "x0": [0, 3, 4, 7], "y0": [0, 1, 4, 5], "z0": [0, 1, 2, 3], "x1": [1, 2, 5, 6]})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3)
setup.displacement("sx", nodes="x0", x=0.0)
setup.displacement("sy", nodes="y0", y=0.0)
setup.displacement("sz", nodes="z0", z=0.0)
setup.pressure("pull", facets="x1", p=-1e8)
structure = setup.build()
result = dj.analysis.static_analysis(structure)

state = structure.stress_state(result.displacement)
mises = dj.elements.materials.von_mises(state.stress)      # [n_nodes]
assert np.allclose(mises, 1e8, rtol=1e-10)                 # 100 MPa of traction
```

## The viewer

{py:func}`~dyna_jax.view.scene` gathers a structure and a result, with one step per load increment, mode or instant. The
other functions draw it:

| Function | What it makes |
|---|---|
| {py:func}`~dyna_jax.view.show` | an image in a notebook; `backend="html"` for a view that turns, `sliders=True` for the steps |
| {py:func}`~dyna_jax.view.shot` | an image file |
| {py:func}`~dyna_jax.view.figure` | a Matplotlib figure, for a paper |
| {py:func}`~dyna_jax.view.film` | a GIF of the steps, or of a mode that oscillates with `mode=0` |
| {py:func}`~dyna_jax.view.mac_figure` | the matrix that compares two sets of modes ({doc}`/analyses/modal`) |

They share their options:

| To choose | Options |
|---|---|
| what is coloured | `field=` (`"displacement"`, `"von_mises"`, `"stress"`, `"material"`, `"part"`...), `component=`, `clim=`, `cmap=` |
| the deformed shape | `warp=`: a scale, `"auto"` or `None` |
| what is drawn | `on=` a region, `outside=`, `sets=`, `edges=`, `labels=`, `bounds=` |
| what is added | `arrows=` (loads, reactions), `annotate=` (supports, contacts), `frames=`, `title=`, `triad=` |
| the look | `camera=`, and `style=`, a {py:class}`~dyna_jax.view.Style`: font, colours, colour bar, LaTeX |

```python
scene = dj.view.scene(structure, result)
print(sorted(scene.fields))                                # what can be drawn
dj.view.shot(scene, "cube.png", field="von_mises")
```

`scene` also takes your own fields, `point_data={"error": values}` at the nodes or `cell_data=` in the cells.

## Files for ParaView

{py:func}`~dyna_jax.exchange.write_scene` writes a scene in a VTKHDF file, with its steps and its fields, and
{py:func}`~dyna_jax.exchange.read_scene` reads it again.

```python
path = dj.exchange.write_scene(scene, "cube.vtkhdf", overwrite=True)
again = dj.exchange.read_scene(path)
assert np.allclose(again.fields["displacement"].values,
                   scene.fields["displacement"].values, rtol=1e-6)      # float32
```

## Limits

- The average at the nodes smooths the jump of the stresses between two materials. Read `point_stress` there.
- The stresses are differentiable. `principal` is so only where its three values are distinct. The viewer and the files
  are not.

## Signature

:::{dropdown} `StressState`
```{eval-rst}
.. autoclass:: dyna_jax.model.StressState
   :no-index:
   :no-members:
```
:::

:::{dropdown} `materials.von_mises`
```{eval-rst}
.. autofunction:: dyna_jax.elements.materials.von_mises
   :no-index:
```
:::

:::{dropdown} `materials.principal`
```{eval-rst}
.. autofunction:: dyna_jax.elements.materials.principal
   :no-index:
```
:::

:::{dropdown} `scene`
```{eval-rst}
.. autofunction:: dyna_jax.view.scene
   :no-index:
```
:::

:::{dropdown} `show`
```{eval-rst}
.. autofunction:: dyna_jax.view.show
   :no-index:
```
:::

:::{dropdown} `shot`
```{eval-rst}
.. autofunction:: dyna_jax.view.shot
   :no-index:
```
:::

:::{dropdown} `figure`
```{eval-rst}
.. autofunction:: dyna_jax.view.figure
   :no-index:
```
:::

:::{dropdown} `film`
```{eval-rst}
.. autofunction:: dyna_jax.view.film
   :no-index:
```
:::

:::{dropdown} `Style`
```{eval-rst}
.. autoclass:: dyna_jax.view.Style
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Scene`
```{eval-rst}
.. autoclass:: dyna_jax.exchange.Scene
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Field`
```{eval-rst}
.. autoclass:: dyna_jax.exchange.Field
   :no-index:
   :no-members:
```
:::

:::{dropdown} `write_scene`
```{eval-rst}
.. autofunction:: dyna_jax.exchange.write_scene
   :no-index:
```
:::

:::{dropdown} `read_scene`
```{eval-rst}
.. autofunction:: dyna_jax.exchange.read_scene
   :no-index:
```
:::
