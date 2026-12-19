# Post-processing and visualization

Results are arrays: displacements, reactions, contact states, histories. Stresses are
computed from a displacement field by the structure, and `dj.view` turns a structure and
its results into a scene that is drawn in a notebook, saved as an image, a figure or a
film, or written as a VTKHDF file for ParaView.

## Fields of the results

| Result | Fields | Shapes |
|---|---|---|
| `StaticResult` ({doc}`static`) | `displacement`, `reactions`, `contact`, `state` | `[n_nodes, d]`; a leading axis per increment on a path |
| `TransientResult` ({doc}`dynamics`) | `time`, `displacement`, `velocity`, `acceleration`, `reactions`, `contact`, `energy`, `observed` | `[n_t, n_nodes, d]` |
| `HarmonicResult` | `frequency`, `displacement`, `velocity`, `acceleration`, `reactions`, `observed` | complex `[n_f, n_nodes, d]` |
| `ModalResult` | `frequencies`, `eigenvalues`, `modes` | modes on the free dofs `[n_free, n_modes]`: `structure.dofmap.expand` gives nodal fields |

d is 2 in a planar model, 3 in 3D, 6 with rotations (x, y, z, rx, ry, rz).

## Stresses

`structure.stress_state(u, values=None, *, frame=None)` returns a `StressState`:

| Field | Meaning |
|---|---|
| `stress`, `strain` | `[n_nodes, 3, 3]`: the point values extrapolated to the nodes of each cell, then averaged at the nodes |
| `point_stress`, `point_strain` | one array per block of cells, `[n_cells, n_points, 3, 3]`, at the integration points (for shells, three layers) |
| `resultants` | one array per block of beams or shells: the section forces (N, V2, V3, T, M2, M3 at the two ends of a beam) |

The components are in the global axes; `frame="material"` gives them in the axes of the
material of each cell ({doc}`materials`). `dj.elements.materials.von_mises(stress)` and
`dj.elements.materials.principal(stress)` reduce a stress tensor (the principal values
in decreasing order).

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


mesh = box_mesh(4, 1, 1, 1.0, 0.1, 0.1)
faces = {f"{a}0": np.flatnonzero(np.isclose(mesh.nodes[:, i], 0.0))
         for i, a in enumerate("xyz")}
faces["x1"] = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 1.0))
mesh = mesh.with_sets(node_sets=faces)
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("sx", nodes="x0", x=0.0)
setup.displacement("sy", nodes="y0", y=0.0)
setup.displacement("sz", nodes="z0", z=0.0)
setup.pressure("pull", facets="x1", p=-1e8)            # 100 MPa of traction
structure = setup.build()
result = dj.analysis.static_analysis(structure)

state = structure.stress_state(result.displacement)
print(state.stress.shape, [block.shape for block in state.point_stress])
mises = dj.elements.materials.von_mises(state.stress)
principal = dj.elements.materials.principal(state.stress)
print(principal[0])
assert np.allclose(mises, 1e8, rtol=1e-10)             # uniaxial: measured 4e-15
```

:::{admonition} Differentiability
:class: dj-differentiable

`stress_state` is differentiable in `u`, the values and the coordinates: a gradient of
a stress criterion is one more `jax.grad`. `von_mises` has a safe square root (a finite
gradient everywhere, a kink at a hydrostatic stress); `principal` is differentiable only
where the three values are distinct.
:::

## The viewer

| Function | What it does |
|---|---|
| `dj.view.scene(structure, result=None, *, steps=None, tree=None, point_data=None, cell_data=None)` | a `Scene`: the mesh, its sets and the fields of the model and of the result, one step per case, increment, mode or instant |
| `dj.view.show(scene, *, step=0, backend="static", sliders=False, ...)` | draws it in a notebook: a PNG (`"static"`) or an interactive view (`"html"`) |
| `dj.view.shot(scene, path, *, step=0, ...)` | writes an image |
| `dj.view.figure(scene, *, step=0, size=(3.5, None), dpi=300, ax=None, ...)` | a Matplotlib figure for a paper (vector or raster) |
| `dj.view.film(scene, path, *, steps=None, mode=None, images=36, fps=12, ...)` | a film of the steps, or of a mode that oscillates |
| `dj.view.Style(...)` | fonts, colours, colour bar, legend, LaTeX names |

The drawing functions share their options: `field` (`"displacement"`, `"von_mises"`,
`"stress"`, `"material"`, `"part"`...; `"auto"` the displacement of a result),
`component`, `warp` (the amplification of the deformed shape, `"auto"` by default),
`cmap`, `clim`, `edges`, `sets` (named sets drawn), `on` (a region drawn, the rest
`outside="ghost"` or `"hidden"`), `arrows` (loads and reactions), `labels`, `camera`,
`annotate`, `title`, `triad`, `style`. `help(dj.view)` describes them in detail.

A scene of a static result holds the fields `displacement`, `reactions`, `stress`,
`strain`, `von_mises`, `principal` (and the contact fields with a contact); `point_data=`
and `cell_data=` add your own fields.

```python
scene = dj.view.scene(structure, result)
print(sorted(scene.fields))
dj.view.shot(scene, "bar.png", field="von_mises")
figure = dj.view.figure(scene, field="displacement", component="x")
```

## Scene files

`dj.exchange.write_scene(scene, path, *, precision="float32", compression=None,
overwrite=False)` writes a scene as a VTKHDF file (`.vtkhdf`, schema
`dyna_jax-scene/2`), which ParaView opens with its steps and fields;
`dj.exchange.read_scene(path)` reads it back for `dj.view`. Each field of a scene is an
`exchange.Field`, its `values` `[n_steps, n, ...]`.

```python
path = dj.exchange.write_scene(scene, "bar.vtkhdf", overwrite=True)
again = dj.exchange.read_scene(path)
written = np.asarray(again.fields["displacement"].values)
computed = np.asarray(scene.fields["displacement"].values)
gap = np.abs(written - computed).max() / np.abs(computed).max()
print(f"{written.shape}, written in float32: {gap:.1e}")
assert gap < 1e-6                                  # float32 rounding; measured 1e-8
```

## Limits

- The nodal stresses are averaged at the nodes across parts and materials: jumps at an
  interface are smoothed. Read `point_stress` for the values of each cell.
- The viewer runs on the host (PyVista and Matplotlib): it is no JAX function.
