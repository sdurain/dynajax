# Mesh

A {py:class}`~dyna_jax.model.Mesh` holds the nodes, the cells by type, and named sets. It knows nothing of the materials
nor of the loads. It comes from arrays, as here, or from a file ({doc}`files`). The theory:
[the shape functions of the cells](#th-fe-interpolation).

| Argument | Content |
|---|---|
| `nodes` | the coordinates `[n_nodes, 3]`, or `[n_nodes, 2]` in a plane |
| `cells` | `{type: connectivity}`, with the indices of the nodes `[n_cells, nodes per cell]`, from 0 |
| `node_sets`, `element_sets` | `{name: indices}` |
| `facet_sets` | `{name: rows (cell, side)}`, named surfaces |

The cells are numbered type after type, in the order of `cells`. The units are yours, if they are consistent: m, kg, s,
N, Pa, or mm, t, s, N, MPa. Nothing is converted.

| Kind | Cell types | Page |
|---|---|---|
| solids | `hex8`, `hex20`, `tet4`, `tet10` | {doc}`/elements/solids` |
| planar cells, or shells in space | `quad4`, `quad8`, `tri3`, `tri6` | {doc}`/elements/planar`, {doc}`/elements/shells` |
| lines | `bar2`, `beam2` | {doc}`/elements/beams_and_trusses` |
| discrete | `spring`, `bush`, `spring1`, `bush1`, `mass` | {doc}`/elements/springs_and_masses` |

The figures of these pages give the order of the nodes, which is that of VTK.

```python
import numpy as np

import dyna_jax as dj


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells; node (i, j, k) has the number i + (nx+1) (j + (ny+1) k)."""
    z, y, x = np.meshgrid(np.linspace(0, lz, nz + 1), np.linspace(0, ly, ny + 1),
                          np.linspace(0, lx, nx + 1), indexing="ij")
    k, j, i = (a.ravel() for a in np.indices((nz, ny, nx)))
    first = i + (nx + 1) * (j + (ny + 1) * k)
    right, back, up = 1, nx + 1, (nx + 1) * (ny + 1)
    base = np.array([0, right, right + back, back])
    cells = first[:, None] + np.r_[base, base + up]
    return dj.model.Mesh(np.c_[x.ravel(), y.ravel(), z.ravel()], {"hex8": cells})


mesh = box_mesh(4, 2, 2, 0.4, 0.1, 0.1)
assert mesh.n_nodes == 45 and mesh.n_cells == 16
```

## Named sets

A condition on the coordinates gives indices, and `with_sets` names them. A mesh never changes: each method returns a
new one.

```python
left = mesh.cells_where(lambda x, y, z: x < 0.2)           # on the centres of the cells
right = mesh.cells_where(lambda x, y, z: x > 0.2)
root = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
mesh = mesh.with_sets(element_sets={"LEFT": left, "RIGHT": right},
                      node_sets={"root": root})
```

| Method | What it gives |
|---|---|
| `nodes_where(f)`, `cells_where(f)` | the nodes, or the cells by their centre, where `f(x, y, z)` is true |
| `cell_centers()`, `nodes_of(cells)`, `used_nodes()` | the centres, the nodes of some cells, the nodes of at least one cell |
| `boundary(groups=None)` | the skin, a `Boundary`; with `groups`, also the facets between two groups |
| `with_sets(...)` | the mesh with more sets |
| `with_degree(2)` | the same cells with a node at the middle of each edge; `1` takes them out |
| `with_points(name, points)` | points in no cell, for a `connection` or a `constraint` |
| `with_cells(type, connectivity, element_set=None)` | more cells, as masses or springs |

(regions)=
## Regions

Every argument that takes cells, nodes or facets takes a **region**, by one rule:

- a **name**: a part of the product tree, an element set, a node set or a facet set;
- `(kind, name)`, with `"part"`, `"cell"`, `"node"` or `"facet"`, when a name exists in several of them;
- **numbers**: nodes, cells, or rows `(cell, side)` for facets;
- a **list** of these, for their union.

| Argument | A part, an element set | A node set | A facet set |
|---|---|---|---|
| `cells=` | its cells | refused | refused |
| `nodes=` | the nodes of its cells | its nodes | the nodes of its facets |
| `facets=`, `slave=`, `master=` | the facets of its cells on the skin | the facets of the skin that have all their nodes in it | its facets |

The skin is that of the whole mesh: the facets between two cells are not in it. `boundary(groups=...)` finds them, and a
facet set names them.

## The product tree

A {py:class}`~dyna_jax.model.ProductTree` names the parts of a product as a CAD tool does. A part points to sets of the
mesh by a `Zone`, and may carry its material. Its path is then the name of a region:

```python
model = dj.model
tree = model.ProductTree(model.Assembly("bench", children=(
    model.Part("left", zone=model.Zone(elements=("LEFT",)), material="steel"),
    model.Part("right", zone=model.Zone(elements=("RIGHT",)), material="aluminium"))))
assert tree.check(mesh) == []                              # no unknown set, no overlap

setup = model.Setup(mesh, tree)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.material("aluminium", E=70e9, nu=0.33, rho=2700.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.gravity("weight", z=-9.81)
structure = setup.build()
print(tree.paths())

weight = 9.81 * 0.002 * (7850.0 + 2700.0)                  # N, two halves of 0.002 m3
reactions = dj.analysis.static_analysis(structure).reactions[:, 2]
assert np.isclose(reactions.sum(), weight, rtol=1e-9)
```

`ProductTree.from_deck` reads the tree of a file. `with_material(path, name)` changes a material, and `to_mapping` and
`from_mapping` write the tree as plain data.

## Limits

- The readers also know wedges, pyramids, quadratic beams, dampers and gaps. A mesh may hold them, but `Setup` refuses
  them.
- A linear cell and a quadratic one cannot share an edge, and `with_degree(2)` refuses a tetrahedron on the face of a
  hexahedron.
- The mesh is fixed in a structure. Its coordinates may still vary, and be differentiated, by
  `structure.with_nodes(nodes)`.

## Signature

:::{dropdown} `Mesh`
```{eval-rst}
.. autoclass:: dyna_jax.model.Mesh
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Boundary`
```{eval-rst}
.. autoclass:: dyna_jax.model.Boundary
   :no-index:
   :no-members:
```
:::

:::{dropdown} `ProductTree`
```{eval-rst}
.. autoclass:: dyna_jax.model.ProductTree
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Assembly`
```{eval-rst}
.. autoclass:: dyna_jax.model.Assembly
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Part`
```{eval-rst}
.. autoclass:: dyna_jax.model.Part
   :no-index:
   :no-members:
```
:::

:::{dropdown} `PartDefinition`
```{eval-rst}
.. autoclass:: dyna_jax.model.PartDefinition
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Zone`
```{eval-rst}
.. autoclass:: dyna_jax.model.Zone
   :no-index:
   :no-members:
```
:::

```{toctree}
:hidden:
:maxdepth: 1

files
results
```
