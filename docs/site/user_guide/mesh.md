# Meshes, sets and regions

A {py:class}`~dyna_jax.model.Mesh` holds the nodes, the cells grouped by type and named
sets. It does no computation and knows nothing of materials or loads. A mesh is made
from NumPy arrays, as on this page, or read from a model file ({doc}`files`). The
theory of the elements is in {doc}`/theory/finite_elements`.

## The mesh

```text
Mesh(nodes, cells, node_sets={}, element_sets={}, node_ids=None, cell_ids=None, *,
     facet_sets={})
```

| Argument | Meaning |
|---|---|
| `nodes` | coordinates `[n_nodes, 3]`; `[n_nodes, 2]` is a planar mesh, completed by z = 0 |
| `cells` | `{cell type: connectivity [n_cells_of_type, n_nodes_per_cell]}`, 0-based node indices in the VTK node order |
| `node_sets` | `{name: node indices}` |
| `element_sets` | `{name: cell indices}` in the global cell order (the blocks of `cells` one after the other) |
| `node_ids`, `cell_ids` | the ids of the source file, `None` for a mesh built in code |
| `facet_sets` | `{name: rows (cell, side) [n, 2]}`: named surfaces, the side being the face number of the cell type |

Units are those of the numbers: nothing is converted. Use a consistent system (m, kg,
s, N, Pa, or mm, t, s, N, MPa).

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


mesh = box_mesh(4, 2, 2, 0.4, 0.1, 0.1)
print(mesh.nodes.shape, {t: c.shape for t, c in mesh.cells.items()})
```

## Cell types

The cell types that DynaJAX computes, with the formulations of {doc}`elements`:

| Kind | Cell types |
|---|---|
| Solids | `hex8`, `hex20`, `tet4`, `tet10` |
| Planar cells (2D models) or shells (3D models) | `quad4`, `quad8`, `tri3`, `tri6` |
| Facets (edges of planar cells) | `line2`, `line3` |
| Trusses and beams | `bar2`, `beam2` |
| Springs and point masses | `spring`, `bush` (two nodes), `spring1`, `bush1` (one node, grounded), `mass` |

The readers know more types (`wedge6`, `wedge15`, `pyramid5`, `beam3`, dampers, gaps):
a mesh may hold them, but `Setup(mesh)` refuses a model with a cell type that has no
element, and names it.

## Sets and conditions on coordinates

Sets are named groups of nodes, cells or facets. `nodes_where` and `cells_where` turn a
condition on the coordinates (of the nodes, or of the cell centres) into indices;
`with_sets` returns a new mesh with the sets added (a mesh never changes in place).

```python
left = mesh.cells_where(lambda x, y, z: x < 0.2)
right = np.setdiff1d(np.arange(16), left)
root = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
mesh = mesh.with_sets(element_sets={"LEFT": left, "RIGHT": right},
                      node_sets={"root": root})
print(len(left), len(right), len(root))
```

| Method | Returns |
|---|---|
| `nodes_where(predicate)` | indices of the nodes where `predicate(x, y, z)` is true |
| `cells_where(predicate)` | indices of the cells whose centre satisfies it |
| `cell_centers()` | the centres of the cells, in the global cell order |
| `nodes_of(cells)` | the sorted nodes of some cells |
| `used_nodes()` | the nodes that belong to at least one cell |
| `boundary(groups=None)` | the skin, a `Boundary` (facet connectivities by type, `cell`, `side`); with `groups`, also the facets between two groups |
| `with_sets(node_sets=, element_sets=, facet_sets=)` | a new mesh with these sets added |
| `with_degree(degree)` | the same mesh in quadratic (2) or linear (1) cells |
| `with_points(name, points)` | a new mesh with points in no cell, gathered in the node set `name` |
| `with_cells(cell_type, connectivity, *, element_set=None)` | a new mesh with cells added (point masses, springs) |

```python
skin = mesh.boundary()
print({t: f.shape for t, f in skin.facets.items()}, skin.cell.shape)
```

## Regions: the one rule

Every argument of a declaration that names cells, nodes or facets takes a **region**,
always by the same rule. A region is one of:

- **a name**, searched among the part paths of the product tree (an assembly takes the
  cells of its parts), the element sets, the node sets and the facet sets. A name found
  in several of them that give different items is refused, and the message lists the
  explicit forms;
- **an explicit form** `(kind, name)`, the kind among `"part"`, `"cell"`, `"node"`,
  `"facet"`: `("node", "TOP")`;
- **a list** of names and explicit forms: their union;
- **numbers**: node indices, cell indices, or rows `(cell, side)` for facets.

What a region gives depends on the argument that takes it:

| Argument | a part or an element set | a node set | a facet set |
|---|---|---|---|
| `cells=` | its cells | refused | refused |
| `nodes=` | the nodes of its cells | its nodes | the nodes of its facets |
| `facets=`, `slave=` | the facets of the skin of its cells | the skin facets whose nodes all belong to it | its facets |

The skin is that of the whole mesh: a facet between two cells is not a facet of either.
Name such an interface with a facet set (`boundary(groups=)` finds it). In a 3D model
the planar cells are shells, and a part of shells gives the shells themselves as facets.

## The product tree

A {py:class}`~dyna_jax.model.ProductTree` is the assembly, sub-assemblies and parts of
a product, as a CAD tool shows it. Its parts point to sets of the mesh through a `Zone`
and may carry a material; the part paths (`"bench/left"`) become region names.
`ProductTree.from_deck(deck)` reads the tree that a model file describes
({doc}`files`); in code it is built from `Assembly` and `Part`.

```python
Zone, Part = dj.model.Zone, dj.model.Part
tree = dj.model.ProductTree(dj.model.Assembly("bench", children=(
    Part("left", zone=Zone(elements=("LEFT",)), material="steel"),
    Part("right", zone=Zone(elements=("RIGHT",)), material="aluminium"))))
assert tree.check(mesh) == []           # unknown sets, overlaps, cells in no part
print(tree.paths())

setup = dj.model.Setup(mesh, tree)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.material("aluminium", E=70e9, nu=0.33, rho=2700.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.gravity("weight", z=-9.81)
structure = setup.build()

weight = 9.81 * 0.002 * (7850.0 + 2700.0)      # each half of the box is 0.002 m3
reaction = dj.analysis.static_analysis(structure).reactions[:, 2].sum()
print(f"reaction {float(reaction):.6f} N, weight {weight:.6f} N")
assert abs(float(reaction) - weight) < 1e-9 * weight   # measured below 1e-14
```

The material of a part applies to its cells unless an explicit `Setup.assign` gives
them another ({doc}`materials`). `with_material(path, name)` returns a tree with a
material changed, `to_mapping` and `from_mapping` write it as JSON or YAML. Joints,
parameter groups and placements of the parts are not read; the link elements of a
file are counted in `tree.metadata["link_elements"]`, not read as joints.

## Quadratic cells, extra points, extra cells

`with_degree(2)` adds a node at the middle of every edge (hex8 to hex20, tet4 to tet10,
quad4 to quad8, tri3 to tri6), with straight edges. Quadratic cells are the choice for
bending: a hex8 cantilever of 4 x 1 x 1 cells gives 0.28 of Timoshenko's deflection, a
hex20 one of 10 x 1 x 1 cells 0.98 (`Mesh.with_degree` docstring). A mesh may not mix a
linear and a quadratic cell across an edge (`Setup(mesh)` refuses it), and
`with_degree(2)` refuses tetrahedra on a hexahedron face.

`with_points` adds reference points in no cell, for a `connection` or a `constraint`
({doc}`boundary_conditions`); `with_cells` adds cells to a mesh made in code, as the
point masses of {doc}`elements`.

```python
quadratic = mesh.with_degree(2)
with_rp = quadratic.with_points("RP", [[0.4, 0.05, 0.05]])
tip = with_rp.nodes_where(lambda x, y, z: np.isclose(x, 0.4))
with_mass = with_rp.with_cells("mass", tip[:1, None], element_set="TIP_MASS")
print(list(with_mass.cells), with_mass.node_sets["RP"])
```

:::{admonition} Differentiability
:class: dj-differentiable

The mesh is static: its connectivity, cell counts and sets are fixed at the build. The
coordinates can still be a variable: `structure.with_nodes(nodes)` returns the
structure on new coordinates of the same shape, and `jax.grad` differentiates through
it (shape sensitivities, {doc}`differentiation`). Some declarations freeze geometric
data at the build and refuse coordinates that move it (the arms of a connection, the
axes of a cylindrical frame, the pairing of a bond).
:::

## Limits

- No wedges or pyramids, no quadratic beam (`beam3`).
- A tetrahedron on a hexahedron face cannot be made quadratic by `with_degree(2)`.
- The mesh is fixed for the life of a structure: no remeshing, no adaptivity.
