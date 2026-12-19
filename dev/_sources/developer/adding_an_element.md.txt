# Adding an element

An element of DynaJAX has two halves that live in different packages: its **reference element** (`dyna_jax/elements`:
parent nodes, shape functions, quadrature), which computes nothing about a structure, and its **formulation**
(`dyna_jax/elements/solid.py`, `shell.py`, `beam.py`, `discrete.py`), the energy of a cell of that type under a
kinematic hypothesis. The model (`dyna_jax/model`) declares which formulation the cells of a mesh compute with
`Setup.elements`. Adding a cell type touches both, and the readers and the viewer that must recognise it.

## The reference element

`dj.elements.reference_element(cell_type, order=None)` returns a {py:class}`~dyna_jax.elements.ReferenceElement`: its
parent nodes, its shape functions and their gradients, and its quadrature points and weights.

```python
import numpy as np

import dyna_jax as dj

ref = dj.elements.reference_element("quad8")
# 3 x 3 Gauss points; the weights sum to the area 4 of [-1, 1]^2
print(ref.points.shape, ref.weights.sum())
assert np.isclose(ref.weights.sum(), 4.0)
```

The table of the cell types is `_ELEMENTS` in `dyna_jax/elements/__init__.py`: for each type, its parent nodes (the
`NODES` of its module, `hex8.py`, `tet10.py`...), its family of shape functions (`hypercube_linear`,
`hypercube_serendipity`, `simplex_linear`, `simplex_quadratic` of `reference.py`) and its rule (a number of Gauss
points per direction for a hypercube, or the `POINTS` and `WEIGHTS` of a simplex). A new cell type adds:

1. **Its module** in `dyna_jax/elements/`: the parent nodes in the node order of VTK (and of Abaqus, which matches it;
   the readers permute the others), the quadrature rule if it is a simplex, its edges (`EDGES`) if it is quadratic, and
   a docstring that cites the rule (its degree of exactness, its points, its source).
2. **Its line in `_ELEMENTS`**, and its family of shape functions if none of the four fits.
3. **Its facets** (`exchange/_facets.py`, `elements/surface.py`): the faces of a solid cell or the edges of a planar
   one, for pressures, contact and the viewer.
4. **Its degree** (`model/mesh.py`: `_EDGES`, `_LINEAR`): which linear cell it raises from with `Mesh.with_degree(2)`.
5. **Its formulations**: which formulations of `Setup.elements` accept it (`model/setup.py`), and in `solid.py` (or
   `shell.py`) the geometry, the strain operator and the mass of a cell of that type if the generic isoparametric
   path does not cover it.
6. **Its readers and its viewer**: the element names of each format (`exchange/_abaqus.py`, `_nastran.py`,
   `_ansys.py`, `_unv.py`, `_meshio.py`) and its VTK cell type (`exchange/scene.py`, `view/_staging.py`).

## The tests an element must pass

* **Partition of unity and interpolation**: $\sum_a N_a = 1$, $N_a(\xi_b) = \delta_{ab}$, and the gradients summing to
  zero, at random points.
* **Quadrature**: polynomials up to the degree of the rule integrated exactly; the consistent mass of a cell with
  straight edges exact.
* **Patch tests**: a uniform strain reproduced exactly by an irregular mesh; the rigid-body modes of a free cell (six
  zero eigenvalues in 3D, three in 2D) and no other (no spurious zero-energy mode).
* **Convergence**: the order of the error against a closed form under refinement ({doc}`/verification/verification`).
* **Readers**: a deck of each format that holds the cell read back with its node order.
* **Derivatives**: `jax.grad` of a response with respect to the coordinates (`Structure.with_nodes`) against finite
  differences.

## What not to do

* Do not add a second entry point (a `hex27_element()` beside `reference_element`): a cell type is a key of the one
  table.
* Do not integrate the mass with a rule of the stiffness that underintegrates it (the 14-point rule of tet10 is there
  for that), and do not offer a reduced rule on a cell whose reduced rule has spurious modes without a stabilization
  (hex8 and quad4 refuse `integration="reduced"`).
