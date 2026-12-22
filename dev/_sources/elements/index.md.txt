# Elements

An element is a cell of the mesh and a **formulation**: what the cell computes. The unknown is interpolated from the
nodes, and the integrals are sums over integration points,

$$ u(x) = \sum_a N_a(x)\, u_a, \qquad K_e = \int_{\Omega_e} B^T \mathbb C B\, dV \approx
\sum_q w_q\, |J_q|\, B_q^T \mathbb C B_q . $$

{py:meth}`~dyna_jax.model.Setup.elements` gives a formulation to a region of cells. The theory:
[the interpolation](#th-fe-interpolation), [the element matrices](#th-fe-element-matrices).

| `formulation` | Cells | Parameters | dofs per node | Page |
|---|---|---|---|---|
| `"solid"`, the default of the solid cells | hex8, hex20, tet4, tet10 | none | 3 | {doc}`solids` |
| `"plane_strain"`, `"plane_stress"` | quad4, quad8, tri3, tri6 in $z = 0$ | `thickness` (1.0) | 2 | {doc}`planar` |
| `"axisymmetric"` | the same; $x$ is the radius, $y$ the axis | none | 2 | {doc}`planar` |
| `"shell"` | quad4, quad8, tri3, tri6 in space | `thickness`, `drilling` (0.01) | 6 | {doc}`shells` |
| `"truss"` | bar2, beam2 | `area` | 3 | {doc}`beams_and_trusses` |
| `"beam"` | bar2, beam2 | `area`, `inertia_y`, `inertia_z`, `torsion`, `orientation`, `shear_y`, `shear_z` | 6 | {doc}`beams_and_trusses` |
| `"spring"` | spring, bush, spring1, bush1 | `axial`, `x`, `y`, `z`, `rx`, `ry`, `rz` | 3 or 6 | {doc}`springs_and_masses` |
| `"point_mass"` | mass | `mass`, `inertia_x`, `inertia_y`, `inertia_z` | 3 or 6 | {doc}`springs_and_masses` |

Only the solid cells can do without a declaration. Each parameter is a number or one value per cell, and a
[named value](#named-values), `"<name>.<parameter>"`.

```python
import numpy as np

import dyna_jax as dj

x, y = np.meshgrid([0.0, 0.5, 1.0, 1.5], [0.0, 0.4])
mesh = dj.model.Mesh(np.c_[x.ravel(), y.ravel()],
                     {"quad4": np.array([[i, i + 1, i + 5, i + 4] for i in range(3)])})
setup = dj.model.Setup(mesh)
setup.elements("sheet", formulation="plane_stress", thickness=0.01)
setup.material("steel", E=210e9, nu=0.3)
setup.displacement("held", nodes=[0, 4], x=0.0, y=0.0)
structure = setup.build()
assert float(structure.values["sheet.thickness"]) == 0.01
```

## Integration

| Cell | `"full"` (default) | `"reduced"` | `"bbar"` |
|---|---|---|---|
| hex8 | 2 × 2 × 2 | | 2 × 2 × 2, mean dilatation |
| hex20 | 3 × 3 × 3 | 2 × 2 × 2 | |
| tet4, tet10 | 4 points, 14 points | | |
| quad4 | 2 × 2 | | |
| quad8 | 3 × 3 | 2 × 2 | |
| tri3, tri6 | 3 points, 7 points | | |

`integration=` changes the stiffness, the internal forces and the stresses at the points. The mass and the gravity keep
the full rule. The shells have a rule of their own, and the beams, trusses, springs and masses need none.

## Degrees of freedom

- A solid node has three displacements `x`, `y`, `z`; a node of a planar model has `x` and `y`.
- The shells, the beams, a spring with `rx`, `ry` or `rz`, a point mass with an inertia and the reference node of a
  rigid `connection` also have three small rotations `rx`, `ry`, `rz` ([how they are used](#th-se-dofs)), in radians
  about the global axes. The results of the model then have six components per node.
- The rotations are components like the others for `displacement`, `force` (a moment) and `initial_velocity`. One given
  to a node that has none is refused.

`structure.dofmap` holds the numbering, a `DofMap`: the free dofs, once the [prescribed ones](#th-fe-dirichlet) are
out. `dj.elements.reference_element("hex20")` gives the shape functions and the integration points of a cell, a
`ReferenceElement`, to compute your own integrals.

## Limits

- Small strains and small rotations. No wedge, no pyramid, no quadratic beam.
- The formulation and the integration are fixed when the structure is built.

## Signature

:::{dropdown} `Setup.elements`
```{eval-rst}
.. automethod:: dyna_jax.model.Setup.elements
   :no-index:
```
:::

:::{dropdown} `DofMap`
```{eval-rst}
.. autoclass:: dyna_jax.assembly.DofMap
   :no-index:
   :no-members:
```
:::

:::{dropdown} `ReferenceElement`
```{eval-rst}
.. autoclass:: dyna_jax.elements.ReferenceElement
   :no-index:
   :no-members:
```
:::

:::{dropdown} `reference_element`
```{eval-rst}
.. autofunction:: dyna_jax.elements.reference_element
   :no-index:
```
:::

```{toctree}
:hidden:
:maxdepth: 1

solids
planar
shells
beams_and_trusses
springs_and_masses
```
