# Planar

A model in the plane $(x, y)$: every cell is a triangle or a quadrilateral in $z = 0$, with two displacements per node.
The formulation says what happens in the third direction. The theory: [the planar models](#th-fe-planar).

::::{div} dj-figures

:::{figure} /_static/reference/quad4.svg
:alt: quad4: 4 nodes, 4 points
:class: dark-light

quad4: 4 nodes, 4 points
:::

:::{figure} /_static/reference/quad8.svg
:alt: quad8: 8 nodes, 9 points
:class: dark-light

quad8: 8 nodes, 9 points
:::

:::{figure} /_static/reference/tri3.svg
:alt: tri3: 3 nodes, 3 points
:class: dark-light

tri3: 3 nodes, 3 points
:::

:::{figure} /_static/reference/tri6.svg
:alt: tri6: 6 nodes, 7 points
:class: dark-light

tri6: 6 nodes, 7 points
:::

::::

The blue numbers are the order of the nodes in the connectivity, the orange points are the integration points.

| `formulation` | Third direction | For | Loads and results |
|---|---|---|---|
| `"plane_stress"` | no stress | a thin plate | of the `thickness` |
| `"plane_strain"` | no strain | a long body | of the `thickness`, 1.0 by default |
| `"axisymmetric"` | the hoop | a body of revolution | of the whole turn |

In axisymmetry $x$ is the radius $r \ge 0$, $y$ is the axis, and the hoop strain is $u_r / r$.

A tube under an internal pressure, against the solution of Lamé:

```python
import numpy as np

import dyna_jax as dj

inner, outer, p = 0.1, 0.2, 1e7                            # m, m, Pa
r = np.linspace(inner, outer, 9)
nodes = np.r_[np.c_[r, 0 * r], np.c_[r, 0 * r + 0.02]]     # one row of cells
i = np.arange(8)
mesh = dj.model.Mesh(nodes, {"quad4": np.c_[i, i + 1, i + 10, i + 9]}).with_degree(2)
mesh = mesh.with_sets(node_sets={
    "bore": mesh.nodes_where(lambda x, y, z: np.isclose(x, inner)),
    "ends": mesh.nodes_where(lambda x, y, z: np.isclose(y, 0) | np.isclose(y, 0.02))})
setup = dj.model.Setup(mesh)
setup.elements("tube", formulation="axisymmetric")
setup.material("steel", E=210e9, nu=0.3)
setup.displacement("long", nodes="ends", y=0.0)            # no axial strain
setup.pressure("inside", facets="bore", p=p)
u = dj.analysis.static_analysis(setup.build()).displacement

ratio = inner**2 / (outer**2 - inner**2)
lame = 1.3 * p * ratio / 210e9 * ((1 - 0.6) * inner + outer**2 / inner)
opening = u[mesh.node_sets["bore"], 0].mean()
print(opening, lame)                                       # m
assert abs(opening / lame - 1) < 1e-3
```

The linear cells are too stiff in bending here too: the cantilever of the page {doc}`solids`, in plane stress, gives
0.71 of the theory with quad4, 0.37 with tri3, and 1.00 with quad8 and tri6.

## Limits

- One thickness enters the stiffness, the mass and the loads of the facets; the springs, the point masses and the forces
  of a planar model are given for this thickness, or for the whole turn in axisymmetry.
- An orthotropic material in axisymmetry needs a frame ({doc}`/materials/orthotropic`).

The keywords are those of `Setup.elements`, in {doc}`index`.
