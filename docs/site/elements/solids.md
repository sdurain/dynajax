# Solids

The cells of a body in space, with three displacements per node. They need no declaration, unless for another
integration. The theory: [the interpolation](#th-fe-interpolation), [the quadrature](#th-fe-quadrature),
[the matrices of a cell](#th-fe-element-matrices), [B-bar](#th-fe-bbar).

::::{div} dj-figures

:::{figure} /_static/reference/hex8.svg
:alt: hex8: 8 nodes, 8 points
:class: dark-light

hex8: 8 nodes, 8 points
:::

:::{figure} /_static/reference/hex20.svg
:alt: hex20: 20 nodes, 27 points
:class: dark-light

hex20: 20 nodes, 27 points
:::

:::{figure} /_static/reference/tet4.svg
:alt: tet4: 4 nodes, 4 points
:class: dark-light

tet4: 4 nodes, 4 points
:::

:::{figure} /_static/reference/tet10.svg
:alt: tet10: 10 nodes, 14 points
:class: dark-light

tet10: 10 nodes, 14 points
:::

::::

The blue numbers are the order of the nodes in the connectivity, the orange points are the integration points.
`Mesh.with_degree(2)` makes hex20 cells of hex8 ones, and tet10 of tet4.

## Which cell

The linear cells are too stiff in bending, and the deflection of a cantilever of ten cells in length and 2 × 2 in
section shows it. It is divided here by that of the theory of beams, for $\nu$ = 0.3 and for $\nu$ = 0.499, a nearly
incompressible material:

| Cell | Nodes | $\nu$ = 0.3 | $\nu$ = 0.499 |
|---|---|---|---|
| tet4 | 99 | 0.35 | 0.03 |
| hex8 | 99 | 0.70 | 0.26 |
| hex8, `integration="bbar"` | 99 | 0.77 | 0.76 |
| tet10 | 525 | 0.99 | 0.89 |
| hex20 | 321 | 0.99 | 0.92 |
| hex20, [`integration="reduced"`](#th-fe-reduced) | 321 | 1.00 | 0.96 |

- Take **quadratic cells** for bending: hex20, or tet10 where the shape asks for tetrahedra.
- Take **`"bbar"`** for a hex8 of a nearly incompressible material. It does not cure the bending.
- `linearize` about a contact and the central differences need the linear cells.

```python
import numpy as np

import dyna_jax as dj

grid = np.linspace(0, 0.1, 3)
nodes = [[x, y, z] for x in np.linspace(0, 1, 11) for y in grid for z in grid]
first = np.array([9 * i + 3 * j + k for i in range(10) for j in (0, 1) for k in (0, 1)])
cells = first[:, None] + np.array([0, 9, 12, 3, 1, 10, 13, 4])
linear = dj.model.Mesh(np.array(nodes), {"hex8": cells})


def deflection(mesh, integration):
    mesh = mesh.with_sets(node_sets={
        "root": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0)),
        "tip": mesh.nodes_where(lambda x, y, z: np.isclose(x, 1))})
    setup = dj.model.Setup(mesh)
    setup.elements("bar", integration=integration)
    setup.material("steel", E=210e9, nu=0.3)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    setup.force("end", nodes="tip", z=-1e3, total=True)
    u = dj.analysis.static_analysis(setup.build()).displacement
    return -u[mesh.node_sets["tip"], 2].mean()


theory = 1e3 / (3 * 210e9 * 0.1**4 / 12)                   # F L^3 / 3 E I
hex8 = deflection(linear, "full") / theory
hex20 = deflection(linear.with_degree(2), "reduced") / theory
print(hex8, hex20)                                         # 0.695 0.997
assert hex8 < 0.75 and abs(hex20 - 1) < 0.01
```

## Limits

- `"reduced"` leaves motions without energy in a hex20 alone, or in a column of them one cell across; the build gives a
  warning. Take two cells across, or the full rule.
- Near $\nu = 1/2$ the matrices are ill-conditioned, and a static analysis may ask for a larger `tol`, as `1e-8` for the
  table above.

The keywords are those of `Setup.elements`, in {doc}`index`. The matrices of one cell are functions of
{py:mod}`dyna_jax.elements.solid`.
