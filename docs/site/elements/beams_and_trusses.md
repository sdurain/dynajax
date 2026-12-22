# Beams and trusses

A slender body, meshed by its axis: two nodes per cell, and a section given by its numbers. A truss carries its axial
force $N = E A\, u'$ alone. A beam also bends, twists and shears:

$$ M_y = E I_y\, \theta_y', \qquad M_z = E I_z\, \theta_z', \qquad T = G J\, \theta_x', \qquad
V = k G A\, \gamma . $$

The theory: [the truss](#th-se-truss), [the beam](#th-se-beam).

::::{div} dj-figures

:::{figure} /_static/reference/beam2.svg
:alt: beam2 and bar2: the local axes of a beam
:class: dark-light

beam2 and bar2: the local axes of a beam
:::

::::

| Parameter | Meaning | Truss | Beam |
|---|---|---|---|
| `area` | $A$ | required | required |
| `inertia_y` | $I_y = \int z^2 dA$, bending in the local plane $(x, z)$ | | required |
| `inertia_z` | $I_z = \int y^2 dA$, bending in the local plane $(x, y)$ | | required |
| `torsion` | $J$, the torsion constant of Saint-Venant | | required |
| `orientation` | a vector `[3]` in global components, towards the local axis $y$ | | required |
| `shear_y`, `shear_z` | the shear factors $k$, 5/6 for a rectangle | | none: rigid in shear |

The local $x$ goes from the first node to the second; the local $y$ is the part of `orientation` that is normal to it.

```python
import numpy as np

import dyna_jax as dj

x = np.linspace(0.0, 2.0, 5)
i = np.arange(4)
mesh = dj.model.Mesh(np.c_[x, 0 * x, 0 * x], {"beam2": np.c_[i, i + 1]},
                     node_sets={"root": [0], "tip": [4]})
b, h = 0.05, 0.1                                           # the section, h along z
setup = dj.model.Setup(mesh)
setup.elements("arm", formulation="beam", area=b * h, inertia_y=b * h**3 / 12,
               inertia_z=h * b**3 / 12, torsion=2.86e-6, orientation=(0.0, 1.0, 0.0))
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
setup.force("load", nodes="tip", z=-1e3)
beam = setup.build()

u = dj.analysis.static_analysis(beam).displacement         # [n_nodes, 6]
theory = -1e3 * 2.0**3 / (3 * 210e9 * b * h**3 / 12)
assert abs(u[4, 2] / theory - 1) < 1e-9                    # exact at the nodes

forces = beam.stress_state(u).resultants[0]                # [cells, 2 ends, 6]
print(forces[0, 0])                                        # N, V2, V3, T, M2, M3
```

In statics, under forces at the nodes, the beam is exact whatever the number of cells. The modes need a finer mesh.

## Limits

- Isotropic material, constant section in a cell, models in space only.
- The sections and orientations of a model file are not read: declare them.
- The central differences take no beam.

The keywords are those of `Setup.elements`, in {doc}`index`. The matrices of one cell are functions of
{py:mod}`dyna_jax.elements.beam`.
