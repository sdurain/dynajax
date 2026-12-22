# Orthotropic

Three directions of its own, as a ply of fibres, wood or a rolled sheet. Nine parameters, in the axes of the material:

$$ \varepsilon_{xx} = \frac{\sigma_{xx}}{E_x} - \frac{\nu_{xy}}{E_x} \sigma_{yy} - \frac{\nu_{xz}}{E_x} \sigma_{zz},
\qquad \gamma_{xy} = \frac{\sigma_{xy}}{G_{xy}}, $$

and the same for the other directions. The theory: [the orthotropic law](#th-cl-orthotropic).

| Keywords | Meaning | Unit |
|---|---|---|
| `Ex`, `Ey`, `Ez` | moduli along the three axes | Pa |
| `nu_xy`, `nu_yz`, `nu_xz` | `nu_ij`: the contraction along $j$ under a stress along $i$, over the extension along $i$ | none |
| `G_xy`, `G_yz`, `G_xz` | shear moduli, for the angles $\gamma_{ij} = 2 \varepsilon_{ij}$ | Pa |

- A table that gives the other ratio, the contraction along $i$ under a stress along $j$, converts by
  $\nu_{ij} = \nu_{ji} E_i / E_j$.
- The parameters must give a positive energy to every strain; others are refused.

## The axes of the material

They are the global axes, unless the assignment names a frame, declared by
{py:meth}`~dyna_jax.model.Setup.frame`:

| Frame | Axes of the material |
|---|---|
| `setup.frame("f", axes=[[...], [...], [...]])` | the three rows, in global components: the same everywhere, or one set per node |
| `setup.frame("f", shape="cylindrical", origin=..., axis=...)` | radial, hoop, and along the axis, at each point |

The same block pulled along $x$, its fibres along $x$ and then along $y$:

```python
import numpy as np

import dyna_jax as dj

corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
mesh = dj.model.Mesh(corners, {"hex8": np.arange(8)[None]}, node_sets={
    "x0": [0, 3, 4, 7], "y0": [0, 1, 4, 5], "z0": [0, 1, 2, 3], "x1": [1, 2, 5, 6]},
    element_sets={"PLY": [0]})


def pulled(frame=None):
    setup = dj.model.Setup(mesh)
    setup.material("ply", law="orthotropic_elastic", Ex=140e9, Ey=10e9, Ez=10e9,
                   nu_xy=0.3, nu_yz=0.4, nu_xz=0.3, G_xy=5e9, G_yz=3.6e9, G_xz=5e9)
    setup.frame("along_y", axes=[[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    setup.assign("ply", cells="PLY", frame=frame)
    setup.displacement("sx", nodes="x0", x=0.0)
    setup.displacement("sy", nodes="y0", y=0.0)
    setup.displacement("sz", nodes="z0", z=0.0)
    setup.pressure("pull", facets="x1", p=-1e8)
    return dj.analysis.static_analysis(setup.build()).displacement[6]


assert np.allclose(pulled()[:2], [1e8 / 140e9, -0.3e8 / 140e9], rtol=1e-9)
assert np.allclose(pulled("along_y")[:2], [1e8 / 10e9, -0.3e8 / 140e9], rtol=1e-9)
```

`structure.stress_state(u, frame="material")` gives the stresses in these axes ({doc}`/mesh/results`).

## Limits

- Refused on shells, beams and trusses, and in axisymmetry without a frame.
- The parameters are differentiable; the axes are fixed when the structure is built.

The signature is that of `Setup.material`, in {doc}`index`.
