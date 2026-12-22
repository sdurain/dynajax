# Springs and masses

The discrete elements: a stiffness between two nodes, or between a node and the ground, and a mass at a node,

$$ f = k\, (u_2 - u_1), \qquad f = m\, \ddot u . $$

They have no material. The theory: [the discrete elements](#th-se-discrete).

| Cell | Nodes | `formulation` | Parameters |
|---|---|---|---|
| `spring`, `bush` | two | `"spring"` | `axial`, along the line of the nodes; `x`, `y`, `z`, along the global axes (N/m) |
| `spring1`, `bush1` | one, tied to the ground | `"spring"` | `x`, `y`, `z` |
| the same | | `"spring"` | `rx`, `ry`, `rz`, about the global axes (N m/rad) |
| `mass` | one | `"point_mass"` | `mass` (kg); `inertia_x`, `inertia_y`, `inertia_z` (kg m²) |

A spring needs one parameter at least. The parameters are zero or more.

```python
import numpy as np

import dyna_jax as dj

mesh = dj.model.Mesh(np.zeros((1, 3)),
                     {"spring1": np.array([[0]]), "mass": np.array([[0]])},
                     element_sets={"SPRING": [0], "MASS": [1]})
setup = dj.model.Setup(mesh)
setup.elements("mount", cells="SPRING", formulation="spring", x=4e4, y=9e4, z=1.6e5)
setup.elements("block", cells="MASS", formulation="point_mass", mass=2.5)
oscillator = setup.build()

dense = dj.analysis.modal_settings(method="dense")
modes = dj.analysis.modal_analysis(oscillator.stiffness(), oscillator.mass(), 2,
                                   settings=dense)
theory = np.sqrt(np.array([4e4, 9e4]) / 2.5) / (2 * np.pi)      # Hz
assert np.allclose(modes.frequencies, theory, rtol=1e-10)
```

`mesh.with_cells("mass", nodes[:, None], element_set="MASS")` adds masses or springs to an existing mesh
({doc}`/mesh/index`).

## Limits

- Linear, without damping of their own, and the rotations of a spring do not depend on its translations.
- The local frame of a bush of a model file is not read.

The keywords are those of `Setup.elements`, in {doc}`index`. The matrices of one cell are functions of
{py:mod}`dyna_jax.elements.discrete`.
