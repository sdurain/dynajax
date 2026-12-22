# Isotropic

The same behaviour in every direction, with two parameters:

$$ \sigma = \lambda\, \mathrm{tr}(\varepsilon)\, I + 2 \mu\, \varepsilon, \qquad
\lambda = \frac{E \nu}{(1 + \nu)(1 - 2\nu)}, \quad \mu = \frac{E}{2 (1 + \nu)} . $$

The theory: [the isotropic law](#th-cl-isotropic), [the plane stress](#th-cl-plane-stress).

| Keyword | Meaning | Unit | Valid, not checked |
|---|---|---|---|
| `E` | Young's modulus | Pa | $E > 0$ |
| `nu` | Poisson's ratio | none | $-1 < \nu < 1/2$ |

A cube pulled by 100 MPa along $x$ lengthens by $\sigma / E$ and narrows by $\nu \sigma / E$:

```python
import numpy as np

import dyna_jax as dj

corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
mesh = dj.model.Mesh(corners, {"hex8": np.arange(8)[None]}, node_sets={
    "x0": [0, 3, 4, 7], "y0": [0, 1, 4, 5], "z0": [0, 1, 2, 3], "x1": [1, 2, 5, 6]})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3)
setup.displacement("sx", nodes="x0", x=0.0)                # three planes of symmetry
setup.displacement("sy", nodes="y0", y=0.0)
setup.displacement("sz", nodes="z0", z=0.0)
setup.pressure("pull", facets="x1", p=-1e8)
u = dj.analysis.static_analysis(setup.build()).displacement
assert np.allclose(u[6], np.array([1.0, -0.3, -0.3]) * 1e8 / 210e9, rtol=1e-9)
```

## Limits

- Near $\nu = 1/2$ the volume hardly changes, and the hex8 becomes too stiff: take `integration="bbar"` or quadratic
  cells ({doc}`/elements/solids`).

The signature is that of `Setup.material`, in {doc}`index`.
