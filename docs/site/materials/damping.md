# Damping

The damping matrix is a combination of the mass and of the stiffness (Rayleigh), for the whole structure and for each
material:

$$ C = \alpha M + \beta K + \sum_m \left( \alpha_m M_m + \beta_m K_m \right), \qquad
\zeta(\omega) = \frac{\alpha}{2 \omega} + \frac{\beta \omega}{2}, $$

with $M_m$ and $K_m$ the matrices of the cells of the material $m$, and $\zeta$ the damping ratio of a mode of circular
frequency $\omega$ under $\alpha$ and $\beta$ alone. The theory: [the damping](#th-fe-damping).

| Declaration | Named value | Symbol | Unit |
|---|---|---|---|
| `setup.damping(mass=...)` | `"damping.mass"` | $\alpha$ | 1/s |
| `setup.damping(stiffness=...)` | `"damping.stiffness"` | $\beta$ | s |
| `setup.damping(ratio=...)` | `"damping.ratio"` | $\zeta$, the same for every mode | none |
| `setup.material(..., damping_mass=...)` | `"<material>.damping_mass"` | $\alpha_m$ | 1/s |
| `setup.material(..., damping_stiffness=...)` | `"<material>.damping_stiffness"` | $\beta_m$ | s |

Two frequencies $\omega_1$ and $\omega_2$ with the same ratio $\zeta$ give
$\alpha = 2 \zeta \omega_1 \omega_2 / (\omega_1 + \omega_2)$ and $\beta = 2 \zeta / (\omega_1 + \omega_2)$:

```python
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

ratio, w1, w2 = 0.02, 2 * np.pi * 50.0, 2 * np.pi * 500.0      # 2 % at 50 and 500 Hz

section = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.1
nodes = [[x, y, z] for x in (0.0, 0.1, 0.2) for y, z in section]
cells = np.array([np.arange(8), np.arange(4, 12)])
mesh = dj.model.Mesh(np.array(nodes), {"hex8": cells},
                     node_sets={"root": np.arange(4)})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0, damping_stiffness=2e-6)
setup.damping(mass=2 * ratio * w1 * w2 / (w1 + w2), stiffness=2 * ratio / (w1 + w2))
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
structure = setup.build()

K, M, C = (matrix.todense() for matrix in (
    structure.stiffness(), structure.mass(), structure.damping()))
alpha, beta = structure.values["damping.mass"], structure.values["damping.stiffness"]
assert jnp.allclose(C, alpha * M + (beta + 2e-6) * K, rtol=1e-10)
```

Which analysis takes it:

| Analysis | `mass`, `stiffness`, by material | `ratio` |
|---|---|---|
| static | not used | not used |
| modes | as `C=structure.damping()`, for complex modes | not in this matrix |
| harmonic, transient, `linearize`, reduced model | yes | refused |
| on modes: `harmonic_settings(method="modal")`, `transient_settings(modes=n)` | yes | yes |

## Limits

- The coefficients are zero or more. A component damped otherwise needs its own material.
- The cells of beams, trusses and shells share one damping with the rest of the model: a damping by material is refused
  when they would differ.
- A structure without any damping gives `structure.damping()` equal to `None`.

## Signature

```{eval-rst}
.. automethod:: dyna_jax.model.Setup.damping
   :no-index:
```

The keywords of a material are in {doc}`index`.
