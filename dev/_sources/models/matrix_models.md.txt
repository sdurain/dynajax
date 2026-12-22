# Matrix models

A model may be given by its matrices alone, those of another code or of your own, with loads of fixed shapes $f_j$:

$$ M \ddot u + C \dot u + K u = \sum_j s_j f_j . $$

{py:class}`~dyna_jax.model.MatrixModel` is taken by `static_analysis` and `transient_analysis` like a structure.
The theory: [the equation](#th-ti-semidiscrete), [the schemes on your own matrices](#th-ti-reduced).

| Argument | Accepted | Default |
|---|---|---|
| `K`, `M` | `[n, n]` real: `linalg.SparseMatrix`, a SciPy sparse matrix or an array, all sparse or all dense; M symmetric positive definite | |
| `C` | the same | no damping |
| `loads` | `{"<name>": f}`, f `[n]` | no load |

The scale $s_j$ is the named value `"<name>.scale"`, 1 by default. The results are vectors `[n]`.

A chain of twenty masses and springs, held at both ends and pushed on its last mass:

```python
import numpy as np

import dyna_jax as dj

n, k, m = 20, 1e4, 1.0                                   # N/m, kg
K = k * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
chain = dj.model.MatrixModel(K, m * np.eye(n), loads={"push": np.eye(n)[-1]})

static = dj.analysis.static_analysis(chain, {"push.scale": 10.0})
exact = 10.0 / k * np.arange(1, n + 1) / (n + 1)         # linear along the chain
assert np.allclose(static.displacement, exact, rtol=1e-10)

time = np.linspace(0.0, 0.5, 201)                        # the push applied at once
motion = dj.analysis.transient_analysis(chain, {"push.scale": 10.0}, {"time": time})
print(motion.displacement.shape)                         # (201, 20)
```

## Limits

- No contact, no supports: remove the prescribed unknowns from the matrices first.
- The matrices of a harmonic or modal analysis are arguments of their own: `modal_analysis(K, M, n)` takes them
  without a model ({doc}`/analyses/modal`).

## Signature

```{eval-rst}
.. autoclass:: dyna_jax.model.MatrixModel
   :no-index:
   :no-members:
```
