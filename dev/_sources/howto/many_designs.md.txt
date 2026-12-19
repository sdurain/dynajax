# How to evaluate many designs at once

`jax.vmap` maps an analysis over a batch of values: one compiled program for the whole batch, the matrices of the
model shared.

```python
from pathlib import Path

import jax
import jax.numpy as jnp

import dyna_jax as dj

REPOSITORY = Path(dj.__file__).resolve().parents[1]
deck = dj.exchange.read_deck(
    REPOSITORY / "examples" / "geom_basic" / "beam_3d.msh", units="m")
mesh = dj.model.Mesh.from_deck(deck)
tip = mesh.node_sets["tip"]
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)
structure = setup.build()
```

**A batch of one value**: map over the values, not over the structure (`in_axes=(None, 0)`):

```python
moduli = jnp.linspace(150e9, 300e9, 16)
results = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))(
    structure, {"steel.E": moduli})
deflections = -results.displacement[:, tip, 2].mean(axis=-1)
print(deflections.shape)                                     # [16]
assert jnp.allclose(deflections * moduli, deflections[0] * moduli[0], rtol=1e-8)
```

**Several values varied together**: give each a batch of the same length.

```python
key = jax.random.PRNGKey(0)
E = 210e9 * (1 + 0.1 * jax.random.normal(key, (64,)))
F = -1e3 * (1 + 0.2 * jax.random.uniform(key, (64,)))
batch = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))(
    structure, {"steel.E": E, "load.z": F})
print(f"mean deflection {-batch.displacement[:, tip, 2].mean():.3e} m")
```

**Gradients of a batch**: compose `jax.vmap` and `jax.grad`.

```python
def deflection(E):
    return -dj.analysis.static_analysis(
        structure, {"steel.E": E}).displacement[tip, 2].mean()


sensitivities = jax.vmap(jax.grad(deflection))(moduli)       # one per design
```

For a design of experiments with a sampling plan, outputs kept on disk and a bounded memory, use
{doc}`/user_guide/design_of_experiments` (`dj.doe`).
