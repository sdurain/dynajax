# How to compute and check a gradient

Every number of a model is a {term}`named value`; an analysis is a function of them, and `jax.grad` differentiates
it.

**1. Build the model** (here the beam of the repository's examples):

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

**2. Write the quantity as a function of the values** you differentiate, and take `jax.grad`:

```python
def deflection(E, F):
    values = {"steel.E": E, "load.z": F}
    result = dj.analysis.static_analysis(structure, values)
    return -result.displacement[tip, 2].mean()


dE, dF = jax.grad(deflection, argnums=(0, 1))(210e9, -1e3)
print(f"d deflection / dE = {dE:.3e} m/Pa, d deflection / dF = {dF:.3e} m/N")
```

**3. Check it** against central finite differences. The step trades truncation against round-off: about 1e-4 of
the value here (1e-3 and 1e-6 give a gap of 1e-6; 1e-4 gives 4e-9).

```python
E, h = 210e9, 210e9 * 1e-4
fd = (deflection(E + h, -1e3) - deflection(E - h, -1e3)) / (2 * h)
print(f"relative gap to finite differences: {abs(dE / fd - 1):.1e}")
assert abs(dE / fd - 1) < 1e-6                          # measured 4e-9
```

**4. Forward mode** gives a directional derivative in one pass, the same number:

```python
_, tangent = jax.jvp(lambda E: deflection(E, -1e3), (210e9,), (1.0,))
assert jnp.allclose(tangent, dE, rtol=1e-10)
```

A value can be a field, one number per cell (`jnp.full(structure.n_cells, 210e9)`): the gradient is then one
number per cell. What is differentiable, and how: {doc}`/user_guide/differentiation`.
