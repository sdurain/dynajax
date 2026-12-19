# How to model contact with friction

A contact is declared between a slave surface (its nodes) and a master (a surface of the mesh, or a rigid plane);
{py:func}`~dyna_jax.analysis.static_analysis` then solves the equilibrium with the contact.

**1. The model**: the beam of the examples lying on a rigid floor, pressed by 10 µm from above.

```python
from pathlib import Path

import jax.numpy as jnp

import dyna_jax as dj

REPOSITORY = Path(dj.__file__).resolve().parents[1]
deck = dj.exchange.read_deck(
    REPOSITORY / "examples" / "geom_basic" / "beam_3d.msh", units="m")
mesh = dj.model.Mesh.from_deck(deck)                  # node sets bottom, top
top = mesh.node_sets["top"]


def pressed(**contact):
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    setup.contact("seat", slave="bottom", master="floor", **contact)
    setup.displacement("press", nodes="top", x=0.0, y=0.0, z=-1e-5)
    return setup.build()
```

**2. Choose the method.** `"penalty"` (the default) lets the bodies penetrate a little; `"augmented"` (augmented
Lagrangian) and `"lagrange"` (multipliers) close the gap.

```python
result = dj.analysis.static_analysis(pressed(method="augmented"))
seat = result.contact["seat"]
force = -float(result.reactions[top, 2].sum())
print(f"force {force:.4e} N, penetration {-float(seat.gap.min()):.1e} m")
assert abs(float(seat.normal.sum()) / force - 1) < 1e-8      # equilibrium
```

**3. Add Coulomb friction** with `friction=`; each pair is then stuck or sliding:

```python
rough = dj.analysis.static_analysis(pressed(method="augmented", friction=0.3))
seat = rough.contact["seat"]
stuck = int((seat.status == dj.model.STUCK).sum())
print(f"{stuck} of {seat.status.size} pairs stuck")
ratio = jnp.linalg.norm(seat.tangential, axis=-1) / seat.normal
assert float(ratio.max()) <= 0.3 * (1 + 1e-8)                # inside the cone
```

`result.contact["seat"]` holds, per pair, the gap, the pressure, the normal and tangential forces, the slip and the
status. A disc that turns under a pad (`drive="rotation"`, `omega=`), large sliding and the derivatives with respect
to the friction: {doc}`/user_guide/contact`.
