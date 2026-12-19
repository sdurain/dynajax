# How to build and use a reduced model

A reduced model projects the structure on a basis B of a few shapes, u = B q: the modes, plus static shapes that
make the response to the loads exact. Its analyses take it as they take the structure.

**1. The model** (the beam of the examples):

```python
from pathlib import Path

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
setup.damping(stiffness=1e-5)
structure = setup.build()
```

**2. The basis**: the lowest modes, the static response to each load, then one basis orthonormal in K.

```python
K, M = structure.stiffness(), structure.mass()
modes = dj.analysis.modal_analysis(K, M, 6).modes
static = dj.reduction.static_basis(structure, ["loads"])
basis = dj.reduction.concatenate_basis([modes, static], orthonormal=K)
print(basis.shape)                                   # [n_free, 7]
```

**3. Reduce**, keeping the results at the nodes of `keep`:

```python
reduced = dj.reduction.reduce(basis, structure, keep="tip")
print(reduced.n_dofs, "coordinates instead of", structure.dofmap.n_free)
```

**4. Analyse it**: the displacements come at the kept nodes, `reduced.rows("tip")`.

```python
full = dj.analysis.static_analysis(structure).displacement[tip, 2].mean()
small = dj.analysis.static_analysis(reduced).displacement[reduced.rows("tip"), 2]
assert abs(float(small.mean() / full) - 1) < 1e-8     # the load shape is in the basis

t = jnp.linspace(0.0, 0.02, 201)
motion = dj.analysis.transient_analysis(
    reduced, None, {"time": t},
    observe={"tip": lambda r: r.displacement[reduced.rows("tip"), 2].mean()})
print(f"peak deflection {-float(motion.observed['tip'].min()):.3e} m")
```

The loads, the imposed displacements and the contact values stay live in a reduced model (named values); the values
of the materials and the elements are frozen at the reduction. `cache=` keeps the modes and the static shapes in a
file. Everything else: {doc}`/user_guide/reduction`.
