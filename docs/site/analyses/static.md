# Static analysis

The equilibrium of a structure under its loads, its supports and its contacts:

$$ K u + f_c(u) = f . $$

{py:func}`~dyna_jax.analysis.static_analysis` solves it by a Newton method with exact tangents, in one step when
nothing is nonlinear. The theory: [the equilibrium](#th-ns-equilibrium), [Newton](#th-ns-newton),
[the load path](#th-ns-path).

| Argument | What it accepts |
|---|---|
| `structure` | a `Structure`, a `ReducedModel` ({doc}`/models/reduced_models`) or a `MatrixModel` ({doc}`/models/matrix_models`) |
| `values` | other [named values](#named-values); those left out keep the value of the declarations |
| `path` | the values that change from one increment to the next, with a leading axis |
| `start` | the state that the first increment starts from: a `StaticResult` or a `TransientState` |

| `StaticResult` field | Content |
|---|---|
| `displacement` | $u$ `[n_nodes, d]`: $d$ = 3, 2 for plane cells, 6 for a model with rotations |
| `reactions` | the forces that the supports apply `[n_nodes, d]`, zero elsewhere |
| `contact` | the gaps, pressures and forces of the contacts ({doc}`/models/contact`), or `None` |
| `iterations` | the number of Newton steps |
| `state` | the slips and the multipliers of the contacts, where the next increment starts |

A cantilever under a force at its end:

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

section = np.array([[0, 0], [0.1, 0], [0.1, 0.05], [0, 0.05]])
nodes = [[x, y, z] for x in np.linspace(0, 1, 9) for y, z in section]
cells = [np.arange(4 * i, 4 * i + 8) for i in range(8)]
mesh = dj.model.Mesh(np.array(nodes), {"hex8": np.array(cells)}).with_degree(2)
mesh = mesh.with_sets(node_sets={
    "root": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0)),
    "tip": mesh.nodes_where(lambda x, y, z: np.isclose(x, 1))})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
setup.damping(stiffness=1e-5)
beam = setup.build()
tip = mesh.node_sets["tip"]

result = dj.analysis.static_analysis(beam)
deflection = -result.displacement[tip, 2].mean()
theory = 1e3 * 1.0**3 / (3 * 210e9 * 0.1 * 0.05**3 / 12)   # F L^3 / 3 E I
print(deflection, theory)                                  # m
assert abs(deflection / theory - 1) < 3e-2                 # 8 quadratic cells: 2.5 %

support = result.reactions[mesh.node_sets["root"], 2].sum()
assert abs(support - 1e3) < 1e-6                           # N, it balances the force
```

`structure.stress_state(result.displacement)` gives the stresses ({doc}`/mesh/results`).

## A load path

A path gives the loads in increments. Each increment starts from the equilibrium of the previous one, and every field
of the result has a leading axis of increments. A path holds what loads the model or moves its contacts: forces,
pressures, accelerations, imposed displacements, positions of rigid bodies, gaps, penalties.

```python
force = jnp.linspace(-250.0, -1e3, 4)
path = dj.analysis.static_analysis(beam, None, {"end.z": force})
w = path.displacement[:, tip, 2].mean(1)
assert jnp.allclose(w / force, w[0] / force[0], rtol=1e-9)   # a linear structure
```

The path matters with friction, whose equilibrium depends on the order of the loads. To go on from the end of a path,
give its last increment as [`start`](#th-ns-start):

```python
last = jax.tree.map(lambda a: a[-1], path._replace(values={}))
unloaded = dj.analysis.static_analysis(beam, None, {"end.z": jnp.zeros(1)}, last)
assert jnp.abs(unloaded.displacement).max() < 1e-12
```

Independent cases are no path: use `jax.vmap` over the values ({doc}`design_of_experiments`).

## Limits

- The supports must hold the structure. A body held by its contact alone raises an error: give it a weak spring, or an
  imposed displacement.
- A value that enters the stiffness (a modulus, a thickness) is refused in a path: give it in `values`.
- With friction, a large increment may need more than 50 Newton steps. Take more increments, or raise `max_steps`
  ([the residual and its tolerance](#th-ns-scales)).
- A second derivative is `jax.jacfwd(jax.grad(f))`; `jax.grad(jax.grad(f))` fails along a path with friction.
- The strains and the displacements are small.

## Signature

:::{dropdown} `static_analysis`
```{eval-rst}
.. autofunction:: dyna_jax.analysis.static_analysis
   :no-index:
```
:::

:::{dropdown} `StaticResult`
```{eval-rst}
.. autoclass:: dyna_jax.analysis.StaticResult
   :no-index:
   :no-members:
```
:::
