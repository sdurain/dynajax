# Reduced models

A reduced model replaces the $n$ free degrees of freedom of a structure by $m$ coordinates on a basis,

$$ u = B q, \qquad K_r = B^T K B, \qquad M_r = B^T M B, $$

with $m$ a few hundreds where $n$ may be a million. Its loads and its contacts stay live: they keep their values, and
the static and transient analyses take the reduced model in place of the structure. The theory:
[the projection](#th-rd-projection), [the basis](#th-rd-basis), [the contact](#th-rd-static).

| Step | Function | What it gives |
|---|---|---|
| 1 | {py:func}`~dyna_jax.analysis.modal_analysis` | the modes, `[n, k]` |
| 2 | {py:func}`~dyna_jax.reduction.static_basis` | the [static responses](#th-rd-static-modes) to the loads and to the contact forces |
| 3 | {py:func}`~dyna_jax.reduction.concatenate_basis` | [one basis](#th-rd-concatenation), orthonormal, without its dependent columns |
| 4 | {py:func}`~dyna_jax.reduction.reduce` | the `ReducedModel` (or $B^T A B$ for a matrix, $B^T f$ for a vector) |

Give `static_basis` the names of the contacts, then `"loads"`. With the loads in the basis, the static response of the
reduced model is the exact one; with a contact, its static responses are needed, or the reduced contact is too soft.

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

K, M = beam.stiffness(), beam.mass()
modes = dj.analysis.modal_analysis(K, M, 6, cache="cache/modes.npz")
static = dj.reduction.static_basis(beam, ["loads"], cache="cache/static.npz")
basis = dj.reduction.concatenate_basis([modes.modes, static], orthonormal=K)
reduced = dj.reduction.reduce(basis, beam, keep="tip")
print(basis.shape)                       # (288, 10): 288 unknowns, 10 coordinates
```

`cache=` writes a file, read again by the next run on the same inputs.

## Its analyses

The results of a reduced model are given at the nodes that it keeps: those of `keep=`, of the contacts and of the
loads. `reduced.rows(region)` finds a region among them.

```python
time = jnp.linspace(0.0, 0.05, 201)
rows = reduced.rows("tip")
full = dj.analysis.transient_analysis(beam, None, {"time": time})
small = dj.analysis.transient_analysis(reduced, None, {"time": time})
w = full.displacement[:, mesh.node_sets["tip"], 2].mean(1)
w_reduced = small.displacement[:, rows, 2].mean(1)
assert jnp.abs(w_reduced - w).max() < 1e-2 * jnp.abs(w).max()


def sag(force):
    result = dj.analysis.static_analysis(reduced, {"end.z": force})
    return result.displacement[rows, 2].mean()


assert abs(jax.grad(sag)(-1e3) / (sag(-1e3) / -1e3) - 1) < 1e-10
```

| Live: an analysis may change them | Frozen: reduce again |
|---|---|
| forces, pressures, gravities, imposed displacements, initial velocities | the materials, the sections and thicknesses |
| the friction, gap, penalty and drive of the contacts | the damping |
| the position, normal and angle of a rigid body | the assignment of the materials |

A frozen value given to an analysis is refused with a message.

## Limits

- The basis is computed on the host, without derivative: call these functions outside `jax.jit`, `jax.vmap` and
  `jax.grad`. To differentiate with respect to a material, project a differentiable matrix,
  `reduce(basis, beam.stiffness({"steel.E": E}))`.
- The contacts are in small sliding, on linear facets, with the methods `"penalty"` and `"augmented"`.
- A body held by its contact alone needs a support for `static_basis`; a support pushed by a force (`z_force=`) gives
  its rigid motions as additional columns.
- A modal damping ratio is refused: it is no matrix.

## Signature

:::{dropdown} `static_basis`
```{eval-rst}
.. autofunction:: dyna_jax.reduction.static_basis
   :no-index:
```
:::

:::{dropdown} `concatenate_basis`
```{eval-rst}
.. autofunction:: dyna_jax.reduction.concatenate_basis
   :no-index:
```
:::

:::{dropdown} `reduce`
```{eval-rst}
.. autofunction:: dyna_jax.reduction.reduce
   :no-index:
```
:::

:::{dropdown} `ReducedModel`
```{eval-rst}
.. autoclass:: dyna_jax.reduction.ReducedModel
   :no-index:
   :no-members:
```
:::

:::{dropdown} `StaticBasis`
```{eval-rst}
.. autoclass:: dyna_jax.reduction.StaticBasis
   :no-index:
   :no-members:
```
:::
