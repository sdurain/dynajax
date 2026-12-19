# Reduced models

A reduced model replaces the n free dofs of a structure by the m coordinates q of a
basis B, u = B q (plus the liftings of the imposed displacements). With modes, static
modes of the loads and static modes of the contact, a few hundred coordinates reproduce
a model of millions of dofs, and the static and transient analyses of the reduced model
keep its contacts and loads live: they remain differentiable values. The theory is in
{doc}`/theory/reduction`.

## The chain

| Step | Function | What it gives |
|---|---|---|
| 1 | `modal_analysis(K, M, n, cache=)` | the free-interface modes Phi `[n_free, n]` ({doc}`dynamics`) |
| 2 | {py:func}`~dyna_jax.reduction.static_basis` `(structure, what, values=None, *, cache=None, backend=None)` | static modes: K^-1 G^T per contact pair direction, K^-1 F per load value |
| 3 | {py:func}`~dyna_jax.reduction.concatenate_basis` `(blocks, *, orthonormal, tol=1e-12)` | a basis B with B^T A B = I (A = K, M, or `None`), dependent directions dropped |
| 4 | {py:func}`~dyna_jax.reduction.reduce` `(basis, A, values=None, *, keep=None)` | a matrix B^T A B, a load B^T f, or a `ReducedModel` of a structure |

`static_basis(structure, what)` takes a list of contact names and `"loads"` (in that
order, `"loads"` last): one column per direction of each pair, one per load value
(forces, pressures, gravities, imposed displacements, right-hand sides of relations).
With the load modes in the basis the reduced static response equals the full one. A
body held only by a support driven by a force and the contact gets constraint modes
(a fixed-interface basis of Craig and Bampton {footcite}`craig1968`), appended last.

`reduce(basis, structure, keep=region)` keeps the rows of B at the nodes of `keep` (and
at the contact and loaded nodes): the results of the reduced analyses are given there,
and `reduced.rows(region)` gives their positions.

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


mesh = box_mesh(8, 1, 1, 1.0, 0.1, 0.05).with_degree(2)
x = mesh.nodes[:, 0]
tip = np.flatnonzero(np.isclose(x, 1.0))
mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                 "tip": tip})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
setup.damping(stiffness=1e-5)
structure = setup.build()

K, M = structure.stiffness(), structure.mass()
modal = dj.analysis.modal_analysis(K, M, 6, cache="cache/modes.npz")
static = dj.reduction.static_basis(structure, ["loads"], cache="cache/static.npz")
basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
reduced = dj.reduction.reduce(basis, structure, keep="tip")
print(static.shape, basis.shape)
print(reduced)
```

## Analyses of a reduced model

`static_analysis` and `transient_analysis` take a `ReducedModel` as they take a
structure ({doc}`static`, {doc}`dynamics`); `linearize` too. Their displacements are
given at the kept nodes, `[n_kept, d]`.

```python
full = dj.analysis.static_analysis(structure)
small = dj.analysis.static_analysis(reduced)
w_full = full.displacement[tip, 2].mean()
w_small = small.displacement[reduced.rows("tip"), 2].mean()
error = float(w_small / w_full - 1)
print(f"static: {error:.1e} with {reduced.n_dofs} coordinates")
assert abs(error) < 1e-8                  # load modes in the basis; measured 1e-10

t = jnp.linspace(0.0, 0.05, 201)
on_full = dj.analysis.transient_analysis(
    structure, None, {"time": t},
    observe={"tip": lambda r: r.displacement[tip, 2].mean()})
on_basis = dj.analysis.transient_analysis(
    reduced, None, {"time": t},
    observe={"tip": lambda r: r.displacement[reduced.rows("tip"), 2].mean()})
gap = jnp.abs(on_basis.observed["tip"] - on_full.observed["tip"]).max()
gap = float(gap / jnp.abs(on_full.observed["tip"]).max())
print(f"transient: {gap:.1e} of the peak")
assert gap < 1e-2                         # 6 modes + 4 load modes; measured 3e-4
```

| Live in a reduced model (named values) | Frozen at the reduction |
|---|---|
| loads, imposed displacements, initial velocities | the values of materials (E, nu, rho...) |
| friction, gap, penalty, drive of the contacts | the values of elements (thickness, sections) |
| rigid positions, normals, angles | the damping values, the assignments |

A frozen value given to an analysis of the reduced model is refused with a message:
reduce again at that value (`dj.reduction.FROZEN` lists the kinds).

```python
gradient = jax.grad(lambda F: dj.analysis.static_analysis(
    reduced, {"end.z": F}).displacement[reduced.rows("tip"), 2].mean())(-1e3)
assert abs(float(gradient) / (float(w_small) / -1e3) - 1) < 1e-10   # linear: 2e-16
```

## Caches

`cache=` (a path) on `modal_analysis` and `static_basis` writes their result in a `.npz`
file keyed by a hash of their inputs (the matrices, the settings, the solver and the
source of the solvers): a second run with the same inputs reads the file, another input
computes again. The files are caches, not a saved format.

:::{admonition} Differentiability
:class: dj-differentiable

The analyses of a `ReducedModel` are differentiable (`jax.grad`, `jax.jvp`, second
order) and batched (`jax.vmap`) in the live values. The basis is built on the host:
`static_basis`, `concatenate_basis`, `reduce(basis, structure)` and `cache=` raise under
`jax.jit`, `jax.vmap` or `jax.grad`. The projection of a matrix, `reduce(basis, K)`, is
plain JAX: to differentiate a reduced model in E, project differentiable matrices,
`jax.jacfwd(lambda E: dj.reduction.reduce(basis, structure.stiffness({"steel.E": E})))`
(K_r is affine in E).
:::

## Limits

- No derivative through the basis; a new frozen value needs a new reduction.
- Contacts of a reduced model: small sliding on linear facets, `"penalty"` or
  `"augmented"`; `static_basis` refuses large sliding, `"lagrange"` and a GPU backend.
- The modal damping ratio is refused by `reduce` (it is no matrix).

```{footbibliography}
```
