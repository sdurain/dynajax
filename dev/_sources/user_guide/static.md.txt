# Static analysis

{py:func}`~dyna_jax.analysis.static_analysis` finds the equilibrium of a structure under
its loads: in one increment, along a load path, or with contact. The theory is in
{doc}`/theory/nonlinear_solvers`.

```text
static_analysis(structure, values=None, path=None, start=None, *, tol=1e-10,
                max_steps=50, preconditioner="auto", backend=None,
                contact_tol=1e-4) -> StaticResult
```

| Argument | Default | Meaning |
|---|---|---|
| `structure` | | a `Structure`, a `ReducedModel` ({doc}`reduction`) or a `MatrixModel` ({doc}`assembly_and_solvers`) |
| `values` | `None` | named values, optional and partial ({doc}`index`) |
| `path` | `None` | a load path: named values whose leading axis is that of the increments; positional |
| `start` | `None` | a previous `StaticResult` or a `TransientState`: the equilibrium starts from its state; positional |
| `tol` | `1e-10` | relative tolerance of the Newton residual |
| `max_steps` | `50` | Newton steps per increment |
| `preconditioner` | `"auto"` | `"auto"`, `"factorization"`, `"jacobi"`, `"multigrid"` ({doc}`assembly_and_solvers`) |
| `backend` | `None` | the sparse direct solver: `"pardiso"`, `"superlu"`, `"cudss"` |
| `contact_tol` | `1e-4` | tolerance of the augmented Lagrangian, times the facet size ({doc}`contact`) |

The solver is a Newton method with exact tangents (automatic differentiation); a linear
model converges in one or two steps. With friction or large sliding the tangent is not
symmetric and the Newton is damped, its linear solves by BiCGStab. A failure raises:
the returned results are `ok`.

| `StaticResult` field | Shape (one increment) | Meaning |
|---|---|---|
| `displacement` | `[n_nodes, d]` | displacements, d = 2, 3, or 6 with rotations |
| `reactions` | `[n_nodes, d]` | forces on the prescribed dofs, zero elsewhere |
| `contact` | `ContactState` or `None` | the contact pairs ({doc}`contact`) |
| `state` | | the history carried to the next increment (friction, multipliers) |
| `iterations` | `[]` | Newton steps |
| `values`, `path` | | the values and the path used, checked, in float64 |
| `ok`, `message` | | success and its text |

Along a path every field takes a leading axis of increments.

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


cube = box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
faces = {f"{a}0": np.flatnonzero(np.isclose(cube.nodes[:, i], 0.0))
         for i, a in enumerate("xyz")}
faces["x1"] = np.flatnonzero(np.isclose(cube.nodes[:, 0], 1.0))
cube = cube.with_sets(node_sets=faces)


def unit_cube(law=None, **parameters):
    """A unit cube on three symmetry planes: a uniform uniaxial stress."""
    setup = dj.model.Setup(cube)
    setup.material("m", law=law, **parameters)
    setup.displacement("sx", nodes="x0", x=0.0)
    setup.displacement("sy", nodes="y0", y=0.0)
    setup.displacement("sz", nodes="z0", z=0.0)
    return setup
```

## Load paths

A path is a dictionary of named values with a leading axis of increments. Each increment
starts from the equilibrium of the previous one, the first from rest, in a `lax.scan`
that carries the displacements and the history. A path holds the values that load the
model or move its contacts (forces, pressures, gravities, imposed displacements, rigid
positions, gaps, penalties). Values that enter K (E, nu, thickness) are refused in a
path: give them in `values` and sweep them with `jax.vmap`.

The cube pulled by an imposed displacement in ten increments carries the uniaxial
stress sigma = E eps at each of them, the stress being uniform:

```python
setup = unit_cube(E=210e3, nu=0.3)
setup.displacement("pull", nodes="x1", x=0.0)
bar = setup.build()

strain = jnp.linspace(0.0005, 0.005, 10)                 # 10 increments
history = dj.analysis.static_analysis(bar, None, {"pull.x": strain})
stress = history.reactions[:, faces["x1"], 0].sum(-1)    # area 1
E = 210e3
print(history.displacement.shape, history.iterations)
error = float(jnp.abs(stress / (E * strain) - 1).max())
print(f"largest error on the path {error:.1e}")
assert error < 1e-9                                      # measured 2e-16
```

## Starting from a state

`start` (the fourth positional argument) continues from a previous result: its
displacements and its contact and friction history. A path in two parts equals the path
in one piece. Here the cube is unloaded from the end of the path above:

```python
end = jax.tree.map(lambda a: a[-1], history)             # the last increment
unload = dj.analysis.static_analysis(bar, None, {"pull.x": jnp.array([0.004])}, end)
unloaded = float(unload.reactions[0, faces["x1"], 0].sum())
print(f"{unloaded:.6f} MPa after unloading by 0.001")
assert abs(unloaded - (float(stress[-1]) - E * 0.001)) < 1e-9 * E   # elastic slope
```

A `TransientState` (the state of a transient analysis at one instant) is a start too.
The equilibrium depends on the history only (the friction); the values are those given
now, and a WARNING names those of the start that are not given again.

## Stresses

`structure.stress_state(u)` gives the stresses and strains at the nodes (averaged from
the points), at the integration points, and the resultants of beams and shells;
`dj.elements.materials.von_mises` and `principal` reduce them. See
{doc}`postprocessing`.

## Linearizing about an equilibrium

{py:func}`~dyna_jax.analysis.linearize` returns the `LinearizedSystem` of a static
equilibrium (`stiffness`, `mass`, `damping`, `symmetric`): the tangent of the contact
and of the friction at that equilibrium, for the modes and the complex eigenvalues of a
pressed or sliding contact ({doc}`dynamics`, {doc}`contact`).

```text
linearize(structure, start, values=None, *, lumped=False, slip_damping=False,
          friction=True, basis=None)
```

`friction=False` drops the friction of the sliding pairs from the tangent (same statuses,
same equilibrium): a symmetric system, the nominal problem of the homotopy of the complex
modes ({doc}`dynamics`). `basis=` (motions of the free dofs, `[n_free, m]`) projects the
tangent on them: the matrices are then dense, `[m, m]`.

Off contact it is the model itself (K_T = K): the modes of a linearized structure
without contact are those of K and M.

:::{admonition} Differentiability
:class: dj-differentiable

`static_analysis` is differentiable in reverse and forward mode with respect to every
named value and the path, by the implicit function theorem at the converged equilibrium
(one transposed solve per gradient). `jax.vmap` takes `in_axes=(None, 0)` for values,
`(None, 0, None)` with a shared path. Along a path the reverse mode keeps the carry of
each increment and solves it again (`jax.checkpoint`). Second derivatives: use
`jax.jacfwd(jax.grad(f))`; `jax.grad(jax.grad(f))` fails along a path with friction.
The derivative accuracy is limited by `tol` ({doc}`differentiation`).
:::

## Limits

- A body must be held by its prescribed dofs, not by the contact alone: K must be
  invertible. A reduced model with constraint modes is the way around it ({doc}`reduction`).
- With friction a hard increment may need more than 50 Newton steps: raise `max_steps`
  or take more increments.
