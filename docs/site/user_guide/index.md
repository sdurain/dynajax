# User guide

The user guide is the reference of DynaJAX by topic. It assumes the
{doc}`quickstart </getting_started/first_steps/plot_01_quickstart>`: you have built a
model and run one analysis. Each page gives the concepts of its topic, every
declaration and keyword with its meaning and default, short examples that run, what is
static and what is a differentiable value, and the limits. The equations are in the
{doc}`theory </theory/index>`, the full signatures in the {doc}`API reference </api/index>`
and complete studies in the {doc}`examples </examples/index>`.

```{toctree}
:maxdepth: 1

mesh
elements
materials
boundary_conditions
assembly_and_solvers
static
dynamics
contact
differentiation
reduction
design_of_experiments
gpu
postprocessing
files
```

## The workflow

Every model goes through the same five objects:

| Step | Object | What it holds | Made by |
|---|---|---|---|
| 1 | {py:class}`~dyna_jax.model.Mesh` | nodes, cells by type, named sets | NumPy arrays, or a file ({doc}`files`) |
| 2 | {py:class}`~dyna_jax.model.Setup` | the declarations: elements, materials, supports, loads, contacts | one call per line |
| 3 | `setup.build()` | the checks of the whole model, the numbering, the sparse pattern | once, on the host |
| 4 | {py:class}`~dyna_jax.model.Structure` | the compiled model and its named values | `build()` |
| 5 | an analysis | a result: displacements, modes, a history | {doc}`static`, {doc}`dynamics` |

The setup is plain Python and does no computation. The build does the host work once:
it checks the model, numbers the degrees of freedom and pairs the contacts. The
structure is a JAX pytree, so it can be passed to `jax.jit` and `jax.vmap` and through a
derivative. The analyses are functions of the structure and of the values.

The example below is the cantilever of the quickstart. The rest of this page uses it.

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


mesh = box_mesh(8, 1, 1, 1.0, 0.1, 0.1).with_degree(2)
root = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
tip = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 1.0))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})

setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
structure = setup.build()
print(structure)
```

## Named values

Every number given to a declaration is a **named value** `"<declaration>.<keyword>"`:
the modulus `E` of the material `steel` is `"steel.E"` and the force `z` of the
declaration `end` is `"end.z"`. The structure keeps them all in `structure.values`, a
flat dictionary.

```python
print(sorted(structure.values))
```

Every analysis takes `values=`, a dictionary of the same keys, and in it:

- **values are optional**: `None` takes the declared ones;
- **values are partial**: a dictionary that gives `"steel.E"` alone keeps every other
  declared value;
- a value is a number, or a **field**: one value per cell `[n_cells]` for the
  quantities of the cells (moduli, densities, thicknesses), one per node `[n_nodes]` for
  those of the nodes (forces, imposed displacements, contact gaps).

```python
reference = dj.analysis.static_analysis(structure)
soft = jnp.full(structure.n_cells, 105e9)            # one modulus per cell
softer = dj.analysis.static_analysis(structure, {"steel.E": soft})
ratio = softer.displacement[tip, 2].mean() / reference.displacement[tip, 2].mean()
print(f"deflection ratio at E / 2: {ratio:.12f}")
assert abs(ratio - 2.0) < 1e-9          # linear in 1 / E; measured error below 1e-12
```

A value is data, not structure: changing it never rebuilds the model, and `jax.grad`,
`jax.jvp` and `jax.vmap` take it. The rest of a declaration (its regions, the
components it prescribes, the formulation, the law, the contact pairs, the shapes of
the values) is **static**: it is fixed at the build, and changing it means declaring
again and building again. {doc}`differentiation` gives the full list.

```python
moduli = jnp.array([190e9, 210e9, 230e9])
sweep = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))(
    structure, {"steel.E": moduli})
print(sweep.displacement.shape)                     # [3, n_nodes, 3]
```

:::{admonition} Differentiability
:class: dj-differentiable

Pass the structure as an argument and the values as the variable:
`jax.vmap(analysis, in_axes=(None, 0))`, `jax.grad(lambda v: f(structure, v))`.
Never build the structure inside a transformed function.
{doc}`differentiation` is the reference of what each analysis supports.
:::

## Messages

DynaJAX writes nothing until `dj.log` is called. It sets the logger `dyna_jax` only
(the root logger and the messages of JAX are left alone), and a second call replaces
the first.

| `level` | What is written |
|---|---|
| `"quiet"` | warnings and errors only |
| `"normal"` (default) | a few lines per operation: the model, the contact, the analysis, its end |
| `"detailed"` | also the sparse factorizations and their cost, the backward errors of the modes, the keywords (cards) of a file that are not read |
| `"off"` | the state before the first call |

`file=` also appends the lines to a file, `console=False` writes to the file alone,
and `stream=` sets where the console lines go (`sys.stderr` by default).

```python
dj.log("normal")
dj.analysis.static_analysis(structure)
dj.log("off")
```

Every analysis ends its message with the device it ran on (`on cpu`, `on gpu`): see
{doc}`gpu`.

## Where each topic is

| Topic | Page |
|---|---|
| Meshes, sets, regions, product tree | {doc}`mesh` |
| Element formulations, integration, shells, beams, springs | {doc}`elements` |
| Material laws, assignments, damping | {doc}`materials` |
| Supports, loads, relations, connections, frames | {doc}`boundary_conditions` |
| Matrices, factorizations, preconditioners, matrix models | {doc}`assembly_and_solvers` |
| Static equilibrium, load paths, starts from a state | {doc}`static` |
| Modes, transient and harmonic analyses, complex modes | {doc}`dynamics` |
| Contact and friction | {doc}`contact` |
| Gradients, batches, what is differentiable | {doc}`differentiation` |
| Reduced models | {doc}`reduction` |
| Design of experiments | {doc}`design_of_experiments` |
| CPU or GPU | {doc}`gpu` |
| Stresses, the viewer, scene files | {doc}`postprocessing` |
| Model files and saved setups | {doc}`files` |
