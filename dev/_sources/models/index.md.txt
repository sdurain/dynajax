# Models

A model is declared on a mesh, once. Every analysis is then a function of the numbers of the declarations. The theory:
[the equations and their notations](#th-notation), [the assembly](#th-fe-assembly).

| Step | Object | What it holds |
|---|---|---|
| 1 | {py:class}`~dyna_jax.model.Mesh` | the nodes, the cells, the named sets ({doc}`/mesh/index`) |
| 2 | {py:class}`~dyna_jax.model.Setup` | the declarations, one call per line; no computation |
| 3 | {py:class}`~dyna_jax.model.Structure` | the model that `setup.build()` has checked and numbered, with its values |
| 4 | a result | what an analysis of the structure returns ({doc}`/analyses/index`) |

```python
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj

section = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
nodes = [[x, y, z] for x in np.linspace(0, 1, 9) for y, z in section]
cells = [np.arange(4 * i, 4 * i + 8) for i in range(8)]
mesh = dj.model.Mesh(np.array(nodes), {"hex8": np.array(cells)}, node_sets={
    "root": np.arange(4), "tip": np.arange(32, 36)})

setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
structure = setup.build()
```

## The declarations

| Subject | Methods of `Setup` | Page |
|---|---|---|
| what a cell computes | `elements` | {doc}`/elements/index` |
| materials | `material`, `assign` | {doc}`/materials/index` |
| damping | `damping` | {doc}`/materials/damping` |
| supports and loads | `displacement`, `force`, `pressure`, `gravity`, `spin`, `initial_velocity`, `frame` | {doc}`supports_and_loads` |
| relations between dofs | `constraint`, `connection`, `bond` | {doc}`supports_and_loads` |
| contact | `contact`, `rigid` | {doc}`contact` |

The order of the calls is free, but for two rules: a material comes before its `assign`, and the shells, the beams and
the other formulations before the supports and the loads. `setup.copy()` gives an independent variant.
`setup.to_mapping()` writes the declarations as plain data, for a JSON file, and `Setup.from_mapping(data, mesh)`
reads them back.

`build` checks the whole model, and its messages name the declaration to correct. The structure keeps its own copy:
what is declared afterwards changes nothing in it.

(named-values)=
## Named values

Each number of a declaration is a **named value**, `"<declaration>.<keyword>"`. The structure holds them all, and an
analysis takes others in their place:

```python
print(sorted(structure.values))        # ['clamp.x', ..., 'end.z', 'steel.E', ...]

reference = dj.analysis.static_analysis(structure)
softer = dj.analysis.static_analysis(structure, {"steel.E": 105e9})
ratio = softer.displacement[32, 2] / reference.displacement[32, 2]
assert abs(ratio - 2) < 1e-9                                    # half the modulus
```

- The dictionary is partial: the values that it leaves out are the declared ones. `None` takes them all.
- A value is a number, or a **field**: one number per cell `[n_cells]` for a modulus, a density, a thickness or a
  pressure, one per node `[n_nodes]` for a force, an imposed displacement or an initial gap.
- Changing a value never builds the model again, and `jax.grad`, `jax.jvp` and `jax.vmap` take the values.

Everything else is **static**: the regions, the prescribed components, the formulation, the law, the pairs of a
contact. Changing it means building again.

```python
soft_tip = jnp.where(jnp.arange(8) < 4, 210e9, 105e9)           # one modulus per cell
dj.analysis.static_analysis(structure, {"steel.E": soft_tip})

moduli = jnp.array([190e9, 210e9, 230e9])                       # a batch of models
batch = jax.vmap(dj.analysis.static_analysis, in_axes=(None, 0))(
    structure, {"steel.E": moduli})
print(batch.displacement.shape)                                 # (3, 36, 3)
```

Pass the structure as an argument of a transformed function, as here, and build it outside.

## The structure

It gives what the analyses compute with. Each method takes the same partial `values`:

| Method or property | What it gives |
|---|---|
| `stiffness(values)`, `mass(values, lumped=False)`, `damping(values)` | the matrices of the free dofs ([assembly](#th-fe-assembly), [mass](#th-fe-mass)), as `linalg.SparseMatrix` ({doc}`/solvers/index`) |
| `gyroscopic(values)` | the Coriolis matrix of the cells that {doc}`spin <supports_and_loads>` ([rotating frame](#th-fe-spin)) |
| `load(values)` | the load vector `[n_free]`, imposed displacements included |
| `stress_state(u, values)` | stresses and strains ({doc}`/mesh/results`) |
| `contact_state(u, values)` | the state of the contacts ({doc}`contact`) |
| `strain_energy(u, values)` | the strain energy |
| `with_nodes(nodes)` | the same structure on moved nodes, for the derivatives with respect to the shape ({doc}`/differentiability`) |
| `dofmap` | the numbering of the dofs: `dofmap.expand(q)` puts a vector of the free dofs on the nodes |
| `mesh`, `values`, `n_cells`, `cell_volume` | the mesh, the declared values, the number of cells and their volumes |

(messages)=
## Messages

The library writes nothing until `dj.log` is called:

```python
dj.log()                                # a few lines per operation
dj.analysis.static_analysis(structure)
dj.log("off")
```

| Level | What is written |
|---|---|
| `"quiet"` | warnings and errors |
| `"normal"` (default) | the model, the contact, the analysis and its iterations, the device |
| `"detailed"` | also the factorizations and their cost, and what was not read in a file |
| `"off"` | nothing |

`every=10` writes a line every ten increments or time steps, `show=` chooses its columns, and `file=` writes the lines
to a file too. Only the logger `dyna_jax` of `logging` changes, not those of JAX or of your program.

## Limits

- The mesh is checked when the setup is created: a cell type without an element, or a linear cell that shares an edge
  with a quadratic one, is refused.
- Planar cells in z = 0 alone make a planar model, with two components per node; any other mesh makes a model in space.

## Signature

```{eval-rst}
.. autoclass:: dyna_jax.model.Setup
   :no-index:
   :no-members:

.. automethod:: dyna_jax.model.Setup.build
   :no-index:

.. automethod:: dyna_jax.model.Setup.copy
   :no-index:

.. autoclass:: dyna_jax.model.Structure
   :no-index:
   :no-members:

.. autofunction:: dyna_jax.log
```

```{toctree}
:hidden:
:maxdepth: 1

supports_and_loads
contact
reduced_models
matrix_models
```
