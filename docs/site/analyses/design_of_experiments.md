# Design of experiments

The same analysis, at many points of its parameters. For a few dozen points, `jax.vmap` is enough: one compiled program
computes the whole batch.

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


def deflection(values):
    return -dj.analysis.static_analysis(beam, values).displacement[tip, 2].mean()


E = jnp.linspace(190e9, 220e9, 8)
batch = jax.vmap(deflection)({"steel.E": E})                                # [8]
together = jax.vmap(deflection)({"steel.E": E, "end.z": -100.0 * jnp.arange(1, 9)})
slopes = jax.vmap(jax.grad(deflection))({"steel.E": E})["steel.E"]          # [8]
assert jnp.allclose(slopes, -batch / E, rtol=1e-8)          # the deflection goes as 1/E
```

`dj.doe` does it for larger studies: it draws the points, computes them by batches, keeps the outputs that are asked,
and writes them to the disk as it goes. The theory: [the sampling](#th-ip-doe).

| Step | Function | What it gives |
|---|---|---|
| 1 | {py:func}`~dyna_jax.doe.lhs` | a `Design`: the points of a Latin hypercube, one per stratum of each parameter |
| 2 | {py:func}`~dyna_jax.doe.run` | the `Results`: the outputs at every point, and their derivatives |
| 3 | {py:func}`~dyna_jax.doe.export`, {py:func}`~dyna_jax.doe.load` | a folder, or a `.npz`, `.csv` or `.json` file; `load` reads the first two |

## The points

A space is a dictionary, one law per named value:

| Law | Meaning |
|---|---|
| `(low, high)` or `dj.doe.Uniform(low, high)` | uniform |
| `dj.doe.Normal(mean, std)` | normal |
| `dj.doe.LogNormal(mean, std)` | log-normal, with the mean and the standard deviation of the value itself |

```python
space = {"steel.E": dj.doe.Normal(210e9, 5e9),
         "steel.rho": dj.doe.LogNormal(7850.0, 50.0),
         "end.z": (-1.1e3, -0.9e3)}
design = dj.doe.lhs(space, 8, key=0)               # the same key, the same points
print(design.samples["steel.E"])                           # [8]
```

A dictionary of arrays `[n]` is a design too.

## The calculation

`run` calls `model(sample)`, where `sample` holds one number per parameter and the model returns a dictionary of arrays.

```python
def model(sample):
    static = dj.analysis.static_analysis(beam, sample)
    modes = dj.analysis.modal_analysis(beam.stiffness(sample), beam.mass(sample), 2)
    return {"displacement": static.displacement, "frequency": modes.frequencies}


sag = dj.doe.Select("displacement", nodes="tip", components="z", reduce="max_abs",
                    structure=beam)
results = dj.doe.run(model, design, gradients=True, batch_size=4,
                     outputs={"sag": sag, "f1": lambda out: out["frequency"][0]})

f1, rho = results.outputs["f1"], design.samples["steel.rho"]
slope = results.gradients["f1"]["steel.rho"]               # f1 goes as rho^(-1/2)
assert np.allclose(slope, -f1 / (2 * rho), rtol=1e-8)
```

| `outputs` | What is kept |
|---|---|
| `None` (default) | everything that the model returns |
| `["displacement"]` | the quantities of these names |
| `{"name": choice}` | a choice is a name, a function of the dictionary of the model, or a `Select` |

`Select` keeps a part of a nodal field: a region, some components, and as `reduce` the largest absolute value
(`"max_abs"`), the root mean square (`"rms"`) or the largest norm of a node (`"norm_max"`). What is not selected is
neither stored nor copied from the GPU.

`store="folder"` writes each batch when it is done, and the same call later goes on after the last one. Without it,
`run` computes the size of the results first, and refuses what exceeds `memory_limit` (2 GiB).

```python
path = dj.doe.export(results, "study.npz", overwrite=True)
again = dj.doe.load(path)
assert np.array_equal(again.outputs["sag"], results.outputs["sag"])
```

## Limits

- `gradients=True` is the forward mode: a transient analysis needs `transient_settings(derivatives="forward")`.
- Each point of a batch keeps its factorizations. Keep `batch_size` times those of one point below 64, or raise
  `dj.linalg.STORE.configure(max_count=...)`.
- An interrupted study resumes from its folder, with the same design and the same outputs; a change of the model is not
  seen.
- A value that makes a matrix not finite, as a modulus that is not a number, stops the whole batch. A transient that
  fails with `throw=False` gives results that are not numbers at its point, and the others go on.

## Signature

:::{dropdown} `lhs`
```{eval-rst}
.. autofunction:: dyna_jax.doe.lhs
   :no-index:
```
:::

:::{dropdown} `Uniform`
```{eval-rst}
.. autoclass:: dyna_jax.doe.Uniform
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Normal`
```{eval-rst}
.. autoclass:: dyna_jax.doe.Normal
   :no-index:
   :no-members:
```
:::

:::{dropdown} `LogNormal`
```{eval-rst}
.. autoclass:: dyna_jax.doe.LogNormal
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Design`
```{eval-rst}
.. autoclass:: dyna_jax.doe.Design
   :no-index:
   :no-members:
```
:::

:::{dropdown} `run`
```{eval-rst}
.. autofunction:: dyna_jax.doe.run
   :no-index:
```
:::

:::{dropdown} `Select`
```{eval-rst}
.. autoclass:: dyna_jax.doe.Select
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Results`
```{eval-rst}
.. autoclass:: dyna_jax.doe.Results
   :no-index:
   :no-members:
```
:::

:::{dropdown} `export`
```{eval-rst}
.. autofunction:: dyna_jax.doe.export
   :no-index:
```
:::

:::{dropdown} `load`
```{eval-rst}
.. autofunction:: dyna_jax.doe.load
   :no-index:
```
:::
