# Design of experiments

`dj.doe` draws a design over the named values, evaluates a model at every point in
compiled, vectorized batches, keeps only the outputs you choose (with their derivatives
if asked), and writes or reads the results. It is the batch form of
{doc}`differentiation`: the same model, `jax.vmap` over the points.

## Laws and designs

| Law | Parameters | Meaning |
|---|---|---|
| `dj.doe.Uniform(low, high)` | bounds | uniform on [low, high]; a tuple `(low, high)` is the same |
| `dj.doe.Normal(mean, std)` | mean, standard deviation | normal |
| `dj.doe.LogNormal(mean, std)` | mean and standard deviation **of X itself** | ln X normal with sigma^2 = ln(1 + (std/mean)^2), mu = ln(mean) - sigma^2/2 |

`dj.doe.lhs(space, n_samples, key=0, candidates=1)` is a Latin hypercube of `n_samples`
points over `space`, a dict `{named value: law}`: one stratum per point and per
parameter. The same `key` gives the same design; with `candidates > 1` the maximin one
of several hypercubes is kept. A `Design` holds `samples` (a dict of arrays `[n]`),
`unit` (the points in the unit cube `[n, p]`), `space`, `method` and `settings`; a plain
dict of arrays is a design too (read from a file, for example).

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


mesh = box_mesh(6, 1, 1, 1.0, 0.1, 0.05)
x = mesh.nodes[:, 0]
mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                 "tip": np.flatnonzero(np.isclose(x, 1.0))})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
structure = setup.build()

space = {"steel.E": dj.doe.Normal(210e9, 5e9),
         "steel.rho": dj.doe.LogNormal(7850.0, 50.0),
         "end.z": (-1.1e3, -0.9e3)}                    # bounds: a uniform law
design = dj.doe.lhs(space, 8, key=0)
print(design)
```

## Running a design

```text
dj.doe.run(model, design, outputs=None, gradients=False, batch_size=16, store=None,
           memory_limit=2 * 2**30, metadata=None) -> Results
```

| Argument | Meaning |
|---|---|
| `model` | `model(sample) -> dict`: `sample` maps each parameter to a scalar; traceable by JAX |
| `outputs` | `None` keeps everything; a list of names; or `{stored name: choice}`, a choice being a name, a `Select` or a function of the model's dict |
| `gradients` | also keep the derivative of every real output with respect to every parameter, by `jax.jacfwd` |
| `batch_size` | points per vectorized call |
| `store` | `None` keeps the results in memory; a folder writes them batch by batch (memory-mapped `.npy`), resumable after the last finished batch |
| `memory_limit` | bytes allowed in memory without `store`: the size is known beforehand by `jax.eval_shape`, and `run` raises rather than filling the RAM |
| `metadata` | free JSON provenance, kept in `results.info["metadata"]` |

`dj.doe.Select(name, nodes=None, components=None, reduce=None, *, structure=None)`
keeps part of a nodal field `[..., n_nodes, d]` inside the compiled evaluation: a region
of nodes (with `structure=` to resolve its name) or node numbers, components among
`"xyz"` (or `"rx"`, ...), and `reduce` among `"max_abs"`, `"rms"`, `"norm_max"`. The
fields not selected are never stored nor transferred.

```python
def model(sample):
    static = dj.analysis.static_analysis(structure, sample)
    K, M = structure.stiffness(sample), structure.mass(sample)
    modes = dj.analysis.modal_analysis(K, M, 2)
    return {"displacement": static.displacement, "frequency": modes.frequencies}


tip = dj.doe.Select("displacement", nodes="tip", components="z", reduce="max_abs",
                    structure=structure)
results = dj.doe.run(model, design, gradients=True, batch_size=4,
                     outputs={"tip": tip, "f1": lambda o: o["frequency"][0]})
print({name: value.shape for name, value in results.outputs.items()})

E, rho = design.samples["steel.E"], design.samples["steel.rho"]
w, f1 = results.outputs["tip"], results.outputs["f1"]
dw = results.gradients["tip"]["steel.E"]                    # w is proportional to 1/E
df = results.gradients["f1"]["steel.rho"]                   # f goes as rho^-1/2
assert np.allclose(dw, -w / E, rtol=1e-8)                   # measured 4e-12
assert np.allclose(df, -f1 / (2 * rho), rtol=1e-8)          # measured 7e-16
```

`Results` holds `design` (and `samples`), `outputs` (`[n, ...]` per output),
`gradients` (`gradients[output][parameter]`, or `None`), `selection`, `info` (timings,
batch count, versions, the statuses of Diffrax) and `done` (the points computed).

## Writing and reading

`dj.doe.export(results, path, overwrite=False)` writes a folder (no suffix), an `.npz`,
a `.csv` or a `.json`; `dj.doe.load(path)` reads a folder (memory-mapped) or an `.npz`.

```python
path = dj.doe.export(results, "study", overwrite=True)
again = dj.doe.load(path)
assert np.array_equal(again.outputs["tip"], results.outputs["tip"])
```

:::{admonition} Differentiability
:class: dj-differentiable

`gradients=True` is the forward mode, `jax.jacfwd` of the model: a transient analysis
in the model needs `transient_settings(derivatives="forward")`, and the default reverse
mode is refused before any computation, with the setting to give. Integer outputs
(statuses, counts) are kept without derivative; a point that fails with `throw=False`
gives NaN outputs and NaN derivatives, the other points going on.
:::

## Limits

- `run` compiles the model once per call, with the structure in its closure (the one
  exception to the rule of {doc}`differentiation`): a new call compiles again.
- Each point holds its sparse factorizations in `dj.linalg.STORE` during a batch: keep
  `batch_size` times the factorizations of one point below `STORE.max_count` (64), or
  raise it with `STORE.configure`.
- A store folder is resumed with the same model: the model is not hashed. Another design
  or choice of outputs on that folder raises.
- Values that make the matrices not finite (a NaN modulus) raise for the whole batch.
