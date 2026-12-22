# CPU and GPU

The same code runs on the CPU and on an NVIDIA card, with the same results to the tolerance of the solvers. The device
is that of JAX, not a keyword: the device of the arrays that `jax.device_put` has placed, or else `jax.default_device`,
or else the first of `JAX_PLATFORMS`. {doc}`/installation` installs JAX for the GPU.

| Computation | On the CPU | On the GPU |
|---|---|---|
| assembly, stresses, explicit transients, Diffrax, projections, `doe.run` | JAX | JAX, on the card |
| static, implicit transient | factorization | conjugate gradient with `"jacobi"`, on the card |
| the same, `preconditioner="factorization"` | PARDISO or SuperLU | cuDSS on the card; without it, the library of the CPU |
| the same, `preconditioner="multigrid"` | levels built by SciPy, cycles in JAX | the same, the cycles on the card |
| contact by penalty or augmented Lagrangian | factorization, exact on the contact dofs | iterations, exact on the contact dofs, on the card |
| contact by Lagrange multipliers, large sliding | on the CPU | partly on the CPU, with a warning |
| harmonic, each frequency | complex factorization by SuperLU | dense, on the card, up to 6000 unknowns; SuperLU on the CPU above |
| real modes | Lanczos | LOBPCG, on the card |
| complex modes | Arnoldi | dense, on the card, up to 3000 unknowns; Arnoldi on the CPU above, with a warning |

`"auto"` takes the best method of the device. Where a method exists on the CPU only, the calculation still runs: the
data go to the CPU and come back, the result is the same, and one warning says what to take instead. A method that you
name is used as it is. With `dj.log()`, the message of each analysis ends with its device.

```python
import jax
import numpy as np

import dyna_jax as dj

mesh = dj.model.Mesh(np.zeros((1, 3)),
                     {"spring1": np.array([[0]]), "mass": np.array([[0]])},
                     element_sets={"SPRING": [0], "MASS": [1]}, node_sets={"n": [0]})
setup = dj.model.Setup(mesh)
setup.elements("mount", cells="SPRING", formulation="spring", x=1e4, y=1e4, z=1e4)
setup.elements("block", cells="MASS", formulation="point_mass", mass=1.0)
setup.force("push", nodes="n", z=10.0)
structure = setup.build()

dj.log()
with jax.default_device(jax.devices("cpu")[0]):            # or jax.devices("gpu")[0]
    result = dj.analysis.static_analysis(structure)
dj.log("off")
assert np.isclose(result.displacement[0, 2], 1e-3)         # F / k
```

## A model on the GPU

Build the model on the CPU, then place it on the card once, with its values:

```text
import os
os.environ["JAX_PLATFORMS"] = "cuda,cpu"                   # before JAX is imported
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
import dyna_jax as dj

cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
with jax.default_device(cpu):
    structure = setup.build()
structure, values = jax.device_put((structure, values), gpu)
with jax.default_device(gpu):
    motion = dj.analysis.transient_analysis(structure, values, {"time": time})
```

- Both lines matter: `device_put` places the arrays, `default_device` those that the analyses create. With the second
  alone, the matrices are copied to the card at each call.
- `JAX_PLATFORMS=cuda` without `cpu` forbids every method of the CPU, and these then raise an error.

## Memory

By default JAX takes most of the card when it starts. `XLA_PYTHON_CLIENT_PREALLOCATE=false` makes it take what it needs,
and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` sets a limit. It keeps what it has taken until the end of the program:
deleting an array gives its memory back to JAX, not to the other users of the card. With
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` it does give it back, and each step is a little slower.

The factors of cuDSS have their own limit, `max_device_bytes` of [the store](index.md#the-store-of-factors).

## Limits

- One model runs on one card.
- The arrays of one calculation are on one device; JAX raises an error otherwise.
- On the GPU the conjugate gradient stops at `tol`. To compare a gradient with finite differences, use the
  factorization, or the CPU.
- LOBPCG is slow on thin shells: `modal_settings(method="lanczos")` runs on the CPU.

What each device gives in time: {doc}`/performance`.
