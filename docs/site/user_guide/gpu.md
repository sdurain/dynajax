# CPU or GPU

DynaJAX runs on the CPU and on an NVIDIA GPU with the same code and the same results to
the tolerance of the solvers. There is no `device=` keyword: the device of a computation
is JAX's. Installing JAX with CUDA, and the optional cuDSS solver, is described in
{doc}`/getting_started/installation`.

## The rule

1. **The device of a computation is JAX's**: that of its first committed input array
   (`jax.device_put`), else `jax.default_device`, else the default backend
   (`JAX_PLATFORMS`).
2. **`"auto"` takes the best path of that device.** Where the GPU has no path of its own
   (a host callback: SuperLU, PARDISO, ARPACK, the large-sliding search), the
   computation runs anyway through the host, with the same result, and **one WARNING**
   says what crosses between the GPU and the host and what to take instead.
3. **An explicit choice is honoured**: `preconditioner="factorization"` on the GPU runs
   by cuDSS on the card when it is installed, else on the host, without a WARNING.
4. **The INFO message of every analysis ends with its device**: `..., on cpu`,
   `..., on gpu, the factorization on the host`.
5. **Refusals stay**: an unknown choice, `backend=` with Jacobi, Jacobi with Lagrange
   multipliers, a platform other than the CPU and the GPU.

## Where each computation runs

With the default `"auto"` choices:

| Computation | CPU (`"auto"`) | GPU (`"auto"`) |
|---|---|---|
| `static_analysis`, the step of the implicit transient | sparse factorization on the host: PARDISO with MKL, SuperLU without it or below 1000 dofs | Jacobi CG on the device; `preconditioner="factorization"`: cuDSS on the device when installed, else the CPU factorization on the host |
| their linear solves with contact (all methods but `"lagrange"`) | exact Woodbury solve on the contact dofs, K^-1 by the factorization | BiCGStab (CG without friction) with block Jacobi, the contact dofs inverted exactly, on the device |
| `preconditioner="multigrid"` | hierarchy built on the host, V-cycles in JAX | the same, cycles on the GPU |
| contact `method="lagrange"` | bordered system factorized on the host | the same on the host, WARNING (take `"augmented"`, or `backend="cudss"`) |
| contact `sliding="large"` | k-d tree search on the host | the same on the host, WARNING |
| `modal_analysis` of sparse matrices | Lanczos, ARPACK on the host | LOBPCG with Jacobi on the device; `method="lanczos"`: ARPACK on the host |
| `modal_analysis`, `method="dense"` | LAPACK in JAX | the same, on the device |
| complex modes, sparse | Arnoldi, ARPACK on the host | dense state form on the device up to 3000 free dofs, Arnoldi on the host above (WARNING) |
| central differences, Diffrax solvers, assembly, stresses, the projection `reduction.reduce(basis, K)`, `doe.run` | JAX | JAX, on the device |

```python
import jax
import numpy as np

import dyna_jax as dj

nodes = np.zeros((1, 3))
mesh = dj.model.Mesh(nodes, {"spring1": np.array([[0]]), "mass": np.array([[0]])},
                     element_sets={"SPRING": [0], "MASS": [1]}, node_sets={"n": [0]})
setup = dj.model.Setup(mesh)
setup.elements("mount", cells="SPRING", formulation="spring", x=1e4, y=1e4, z=1e4)
setup.elements("block", cells="MASS", formulation="point_mass", mass=1.0)
setup.force("push", nodes="n", z=10.0)
structure = setup.build()

dj.log("normal")                                   # the device ends each message
with jax.default_device(jax.devices("cpu")[0]):   # here the CPU; "gpu" on a card
    result = dj.analysis.static_analysis(structure)
dj.log("off")
assert abs(float(result.displacement[0, 2]) - 1e-3) < 1e-15    # F / k, exact
```

## Running a model on the GPU

Build the model and its reduced basis on the host, then commit the operators and the
values to the card once.

```text
import os
os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")   # the GPU first, the CPU for callbacks
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # a shared card
import jax
import dyna_jax as dj

cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
jax.config.update("jax_default_device", cpu)        # build on the host
structure = setup.build()
reduced = dj.reduction.reduce(basis, structure)
on_gpu, values = jax.device_put((reduced, values), gpu)   # once
with jax.default_device(gpu):                       # arrays made inside the analyses
    pressed = dj.analysis.static_analysis(on_gpu, values)
    motion = dj.analysis.transient_analysis(on_gpu, values, {"time": t}, pressed)
```

- **Both placements matter.** `jax.device_put` commits the arrays; `jax.default_device`
  places what the analyses create and decides the paths of DynaJAX under your own
  `jax.jit`. With `default_device` alone the operators are copied to the card at every
  call; with neither, everything runs on the CPU (13 to 35 times slower on the reduced
  pin-disc friction bench of the author's PhD thesis, measured on 3 December 2026 on a
  V100S).
- **`JAX_PLATFORMS=cuda` alone** keeps the GPU paths, but every host callback (SuperLU,
  PARDISO, ARPACK, the dense mode report, the multigrid setup, the large-sliding
  search) raises at once with a message: set `JAX_PLATFORMS=cuda,cpu`.
- **`result.ok` and `result.message`** say whether each case succeeded (one per case
  under `jax.vmap`).

## Solvers of the GPU

- **cuDSS** (`backend="cudss"`) is the sparse direct solver of the card; its factors stay
  on the card, 4 GiB by default (`dj.linalg.STORE.configure(max_device_bytes=...)`).
- **LOBPCG** (`modal_settings(method="lobpcg")`) computes the lowest modes in JAX, with a
  Jacobi preconditioner; its iterations grow as about 1/h, slow on thin shells.
- **Multigrid** (`preconditioner="multigrid"`) is built on the host once per analysis or
  step size, its cycles on the device.
- A conjugate gradient that stalls at the round-off of its iterate stops there.

## Memory

On a shared machine set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing JAX: the
card's memory is then taken as needed. JAX keeps what it allocated in its pool until
the process ends: `del` and `jax.clear_caches()` give memory back to JAX, not to the
card (measured on 3 December 2026 on a V100S: 2364 MiB held after deleting an array
of 2 GiB). `XLA_PYTHON_CLIENT_ALLOCATOR=platform` frees each array when it is deleted,
each step slower (1.08 to 1.23 times, measured the same day);
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` caps the pool instead.

:::{admonition} Differentiability
:class: dj-differentiable

Derivatives run on the device of the forward computation, with the same rules
({doc}`differentiation`). With the Jacobi CG of the GPU the solves are converged to
`tol` only: a finite-difference check there carries tol / step, so check gradients with
the factorization (cuDSS) or on the CPU.
:::

## Limits

- Arrays committed to two devices in one computation raise JAX's error.
- The host paths (Lagrange multipliers, large sliding, ARPACK, complex modes above
  their dense limit) cross between the GPU and the host at every call.
- No multi-GPU distribution of one model.
