# How to run on a GPU

DynaJAX runs where JAX puts the arrays: there is no device keyword. Install the CUDA plugin of the installed JAX
(`pip install "jax[cuda12]==<the version of jax>"`) and check what JAX sees:

```python
import jax

print(jax.default_backend(), jax.devices())
```

**The recipe**: build the model on the host, then commit the operators and the values to the card once, and run the
analyses under the GPU as default device.

```text
import os
os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")    # the GPU first, the CPU for the host steps
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # a card shared with others
import jax
import dyna_jax as dj

cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
jax.config.update("jax_default_device", cpu)          # build on the host
structure = setup.build()
reduced = dj.reduction.reduce(basis, structure)       # a reduced model, built on the host
on_gpu, values = jax.device_put((reduced, values), gpu)   # once
with jax.default_device(gpu):                         # what the analyses create
    pressed = dj.analysis.static_analysis(on_gpu, values)
    motion = dj.analysis.transient_analysis(on_gpu, values, {"time": t}, pressed)
```

- **Both placements matter.** `jax.device_put` moves the arrays once; `jax.default_device` places what the analyses
  create. With only the second, the operators are copied to the card at every call; with neither, everything runs on
  the CPU.
- **Keep the CPU in `JAX_PLATFORMS`** (`"cuda,cpu"`): the sparse direct solvers and the eigensolver ARPACK run on the
  host. With `"cuda"` alone they stop with a message.
- **Large models**: reduce them first ({doc}`reduced_model`); the reduced analyses run on the card in dense algebra.

Where each computation runs, the solvers of the GPU and its memory: {doc}`/user_guide/gpu`.
