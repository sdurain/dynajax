# Solvers

Every analysis solves linear systems $K x = b$, with $K$ sparse. Two families of methods do it: a **factorization**,
$K = L D L^T$ or $L U$, then two triangular solves, or an **iteration**, the conjugate gradient with a preconditioner
$P \approx K^{-1}$. The theory: [the direct solvers](#th-la-backends), [the preconditioners](#th-la-preconditioners).

`preconditioner=` chooses the method, in `static_analysis` and in `transient_settings`:

| `preconditioner` | Method | When |
|---|---|---|
| `"auto"` | `"factorization"` on the CPU, `"jacobi"` on the GPU | the default |
| `"factorization"` | direct, to round-off; [with contact](#th-la-woodbury), while its surface is small, an iteration beyond | most models; many solves with one matrix |
| [`"multigrid"`](#th-la-amg) | conjugate gradient, smoothed-aggregation algebraic multigrid | large models, when the factors do not fit in memory |
| `"jacobi"` | conjugate gradient, with the diagonal | the GPU; matrices that are not too ill-conditioned |

With friction the matrix is not symmetric, and the stabilized biconjugate gradient takes the place of the conjugate
gradient ([both methods](#th-la-krylov)). `tol=` is the relative residual of both.

`backend=` chooses the library of the factorization ([direct solvers](#th-la-backends)):

| `backend` | Library | Runs on | Default |
|---|---|---|---|
| `"superlu"` | SuperLU, in SciPy | the CPU | without MKL, below 1000 unknowns, and for complex matrices |
| `"pardiso"` | Intel MKL PARDISO | the CPU | when MKL is installed |
| `"cudss"` | NVIDIA cuDSS | the GPU | with `"factorization"` on the GPU, when it is installed |

The variable `DYNA_JAX_SOLVER` sets the default of the CPU. {doc}`/installation` installs the last two. The modes have
their own methods ({doc}`/analyses/modal`).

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

direct = dj.analysis.static_analysis(structure).displacement
for name in ("multigrid", "jacobi"):
    other = dj.analysis.static_analysis(structure, preconditioner=name).displacement
    assert jnp.allclose(other, direct, rtol=0, atol=1e-9 * jnp.abs(direct).max())
```

## Writing your own analysis

The matrices of a structure ([their assembly](#th-fe-assembly)) are JAX functions of its [named
values](#named-values), and {py:func}`~dyna_jax.linalg.factorize` solves with them:

```python
K, M, f = structure.stiffness(), structure.mass(), structure.load()
factors = dj.linalg.factorize(K)
u = structure.dofmap.expand(factors.solve(f))              # [n_nodes, 3]
assert jnp.allclose(u, direct, rtol=0, atol=1e-9 * jnp.abs(direct).max())


def compliance(E):
    values = {"steel.E": E}
    load = structure.load(values)
    return load @ dj.linalg.factorize(structure.stiffness(values)).solve(load)


c, slope = jax.value_and_grad(compliance)(210e9)
assert abs(slope * 210e9 / c + 1) < 1e-8                   # the compliance goes as 1/E
```

- A {py:class}`~dyna_jax.linalg.SparseMatrix` ([its storage](#th-la-sparse)) holds its `values` `[nnz]`, traced by
  JAX, on a fixed `pattern`. `K @ x` multiplies, `K + 2.0 * M` combines, `todense()`, `to_scipy()` and `diagonal()`
  convert.
- The derivative of `solve` uses the same factors, transposed. Under `jax.vmap`, each matrix has its own factorization.
- [A singular matrix](#th-la-singular) raises `SingularMatrixError`: most often, a body without supports.

## The store of factors

The factors live outside JAX, in [the store](#th-la-store) `dj.linalg.STORE`: 64 factorizations, 16 GiB in memory and
4 GiB on the card at most. The oldest go first. A derivative that needs factors that are gone raises
`FactorizationEvictedError`: take smaller batches, or raise the limits.

```python
dj.linalg.STORE.configure(max_count=128, max_bytes=32 * 2**30)
dj.linalg.STORE.clear()                                    # frees the memory
```

## Limits

- The conjugate gradient with `"jacobi"` may miss `tol=1e-10` on a slender model, whose matrix is ill-conditioned:
  take the factorization, or raise `tol`.
- `"jacobi"` takes no `backend=`, and no contact by Lagrange multipliers.

## Signature

:::{dropdown} `factorize`
```{eval-rst}
.. autofunction:: dyna_jax.linalg.factorize
   :no-index:
```
:::

:::{dropdown} `Factorization`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.Factorization
   :no-index:
   :no-members:
```
:::

:::{dropdown} `DenseFactorization`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.DenseFactorization
   :no-index:
   :no-members:
```
:::

:::{dropdown} `SparseMatrix`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.SparseMatrix
   :no-index:
   :no-members:
```
:::

:::{dropdown} `SparsePattern`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.SparsePattern
   :no-index:
   :no-members:
```
:::

:::{dropdown} `backend_names`
```{eval-rst}
.. autofunction:: dyna_jax.linalg.backend_names
   :no-index:
```
:::

:::{dropdown} `get_backend`
```{eval-rst}
.. autofunction:: dyna_jax.linalg.get_backend
   :no-index:
```
:::

:::{dropdown} `register_backend`
```{eval-rst}
.. autofunction:: dyna_jax.linalg.register_backend
   :no-index:
```
:::

:::{dropdown} `SuperLU`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.SuperLU
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Pardiso`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.Pardiso
   :no-index:
   :no-members:
```
:::

:::{dropdown} `SingularMatrixError`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.SingularMatrixError
   :no-index:
   :no-members:
```
:::

:::{dropdown} `FactorizationEvictedError`
```{eval-rst}
.. autoclass:: dyna_jax.linalg.FactorizationEvictedError
   :no-index:
   :no-members:
```
:::

:::{dropdown} `Assembler`
```{eval-rst}
.. autoclass:: dyna_jax.assembly.Assembler
   :no-index:
   :no-members:
```
:::

```{toctree}
:hidden:
:maxdepth: 1

devices
```
