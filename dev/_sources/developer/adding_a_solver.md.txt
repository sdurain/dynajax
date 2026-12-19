# Adding a solver

The sparse direct solvers of DynaJAX are *backends* (`dyna_jax/linalg/backends.py`): SciPy's SuperLU, which ships
with the library; Intel MKL PARDISO, registered when MKL is installed and then the default of the CPU from 1000 rows
on; NVIDIA cuDSS on the GPU, registered when its library file is found. Another solver (MUMPS, a GPU solver, a solver
of your own) plugs in by {py:func}`~dyna_jax.linalg.register_backend`, and every analysis can then take it by name:
`dj.linalg.factorize(K, backend="<name>")`, `static_analysis(..., backend="<name>")`.

## The protocol of a backend of the host

A backend has a `name`, and a `factorize(csc)` that takes a SciPy CSC matrix and returns a factorization object with:

```text
solve(b, trans)   b [n] or [n, k]; trans "N" (A x = b) or "T" (A^T x = b, never the conjugate); never writes b
nbytes            the approximate memory held by the factors
```

and optionally `dtypes` (the types of the values it factorizes, `("float64",)` without the attribute) and `where`
(`"host"` without the attribute; `"device"` for a backend that keeps its factors on the GPU and gives JAX functions
instead: see the module docstring of `backends.py` and the cuDSS backend).

## A complete example: a dense LU

The backend below factorizes with LAPACK through SciPy. It is useless for large models, but it shows that nothing
else is needed: the factorization is called on the host by a JAX callback, and the solve is a
`jax.lax.custom_linear_solve`, so that the derivatives, `jax.vmap` and `jax.jit` come for free.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

import dyna_jax as dj


class DenseLU:
    """A sparse matrix factorized as a dense one, by LAPACK (scipy.linalg.lu_factor)."""

    name = "dense_lu"

    def factorize(self, csc):
        lu = sla.lu_factor(csc.toarray())

        class Factors:
            nbytes = lu[0].nbytes

            def solve(self, b, trans="N"):
                return sla.lu_solve(lu, np.asarray(b), trans=0 if trans == "N" else 1)

        return Factors()


dj.linalg.register_backend(DenseLU())
assert "dense_lu" in dj.linalg.backend_names()
```

A unit cube of one hex8 cell, held at its base and pulled at its top, solved by the new backend and by the default
one; then differentiated through the new backend:

```python
nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
mesh = dj.model.Mesh(nodes, {"hex8": np.arange(8)[None]})
mesh = mesh.with_sets(node_sets={"base": [0, 1, 2, 3], "top": [4, 5, 6, 7]})
setup = dj.model.Setup(mesh)
setup.material("block", E=1.0, nu=0.3)
setup.displacement("held", nodes="base", x=0.0, y=0.0, z=0.0)
setup.force("pull", nodes="top", z=1.0, total=True)
structure = setup.build()
K, f = structure.stiffness(), structure.load()

u_dense = dj.linalg.factorize(K, backend="dense_lu").solve(f)
u_default = dj.linalg.factorize(K).solve(f)
assert jnp.allclose(u_dense, u_default, rtol=1e-12, atol=1e-14)


def stretch(E):
    K = structure.stiffness({"block.E": E})
    return dj.linalg.factorize(K, backend="dense_lu").solve(f).sum()


slope = jax.grad(stretch)(1.0)                 # the solve is linear in 1/E
assert jnp.allclose(slope, -stretch(1.0), rtol=1e-10)
static = dj.analysis.static_analysis(structure, backend="dense_lu")
assert jnp.allclose(static.displacement[4:, 2], static.displacement[4, 2], rtol=1e-12)
```

The derivative with respect to the modulus went through the custom backend without any derivative code: JAX
differentiated the linear equation $K(E)\,u = f$, whose tangent and adjoint are two more solves with the same factors
(the second one transposed, `trans="T"`).

## What a production backend adds

* **Speed where it matters**: a backend may define `_factorize_structure(csc, values)` to prepare its index arrays
  once per sparsity pattern (PARDISO does), or `_factorize_definite(A)` to use a symmetric positive definite
  factorization when the library knows the matrix is one (the stiffness of a held structure, the step matrix of
  generalized-$\alpha$; SuperLU's symmetric mode is 9 to 13 times faster there).
* **Errors the library understands**: `dj.linalg.SingularMatrixError` for a singular matrix (a structure not held).
* **Its licence**: a dependency must be MIT, BSD or Apache, LGPL only as an option, never GPL; an optional extra of
  `pyproject.toml`, checked by `tools/licenses.py` ({doc}`contributing`).
* **Its line in the device table** (`linalg/_devices.py`) if it changes what `"auto"` takes on a platform, and the
  tests of {doc}`testing`: the same solutions and derivatives as SuperLU, on every analysis that takes `backend=`.

## Iterative solvers and preconditioners

The iterative paths are not backends: the conjugate gradient of the static Newton is that of lineax, its
preconditioners are keywords of the analyses (`preconditioner="factorization"`, `"jacobi"`, `"multigrid"`, `"auto"`;
`dj.analysis.PRECONDITIONERS`). A new preconditioner is a new value of that keyword, implemented in `dyna_jax/linalg/`
(as the smoothed-aggregation multigrid of `_multigrid.py`) and wired in `analysis/static.py`, with its line in the
device table.
