# Assembly and linear solvers

A {py:class}`~dyna_jax.model.Structure` assembles its operators on demand, as functions
of the named values: the stiffness, the mass, the damping and the load. The analyses use
them internally; you can use them directly to write your own computation, with the sparse
direct solvers and the preconditioners of {py:mod}`dyna_jax.linalg`. The theory is in
{doc}`/theory/linear_algebra`.

## The operators of a structure

| Method | Returns |
|---|---|
| `stiffness(values=None)` | K on the free dofs, a `SparseMatrix` |
| `mass(values=None, *, lumped=False)` | M on the free dofs, consistent or lumped (row sums) |
| `damping(values=None, *, lumped=False)` | C on the free dofs, `None` without damping ({doc}`materials`) |
| `load(values=None)` | the load vector on the free dofs, the imposed displacements lifted |
| `strain_energy(u, values=None)` | the strain energy of a displacement field `[n_nodes, d]` |
| `stress_state(u, values=None, *, frame=None)` | stresses and strains ({doc}`postprocessing`) |
| `contact_state(u, values=None)` | the state of every contact pair ({doc}`contact`) |
| `with_nodes(nodes)` | the same structure on new coordinates of the same shape |

`structure.dofmap` maps between the free dofs and the nodal fields: `expand(u_free)`
gives `[n_nodes, d]` with the prescribed values, `restrict(u)` the free part.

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


mesh = box_mesh(8, 2, 2, 1.0, 0.1, 0.1)
x = mesh.nodes[:, 0]
mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                 "tip": np.flatnonzero(np.isclose(x, 1.0))})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-1e3, total=True)
structure = setup.build()

K, M, f = structure.stiffness(), structure.mass(), structure.load()
print(K.shape, K.nnz, f.shape)
```

## Sparse matrices and factorizations

A `SparseMatrix` is a JAX pytree: its `values` are traced, its `pattern` is static.
`todense()`, `to_scipy()`, `diagonal()` and `with_values(values)` convert or rebuild it;
`K @ v` is the product.

{py:func}`~dyna_jax.linalg.factorize` factorizes a sparse matrix by a direct solver and
returns an object whose `solve(b)` takes a vector or a matrix of columns. Its derivative
is that of the solution, reusing the same factors for the transposed solve.

```python
factors = dj.linalg.factorize(K)
u = structure.dofmap.expand(factors.solve(f))            # [n_nodes, 3]
reference = dj.analysis.static_analysis(structure)
error = float(jnp.abs(u - reference.displacement).max()
              / jnp.abs(reference.displacement).max())
energy = float(structure.strain_energy(u))
print(f"solve against static_analysis {error:.1e}; energy {energy:.6e} J")
assert error < 1e-10                           # Newton tol 1e-10; measured 4e-12
assert abs(energy / (0.5 * float(f @ factors.solve(f))) - 1) < 1e-10   # 4e-12
```

| Backend | Device | When it is the default |
|---|---|---|
| `"pardiso"` (Intel MKL, `dj.linalg.Pardiso(threads=None)`) | CPU, host callback | on the CPU when MKL is installed, from 1000 rows |
| `"superlu"` (SciPy) | CPU, host callback | without MKL, below 1000 rows, and for complex matrices |
| `"cudss"` (NVIDIA cuDSS) | GPU, on the card | on the GPU when it is installed; otherwise the GPU uses the CPU default on the host |

`backend=None` takes the default of the device; `DYNA_JAX_SOLVER` overrides it on the
CPU. `dj.linalg.backend_names()` lists the registered backends and
`dj.linalg.register_backend` adds one. A singular matrix raises
`dj.linalg.SingularMatrixError`.

Factorizations live in a store, `dj.linalg.STORE`: 64 factorizations and 16 GiB of host
memory by default, 4 GiB on the card for cuDSS. `STORE.configure(max_count=,
max_bytes=, max_device_bytes=)` changes the limits and `STORE.clear()` empties it. A
derivative that needs a factorization the store has dropped raises
`FactorizationEvictedError`; raise the limits, or keep batches smaller.

## Preconditioners

`static_analysis` and the implicit transient take `preconditioner=` and `backend=`:

| `preconditioner` | Linear solve | Notes |
|---|---|---|
| `"auto"` (default) | the best path of the device: factorization on the CPU, Jacobi CG on the GPU | see {doc}`gpu` |
| `"factorization"` | sparse direct solve | exact; `backend=` picks the solver |
| `"jacobi"` | conjugate gradient preconditioned by the diagonal (BiCGStab where friction makes the tangent nonsymmetric) | runs on the device; `backend=` refused; refused with Lagrange contact |
| `"multigrid"` | conjugate gradient preconditioned by smoothed-aggregation algebraic multigrid | hierarchy built on the host once per analysis, V-cycles in JAX |

```python
for name in ("jacobi", "multigrid"):
    other = dj.analysis.static_analysis(structure, preconditioner=name)
    error = float(jnp.abs(other.displacement - reference.displacement).max()
                  / jnp.abs(reference.displacement).max())
    print(f"{name}: {error:.1e} from the factorization")
    assert error < 1e-9                           # tol 1e-10; measured 1e-12 and 2e-12
```

## Matrix models

{py:class}`~dyna_jax.model.MatrixModel` is a model given by its matrices,
M a + C v + K u = sum_j s_j f_j, with no mesh: the matrices of another code, or a
reduced model you assembled yourself. `static_analysis` and `transient_analysis` take
it. K and M are `SparseMatrix`, SciPy sparse or dense arrays (all of one kind), M
symmetric positive definite; `loads={"<name>": f}` gives load shapes whose scale is the
named value `"<name>.scale"` (1 by default).

```python
matrices = dj.model.MatrixModel(K, M, loads={"push": f})
doubled = dj.analysis.static_analysis(matrices, {"push.scale": 2.0})
error = float(jnp.abs(doubled.displacement - 2 * factors.solve(f)).max()
              / jnp.abs(factors.solve(f)).max())
assert error < 1e-10                                   # linear; measured 3e-13
```

:::{admonition} Differentiability
:class: dj-differentiable

The operators are differentiable functions of the values: `jax.grad` of
`structure.strain_energy(u, values)` or of a solve with `factorize` gives exact
sensitivities, and `jax.vmap` batches them (one factorization per case). The sparse
pattern, the free dofs and the choice of the solver are static. The host solvers
(PARDISO, SuperLU) are host callbacks: they work under `jax.jit` and `jax.vmap` (one host
call for a batch), and their derivative is the transposed solve, never a derivative of
the callback itself.
:::

## Limits

- With `preconditioner="jacobi"`, a slender model (condition number of 1e7 and more)
  may miss `tol=1e-10` within 10 CG iterations per dof; the factorization reaches it up to
  a condition number of about 1e9.
- Factorizations on the host cross between the GPU and the host when the model is on the
  GPU ({doc}`gpu`).
