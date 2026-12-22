# Architecture

DynaJAX is a stack of packages. Each one imports only packages below it, so that a law, an element or a solver can be
read, tested and changed without the analyses that use it.

## The packages

From the top of the stack to the bottom; the packages of one row do not import one another.

| Package | Role | May import |
|---|---|---|
| {mod}`dyna_jax.doe`, {mod}`dyna_jax.view` | the designs of experiments; the figures, the films and the interactive viewer | everything below |
| {mod}`dyna_jax.analysis` | the static, modal, complex, harmonic and transient analyses of a structure, of its matrices or of a reduced model | `reduction` and below |
| {mod}`dyna_jax.reduction` | the static modes, the concatenation of a basis, the projection of a structure on it | `model`, `integrators` and below |
| {mod}`dyna_jax.model`, {mod}`dyna_jax.integrators` | the mesh, the declarations of a model and the structure they build; the time schemes, as solvers of Diffrax | `assembly`, `elements`, `exchange`, `linalg` |
| {mod}`dyna_jax.assembly`, {mod}`dyna_jax.elements`, {mod}`dyna_jax.exchange` | the numbering of the unknowns and the constraints; the matrices of one cell and the laws; the files of meshes and of results | `linalg`, except `exchange`: a reader of files knows no solver |
| {mod}`dyna_jax.linalg` | the sparse matrices, the factorizations, the eigenvalues, the preconditioners and the device of each operation | none |

`tools/check.sh` verifies these rules on every change, from the contracts written in the file `.importlinter`.

## From a mesh to a result

1. `exchange` reads a file, or the user gives arrays: a {class}`~dyna_jax.model.Mesh` holds nodes, cells and named sets,
   and no physics.
2. {class}`~dyna_jax.model.Setup` holds the declarations: what the cells compute, the materials, the supports, the
   loads, the contacts. Every number declared becomes a named value.
3. {meth}`Setup.build <dyna_jax.model.Setup.build>` prepares on the host what does not depend on the values (the
   numbering, the sparsity pattern, the pairs of contact) and returns a {class}`~dyna_jax.model.Structure`, whose
   matrices and loads are functions of the named values.
4. An analysis takes the structure and the values and returns a result, a pytree of JAX arrays.
5. `view` draws a mesh, a structure or a result, and `doe` repeats an analysis over a design.

## Rules that hold everywhere

* **One public entry per operation.** A variant is an argument of the existing function, never a second function.
* **Patterns on the host, values in JAX.** The numbering and the sparsity patterns are NumPy arrays; the values stay
  JAX arrays that `jax.grad` and `jax.vmap` follow.
* **A solve differentiates its equation**, never the iterations or the library that solved it ({doc}`gradients`).
* **The device is that of JAX**, never an argument ({doc}`/solvers/devices`). A call to a library of the host passes
  through one function, which refuses with a clear message when JAX has no CPU platform.
* **Double precision everywhere**, set when the package is imported.
* **Messages go to the standard `logging`**, one logger per module; the library never prints ({func}`dyna_jax.log`
  shows them).
* **The optional libraries are imported where they are used**: `import dyna_jax` loads neither PyVista nor matplotlib.

## Around the library

| Folder | Contents |
|---|---|
| `tests/` | the tests, and their reference values in `tests/data/` |
| `verification/` | the published benchmarks and the exact solutions: {doc}`/verification/index` |
| `examples/` | the notebooks of {doc}`/examples/index` and their meshes |
| `bench/` | the measurements of {doc}`/performance` |
| `docs/site/` | the pages of this site: {doc}`writing_docs` |
| `tools/` | the checks, the build of the site and the export of the public repository |
