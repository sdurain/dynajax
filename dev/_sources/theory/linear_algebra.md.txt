# Linear solvers

Every analysis ends in linear systems $\mathbf A\mathbf x = \mathbf b$: an equilibrium, a time step, the shift of an
eigensolver, a frequency, and the adjoint of each of them. This page gives the sparse matrices, the direct and iterative
solvers, the preconditioners, and the exact treatment of the contact. Which solver is the default is in
{ref}`th-defaults`, the symbols in {ref}`th-notation`.

(th-la-sparse)=
## Sparse matrices

**Formulation.** The *pattern*, the list of the entries that may be nonzero, is known from the cells and does not
change. A computation produces only the values $a_k$ of these entries, at the rows $r_k$ and the columns $c_k$:

$$
(\mathbf A\mathbf x)_i = \sum_{k:\,r_k = i} a_k\,x_{c_k} .
$$ (eq-la-product)

**Algorithm.** The pattern is built once by NumPy. The assembly and the product are gathers and sums in JAX on the
values, so `jax.vmap` and `jax.grad` act on the values while the pattern stays shared.

:::{admonition} In DynaJAX
:class: tip
{py:class}`~dyna_jax.linalg.SparseMatrix`, {py:class}`~dyna_jax.linalg.SparsePattern`,
{py:class}`~dyna_jax.assembly.Assembler`. Guide: {doc}`/solvers/index`.
:::

(th-la-backends)=
## Direct solvers

**Formulation.** A direct solver writes $\mathbf A$, its rows and columns reordered, as a product of triangular
matrices. Each solve is then two substitutions, forward and backward. The factorization is the expensive part, and one
factorization serves any number of right-hand sides. The order of the unknowns decides how many zeros are filled, and so
the time and the memory.

* **SuperLU** {footcite}`li2005`, from SciPy, is always present. $\mathbf A = \mathbf L\mathbf U$, with a
  minimum-degree order {footcite}`george1973,davis2006`. When $\mathbf A$ is symmetric and positive definite, no
  pivoting is needed {footcite}`golub2013`. It is the only one for complex matrices.
* **PARDISO** {footcite}`schenk2004`, from Intel MKL, is the default from 1000 rows on when it is installed. It is
  parallel. A symmetric matrix
  is written $\mathbf L\mathbf D\mathbf L^{\mathsf T}$ {footcite}`bunch1977`, any other $\mathbf L\mathbf U$.
* **cuDSS**, from NVIDIA, runs on the GPU when it is installed. It uses Cholesky's factorization for a symmetric
  positive definite matrix, $\mathbf L\mathbf D\mathbf L^{\mathsf T}$ for another symmetric one, $\mathbf L\mathbf U$
  otherwise.

A dense matrix, as that of a reduced model, is factorized in JAX.

**Limits.** In three dimensions the memory of the factors grows faster than the number of unknowns: beyond some size,
an iterative solver is the only choice. PARDISO and cuDSS do not factorize complex matrices.

:::{admonition} In DynaJAX
:class: tip
`backend="superlu"`, `"pardiso"` or `"cudss"` of the analyses, or the environment variable `DYNA_JAX_SOLVER` for all
of them on the CPU. {py:func}`~dyna_jax.linalg.factorize` gives the solver for your own matrix:
`factorize(K).solve(f)`. {py:func}`~dyna_jax.linalg.backend_names` lists those present, and
{py:func}`~dyna_jax.linalg.register_backend` adds one ({doc}`/developer/adding_a_solver`).
:::

(th-la-singular)=
### Singular matrices

A structure that is not held has a singular stiffness. Round-off hides it: the factorization succeeds, and the
solution is noise. When the smallest pivot is below $10^{-12}$ times the largest, DynaJAX checks the factors on three
random vectors:

$$
e = \max_{\mathbf z}\frac{|\mathbf A^{-1}(\mathbf A\mathbf z) - \mathbf z|}{|\mathbf z|} .
$$ (eq-la-probe)

Above $10^{-6}$ it raises a {py:class}`~dyna_jax.linalg.SingularMatrixError`. Look first for a missing support.

(th-la-store)=
### The store of factorizations

The factors stay outside JAX, in {py:data}`~dyna_jax.linalg.STORE`, which keeps the most recent ones: 64 at most,
within 16 GiB on the host and 4 GiB on the GPU. A `jax.vmap` over a modulus makes one factorization per case. When one
is needed and no longer there, a {py:class}`~dyna_jax.linalg.FactorizationEvictedError` says so: reduce the batch, or
raise the limits with `STORE.configure`.

(th-la-krylov)=
## Iterative solvers

**Formulation.** They improve a solution by products with $\mathbf A$, without a factorization. A preconditioner
$\mathbf P\approx\mathbf A^{-1}$ makes them fast: the better it is, the fewer the iterations.

* The **conjugate gradient** {footcite}`hestenes1952,saad2003` for the symmetric positive definite matrices. After $i$
  iterations, with $\kappa$ the condition number of the preconditioned matrix and $\mathbf e_i$ the error:

$$
\|\mathbf e_i\|_{\mathbf A} \le 2\left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^{i}\|\mathbf e_0\|_{\mathbf A} .
$$ (eq-la-cg-bound)

* **BiCGStab** {footcite}`vandervorst1992` for the others: friction, large sliding, rotating frame.

**Stopping test.** The iterations stop when the largest residual is small compared with the load, or when it has
reached the level of round-off:

$$
|\mathbf b - \mathbf A\mathbf z| \le 2\max\big(\mathrm{rtol}\,|\mathbf b|,\
\varphi\,\big||\mathbf A|\,|\mathbf P\mathbf b|\big|\big) ,
$$ (eq-la-krylov-stop)

in maximum norms, with $\varphi$ some multiple of the precision of float64. The final check of BiCGStab accepts ten
times this bound. A solve that does not reach it raises an
error: it never returns a wrong solution in silence.

(th-la-preconditioners)=
### Preconditioners

```{list-table}
:header-rows: 1
:widths: 22 40 38

* - `preconditioner=`
  - $\mathbf P$
  - When to take it
* - `"factorization"`
  - the solve with the factors of $\K$, or of the step matrix
  - default on the CPU. Without contact it is the exact solution; with contact too, within the limits of
    {ref}`th-la-woodbury`; beyond them it preconditions the iterations
* - `"jacobi"`
  - the inverse of the diagonal
  - default on the GPU. No memory, but the iterations grow with the mesh and with the slenderness
* - `"multigrid"`
  - one cycle of {ref}`th-la-amg`
  - large solid models on the GPU
```

An exact solve is checked by its residual, and refined if needed {footcite}`higham2002`:

$$
\mathbf z \leftarrow \mathbf z + \mathbf P\,(\mathbf b - \mathbf A\mathbf z) .
$$ (eq-la-refine)

:::{admonition} In DynaJAX
:class: tip
`preconditioner=` of {py:func}`~dyna_jax.analysis.static_analysis` and of
{py:func}`~dyna_jax.analysis.transient_settings`. `"auto"` takes the default of the device. Guide:
{doc}`/solvers/devices`.
:::

(th-la-amg)=
## Multigrid

**Formulation.** Jacobi removes the errors that change from one node to the next, not the smooth ones. A coarser problem
removes the smooth ones cheaply. Multigrid by smoothed aggregation {footcite}`vanek1996` builds the coarse problems from
the matrix alone, without a coarse mesh.

**Algorithm, setup.** From the level $l$ to the level $l+1$:

1. Group the nodes into *aggregates*, each node with its neighbours.
2. On each aggregate, let the coarse unknowns be the amplitudes of its rigid motions. This gives a prolongation
   $\mathbf T_l$, from the coarse unknowns to the fine ones.
3. Smooth it, then project the matrix:

$$
\mathbf P_l = \left(\mathbf I - \omega_l\mathbf D_l^{-1}\mathbf A_l\right)\mathbf T_l,\qquad
\omega_l = \frac{4}{3\rho_l},\qquad
\mathbf A_{l+1} = \mathbf P_l^{\mathsf T}\mathbf A_l\mathbf P_l ,
$$ (eq-la-prolongator)

with $\mathbf D_l$ the diagonal of $\mathbf A_l$ and $\rho_l$ a bound of the largest eigenvalue of $\mathbf D_l^{-1}
\mathbf A_l$. It stops below 2000 unknowns, where the matrix is factorized.

**Algorithm, one cycle.** With $\mathbf S_l$ the smoother, two steps of Chebyshev's iteration on $\mathbf D_l^{-1}
\mathbf A_l$ {footcite}`adams2003`, a cycle $V_l(\mathbf b)$ {footcite}`briggs2000` is:

$$
\mathbf x_1 = \mathbf S_l\mathbf b,\qquad
\mathbf x_2 = \mathbf x_1 + \mathbf P_l V_{l+1}\big(\mathbf P_l^{\mathsf T}(\mathbf b - \mathbf A_l\mathbf x_1)\big),
\qquad
V_l(\mathbf b) = \mathbf x_2 + \mathbf S_l(\mathbf b - \mathbf A_l\mathbf x_2) .
$$ (eq-la-vcycle)

It is symmetric, so the conjugate gradient accepts it. The setup runs on the CPU, the cycles on the device.

**Limits.** Symmetric positive definite matrices only. The aggregates ignore the values of the matrix: the
convergence is slower with very different stiffnesses side by side, and with bodies held by contact only. A
model with rotations (shells, beams) is refused.

(th-la-woodbury)=
## Exact solves with contact

**Formulation.** The contact changes the matrix only on the dofs $\mathbf E$ of the contact nodes:

$$
\mathbf A = \mathbf A_0 + \mathbf E\,\mathbf H\,\mathbf E^{\mathsf T},
$$ (eq-la-contact-jacobian)

with $\mathbf A_0 = \K$ or the step matrix, and $\mathbf H$ a small dense block, symmetric or not. $\mathbf A_0$ does
not change between the iterations: it is factorized once, or once per step size in time. With $\mathbf Z = \mathbf
A_0^{-1}\mathbf E$ computed once per factorization, the formula of Sherman,
Morrison and Woodbury {footcite}`sherman1950,woodbury1950,hager1989` gives the solution with the factors of $\mathbf
A_0$:

$$
\mathbf A^{-1}\mathbf b = \mathbf y - \mathbf Z\,\mathbf H\,(\mathbf I + \mathbf Z_E\mathbf H)^{-1}\mathbf y_E,\qquad
\mathbf y = \mathbf A_0^{-1}\mathbf b ,
$$ (eq-la-woodbury)

where the index $E$ keeps the rows of the contact dofs. Each Newton iteration then costs one solve with the stored
factors and one small dense system.

**Algorithm.** $\mathbf H$ is read from products of the tangent with a few test vectors. One vector tests several dofs
at once when their columns have no row in common {footcite}`curtis1974,coleman1983`. In large sliding each dof is tested
alone.

**When it is used.** With `preconditioner="factorization"`, for all the methods but the Lagrange multipliers, up to 1024
contact dofs, if $\mathbf Z$ takes less than 256 MiB and if 128 products are enough to read $\mathbf H$. Beyond, the
iterative solver takes over, and needs many more solves. With `"jacobi"`, within the same limits of 1024 dofs and 128
products, the block of the contact dofs is inverted exactly in the preconditioner.

(th-la-solve)=
## Derivatives

A solve is differentiated from its equation, never from the factorization: one more solve with the same factors gives
the tangent, one solve with $\mathbf A^{\mathsf T}$ the adjoint. The formulas and their proof are in
{ref}`th-ad-linear`.

(th-la-limits)=
## Limits

* Double precision only.
* The direct solvers of the CPU are called from the program of the GPU when no GPU solver exists: the matrix then
  travels between the two.

```{footbibliography}
```
