# Sparse linear algebra

Every analysis ends in linear systems: the Newton steps of the statics, the implicit time steps, the shifts of the
eigensolvers, the impedance of a harmonic response, and the adjoint of each of them. This page describes the sparse
matrices of DynaJAX, the rule that makes any linear solve differentiable, the direct solvers (backends) and their
store of factorizations, the Krylov wrappers of the nonlinear solvers of {doc}`nonlinear_solvers`, and the two
preconditioners that are more than a diagonal: smoothed-aggregation multigrid and Woodbury's exact solve on the
contact dofs. The notation is that of {ref}`th-notation`.

(th-la-sparse)=
## Sparse matrices on a fixed pattern

**Pattern.** The pattern (which entries exist) is computed once on the host from the cells; a computation produces
only values $\mathbf a \in \mathbb R^{\text{nnz}}$, which are what JAX differentiates. The pattern is built on **node
pairs**: the unique pairs (row node, column node) touched by a cell, each carrying a $d\times d$ block of dofs ($d$ the
dofs per node: 2 for planar cells, 3 for solids, 6 with rotations). Deduplication works on node pairs (64 for a hex8)
rather than dof pairs (576), and the compressed-column (CSC) structure of the dofs follows by a closed formula without
a sort: a column node $j$ with row nodes $i_0 < i_1 < \dots$ gives, for its component $b$, the rows $(d i_0, \dots,
d i_0 + d - 1, d i_1, \dots)$, so that the entry (pair $p$, component $b$, component $a$) sits at

$$
\text{position} = d^2\,\mathrm{ptr}_j + d\,\mathrm{deg}_j\, b + d\,(p - \mathrm{ptr}_j) + a,
$$ (eq-la-position)

$\mathrm{ptr}$, $\mathrm{deg}$ the CSC arrays of the node pairs. The fixed dofs are then dropped from the structure.
An assembly is a gather of the element matrices and one `segment_sum` onto the positions. With linear relations
$\mathbf u = \mathbf T\mathbf q + \mathbf u_0$ the assembled matrix is $\mathbf T^{\mathsf T}\mathbf K\mathbf T$ on
the independent dofs: each element term $(a, b)$ goes to the couples $(i, j)$ that $a$ and $b$ reach through
$\mathbf T$, times $T_{ai}T_{bj}$. With rotations, the dof pairs that no block touches (the rotation of a shell node
against the translation of a solid node) are dropped, so that $\mathbf K$ holds the non-zeros of the elements alone.

**Product.** $\mathbf y = \mathbf A\mathbf x$ is, entry by entry,

$$
y_i = \sum_{k\,:\, \mathrm{row}_k = i} a_k\, x_{\mathrm{col}_k},
$$ (eq-la-product)

computed as a gather of $\mathbf x$ on the columns and a scatter-add on the rows (`segment_sum`), the fastest
formulation measured on the CPU for one vector and on the GPU. Two other formulations are taken for the same product,
chosen per platform by `jax.lax.platform_dependent`: on the CPU, for $\mathbf x$ with at least `CSR_COLUMNS` = 8
columns, XLA's compressed-row kernel; on the GPU, when XLA's operations are made deterministic, sums over padded rows
(an ELL-like layout), the scatter-add being slow there. The
product has no differentiation rule of its own: JAX differentiates the gather and the sum.

(th-la-solve)=
## The differentiable linear solve

A solve $\mathbf x = \mathbf A^{-1}\mathbf b$ is a `jax.lax.custom_linear_solve` whose `matvec` is the product
{eq}`eq-la-product` in JAX and whose `solve` and `transpose_solve` use stored factors. JAX then derives the
derivatives **from the linear equation** $\mathbf A\mathbf x = \mathbf b$, never from the factorization:

$$
\dot{\mathbf x} = \mathbf A^{-1}\big(\dot{\mathbf b} - \dot{\mathbf A}\,\mathbf x\big),
\qquad
\mathbf A^{\mathsf T}\boldsymbol\lambda = \bar{\mathbf x},\quad \bar{\mathbf b} = \boldsymbol\lambda,\quad
\bar a_k = -\lambda_{\mathrm{row}_k}\, x_{\mathrm{col}_k}.
$$ (eq-la-solve-derivative)

The tangent costs one more solve with the same factors; the cotangent one solve with $\mathbf A^{\mathsf T}$ on the
same factors (trans `"T"`), and $\bar{\mathbf a}$ is read on the pattern by differentiating the product. The
transposed solve is with $\mathbf A^{\mathsf T}$, **never with the conjugate** $\mathbf A^{\mathsf H}$: JAX transposes
linear maps without conjugating, so that the derivatives of a complex solve (the impedance of
{doc}`frequency_response`) are right. A real factorization solves the real and imaginary parts of a complex
right-hand side together.

:::{admonition} Differentiability
:class: dj-differentiable
Every linear solve of the library, direct or iterative, follows {eq}`eq-la-solve-derivative`: forward and reverse
mode, any order (the rule is applied again to its own solves), under `jax.jit` and `jax.vmap`. The factorizations,
preconditioners and their host callbacks are built on values under `stop_gradient` (lineax refuses a solver with a
tangent): they change the cost of a solve, never its derivative. The products $\dot{\mathbf A}\mathbf x$ and
$\bar a_k$ need only the values of the pattern, so that the derivative with respect to a modulus or a node position
flows through the assembly by automatic differentiation.
:::

**Host callbacks.** A backend of the host is called through a callback: in a program for the CPU, a
`jax.experimental.buffer_callback` that writes the solution in XLA's buffer; elsewhere (the factors on the host, the
program on the GPU) a `jax.pure_callback`, which copies its arguments. The callbacks exchange arrays only: the factors
stay in a store and JAX carries their integer handle, so that the values of the matrix never cross the boundary again
after the factorization.

(th-la-backends)=
## Direct solvers

A backend factorizes a matrix of the fixed pattern and solves with it (`"N"` for $\mathbf A$, `"T"` for $\mathbf
A^{\mathsf T}$). Three are provided; others plug in through {py:func}`~dyna_jax.linalg.register_backend`.

* **SuperLU** {footcite}`li2005` (SciPy, BSD, always present), ordering `permc_spec="MMD_AT_PLUS_A"`, a minimum-degree
  ordering on the pattern of $\mathbf A + \mathbf A^{\mathsf T}$ {footcite}`george1973,davis2006`, the right model for
  the symmetric patterns of finite elements. General matrices get partial pivoting (threshold 1). A matrix that the
  library builds symmetric and knows positive definite (the stiffness of a held structure, the step matrix of an
  implicit scheme, $\mathbf K - \sigma\mathbf M$ at a shift $\sigma \le 0$) is factorized in **symmetric mode**: the
  ordering applied to rows and columns, `diag_pivot_thresh=0` so that each pivot is the diagonal entry. Gaussian
  elimination without pivoting exists and is stable for a symmetric positive definite matrix
  {footcite}`golub2013`; a pivot $\le 0$, an exchanged row or a zero pivot prove the matrix is not definite, and it is
  factorized again with partial pivoting (one INFO message). SuperLU is the only backend of complex matrices.
* **PARDISO** {footcite}`schenk2004` (Intel MKL, optional), nested-dissection ordering by METIS. A matrix whose
  equilibrated asymmetry $\max|a_{ij} - a_{ji}|/\sqrt{c_i c_j}$ ($c$ the largest magnitude of each column) is below
  `SYMMETRY` = $10^{-13}$ is factorized as symmetric indefinite (`mtype = -2`, $\mathbf L\mathbf D\mathbf L^{\mathsf
  T}$ with Bunch-Kaufman pivots {footcite}`bunch1977`), any other as unsymmetric (`mtype = 11`). A symmetric
  factorization that perturbed pivots (below $10^{-8}|\mathbf A|$: a saddle point, a structure not held) is made again
  as unsymmetric, whose matching and scaling perturb only below $10^{-13}|\mathbf A|$.
* **cuDSS** (NVIDIA, optional, on the GPU): values, factors, right-hand sides and solutions stay on the card, called
  from a `buffer_callback`. A matrix symmetric to `SYMMETRY_TOL` = $10^{-12}$ (row by row, $|\mathbf A\mathbf z -
  \mathbf A^{\mathsf T}\mathbf z|_i \le 10^{-12}(|\mathbf A||\mathbf z| + |\mathbf A^{\mathsf T}||\mathbf z|)_i$ for
  two fixed random vectors, decided in JAX) is factorized by Cholesky, or by the symmetric indefinite factorization if
  Cholesky fails or perturbs pivots; another by LU.

The default (`backend=None`): on the CPU, PARDISO from `SMALL` = 1000 rows when MKL is installed, SuperLU below and
without MKL (variable `DYNA_JAX_SOLVER` to force one); on the GPU, cuDSS when installed; SuperLU for complex
matrices. A dense matrix (a reduced model) is factorized by LU in JAX on its device.

(th-la-singular)=
## Detection of singular matrices

A free-floating body leaves a pivot of round-off size instead of zero, which a sparse LU factorizes silently; the
solution is then noise. The pivot ratio alone depends on the scaling, so it only triggers a test: when
$\min|U_{ii}|/\max|U_{ii}| \le$ `PIVOT_RATIO` (or when PARDISO or cuDSS perturbed pivots), three probes with fixed
random vectors $\mathbf z$ (`default_rng(0)`) measure

$$
e = \max_{\mathbf z}\frac{|\mathbf A^{-1}(\mathbf A\mathbf z) - \mathbf z|}{|\mathbf z|},
$$ (eq-la-probe)

and a `SingularMatrixError` is raised above `PROBE_TOL`. For PARDISO and cuDSS the probes are those of the
equilibrated matrix $\mathbf D\mathbf A\mathbf D$, $\mathbf D = \operatorname{diag}(1/\sqrt{\max_i|a_{ij}|})$, made
with the factors of $\mathbf A$: the error of a probe is about the condition number times the round-off, and
equilibrated it no longer depends on the units of the unknowns (the regular bordered systems of the mode derivatives
of {doc}`eigenproblems` have blocks of $10^{11}$ and 1).

| Constant | Value | Role |
|---|---|---|
| `PIVOT_RATIO` | $10^{-12}$ | pivot ratio below which a factorization is probed |
| `PROBE_TOL` | $10^{-6}$ | relative error of a probe above which the matrix is singular |
| `SYMMETRY` (PARDISO) | $10^{-13}$ | equilibrated asymmetry of a symmetric factorization |
| `SYMMETRY_TOL` (cuDSS) | $10^{-12}$ | relative asymmetry of a symmetric factorization |
| `SMALL` | 1000 | rows below which the CPU default is SuperLU |

(th-la-store)=
## The store of factorizations

The factors live in {py:data}`~dyna_jax.linalg.STORE`, addressed by integer handles, which keeps the most recent ones
within a count and two memory budgets: `max_count` = 64, `max_bytes` = 16 GiB on the host and `max_device_bytes` =
4 GiB on the GPU (the card is shared). A solve that refers to an evicted factorization raises
{py:class}`~dyna_jax.linalg.FactorizationEvictedError`: a large `jax.vmap` over values that change the matrix keeps one
factorization per case, and the budgets are raised with `STORE.configure`. The reverse pass solves on the factors of
the forward pass, which must still be stored when it runs.

(th-la-krylov)=
## The Krylov wrappers

The Newton steps of the statics and their implicit adjoint use two wrappers of lineax's solvers, which carry their
preconditioner $\mathbf P$ and the operator $\mathbf z \mapsto |\mathbf J|\mathbf z$ ($|\mathbf J|$ entrywise, or a
bound of it), both on values without gradient:

* the **preconditioned conjugate gradient** {footcite}`hestenes1952,saad2003` for the symmetric tangents, written in
  the library with the arithmetic of lineax's `lx.CG` step for step, plus a stall test;
* **BiCGStab** {footcite}`vandervorst1992` with right preconditioning for the non-symmetric tangents (friction, large
  sliding); the preconditioner is symmetric, so the transposed solve uses it unchanged.

A solve of $\mathbf J\mathbf z = \mathbf b$ stops when, in max norms,

$$
|\mathbf b - \mathbf J\mathbf z| \le 2\max\big(\mathrm{atol},\ \mathrm{rtol}\,|\mathbf b|,\
\varphi\,|\mathbf J||\mathbf P\mathbf b|\big),
$$ (eq-la-krylov-stop)

$\varphi$ = `FLOOR` for the CG and `BICGSTAB_FLOOR` for BiCGStab: the last term is the round-off level of a residual
evaluated in floating point. Lineax tests the residual component by component against $\mathrm{atol} + \mathrm{rtol}
|b_i|$ and the step against $\mathrm{atol} + \mathrm{rtol}|z_i|$: the wrappers run it on $\mathbf b/c$ with $c$ the
maximum above, and on the unknown in the unit `UNIT` $|\mathbf P\mathbf b|$, so that its step test always passes and
its residual test becomes {eq}`eq-la-krylov-stop`. The relative tolerance of a Newton step is `CG_FRACTION` times the
Newton tolerance (an inexact Newton, {doc}`nonlinear_solvers`); the budget is 10 iterations per free dof.

**Stall.** $\mathbf P\mathbf b$ can be far from $\mathbf z$ (a slender beam preconditioned by Jacobi), and then the
bound {eq}`eq-la-krylov-stop` asks for a residual below what float64 reaches. The CG computes its true residual every
`STABILISE` iterations; when it has not decreased `STALLS` times in a row and lies below `FLOOR` $|\mathbf J||\mathbf
z|$ and below `STALL_RESIDUAL` $|\mathbf b|$, the solve stops at the round-off of its iterate. A singular $\mathbf K$
under a load it cannot balance keeps a residual of the order of $|\mathbf b|$ and still runs to its limit.

**BiCGStab safeguards.** A zero right-hand side gives 0 (lineax's BiCGStab gives $0/0$ there); the start is
$\mathbf P\mathbf b + \mathrm{START}\max|\mathbf P\mathbf b|\,\boldsymbol\xi$, $\boldsymbol\xi$ a fixed normal vector
(lineax takes the initial residual as shadow vector, which a right-hand side on a few dofs breaks down); at the end
the true residual is checked against `RESIDUAL_CHECK` times the bound, and above it (or after a breakdown) BiCGStab
runs again from its iterate, at most `BICGSTAB_RESTARTS` times within the same budget; then it raises.

**Exact solves.** Without contact, with linear laws and the factorization as preconditioner, $\mathbf P =
\mathbf K^{-1}$ to round-off: each solve applies $\mathbf P$ once, checks {eq}`eq-la-krylov-stop` and refines only
where it misses (iterative refinement {footcite}`wilkinson1965,higham2002`),

$$
\mathbf z \leftarrow \mathbf z + \mathbf P(\mathbf b - \mathbf J\mathbf z),\quad\text{at most `REFINEMENTS` times},
$$ (eq-la-refine)

one host solve per linear solve: a linear equilibrium costs two host solves and its gradient three
(`tests/test_static_analysis.py::test_a_linear_equilibrium_makes_two_host_solves_and_its_gradient_three`).

| Constant (`dyna_jax/analysis/static.py`) | Value | Role |
|---|---|---|
| `CG_FRACTION` | 0.1 | relative tolerance of a Newton step, times the Newton `tol` |
| `FLOOR` | $10^3\varepsilon$ | round-off level of the CG residual relative to $\|\mathbf J\|\|\mathbf z\|$ |
| `BICGSTAB_FLOOR` | $10\varepsilon$ | the same for BiCGStab |
| `STABILISE` | 10 | iterations between two true residuals of the CG |
| `STALLS` | 3 | true residuals without decrease that make a stall |
| `STALL_RESIDUAL` | $10^{-6}$ | a stall stops only below this times $\|\mathbf b\|$ |
| `UNIT` | $10^{20}$ | unit of the unknown, times $\|\mathbf P\mathbf b\|$ |
| `START` | $10^{-2}$ | random part of the BiCGStab start |
| `RESIDUAL_CHECK` | 10 | final check of a BiCGStab or exact solve, times the bound |
| `BICGSTAB_RESTARTS` | 10 | runs of BiCGStab after its first |
| `REFINEMENTS` | 10 | refinements of an exact solve |

(th-la-amg)=
## Smoothed-aggregation multigrid

`preconditioner="multigrid"` is one V-cycle of algebraic multigrid by smoothed aggregation {footcite}`vanek1996` for
a symmetric positive definite matrix, given the node of each unknown and the near-null space $\mathbf B_0$ (the rigid
modes of the free dofs; in axisymmetry also the radial translation). From level $l$ to $l+1$:

1. *Graph*: two nodes are neighbours when $\mathbf A_l$ couples one of their unknowns; no filter of the strength of
   the connections (it would depend on the values, and the shapes must not).
2. *Aggregation* in three deterministic phases, in the order of the nodes: each node whose neighbours are all free
   becomes an aggregate with them; each node left joins the aggregate holding most of its neighbours; the nodes still
   left form aggregates with their neighbours still left.
3. *Tentative prolongator*: on each aggregate $a$, the thin SVD $\mathbf B_a = \mathbf U\mathbf S\mathbf V^{\mathsf
   T}$ of its rows of the near-null space, kept to the singular values above `RANK` times the largest; $\mathbf T_l$
   holds the blocks $\mathbf U$ ($\mathbf T^{\mathsf T}\mathbf T = \mathbf I$, $\mathbf T\mathbf R = \mathbf B$), and
   $\mathbf B_{l+1}$ stacks the $\mathbf S\mathbf V^{\mathsf T}$.
4. *Smoothing and Galerkin product*:

   $$
   \mathbf P_l = \big(\mathbf I - \omega_l\mathbf D_l^{-1}\mathbf A_l\big)\mathbf T_l,\quad
   \omega_l = \frac{4}{3\rho_l},\quad
   \mathbf A_{l+1} = \mathbf P_l^{\mathsf T}\mathbf A_l\mathbf P_l,
   $$ (eq-la-prolongator)

   $\rho_l$ = `MARGIN` times the largest eigenvalue of $\mathbf D_l^{-1}\mathbf A_l$ ($\mathbf D_l$ the diagonal),
   computed by ARPACK's Lanczos on $\mathbf D^{-1/2}\mathbf A\mathbf D^{-1/2}$ at $10^{-3}$ from a fixed start, or
   densely below 300 unknowns; $\mathbf A_{l+1}$ made exactly symmetric.
5. *Stop* when $n_{l+1} \le$ `COARSEST`, at `MAX_LEVELS`, or when the coarsening ratio $n_l/n_{l+1}$ falls below
   `RATIO` (that level is not added). The coarsest matrix is dense and factorized by Cholesky in JAX, on the device;
   a coarsest level above `COARSEST_MAX` unknowns is refused.

The patterns of $\mathbf T_l$, $\mathbf P_l$, $\mathbf A_{l+1}$ come from the pattern of $\mathbf A_0$ and the mesh
alone and are built once per pattern; the values are made by SciPy in one host callback for all the cases of a
`jax.vmap`. The **V-cycle** {footcite}`briggs2000` is symmetric, so that the conjugate gradient stays valid:

$$
\mathbf x_1 = \mathbf S_l\mathbf b,\quad
\mathbf x_2 = \mathbf x_1 + \mathbf P_l V_{l+1}\big(\mathbf P_l^{\mathsf T}(\mathbf b - \mathbf A_l\mathbf x_1)\big),
\quad
V_l(\mathbf b) = \mathbf x_2 + \mathbf S_l(\mathbf b - \mathbf A_l\mathbf x_2),
$$ (eq-la-vcycle)

$V_L$ the Cholesky solve, $\mathbf S_l = p(\mathbf D^{-1}\mathbf A)\mathbf D^{-1}$ the Chebyshev smoother
{footcite}`adams2003` of degree `CHEBYSHEV_DEGREE` over $[\rho_l/\mathrm{CHEBYSHEV\_RATIO},\ \rho_l]$, symmetric and
positive since $\rho_l$ bounds the spectrum. The cycle runs in JAX on the device of the right-hand side.

| Constant (`dyna_jax/linalg/_multigrid.py`) | Value | Role |
|---|---|---|
| `COARSEST` | 2000 | unknowns of a coarsest level |
| `COARSEST_MAX` | 6000 | largest coarsest level accepted |
| `MAX_LEVELS` | 10 | levels, the matrix itself included |
| `RATIO` | 1.5 | least coarsening ratio of a level |
| `RANK` | $10^{-10}$ | relative singular value kept in the tentative prolongator |
| `MARGIN` | 1.1 | factor on the estimate of $\lambda_{\max}(\mathbf D^{-1}\mathbf A)$ |
| `CHEBYSHEV_DEGREE` | 2 | degree of the smoother |
| `CHEBYSHEV_RATIO` | 30 | the smoother acts on $[\rho/30, \rho]$ |
| `SINGULAR` | $10^{-14}$ | relative Cholesky pivot of a coarsest matrix not definite |

**Limits.** Without a strength filter, materials of very different stiffnesses or bodies joined only by contact
springs coarsen as if they were one, and the convergence degrades; a structure not held raises (its rigid modes are in
the coarse space exactly); the near-null space is that of the build coordinates.

(th-la-woodbury)=
## Exact solves on the contact dofs

With a contact (every method but the Lagrange multipliers), the contact forces depend on and act on the free contact
dofs $\mathbf E$ alone ($m$ of them), so that the Jacobian is

$$
\mathbf J = \mathbf B + \mathbf E\mathbf H\mathbf E^{\mathsf T},
$$ (eq-la-contact-jacobian)

$\mathbf B = \mathbf K$ (or the step matrix of an implicit step) sparse and symmetric, $\mathbf H$ a dense $m\times m$
block, not symmetric with friction or large sliding, zero on the open pairs. $\mathbf H$ is read **on the operator
itself**: $\mathbf J_{EE} = (\mathbf J\mathbf e_j)_E$ by products on probe vectors, one per colour of a colouring of
the contact dofs {footcite}`curtis1974,coleman1983` in small sliding and one per contact dof in large sliding, `32`
at a time; then $\mathbf H = \mathbf J_{EE} - \mathbf B_{EE}$. With the factorization of $\mathbf B$ and the columns
$\mathbf Z = \mathbf B^{-1}\mathbf E$, the Sherman-Morrison-Woodbury formula
{footcite}`sherman1950,woodbury1950,golub2013` gives, for any $\mathbf H$,

$$
\mathbf J^{-1}\mathbf b = \mathbf y - \mathbf Z\mathbf H\mathbf C^{-1}\mathbf y_E,
\qquad
\mathbf J^{-\mathsf T}\mathbf b = \mathbf y - \mathbf Z\mathbf C^{-\mathsf T}\mathbf H^{\mathsf T}\mathbf y_E,
\qquad
\mathbf y = \mathbf B^{-1}\mathbf b,\ \mathbf C = \mathbf I + \mathbf Z_E\mathbf H,
$$ (eq-la-woodbury)

$\mathbf Z_E = \mathbf E^{\mathsf T}\mathbf Z$, $\mathbf C$ factorized by LU in JAX (declared singular, and the
solve NaN, when its pivot ratio is below $10^3\varepsilon$). Each solve applies {eq}`eq-la-woodbury` once, checks
{eq}`eq-la-krylov-stop` and refines as {eq}`eq-la-refine`; a residual still above `RESIDUAL_CHECK` times the bound is
a failure, never a silent result. The exact solve is used when $m \le$ `WOODBURY_DOFS` = 1024, $\mathbf Z$ holds at
most `WOODBURY_BYTES` = $2^{28}$ bytes and a solve needs at most `WOODBURY_PROBES` = 128 probes; beyond, the Krylov
wrappers with the preconditioner alone.

**Block Jacobi on the GPU.** With `preconditioner="jacobi"` the wrappers take $\mathbf P\mathbf r = \mathbf r /
\operatorname{diag}\mathbf B$ off $\mathbf E$ and $\mathbf J_{EE}^{-1}\mathbf r_E$ on $\mathbf E$ (its transpose in a
transposed solve; the inverse diagonal of $\mathbf B$ where $\mathbf J_{EE}$ is singular): the springs of the contact,
which the diagonal of $\mathbf B$ does not see, are inverted exactly.

(th-la-limits)=
## Limits

* PARDISO and cuDSS factorize real matrices only; complex matrices go to SuperLU on the host.
* The store bounds the live factorizations: a `jax.vmap` beyond `max_count` cases over values that change the matrix
  needs larger budgets.
* Jacobi-preconditioned Krylov solves may not reach their tolerance on ill-conditioned models (slender, finely
  meshed); the messages say to take the factorization.
* The multigrid has no strength filter and takes symmetric positive definite matrices only.

## Implementation and examples

* Files: `dyna_jax/linalg/sparse.py`, `dyna_jax/assembly/assembler.py`, `dyna_jax/linalg/factorization.py`,
  `dyna_jax/linalg/backends.py`, `dyna_jax/linalg/factor_cache.py`, `dyna_jax/linalg/_multigrid.py`,
  `dyna_jax/analysis/static.py` (`_PreconditionedCG`, `_PreconditionedBiCGStab`, `_FactorizedSolve`,
  `_ContactSolve`).
* Public entries: {py:func}`~dyna_jax.linalg.factorize`, {py:class}`~dyna_jax.linalg.SparseMatrix`,
  {py:class}`~dyna_jax.linalg.SuperLU`, {py:class}`~dyna_jax.linalg.Pardiso`,
  {py:func}`~dyna_jax.linalg.register_backend`, {py:func}`~dyna_jax.linalg.get_backend`,
  {py:data}`~dyna_jax.linalg.STORE`, {py:class}`~dyna_jax.linalg.SingularMatrixError`,
  {py:data}`~dyna_jax.analysis.PRECONDITIONERS`.
* Guides: {doc}`/user_guide/assembly_and_solvers`, {doc}`/user_guide/gpu`, {doc}`/learn/plot_06_assembly`,
  {doc}`/api/transformations`.

```{footbibliography}
```
