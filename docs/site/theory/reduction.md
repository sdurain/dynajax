# Model reduction

A reduced model replaces the $n$ free dofs of a structure by $m\ll n$ generalized coordinates on a basis
$\mathbf B\in\mathbb R^{n\times m}$, the Ritz-Galerkin projection of the equations of motion. DynaJAX builds the basis
from **free modes**, **static modes of the contact** and **static modes of the loads** (plus constraint modes when
needed), makes it orthonormal, and projects the structure into a {py:class}`~dyna_jax.reduction.ReducedModel` whose
contact stays **nonlinear** on the rows of its pairs. The chain is

```text
modal   = dj.analysis.modal_analysis(K, M, 50, cache=...)                       # Phi, the free modes
static  = dj.reduction.static_basis(structure, ["rub", "loads"], cache=...)     # K^-1 G^T, K^-1 F
basis   = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)  # B^T K B = I
reduced = dj.reduction.reduce(basis, structure, keep="TOP")                     # ReducedModel
```

The notation is that of {ref}`th-notation`.

(th-rd-projection)=
## Ritz-Galerkin projection

**Hypotheses.** Linear elasticity in small strains (the stiffness, mass and damping are constant), contact in small
sliding on linear facets (constant rows $\mathbf G$ of the relative motions of the pairs), loads that are combinations
of declared load patterns. The displacement is sought as

$$
\mathbf u = \sum_j v_j\,\mathbf L_j + \mathbf B\,\mathbf q ,
$$ (eq-rd-ansatz)

$\mathbf L_j$ the liftings of the imposed displacements (outside the basis) with values $v_j$, and the virtual
displacements are taken in the same space (Galerkin). The reduced operators are

$$
\mathbf K_r = \mathbf B^{\mathsf T}\mathbf K\mathbf B,\quad \mathbf M_r = \mathbf B^{\mathsf T}\mathbf M\mathbf B,\quad
\mathbf C_r = \mathbf B^{\mathsf T}\mathbf C\mathbf B,\quad \mathbf W = \mathbf G\mathbf B,\quad
\mathbf f_r = \mathbf B^{\mathsf T}\mathbf F ,
$$ (eq-rd-operators)

plus the couplings with the liftings ($\mathbf B^{\mathsf T}\mathbf K\mathbf L$, $\mathbf B^{\mathsf T}\mathbf M\mathbf
L$, $\mathbf B^{\mathsf T}\mathbf C\mathbf L$ and the blocks $\mathbf L^{\mathsf T}\mathbf K\mathbf L$, ...), the
projections of the initial velocities, and the rows of $\mathbf B$ at the kept nodes (the contact supports, the loaded
nodes, `keep=`). The Galerkin projection keeps the symmetry and the definiteness of $\mathbf K$ and $\mathbf M$; by the
Rayleigh-Ritz principle, the eigenvalues of $(\mathbf K_r, \mathbf M_r)$ bound those of $(\mathbf K, \mathbf M)$ from
above, rank by rank {footcite}`geradin2015`.

(th-rd-basis)=
## The blocks of the basis

**Free modes** $\boldsymbol\Phi$: the lowest eigenpairs of $(\mathbf K, \mathbf M)$ ({doc}`eigenproblems`), which
represent the dynamics below a cut-off frequency.

**Static modes of the contact** ({py:func}`~dyna_jax.reduction.static_basis` with the name of a contact):

$$
\boldsymbol\Psi = \mathbf K^{-1}\mathbf G^{\mathsf T},
$$ (eq-rd-contact-modes)

one column per direction of each pair: the static response to a unit force at each pair, which the free modes miss
(the local deformation under the contact). They make the reduced model exact for the static contact problem.

**Static modes of the loads** (`"loads"`): $\boldsymbol\Psi_f = \mathbf K^{-1}\mathbf F$, one column per named value of
a force, a pressure, a gravity, an imposed displacement (its load $-\mathbf K_{fp}\mathbf L$) and a right-hand side
of a linear relation ($\mathbf F$ the derivative of the linear load in these values). With $\boldsymbol\Psi$ and
$\boldsymbol\Psi_f$, the static solution of the reduced model equals that of the full model whenever the contact forces
and the loads are those of the pairs and the declarations.

**Constraint modes.** A body held only by a support driven by a force together with the contact has a singular
$\mathbf K$: the masters of those supports are then held ($\mathbf K_h$, a fixed-interface basis in the sense of Craig
and Bampton {footcite}`craig1968`), every static column is zero there, and their constraint modes

$$
\mathbf R = \begin{bmatrix}\mathbf I\\ -\mathbf K_h^{-1}\mathbf K_{hm}\end{bmatrix}
$$ (eq-rd-constraint-modes)

are appended (the motion of each master with the rest free: a rigid motion of the body, of no stiffness).

**Algorithm.** One factorization of $\mathbf K$ on the free dofs (the symmetric-definite path of
{py:func}`~dyna_jax.linalg.factorize`, the default host backend) gives every column, solved in blocks of 256
right-hand sides (`CHUNK`).

(th-rd-concatenation)=
## Concatenation and orthonormalization

{py:func}`~dyna_jax.reduction.concatenate_basis` (`blocks, *, orthonormal, tol=1e-12`) puts the blocks side by side,
$\mathbf X\in\mathbb R^{n\times c}$, and with `orthonormal=A` ($\mathbf K$ or $\mathbf M$; `None` keeps them side by
side) returns $\mathbf B = \mathbf X\mathbf T$ with $\mathbf B^{\mathsf T}\mathbf A\mathbf B = \mathbf I$:

1. the Gram matrix $\mathbf G_X = \mathbf X^{\mathsf T}\mathbf A\mathbf X$ (block products, exactly symmetrized);
2. scaled to a unit diagonal, $\mathbf D^{-1}\mathbf G_X\mathbf D^{-1}$, $\mathbf D = \operatorname{diag}(\mathbf
   G_X)^{1/2}$ (each column of unit energy);
3. its eigendecomposition $\mathbf V\,\mathbf s\,\mathbf V^{\mathsf T}$ (`eigh`); the directions with $s_i <
   \texttt{tol}\cdot\max s$ (`DEPENDENT` = $10^{-12}$) and the columns of no energy are dropped;
4. $\mathbf T = \mathbf D^{-1}\mathbf V\mathbf s^{-1/2}$ and $\mathbf B = \mathbf X\mathbf T$, formed in place by blocks
   of 4096 rows.

This is an orthonormalization by the eigenvectors of the Gram matrix, robust to nearly dependent blocks (a complete set
of modes leaves the static modes dependent to round-off) {footcite}`golub2013`. With `orthonormal=K`, $\mathbf K_r =
\mathbf I$: the projection takes it as the identity when $\|\mathbf K_r - \mathbf I\|$ is below $10^{-9}$ (`IDENTITY`),
dense otherwise (constraint modes, an $\mathbf M$-orthonormal basis).

(th-rd-static)=
## The reduced model with contact

{py:func}`~dyna_jax.reduction.reduce` of a structure returns a {py:class}`~dyna_jax.reduction.ReducedModel` that the
analyses take in place of the structure ({py:func}`~dyna_jax.analysis.static_analysis`,
{py:func}`~dyna_jax.analysis.transient_analysis`, {py:func}`~dyna_jax.analysis.linearize`). Its equilibrium is

$$
\mathbf R(\mathbf x) = \mathbf S(\mathbf x - \mathbf x_0) + \mathbf g - c\,\mathbf W^{\mathsf T}\mathbf F(\mathbf
W\mathbf x + \mathbf r_0) = \mathbf 0 ,
$$ (eq-rd-residual)

$\mathbf F$ the same pair law as the full model ({doc}`contact`) at the relative motions $\mathbf r = \mathbf W\mathbf
x + \mathbf r_0$ ($\mathbf r_0$ from the liftings). In statics $\mathbf S = \mathbf K_r$, $\mathbf x_0 = \mathbf 0$,
$\mathbf g = -\mathbf f_r$, $c = 1$; in an implicit generalized-alpha step $\mathbf S = c_a\mathbf M_r + c_v\mathbf C_r
+ c_u\mathbf K_r$, $c = c_u$ ({doc}`time_integration`). The Jacobian is $\mathbf J = \mathbf S - c\,\mathbf
W^{\mathsf T}\operatorname{blockdiag}(\mathbf D)\mathbf W$.

**Newton on the rows of the pairs.** The contact acts on the $p$ rows of $\mathbf W$ only, so the problem is solved
there: with $\mathbf x_{\text{lin}} = \mathbf x_0 - \mathbf S^{-1}\mathbf g$, $\mathbf r_{\text{lin}} = \mathbf W\mathbf
x_{\text{lin}} + \mathbf r_0$, $\mathbf Z = \mathbf S^{-1}\mathbf W^{\mathsf T}$ and $\mathbf Y = \mathbf W\mathbf Z$,

$$
\mathbf x = \mathbf x_{\text{lin}} + c\,\mathbf Z\,\mathbf F(\mathbf r),\qquad
\boldsymbol\Phi(\mathbf r) = \mathbf r - \mathbf r_{\text{lin}} - c\,\mathbf Y\mathbf F(\mathbf r) = \mathbf 0,
\qquad \frac{\partial\boldsymbol\Phi}{\partial\mathbf r} = \mathbf I - c\,\mathbf Y\mathbf D .
$$ (eq-rd-rows)

$\mathbf S^{-1}$ is an explicit dense inverse (computed once per analysis: one step size per analysis), so that every
operation is a product, in pure JAX, also on the GPU. The Newton starts from the stuck trial, takes whole steps and
then Armijo halvings (as the full model), and in time keeps its tangent across steps while the statuses do not change
(low-rank updates for a few changed pairs, a fresh inverse after a fixed number of steps). When $\mathbf K_r$ is
singular on the motions that only the contact holds, the equation is shifted by a penalty on the pairs, invertible
while one pair holds what $\mathbf K_r$ does not.

**Explicit steps.** Central differences on a reduced model take its exact critical step,
$h = 0.9\cdot 4/(c + \sqrt{c^2 + 4\omega^2})$ with $\omega^2 = \lambda_{\max}(\mathbf K_r + \mathbf W^{\mathsf
T}k\mathbf W, \mathbf M_r)$ and $c = \lambda_{\max}(\mathbf C_r, \mathbf M_r)$, instead of the bound of the full model.

**Frozen and live values.** $\mathbf K_r$, $\mathbf M_r$, $\mathbf C_r$ are computed once: the values of the
materials, the elements and the damping are **frozen** (`FROZEN`, refused by the analyses of a reduced model; reduce
again for new ones). The **live** values stay named values of the reduced model: loads, imposed displacements,
friction, gap, penalty, drive, rigid values, initial velocities.

**Cache.** `cache=` of `modal_analysis` and `static_basis` stores the results as `.npz` files keyed by a
SHA-256 of the inputs, the settings and the source code of the solvers: another key computes again (the files are
caches, not a format).

**Validation.** On the model of the pin-disc friction bench of the author's PhD thesis (337 074 free dofs, 1379
reduced dofs: 50 modes, 1323 static modes of the contact and 6 of the loads), the 50 frequencies of the reduced model
match those of the thesis code to $5.6\times10^{-10}$, and the basis matches a global basis written with SciPy to
principal angles of $3.2\times10^{-13}$.

:::{admonition} Differentiability
:class: dj-differentiable
The basis is built on the host (NumPy, SciPy) **without derivative**: {py:func}`~dyna_jax.reduction.static_basis`,
{py:func}`~dyna_jax.reduction.concatenate_basis` and {py:func}`~dyna_jax.reduction.reduce` of a structure raise under
`jax.jit`, `jax.vmap` and `jax.grad`, and so does `modal_analysis(cache=...)`. The analyses of a reduced model are
differentiable in its live values (friction, gap, penalty, drive, loads...): the root {eq}`eq-rd-rows` is a
`jax.custom_jvp` whose tangent solves with the exact inverse $\mathbf J^{-1}\mathbf y = \mathbf S^{-1}\mathbf y +
c\,\mathbf Z\mathbf D(\mathbf I - c\,\mathbf Y\mathbf D)^{-1}\mathbf Z^{\mathsf T}\mathbf y$ (the push-through form of
Woodbury's identity), in a `custom_linear_solve` transposed in reverse mode, to second order. The projection of a
matrix, `reduce(basis, K)`, is plain JAX: to differentiate in a modulus, project differentiable matrices,
`jax.jacfwd(lambda E: reduce(basis, structure.stiffness({"steel.E": E})))` ($\mathbf K_r$ is affine in $E$).
:::

## Limits

* The basis is fixed: a value of a material, an element or a damping changed requires a new reduction; no
  derivative crosses the basis.
* Contacts: small sliding on linear facets, `"penalty"` or `"augmented"`; refused with large sliding, Lagrange
  multipliers and a GPU backend for the static basis; the structure must be held (or the driven supports give
  constraint modes).
* One step size per transient of a reduced model; the Diffrax solvers take the frictionless penalty only.
* No Guyan condensation and no Craig-Bampton substructuring of interfaces are offered beyond the constraint modes
  above; the quality of the basis (the number of modes) is the user's choice.

## Implementation and examples

* Files: `dyna_jax/reduction/basis.py` (`static_basis`, `concatenate_basis`), `dyna_jax/reduction/projection.py`
  (`reduce`), `dyna_jax/reduction/reduced.py` (`ReducedModel`, `FROZEN`, `IDENTITY`), `dyna_jax/reduction/_cache.py`,
  `dyna_jax/analysis/_reduced.py` (Newton on the pair rows, the implicit derivative, the step).
* Public entries: {py:func}`~dyna_jax.reduction.static_basis`, {py:class}`~dyna_jax.reduction.StaticBasis`,
  {py:func}`~dyna_jax.reduction.concatenate_basis`, {py:data}`~dyna_jax.reduction.DEPENDENT`,
  {py:func}`~dyna_jax.reduction.reduce`, {py:class}`~dyna_jax.reduction.ReducedModel`.
* Examples: {doc}`/user_guide/reduction`, {doc}`/howto/reduced_model`, {doc}`/examples/CEA_homotopique`,
  {doc}`/examples/CEA_temporal_comparaison`.

```{footbibliography}
```
