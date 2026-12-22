# Model reduction

A reduced model replaces the $n$ dofs of a structure by a few coordinates, the amplitudes of well-chosen shapes. It
keeps the contact nonlinear. It is built once, then each analysis costs a small fraction of the full one. This page
gives the projection, the shapes, and the solution with contact. The symbols are in {ref}`th-notation`.

(th-rd-projection)=
## Projection

**Hypotheses.** Linear materials and small strains, so that $\K$, $\M$ and $\C$ are constant. Contact in small sliding.

**Formulation.** The displacement is a combination of the $m$ columns of a basis $\mathbf B$, plus the known motion
$\mathbf L\mathbf v$ of the imposed displacements of values $\mathbf v$:

$$
\mathbf u = \mathbf B\,\mathbf q + \mathbf L\,\mathbf v .
$$ (eq-rd-ansatz)

The equations are projected on the same shapes (Galerkin's method). Without imposed motion:

$$
\M_r\ddot{\mathbf q} + \C_r\dot{\mathbf q} + \K_r\mathbf q = \mathbf B^{\mathsf T}(\mathbf f + \mathbf f_c),\qquad
\K_r = \mathbf B^{\mathsf T}\K\mathbf B,\quad \M_r = \mathbf B^{\mathsf T}\M\mathbf B,\quad
\C_r = \mathbf B^{\mathsf T}\C\mathbf B .
$$ (eq-rd-operators)

The projection keeps the symmetry. The frequencies of the reduced model are above those of the full one, and go down to
them when the basis grows {footcite}`geradin2015`.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.reduction.reduce`: `reduce(basis, structure, keep=)` gives a
{py:class}`~dyna_jax.reduction.ReducedModel`, `reduce(basis, K)` the small matrix. Guide:
{doc}`/models/reduced_models`.
:::

(th-rd-basis)=
## The shapes

### Free modes

The lowest modes of $(\K, \M)$ ({ref}`th-ep-real`) carry the dynamics up to a frequency. Alone, they are
poor for a local load: a point force needs very many modes.

(th-rd-static-modes)=
### Static modes

They are the static responses to unit forces, and fill this gap:

$$
\boldsymbol\Psi_c = \K^{-1}\mathbf G^{\mathsf T},\qquad
\boldsymbol\Psi_f = \K^{-1}\mathbf F .
$$ (eq-rd-static-modes)

$\boldsymbol\Psi_c$ has one column per direction of each contact pair, with $\mathbf G$ the relative motions of the
pairs. $\boldsymbol\Psi_f$ has one column per value of the loads. With both, the static solution of the reduced
model is that of the full model, to round-off, whatever the contact forces are. One factorization of $\K$ gives all the
columns.

(th-rd-constraint-modes)=
### Constraint modes

When a support is driven by a force ({ref}`th-fe-driven`) and only the contact holds the body,
$\K$ is singular. The driven dofs $m$ are then held, and their unit motions are added to the basis, the rest of the
structure following them {footcite}`craig1968`:

$$
\mathbf R = \begin{bmatrix}\mathbf I\\ -\K_{hh}^{-1}\K_{hm}\end{bmatrix} .
$$ (eq-rd-constraint-modes)

$h$ denotes the other free dofs.

### Homotopy basis

For the stability analysis of a sliding contact, the shapes of {ref}`th-ep-homotopy` add the effect
of friction and damping to the real modes.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.modal_analysis`, {py:func}`~dyna_jax.reduction.static_basis` (the names of the contacts and
`"loads"`), {py:func}`~dyna_jax.reduction.homotopy_basis`. With `cache=` each one is written to a file and read
back while its inputs do not change.
:::

(th-rd-concatenation)=
## One orthonormal basis

**Formulation.** The shapes side by side, $\mathbf X$, may be almost dependent. The basis is $\mathbf B = \mathbf X
\mathbf S$ with $\mathbf B^{\mathsf T}\mathbf A\mathbf B = \mathbf I$, where $\mathbf A$ is $\K$ or $\M$.

**Algorithm.**

1. Compute the products of the shapes, $\mathbf X^{\mathsf T}\mathbf A\mathbf X$, and scale them to a unit diagonal by
   $\mathbf D^{-1}$, with $\mathbf D^2$ the diagonal.
2. Diagonalize: $\mathbf D^{-1}\mathbf X^{\mathsf T}\mathbf A\mathbf X\mathbf D^{-1} = \mathbf V\mathbf e
   \mathbf V^{\mathsf T}$ {footcite}`golub2013`.
3. Drop the directions whose $e_i$ is below $10^{-12}$ times the largest: they bring nothing new.
4. Return $\mathbf B = \mathbf X\,\mathbf D^{-1}\mathbf V\mathbf e^{-1/2}$.

With $\mathbf A = \K$ the reduced stiffness is the identity. The constraint modes may have no strain energy: take
$\mathbf A = \M$ when there are some.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.reduction.concatenate_basis` with `orthonormal=K`, `orthonormal=M`, or `None` to keep the columns
as they are.
:::

(th-rd-static)=
## Solution with contact

**Formulation.** The contact forces depend only on the relative motions of the pairs, $\mathbf r = \mathbf W\mathbf q +
\mathbf r_0$, with $\mathbf W = \mathbf G\mathbf B$. The equilibrium

$$
\mathbf S\,\mathbf q = \mathbf b + c\,\mathbf W^{\mathsf T}\mathbf F(\mathbf r)
$$ (eq-rd-residual)

is written with $\mathbf S = \K_r$ and $c = 1$ in statics, and with the step matrix {eq}`eq-ti-step-matrix` and $c =
c_u$ in an implicit step. $\mathbf F$ is the pair law of {doc}`contact`. Multiplying by $\mathbf W\mathbf S^{-1}$
leaves an equation on $\mathbf r$ alone:

$$
\mathbf r - \mathbf r_{\text{lin}} - c\,\mathbf Y\,\mathbf F(\mathbf r) = \mathbf 0,\qquad
\mathbf Y = \mathbf W\mathbf S^{-1}\mathbf W^{\mathsf T},\qquad
\mathbf r_{\text{lin}} = \mathbf W\mathbf S^{-1}\mathbf b + \mathbf r_0 .
$$ (eq-rd-rows)

**Algorithm.** $\mathbf S^{-1}$ and $\mathbf Y$ are computed once per transient analysis, and once per increment in
statics. Newton's method then solves {eq}`eq-rd-rows`, with the matrix $\mathbf I - c\,\mathbf Y\mathbf D$, where
$\mathbf D = \partial\mathbf F/\partial \mathbf r$. Everything is dense and small, in pure JAX, so it suits the GPU
and `jax.vmap`.

With constraint modes $\K_r$ may be singular: the contact alone holds the body. The stiffness of the pairs closed at the
start is then added to $\mathbf S$ and taken off the law, which leaves the solution unchanged. At least one pair must be
closed or touching at the start.

**What stays live.** The loads, the imposed displacements, the friction, the gap, the penalty and the drive remain named
values of the reduced model. The materials, the elements and the damping are frozen in the matrices: reduce again to
change them.

**Limits.**

* Penalty or augmented Lagrangian, in small sliding on linear facets. `linearize` and the central differences take the
  penalty only.
* The basis is yours to choose: compare a few results with the full model, and increase the number of modes.
* One step size per analysis with generalized-alpha.

:::{admonition} In DynaJAX
:class: tip
{py:func}`~dyna_jax.analysis.static_analysis`, {py:func}`~dyna_jax.analysis.transient_analysis` and
{py:func}`~dyna_jax.analysis.linearize` take the {py:class}`~dyna_jax.reduction.ReducedModel` in place of the structure.
:::

## Derivatives

The analyses of a reduced model are differentiable with respect to its live values. The basis itself is computed outside
JAX, so no derivative goes through it. To differentiate with respect to a modulus on a fixed basis, project
differentiable matrices: `reduce(basis, structure.stiffness({"steel.E": E}))`.

```{footbibliography}
```
