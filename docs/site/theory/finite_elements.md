# Finite elements of the continuum

This page states the discretization of a continuous body in DynaJAX: the weak form, the isoparametric cells and
their quadrature rules, the element matrices computed from the energy of a law, their assembly, the mass and the
loads, the planar hypotheses, the two modified rules (B-bar and reduced integration), the recovery of the stresses,
and the conditions on the dofs (prescribed displacements, linear relations, connections, bonds, local frames). The
beams, shells, springs and point masses are in {doc}`structural_elements`, the laws in {doc}`constitutive_laws`.
The notation is that of {ref}`th-notation`.

(th-fe-weak-form)=
## Elastostatics and elastodynamics

**Physical problem.** A body $\Omega$ loaded by body forces $\boldsymbol b$ and tractions $\bar{\boldsymbol t}$ on
$\Gamma_t$, its displacement prescribed on $\Gamma_u$, at rest or in motion from an initial displacement and velocity.

**Hypotheses.** Small displacements and strains ($\boldsymbol\varepsilon = \operatorname{sym}\nabla\boldsymbol u$,
the equilibrium written on the initial geometry); a law given by an energy density
$\psi(\boldsymbol\varepsilon;\boldsymbol\theta)$ ({doc}`constitutive_laws`).

**Governing equations.** Balance of momentum, boundary and initial conditions:

$$
\nabla\cdot\boldsymbol\sigma + \boldsymbol b = \rho\,\ddot{\boldsymbol u}\ \text{in }\Omega,\qquad
\boldsymbol u = \bar{\boldsymbol u}\ \text{on }\Gamma_u,\qquad
\boldsymbol\sigma\boldsymbol n = \bar{\boldsymbol t}\ \text{on }\Gamma_t,\qquad
\boldsymbol\sigma = \frac{\partial\psi}{\partial\boldsymbol\varepsilon}.
$$ (eq-fe-strong)

**Weak form.** For every virtual displacement $\delta\boldsymbol u$ that vanishes on $\Gamma_u$,

$$
\int_\Omega \rho\,\ddot{\boldsymbol u}\cdot\delta\boldsymbol u\,\mathrm d\Omega
+ \int_\Omega \boldsymbol\sigma : \delta\boldsymbol\varepsilon\,\mathrm d\Omega
= \int_\Omega \boldsymbol b\cdot\delta\boldsymbol u\,\mathrm d\Omega
+ \int_{\Gamma_t}\bar{\boldsymbol t}\cdot\delta\boldsymbol u\,\mathrm d\Gamma .
$$ (eq-fe-weak)

It is the stationarity of the action $\int_{t_0}^{t_1}(T - \Pi)\,\mathrm dt$ (Hamilton's principle), with the kinetic
energy $T = \tfrac12\int_\Omega\rho|\dot{\boldsymbol u}|^2$ and the potential $\Pi = \int_\Omega\psi\,\mathrm d\Omega -
W_{\text{ext}}$; at rest, the stationarity of $\Pi$ {footcite}`hughes2000,zienkiewicz2013`. DynaJAX computes the
internal forces as the gradient of the discrete $\int_\Omega\psi$, never from a stress written by hand.

**Discretization.** With $\boldsymbol u^h = \sum_a N_a\mathbf u_a$ the weak form becomes

$$
\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf f_{\text{int}}(\mathbf u) = \mathbf f(t),\qquad
\mathbf f_{\text{int}} = \frac{\partial}{\partial\mathbf u}\sum_e\sum_q \psi(\boldsymbol\varepsilon_q)\,\mathrm dV_q ,
$$ (eq-fe-semidiscrete)

$\mathbf C$ the damping of {ref}`th-fe-damping`; $\mathbf f_{\text{int}} = \mathbf K\mathbf u$ for a linear law. Its
time integration is in {doc}`time_integration`, its static and nonlinear solution in {doc}`nonlinear_solvers`.

(th-fe-interpolation)=
## Isoparametric interpolation

Every cell maps a reference element of parent coordinates $\boldsymbol\xi$ with the same shape functions as the
displacement:

$$
\boldsymbol x(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\boldsymbol x_a,\qquad
\mathbf J = \frac{\partial\boldsymbol x}{\partial\boldsymbol\xi},\qquad
\frac{\partial N_a}{\partial\boldsymbol x} = \frac{\partial N_a}{\partial\boldsymbol\xi}\,\mathbf J^{-1},\qquad
\mathrm dV_q = w_q\det\mathbf J(\boldsymbol\xi_q).
$$ (eq-fe-isoparametric)

The node order of each cell is that of VTK (the readers of `dyna_jax.exchange` convert to it). Four families of shape
functions serve every cell:

```{list-table}
:header-rows: 1
:widths: 24 22 54

* - Family
  - Cells
  - Shape functions
* - multilinear on $[-1,1]^d$
  - line2, quad4, hex8
  - $N_a = \prod_i(1 + \xi_i\xi_{a,i})/2^d$
* - serendipity on $[-1,1]^d$
  - line3, quad8, hex20
  - corner $a$: $\prod_i(1+\xi_i\xi_{a,i})\,(\sum_i\xi_i\xi_{a,i} - d + 1)/2^d$; mid-edge node of direction $j$:
    $(1-\xi_j^2)\prod_{i\ne j}(1+\xi_i\xi_{a,i})/2^{d-1}$
* - linear on the unit simplex
  - tri3, tet4
  - the barycentric coordinates $\lambda_i$, $(1-\sum\xi, \xi_1,\dots,\xi_d)$
* - quadratic on the unit simplex
  - tri6, tet10
  - corner $\lambda_i(2\lambda_i - 1)$, mid-edge node $4\lambda_i\lambda_j$
```

The reference element of a cell type, its points, weights, shape functions and extrapolation matrix, is
{py:func}`~dyna_jax.elements.reference_element`. Implementation: `dyna_jax/elements/reference.py` and one module per
cell (`hex8.py`, `tet10.py`, ...).

(th-fe-quadrature)=
## Quadrature

Each cell has one default rule, used for the stiffness, the mass and the loads; the rules are exact for the
consistent mass of an affine cell, which needs twice the degree of the stiffness.

```{list-table}
:header-rows: 1
:widths: 14 26 60

* - Cell
  - Rule (degree)
  - Points (parent coordinates) and weights
* - tet4
  - 4 points (2)
  - $(b,b,b)$, $(a,b,b)$, $(b,a,b)$, $(b,b,a)$, $a = 0.5854101966249685$, $b = 0.1381966011250105$, $w = 1/24$
* - tet10
  - Walkington's 14 points (5)
  - two orbits $(a,a,a,1-3a)$: $a_1 = 0.09273525031089085$, $w_1 = 0.012248840519393544$; $a_2 =
    0.31088591926330034$, $w_2 = 0.018781320953002337$; one orbit $(b,b,\tfrac12-b,\tfrac12-b)$: $b =
    0.4544962958743485$, $w_3 = 0.007091003462847189$ (barycentric)
* - tri3
  - 3 points (2)
  - $(\tfrac16,\tfrac16)$, $(\tfrac23,\tfrac16)$, $(\tfrac16,\tfrac23)$, $w = 1/6$
* - tri6
  - Radon's 7 points (5)
  - the centroid, $w = 9/80$ (times the area $1/2$); orbits $(a,a,1-2a)$, $a = (6\mp\sqrt{15})/21$, $w =
    (155\mp\sqrt{15})/2400$
* - hex8, quad4, line2
  - Gauss-Legendre $2^d$ (3)
  - $\pm1/\sqrt3$ per direction
* - hex20, quad8, line3
  - Gauss $3^d$ (5); reduced $2^d$
  - $0$, $\pm\sqrt{3/5}$ per direction
```

All points lie inside their cell and all weights are positive. On a tri3 in axisymmetry the mass $\rho N_aN_b r$ is of
degree 3: its total is exact, its entries are not. On curved cells no rule is exact: the rules are those of the
straight-edged cell.

(th-fe-element-matrices)=
## Element matrices from the energy

**Algorithm.** For one cell $e$ of nodes $\mathbf x_e$ and displacements $\mathbf u_e$:

1. at each point $q$, the geometry {eq}`eq-fe-isoparametric` and the displacement gradient $\nabla\boldsymbol u_q =
   \sum_a\mathbf u_a\otimes\partial N_a/\partial\boldsymbol x$, completed to 3 x 3 for a planar cell
   ({ref}`th-fe-planar`);
2. the material tangent at the point, $\mathbb C_q = \partial^2\psi(\operatorname{sym}\boldsymbol G)/\partial\boldsymbol
   G^2$ at $\boldsymbol G = \nabla\boldsymbol u_q$, by `jax.hessian` on the 3 x 3 x 3 x 3 entries;
3. the contraction

$$
K_{e,\,ai\,bk} = \sum_q \mathrm dV_q\,\frac{\partial N_a}{\partial x_j}(\boldsymbol\xi_q)\,
\mathbb C_{q,\,ijkl}\,\frac{\partial N_b}{\partial x_l}(\boldsymbol\xi_q),\qquad
M_{e,\,ai\,bk} = \sum_q \mathrm dV_q\,\rho\,N_a(\boldsymbol\xi_q)N_b(\boldsymbol\xi_q)\,\delta_{ik} .
$$ (eq-fe-element-matrices)

Automatic differentiation is applied at the material point only, on 9 entries, never to the cell or the assembled
energy: the contraction is an explicit `einsum`. For a law whose energy is quadratic at fixed parameters (the linear
laws, `_LINEAR` in `dyna_jax/elements/materials.py`) the energy of the cell is exactly $\tfrac12\mathbf u_e^{\mathsf T}
\mathbf K_e\mathbf u_e$, so its internal force is $\mathbf K_e\mathbf u_e$, computed with the cell matrices once per
analysis. The isotropic law is homogeneous of degree one in $E$,

$$
\mathbf K_e(E,\nu) = E\,\mathbf K_e(1,\nu),
$$ (eq-fe-scale)

so that a batch over $E$ (`jax.vmap`) shares one $\mathbf K_e(1,\nu)$ per cell; the orthotropic law has no such scale. A
law added to the library without being declared linear keeps the gradient of its energy.

:::{admonition} Differentiability
:class: dj-differentiable
$\mathbf K_e$, $\mathbf M_e$ and the internal forces are JAX functions of the coordinates $\mathbf x_e$ (through
$\mathbf J$ and $\det\mathbf J$), of every parameter of the law, of $\rho$ and of the thickness: `jax.jvp` and
`jax.vjp` pass through them with no rule written by hand. The derivative with respect to the nodes is that of the
shape optimization; it is not defined where $\det\mathbf J = 0$.
:::

Implementation: `dyna_jax/elements/solid.py` ({py:func}`~dyna_jax.elements.solid.stiffness_matrix`,
{py:func}`~dyna_jax.elements.solid.mass_matrix`, {py:func}`~dyna_jax.elements.solid.material_tangent`). Examples:
{doc}`/learn/plot_03_shape_functions_and_quadrature`, {doc}`/learn/plot_04_materials_as_energies`.

(th-fe-assembly)=
## Assembly

**Pattern.** The sparsity of $\mathbf K$ is that of the node pairs of the cells: the unique (row node, column node)
pairs, each a $d\times d$ block (64 pairs for a hex8 instead of 576 dof pairs). The matrix is stored in compressed
columns; the entry (row dof $di+a$, column dof $dj+b$) of the pair $k$ of column node $j$ sits at the closed position
$d^2p_j + d\,n_jb + d(k - p_j) + a$, $p_j$ the first pair of column node $j$ and $n_j$ its number of row nodes.

**Values.** The cell blocks are gathered by the index of their pair and summed by `jax.ops.segment_sum`; the free dofs
are then selected (prescribed dofs removed, {ref}`th-fe-dirichlet`). The pattern is built once on the host; the values
are a JAX function of the cell matrices, differentiable and batched by `jax.vmap`. With linear relations the assembly
gives $\mathbf T^{\mathsf T}\mathbf K\mathbf T$ by weights on the same principle ({ref}`th-fe-relations`).
Implementation: `dyna_jax/assembly/assembler.py`, `dyna_jax/linalg/sparse.py`; public entries
{py:class}`~dyna_jax.assembly.Assembler`, {py:meth}`~dyna_jax.model.Structure.stiffness`. Example:
{doc}`/learn/plot_06_assembly`.

(th-fe-mass)=
## Consistent and lumped mass

The consistent mass is {eq}`eq-fe-element-matrices`. The lumped mass is diagonal, its entry at node $a$:

$$
m_a = \rho\int_{\Omega_e} N_a\,\mathrm dV\ \ \text{(linear cells)},\qquad
m_a = \rho\int_{\Omega_e} N_a^2\,\mathrm dV\;
\frac{\int_{\Omega_e}\mathrm dV}{\sum_b\int_{\Omega_e} N_b^2\,\mathrm dV}\ \ \text{(hex20, tet10, quad8, tri6)} .
$$ (eq-fe-lumped)

The row sums of the linear cells are positive; those of the quadratic cells are not (a corner of a hex20 has a
negative row sum), so these take the diagonal scaling of Hinton, Rock and Zienkiewicz {footcite}`hinton1976`, positive
at every node and of the exact total mass. The thickness multiplies both in plane, $2\pi r$ in axisymmetry. The
lumped mass is the default of the explicit integration ({doc}`time_integration`). Implementation:
`dyna_jax/model/structure.py` (`_cell_masses`), {py:meth}`~dyna_jax.model.Structure.mass`.

(th-fe-loads)=
## Loads

* **Nodal forces and moments**, on the dofs of a region ({py:meth}`~dyna_jax.model.Setup.force`).
* **Gravity** ({py:meth}`~dyna_jax.model.Setup.gravity`): node $a$ of a cell takes $\rho\,\boldsymbol g\,V_a$, $V_a =
  \int_{\Omega_e}N_a\,\mathrm dV$, the row sums of the consistent mass of unit density. Their sum is the volume of the
  cell, exact for the default rule of every cell; on an affine cell a corner takes $-V/8$ (hex20), $-V/12$ (quad8),
  $-V/20$ (tet10) or $0$ (tri6).
* **Pressure** ({py:meth}`~dyna_jax.model.Setup.pressure`), positive into the material: node $a$ of a facet takes

$$
\mathbf f_a = -p\,\mathbf A_a,\qquad \mathbf A_a = \int_{\Gamma_e} N_a\,\boldsymbol n\,\mathrm dS
= \int N_a\,(\boldsymbol t_\xi\times\boldsymbol t_\eta)\,\mathrm d\xi\,\mathrm d\eta ,
$$ (eq-fe-pressure)

the area vectors of the facet, integrated exactly by the facet's own rule on curved and warped facets too (an integrand
of degree 1 on a tri3 facet, 4 on a tri6, 2 and 5 per direction on a quad4 and a quad8). The facets are those of
the initial geometry: the pressure does not follow their motion.

Implementation: `dyna_jax/elements/surface.py` ({py:func}`~dyna_jax.elements.surface.area_vectors`),
`dyna_jax/elements/solid.py` ({py:func}`~dyna_jax.elements.solid.nodal_volumes`),
{py:meth}`~dyna_jax.model.Structure.load`. Example: {doc}`/learn/plot_05_boundary_conditions_and_loads`.

(th-fe-planar)=
## Planar hypotheses

A planar cell (tri3, tri6, quad4, quad8) completes its 2 x 2 gradient to 3 x 3, so that the 3D law serves:

* **Plane strain**: $\varepsilon_{zz} = \varepsilon_{xz} = \varepsilon_{yz} = 0$; every integral times the
  thickness $t$ (keyword `thickness`, 1.0 by default).
* **Plane stress**: $\sigma_{zz} = \partial\psi/\partial\varepsilon_{zz} = 0$, $\varepsilon_{zz}$ eliminated at each
  point by one Newton step from $\varepsilon_{zz} = 0$,

$$
\varepsilon_{zz} = -\frac{\partial_{zz}\psi(\boldsymbol\varepsilon)|_{\varepsilon_{zz}=0}}
{\partial^2_{zz}\psi(\boldsymbol\varepsilon)|_{\varepsilon_{zz}=0}} ,
$$ (eq-fe-plane-stress)

  exact for a quadratic energy, whose tangent is the Schur complement of $\mathbb C$ on $zz$ ($E/(1-\nu^2)$ for the
  isotropic law); the laws that are not quadratic are in {doc}`constitutive_laws`.
* **Axisymmetric**: $x$ is the radius $r\ge0$; the hoop strain $\varepsilon_{\theta\theta} = u_r/r = \sum_a (N_a/r)\,
  u_{a,r}$ fills the entry $[2,2]$; every integral is over the whole revolution, $\mathrm dV_q = 2\pi r_q\,w_q\det
  \mathbf J_q$. The stiffness takes the cross terms of the hoop strain with the in-plane gradient and
  $\mathbb C_{2222}(N_a/r)(N_b/r)$.

With the operator $\mathsf G_{a,ijk}$, $(\nabla\boldsymbol u)_{ij} = \sum_a\mathsf G_{a,ijk}u_{ak}$ ($\delta_{ik}
\partial N_a/\partial x_j$, plus $N_a/r$ at $ij = 22$, $k = r$ in axisymmetry), the stiffness of every hypothesis is
$K_{e,ak\,bl} = \sum_q\mathrm dV_q\,\mathsf G_{a,ijk}\mathbb C_{ijmn}\mathsf G_{b,mnl}$. Implementation:
`dyna_jax/elements/solid.py` (`HYPOTHESES`, {py:func}`~dyna_jax.elements.solid.measure`), the hypothesis given by
`formulation=` of {py:meth}`~dyna_jax.model.Setup.elements`. Guide: {doc}`/user_guide/elements`.

(th-fe-bbar)=
## Mean dilatation (B-bar) of the hex8

**Problem.** The full $2\times2\times2$ rule of the hex8 locks as $\nu\to\tfrac12$: the incompressibility imposed at
8 points per cell is too many constraints {footcite}`nagtegaal1974`.

**Method** {footcite}`hughes1980`. The dilatation of each point is replaced by its mean over the cell:

$$
\mathbf m_a = \frac{\sum_q \mathrm dV_q\,\partial N_a/\partial\boldsymbol x(\boldsymbol\xi_q)}{\sum_q \mathrm dV_q},
\qquad \bar\theta = \sum_a\mathbf m_a\cdot\mathbf u_a,\qquad
\nabla\boldsymbol u_q \leftarrow \nabla\boldsymbol u_q + \tfrac13\bigl(\bar\theta - \operatorname{tr}\nabla
\boldsymbol u_q\bigr)\boldsymbol I .
$$ (eq-fe-bbar)

The modified operator is $\mathsf G_{a,ijk} + \delta_{ij}P_{q,ak}$ with $P_{q,ak} = (m_{ak} - \partial N_a/\partial
x_k(\boldsymbol\xi_q))/3$, contracted with $\mathbb C$ as in {eq}`eq-fe-element-matrices`. The deviatoric strain and
the shear stay those of the point; the pressure is one per cell.

**Properties.** It passes the patch test, lifts the volumetric locking and leaves no spurious mode
(`tests/test_bbar.py`); it does not lift the shear locking in bending. **Limits.** `integration="bbar"` is refused on
a declaration holding other cells than hex8. The mass, the gravity and the cell volume
keep the full rule.

(th-fe-reduced)=
## Reduced integration

`integration="reduced"` integrates the stiffness, the energy, the internal forces, the lifting and the stresses of
hex20 and quad8 cells with the $2^d$ Gauss rule {footcite}`zienkiewicz1971`; the mass, the gravity and the cell volume
keep the full rule. It is refused on hex8 and quad4 (one point: zero-energy modes, and DynaJAX has **no
stabilization**). **Limits** (`tests/test_reduced_integration.py`): a hex20 alone, a column of hex20 one cell across,
or a quad8 alone has spurious zero-energy modes that a support does not hold; the build logs these cells at WARNING
level. A hex20 with curved edges integrates the internal forces of a linear field only to the square of its curvature.
A linear cell (hex8, tet4, quad4, tri3) under full integration locks as $\nu\to\tfrac12$ (but in plane stress).

(th-fe-stress-recovery)=
## Stress recovery

At each point the stress is $\boldsymbol\sigma_q = \partial\psi/\partial\boldsymbol\varepsilon$ with the law, the
hypothesis and the mean dilatation that assembled $\mathbf K$. Each cell takes
its point values to its nodes by the extrapolation matrix

$$
\mathbf E = \mathbf N^{+}\ \ (n_{\text{points}}\ge n_{\text{nodes}}),\qquad
N_{qa} = N_a(\boldsymbol\xi_q),
$$ (eq-fe-extrapolation)

the least-squares nodal field of the point values (the inverse of $\mathbf N$ for as many points as nodes). Under a
reduced rule the pseudo-inverse is that of the corner element (hex8, quad4), each mid-edge node taking the mean of its
two corners. The value at a node is the mean over the cells that touch it, across parts and materials: a stress jump
at an interface is smoothed. Every tensor is exactly symmetric. Implementation: `dyna_jax/model/stress.py`,
`dyna_jax/elements/reference.py`; entry {py:meth}`~dyna_jax.model.Structure.stress_state`.

(th-fe-damping)=
## Rayleigh damping per component

$$
\mathbf C = \sum_c\bigl(\alpha_c\mathbf M_c + \beta_c\mathbf K_c\bigr),\qquad
\alpha_c = \alpha_{\text{structure}} + \alpha_{\text{component}},\qquad
\zeta(\omega) = \frac{\alpha}{2\omega} + \frac{\beta\omega}{2},
$$ (eq-fe-rayleigh)

assembled on the pattern of $\mathbf K$, symmetric and positive semidefinite; $\zeta$ the ratio of a mode of a region
of uniform $(\alpha,\beta)$. The values are named `"damping.mass"`, `"damping.stiffness"`
({py:meth}`~dyna_jax.model.Setup.damping`) and `"<component>.damping_mass"`, `"<component>.damping_stiffness"`
({py:meth}`~dyna_jax.model.Setup.assign`). A modal ratio `"damping.ratio"` is no matrix: only the analyses on the modes
take it ({doc}`time_integration`).

(th-fe-dirichlet)=
## Prescribed displacements

The dofs are numbered node-major ($d\,\text{node} + \text{component}$). A prescribed dof is **eliminated**: it is no
unknown, and its value $\mathbf u_p$ enters the free equations as a lifting,

$$
\mathbf K_{ff}\,\mathbf u_f = \mathbf f_f - \mathbf K_{fp}\,\mathbf u_p ,
$$ (eq-fe-lifting)

computed as the gradient of the strain energy at the imposed field alone. The reaction is the residual
on the prescribed dofs. Implementation: `dyna_jax/assembly/dofs.py` ({py:class}`~dyna_jax.assembly.DofMap`); entry
{py:meth}`~dyna_jax.model.Setup.displacement`. Guide: {doc}`/user_guide/boundary_conditions`.

(th-fe-relations)=
## Linear relations

{py:meth}`~dyna_jax.model.Setup.constraint` declares $\sum_i c_iu_i = v$, the first term its slave. With the slaves
$S$, the prescribed dofs $P$ and the retained free dofs $F$, $\mathbf C = [\mathbf C_S, \mathbf C_F, \mathbf C_P]$ and

$$
\mathbf u_S = \mathbf T_S\mathbf u_F + \mathbf B_S\mathbf u_P + \mathbf V_S\mathbf v,\quad
\mathbf T_S = -\mathbf C_S^{-1}\mathbf C_F,\ \mathbf B_S = -\mathbf C_S^{-1}\mathbf C_P,\ \mathbf V_S =
\mathbf C_S^{-1};\qquad \mathbf u = \mathbf T\mathbf q + \mathbf u_0 ,
$$ (eq-fe-relations)

$\mathbf T = [\mathbf I;\mathbf T_S]$ and $\mathbf u_0$ the lifting. The equations solved are $\mathbf T^{\mathsf T}
\mathbf K\mathbf T\mathbf q = \mathbf T^{\mathsf T}(\mathbf f - \mathbf K\mathbf u_0)$ (master-slave elimination,
exact). $\mathbf T_S$, $\mathbf B_S$, $\mathbf V_S$ are computed once on the host; $\mathbf C_S$ is diagonal or
triangular for chains of slaves, factorized for a cycle, refused when singular (condition above $10^{12}$). Every
analysis takes them; a value $v$ is a named value `"<name>.value"`.

(th-fe-connections)=
## Connections, bonds and local frames

All three are linear relations of {eq}`eq-fe-relations`, written at the build from the coordinates, in small
rotations.

* **Rigid connection** ({py:meth}`~dyna_jax.model.Setup.connection`, `kind="rigid"`): $\boldsymbol u_i =
  \boldsymbol u_r + \boldsymbol\theta_r\times(\boldsymbol x_i - \boldsymbol x_r)$, $\boldsymbol\theta_i =
  \boldsymbol\theta_r$.
* **Mean connection** (`kind="mean"`): the reference node follows the weighted mean motion of the nodes,

$$
\bar{\boldsymbol u} = \frac{\sum_i w_i\boldsymbol u_i}{W},\quad
\boldsymbol\theta = \mathbf J^{-1}\sum_i w_i\,\boldsymbol d_i\times\boldsymbol u_i,\quad
\boldsymbol u_r = \bar{\boldsymbol u} + \boldsymbol\theta\times(\boldsymbol x_r - \boldsymbol c),
$$ (eq-fe-mean-connection)

  $W = \sum w_i$, $\boldsymbol c = \sum w_i\boldsymbol x_i/W$, $\boldsymbol d_i = \boldsymbol x_i - \boldsymbol c$,
  $\mathbf J = \sum w_i(|\boldsymbol d_i|^2\mathbf I - \boldsymbol d_i\boldsymbol d_i^{\mathsf T})$; a force and a
  moment on $r$ spread as $\boldsymbol f_i = (w_i/W)\boldsymbol F + w_i\,(\mathbf J^{-1}(\boldsymbol M +
  (\boldsymbol x_r - \boldsymbol c)\times\boldsymbol F))\times\boldsymbol d_i$ (the transpose of the relation).
  The weights are equal, the areas $\int N_i\,\mathrm dS$ of the facets (`weights="area"`), or given per node.
* **Bond** of two non-matching surfaces ({py:meth}`~dyna_jax.model.Setup.bond`): each slave node follows the point
  $\boldsymbol\xi_s$ of the master facet it projects on, $\boldsymbol u_s = \sum_aN_a(\boldsymbol\xi_s)\boldsymbol
  u_a$, plus the terms of the rotation of the master that keep an offset slave exact for rigid motions; redundant
  equations are removed.
* **Local frame** ({py:meth}`~dyna_jax.model.Setup.frame`): a displacement prescribed along an axis
  $\boldsymbol e'_c$ is the relation $\boldsymbol e'_c\cdot\boldsymbol u_n = v_{c'}$, the axes taken at the build
  coordinates.

:::{admonition} Differentiability
:class: dj-differentiable
The coefficients $\mathbf T_S$, $\mathbf B_S$, $\mathbf V_S$ of relations, connections, bonds and frames are host
constants: the values $v$, $\mathbf u_p$ and the loads are differentiable, the coefficients are not.
{py:meth}`~dyna_jax.model.Structure.with_nodes` keeps the arms, weights and offsets of the build and refuses
coordinates that move the nodes of a connection from their reference node, a bonded slave from its master point, or
the nodes of a cylindrical frame about its axis (traced coordinates are not compared: a WARNING). The elimination of
the prescribed dofs is a selection, linear and exact in its derivative.
:::

**Limits.** Small rotations only in connections and bonds; a rigid connection is refused in a planar
model, and in axisymmetry but along $y$; a slave cannot be prescribed nor be the slave of two equations.
Implementation: `dyna_jax/assembly/dofs.py`, `dyna_jax/model/_connections.py`, `dyna_jax/model/_bond.py`,
`dyna_jax/model/_frames.py`. Verification: {doc}`/verification/verification`. To add a cell type:
{doc}`/developer/adding_an_element`.

## Limits

* Small displacements and strains only.
* Linear cells (hex8, tet4, quad4, tri3) under full integration lock as $\nu\to\tfrac12$; B-bar is offered on hex8
  only.
* Reduced integration is offered on hex20 and quad8 only, without hourglass stabilization; isolated cells keep
  spurious zero-energy modes.
* The quadrature rules are those of straight-edged cells: no rule is exact on curved cells.
* Nodal stresses are averaged across materials: a jump at an interface is smoothed.
* Connections and bonds are linear relations in small rotations.

## Implementation and examples

* Files: `dyna_jax/elements/reference.py` and one module per cell, `dyna_jax/elements/solid.py`,
  `dyna_jax/elements/surface.py`, `dyna_jax/assembly/assembler.py`, `dyna_jax/assembly/dofs.py`,
  `dyna_jax/linalg/sparse.py`, `dyna_jax/model/structure.py`, `dyna_jax/model/stress.py`,
  `dyna_jax/model/_connections.py`, `dyna_jax/model/_bond.py`, `dyna_jax/model/_frames.py`.
* Public entries: {py:func}`~dyna_jax.elements.reference_element`, {py:meth}`~dyna_jax.model.Setup.elements`,
  {py:meth}`~dyna_jax.model.Setup.displacement`, {py:meth}`~dyna_jax.model.Setup.constraint`,
  {py:meth}`~dyna_jax.model.Structure.stiffness`, {py:meth}`~dyna_jax.model.Structure.mass`,
  {py:meth}`~dyna_jax.model.Structure.load`, {py:meth}`~dyna_jax.model.Structure.stress_state`.
* Examples: {doc}`/learn/plot_01_fem_in_one_dimension`, {doc}`/learn/plot_02_meshes_and_elements`,
  {doc}`/learn/plot_03_shape_functions_and_quadrature`, {doc}`/learn/plot_06_assembly`, {doc}`/user_guide/elements`,
  {doc}`/verification/verification`.

```{footbibliography}
```
