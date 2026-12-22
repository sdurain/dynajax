# Finite elements of the continuum

This page gives the discretization of a solid body: the weak form, the cells and their quadrature, the element
matrices, the assembly, the loads, the planar hypotheses, the stresses, the damping, the conditions on the degrees of
freedom (dofs), and the rotating frame. Beams, shells, springs and point masses are in {doc}`structural_elements`, the
materials in {doc}`constitutive_laws`, the symbols in {ref}`th-notation`.

(th-fe-weak-form)=
## From the equilibrium to the discrete system

**Hypotheses.** Displacements, rotations and strains are small: the strain is the symmetric part of the gradient, and
the equilibrium is written on the initial geometry.

**Strong form.** At every point of the body, and on the two parts of its boundary:

$$
\nabla\cdot\boldsymbol\sigma + \boldsymbol b = \rho\,\ddot{\boldsymbol u}\ \text{in }\Omega,\qquad
\boldsymbol u = \bar{\boldsymbol u}\ \text{on }\Gamma_u,\qquad
\boldsymbol\sigma\boldsymbol n = \bar{\boldsymbol t}\ \text{on }\Gamma_t,\qquad
\boldsymbol\sigma = \frac{\partial\psi}{\partial\boldsymbol\varepsilon}.
$$ (eq-fe-strong)

**Weak form.** Multiply by a virtual displacement $\delta\boldsymbol u$ that vanishes on $\Gamma_u$, integrate over
$\Omega$, and integrate the stress term by parts:

$$
\int_\Omega \rho\,\ddot{\boldsymbol u}\cdot\delta\boldsymbol u\,\dd V
+ \int_\Omega \boldsymbol\sigma : \delta\boldsymbol\varepsilon\,\dd V
= \int_\Omega \boldsymbol b\cdot\delta\boldsymbol u\,\dd V
+ \int_{\Gamma_t}\bar{\boldsymbol t}\cdot\delta\boldsymbol u\,\dd S .
$$ (eq-fe-weak)

Only first derivatives remain, so functions that are continuous and smooth in each cell are enough. The two boundary
conditions play different roles. The displacement is *essential*: it must be imposed. The traction is *natural*: it is
in the equation, and a boundary with no load is free without any declaration. At rest, {eq}`eq-fe-weak` says that the
potential energy is stationary {footcite}`hughes2000,zienkiewicz2013`.

**Discrete form.** Replace $\boldsymbol u$ by the sum $\sum_a N_a\mathbf u_a$ over the nodes, and take each $N_a$ as a
virtual displacement:

$$
\M\,\ddot{\mathbf u} + \C\,\dot{\mathbf u} + \mathbf f_{\text{int}}(\mathbf u) = \mathbf f(t),\qquad
\mathbf f_{\text{int}} = \frac{\partial}{\partial\mathbf u}\sum_e\sum_q \psi(\boldsymbol\varepsilon_q)\,\dd V_q .
$$ (eq-fe-semidiscrete)

The internal forces are the gradient of the discrete strain energy. For the linear laws, $\mathbf f_{\text{int}} =
\K\mathbf u$. The damping $\C$ is added to the model ({ref}`th-fe-damping`).

**Convergence.** When the cells get smaller, the error of a smooth solution decreases as $h^{p+1}$ for the displacement
and as $h^p$ for the strain and the stress, with $h$ the cell size and $p$ the degree of the cell: 1 for the linear
cells, 2 for the quadratic ones. This is the *discretization* error. It says nothing about the *modelling* error: a
wrong modulus or a wrong support does not decrease with $h$.

(th-fe-interpolation)=
## Shape functions

```{image} /_static/theory/shape-functions-light.png
:class: only-light
:alt: Shape functions of the quad4 and the quad8 on their parent square, with the nodes and the quadrature points.
```

```{image} /_static/theory/shape-functions-dark.png
:class: only-dark
:alt: Shape functions of the quad4 and the quad8 on their parent square, with the nodes and the quadrature points.
```

**Formulation.** A cell is the image of a reference cell, called the parent. The same shape functions interpolate the
position and the displacement, hence the name *isoparametric*:

$$
\boldsymbol x(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\boldsymbol x_a,\qquad
\mathbf J = \frac{\partial\boldsymbol x}{\partial\boldsymbol\xi},\qquad
\frac{\partial N_a}{\partial\boldsymbol x} = \frac{\partial N_a}{\partial\boldsymbol\xi}\,\mathbf J^{-1},\qquad
\dd V_q = w_q\det\mathbf J(\boldsymbol\xi_q).
$$ (eq-fe-isoparametric)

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

Every family has two properties:

* $N_a(\boldsymbol\xi_b) = \delta_{ab}$: the unknown of a node is the displacement at this node;
* $\sum_a N_a = 1$: a rigid translation gives no strain, and a uniform strain is represented exactly.

The nodes of a cell follow the order of VTK: the corners first, then the middles of the edges. In the wrong
order $\det\mathbf J$ is negative at some points, and the build refuses the cell.

:::{admonition} In DynaJAX
:class: tip
The type of a cell is the key of `cells` in {py:class}`~dyna_jax.model.Mesh`, and
{py:meth}`~dyna_jax.model.Mesh.with_degree` changes the degree of a mesh.
{py:func}`~dyna_jax.elements.reference_element` gives the tables of a cell: nodes, shape functions, points, weights.
Guides: {doc}`/mesh/index`, {doc}`/elements/index`.
:::

(th-fe-quadrature)=
## Quadrature

**Formulation.** The integral over a cell is a sum over points. With $n$ points per direction, Gauss's rule is exact
for polynomials up to the degree $2n-1$.

```{list-table}
:header-rows: 1
:widths: 14 26 60

* - Cell
  - Rule (degree)
  - Points (parent coordinates) and weights
* - hex8, quad4, line2
  - Gauss-Legendre $2^d$ (3)
  - $\pm1/\sqrt3$ per direction
* - hex20, quad8, line3
  - Gauss $3^d$ (5); reduced $2^d$
  - $0$, $\pm\sqrt{3/5}$ per direction
* - tri3
  - 3 points (2)
  - $(\tfrac16,\tfrac16)$, $(\tfrac23,\tfrac16)$, $(\tfrac16,\tfrac23)$, $w = 1/6$
* - tri6
  - Radon's 7 points (5)
  - the centroid, $w = 9/80$; orbits $(a,a,1-2a)$, $a = (6\mp\sqrt{15})/21$, $w = (155\mp\sqrt{15})/2400$
* - tet4
  - 4 points (2)
  - $(b,b,b)$, $(a,b,b)$, $(b,a,b)$, $(b,b,a)$, $a = 0.5854101966249685$, $b = 0.1381966011250105$, $w = 1/24$
* - tet10
  - Walkington's 14 points (5)
  - two orbits $(a,a,a,1-3a)$: $a_1 = 0.09273525031089085$, $w_1 = 0.012248840519393544$; $a_2 =
    0.31088591926330034$, $w_2 = 0.018781320953002337$; one orbit $(b,b,\tfrac12-b,\tfrac12-b)$: $b =
    0.4544962958743485$, $w_3 = 0.007091003462847189$ (barycentric)
```

The same rule serves the stiffness, the mass and the loads. All points are inside the cell and all
weights are positive. The rule is exact for the stiffness and for the mass of parallelograms, of parallelepipeds, and of
triangles and tetrahedra with straight edges.

**Limits.** On the other cells the stiffness has a small error. So has the mass of a hexahedron that is not a
parallelepiped, and of a curved quadratic cell. On a tri3 in axisymmetry, the total mass is exact but its entries are
not.

(th-fe-reduced)=
### Reduced integration

**Formulation.** `integration="reduced"` computes the stiffness, the internal forces and the stresses of the hex20 and
quad8 cells with $2^d$ points instead of $3^d$ {footcite}`zienkiewicz1971`. The cell is softer, and it does not lock
when $\nu$ is close to $\tfrac12$. The mass and the gravity keep the full rule.

**Limits.** With fewer points, some displacements give no strain at any point. One quad8 alone, one hex20 alone, or a
column of hex20 that is one cell wide, has such zero-energy modes; a patch of several cells in each direction does not.
The build logs a WARNING for these cells. The reduced rule is refused on hex8 and quad4: they would have one point, and
DynaJAX has no stabilization.

(th-fe-bbar)=
### Mean dilatation (B-bar)

**Problem.** Two kinds of *locking* make linear cells too stiff. In bending, a hex8 cannot curve and answers by a shear
strain that does not exist (shear locking). When $\nu\to\tfrac12$, the volume must stay constant at its 8 points, which
is too many conditions for its few unknowns (volumetric locking) {footcite}`nagtegaal1974`.

**Formulation.** `integration="bbar"` replaces the dilatation of each point by its mean over the cell
{footcite}`hughes1980`:

$$
\begin{gathered}
\mathbf m_a = \frac{\sum_q \dd V_q\,\partial N_a/\partial\boldsymbol x(\boldsymbol\xi_q)}{\sum_q \dd V_q}, \\[4pt]
\bar\theta = \sum_a\mathbf m_a\cdot\mathbf u_a, \\[4pt]
\nabla\boldsymbol u_q \leftarrow \nabla\boldsymbol u_q + \tfrac13\bigl(\bar\theta - \operatorname{tr}\nabla
\boldsymbol u_q\bigr)\boldsymbol I .
\end{gathered}
$$ (eq-fe-bbar)

**Limits.** It removes the volumetric locking, not the shear locking: for bending, take quadratic cells. It exists on
hex8 only. It adds no spurious mode.

:::{admonition} In DynaJAX
:class: tip
`integration="full"` (the default), `"reduced"` or `"bbar"` of {py:meth}`~dyna_jax.model.Setup.elements`. How to choose
a cell: {doc}`/elements/solids`.
:::

(th-fe-element-matrices)=
## Element matrices

**Formulation.** The tangent $\mathbb C$ of the law and the gradients of the shape functions give the stiffness and the
mass of a cell:

$$
\begin{gathered}
K_{e,\,ai\,bk} = \sum_q \dd V_q\,\frac{\partial N_a}{\partial x_j}(\boldsymbol\xi_q)\,
\mathbb C_{q,\,ijkl}\,\frac{\partial N_b}{\partial x_l}(\boldsymbol\xi_q), \\[4pt]
M_{e,\,ai\,bk} = \sum_q \dd V_q\,\rho\,N_a(\boldsymbol\xi_q)N_b(\boldsymbol\xi_q)\,\delta_{ik} .
\end{gathered}
$$ (eq-fe-element-matrices)

**Algorithm.** For each cell:

1. compute $\mathbf J$, $\dd V_q$ and $\partial N_a/\partial\boldsymbol x$ at each point;
2. compute the tangent $\mathbb C$, the second derivative of the energy, by `jax.hessian`: once per cell, or at each
   point when the axes of the material turn;
3. contract the two, by an explicit sum.

Automatic differentiation acts at the material point only, on the 9 entries of the gradient. Differentiating the
energy of a whole cell twice would give the same matrix at a much higher cost.

The isotropic law is proportional to $E$, and so is the stiffness of a cell:

$$
\mathbf K_e(E,\nu) = E\,\mathbf K_e(1,\nu) .
$$ (eq-fe-scale)

The transient analyses use it: a batch over $E$ by `jax.vmap` computes their cells once.

(th-fe-assembly)=
## Assembly

**Formulation.** The global matrices are the sums of the matrices of the cells, each one placed at the dofs of its
nodes. Two nodes that share no cell give a zero block, so the matrices are sparse. For a connected body with no
support, $\K$ has exactly six zero eigenvalues: its rigid motions (three in plane, one in
axisymmetry), with the full rule.

**Algorithm.** The *pattern*, the list of the pairs of nodes that share a cell, is built once on the host. The *values*
are gathered by the index of their pair and added (`jax.ops.segment_sum`). Each pair is a block of $d\times d$ entries,
stored in compressed columns. The values are a JAX function of the cell matrices, so `jax.vmap` and `jax.grad` act on
them while the pattern stays fixed.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Structure.stiffness`, {py:meth}`~dyna_jax.model.Structure.mass` and
{py:meth}`~dyna_jax.model.Structure.damping` return a {py:class}`~dyna_jax.linalg.SparseMatrix` on the free dofs.
{py:class}`~dyna_jax.assembly.Assembler` assembles your own element matrices. Guides: {doc}`/models/index`,
{doc}`/solvers/index`.
:::

(th-fe-mass)=
## Consistent and lumped mass

**Formulation.** The consistent mass is {eq}`eq-fe-element-matrices`. The lumped mass is diagonal, so it needs no
solve. Its entry at node $a$ of a cell is:

$$
m_a = \begin{cases}
\displaystyle\rho\int_{\Omega_e} N_a\,\dd V & \text{on linear cells,}\\[2ex]
\displaystyle\rho\int_{\Omega_e} N_a^2\,\dd V\;
\frac{\int_{\Omega_e}\dd V}{\sum_b\int_{\Omega_e} N_b^2\,\dd V} & \text{on hex20, tet10, quad8 and tri6.}
\end{cases}
$$ (eq-fe-lumped)

The first formula is the sum of a row of the consistent mass. On quadratic cells that sum is zero or negative at the
corners, so these cells take the diagonal, scaled to the total mass {footcite}`hinton1976`: every entry is positive,
and the total is exact. A linear relation whose slave follows several dofs couples them in the projected mass. In
plane the mass is multiplied by the thickness, in axisymmetry by $2\pi r$.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Structure.mass` gives the consistent mass, or the lumped one with `lumped=True`. The analyses
take the consistent mass, except the transient with the central differences or with a solver of Diffrax, which take the
lumped one by default (`mass=` of {py:func}`~dyna_jax.analysis.transient_settings`).
:::

(th-fe-loads)=
## Loads

**Forces and moments** act directly on the dofs of the nodes.

**Gravity.** Node $a$ of a cell takes $\rho\,\boldsymbol g\int_{\Omega_e} N_a\,\dd V$. On quadratic cells the corners
take a zero or negative share of the volume $V$: $-V/8$ on a hex20 that is a parallelepiped, $-V/12$ on a quad8 that is
a parallelogram, $-V/20$ on a tet10 and $0$ on a tri6 with straight edges. The sum over the cell is exact.

**Pressure.** It is positive into the material. Node $a$ of a facet takes

$$
\mathbf f_a = -p\,\mathbf A_a,\qquad \mathbf A_a = \int_{\Gamma_e} N_a\,\boldsymbol n\,\dd S
= \int N_a\,(\boldsymbol t_\xi\times\boldsymbol t_\eta)\,\dd\xi\,\dd\eta ,
$$ (eq-fe-pressure)

with $\boldsymbol t_\xi$, $\boldsymbol t_\eta$ the tangents of the facet. The facets are those of the initial geometry:
the pressure does not follow the motion.

Equal forces on the nodes are not a uniform traction. On a quadratic edge, the consistent shares of a uniform traction
are $\tfrac16, \tfrac23, \tfrac16$. Far from the loaded edge the difference vanishes; near it, use a pressure.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.force` (`total=True` splits a total equally between the nodes),
{py:meth}`~dyna_jax.model.Setup.gravity`, {py:meth}`~dyna_jax.model.Setup.pressure`. The load vector is
{py:meth}`~dyna_jax.model.Structure.load`. Guide: {doc}`/models/supports_and_loads`.
:::

(th-fe-planar)=
## Planar hypotheses

A planar cell fills its 2 x 2 gradient up to 3 x 3, and the three-dimensional law serves unchanged.

**Plane strain** (`"plane_strain"`): $\varepsilon_{zz} = \varepsilon_{xz} = \varepsilon_{yz} = 0$. It is the section of
a body that is long along $z$. The integrals are multiplied by the thickness (1 by default).

**Plane stress** (`"plane_stress"`): $\sigma_{zz} = 0$. It is a thin sheet. The strain $\varepsilon_{zz}$ is
eliminated at each point:

$$
\varepsilon_{zz} = -\frac{\partial_{zz}\psi(\boldsymbol\varepsilon)|_{\varepsilon_{zz}=0}}
{\partial^2_{zz}\psi(\boldsymbol\varepsilon)|_{\varepsilon_{zz}=0}} .
$$ (eq-fe-plane-stress)

**Axisymmetry** (`"axisymmetric"`): $x$ is the radius $r\ge0$ and $y$ the axis. A radial displacement stretches the
circles, which gives the hoop strain

$$
\varepsilon_{\theta\theta} = \frac{u_r}{r} = \sum_a \frac{N_a}{r}\,u_{a,r},\qquad
\dd V_q = 2\pi r_q\,w_q\det\mathbf J_q .
$$ (eq-fe-axisymmetric)

The integrals, the loads and the reactions are for the whole revolution.

:::{admonition} In DynaJAX
:class: tip
`formulation=` and `thickness=` of {py:meth}`~dyna_jax.model.Setup.elements`. Guide: {doc}`/elements/planar`.
:::

(th-fe-stress-recovery)=
## Stresses

**Formulation.** The stress at a quadrature point is $\boldsymbol\sigma_q =
\partial\psi/\partial\boldsymbol\varepsilon$. Each cell takes it to its nodes by the matrix $\mathbf E$:

$$
\mathbf E = \mathbf N^{+},\qquad N_{qa} = N_a(\boldsymbol\xi_q) .
$$ (eq-fe-extrapolation)

$\mathbf N^+$ is the pseudo-inverse: the nodal field of the cell that fits its points best in the sense of least
squares. With the reduced rule, the corner values come from the linear cell with the same corners, and a mid-edge node
takes the mean of its two corners. The value at a node of the mesh is the mean over the cells that touch it.

**Limits.** The mean crosses the materials: a jump of stress at an interface is smoothed. Read the values at the
points there. On a shell, the nodal stress is that of the middle surface. The bending is in the stresses at the points,
given at three heights ({ref}`th-se-shells`).

(th-fe-invariants)=
### Von Mises and principal stresses

With $\boldsymbol s = \boldsymbol\sigma - \tfrac13\operatorname{tr}(\boldsymbol\sigma)\boldsymbol I$ the
deviator, the equivalent stress of von Mises is

$$
\sigma_{\text{vM}} = \sqrt{\tfrac32\,\boldsymbol s:\boldsymbol s} .
$$ (eq-fe-von-mises)

The principal stresses $\sigma_1\ge\sigma_2\ge\sigma_3$ are the eigenvalues of $\boldsymbol\sigma$. They are
differentiable only where they are distinct.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Structure.stress_state` returns the stress and the strain at the nodes and at the points.
{py:func}`~dyna_jax.elements.materials.von_mises` and {py:func}`~dyna_jax.elements.materials.principal` give the
invariants. Guide: {doc}`/mesh/results`.
:::

(th-fe-damping)=
## Rayleigh damping

**Formulation.** The damping is a combination of the mass and of the stiffness {footcite}`rayleigh1877`, with
coefficients that may differ from one material $m$ to another:

$$
\C = \sum_m\bigl(\alpha_m\M_m + \beta_m\K_m\bigr),\qquad
\alpha_m = \alpha_{\text{structure}} + \alpha_{\text{material}},\qquad
\zeta(\omega) = \frac{\alpha}{2\omega} + \frac{\beta\omega}{2} .
$$ (eq-fe-rayleigh)

$\zeta(\omega)$ is the damping ratio of a mode when $\alpha$ and $\beta$ are the same everywhere. The mass term damps
the low frequencies, the stiffness term the high ones. Two measured ratios $\zeta_1$, $\zeta_2$ at $\omega_1$,
$\omega_2$ give the two coefficients:

$$
\alpha = \frac{2\omega_1\omega_2(\zeta_1\omega_2 - \zeta_2\omega_1)}{\omega_2^2 - \omega_1^2},\qquad
\beta = \frac{2(\zeta_2\omega_2 - \zeta_1\omega_1)}{\omega_2^2 - \omega_1^2} .
$$ (eq-fe-rayleigh-fit)

**Limits.** The ratio is imposed at two frequencies and follows from the formula elsewhere. Rayleigh's model is a fit,
not a description of where the energy is lost.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.damping` (`mass=`, `stiffness=`) for the structure, `damping_mass=` and
`damping_stiffness=` of {py:meth}`~dyna_jax.model.Setup.material` for one material. `ratio=` is a modal ratio and makes
no matrix: only the analyses on modes take it. Guide: {doc}`/materials/damping`.
:::

(th-fe-dirichlet)=
## Prescribed displacements

**Formulation.** A prescribed dof is eliminated. It is not an unknown, and its value loads the others:

$$
\K_{ff}\,\mathbf u_f = \mathbf f_f - \K_{fp}\,\mathbf u_p .
$$ (eq-fe-lifting)

The elimination is exact: there is no penalty and no additional unknown. The reactions are the forces that the
supports must give, $\mathbf R_p = \mathbf f_{\text{int},p} - \mathbf f_p$. When the supports alone hold the model, the
sum of the loads and of the reactions is zero: it is a useful check of a static result. A contact with a rigid body, the
springs to the ground and the centrifugal load enter this balance. In axisymmetry only the sum along $y$ is zero.

**Limits.** The supports must stop every rigid motion of a static model, or $\K_{ff}$ is singular
({ref}`th-la-singular`).

(th-fe-driven)=
### Supports driven by a force

A press pushes a plate by a force, and the plate stays flat. With `z_force=F`, all the nodes of the region move by the
same unknown displacement $u_F$ along $z$, and the total force $F$ acts on it:

$$
u_{a,z} = u_F\ \text{ for every node } a \text{ of the region},\qquad
\sum_a \bigl(f_{\text{int},a,z} - f_{a,z}\bigr) = F .
$$ (eq-fe-driven)

These equalities are linear relations ({ref}`th-fe-relations`) whose retained dof is the first node of the region.

**Limits.** A static analysis needs each body to be held without the contact. When only the driven support and the
contact hold a body, the full static analysis refuses the model: impose the displacement, or take a reduced model with
constraint modes ({ref}`th-rd-constraint-modes`).

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.displacement`: `x=`, `y=`, `z=` prescribe a value, `x_force=`, `y_force=`, `z_force=`
drive the region by a force.
:::

(th-fe-relations)=
## Linear relations

**Formulation.** A relation $\sum_i c_i u_i = v$ expresses one dof, the *slave*, by the others. With $S$ the slaves, $F$
the free dofs that remain and $P$ the prescribed dofs, the relations $\mathbf C_S\mathbf u_S + \mathbf C_F\mathbf u_F +
\mathbf C_P\mathbf u_P = \mathbf v$ give

$$
\mathbf u_S = -\mathbf C_S^{-1}\mathbf C_F\,\mathbf u_F - \mathbf C_S^{-1}\mathbf C_P\,\mathbf u_P
+ \mathbf C_S^{-1}\mathbf v,\qquad\text{that is}\qquad
\mathbf u = \mathbf T\mathbf q + \mathbf u_0 ,
$$ (eq-fe-relations)

with $\mathbf q = \mathbf u_F$ the unknowns and $\mathbf u_0$ the part given by the prescribed values. The equations are
projected with the same matrix:

$$
\mathbf T^{\mathsf T}\K\mathbf T\,\mathbf q = \mathbf T^{\mathsf T}(\mathbf f - \K\mathbf u_0) .
$$ (eq-fe-relations-projected)

**Algorithm.** The slaves are eliminated when the model is built. A slave may depend on another slave (a chain). The
build refuses relations that contradict each other or repeat one another.

**Limits.** A slave cannot be prescribed, nor be the slave of two relations. The coefficients $c_i$ are fixed at the
build: the values $v$ are differentiable, the coefficients are not.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.constraint`. The first term given is the slave. The value $v$ is the named value
`"<name>.value"`.
:::

(th-fe-connections)=
## Connections, bonds and local frames

They are linear relations that the build writes from the coordinates of the nodes, for small rotations.

**Rigid connection** (`kind="rigid"`). The nodes $i$ follow the reference node $r$ like a rigid body:

$$
\boldsymbol u_i = \boldsymbol u_r + \boldsymbol\theta_r\times(\boldsymbol x_i - \boldsymbol x_r),\qquad
\boldsymbol\theta_i = \boldsymbol\theta_r .
$$ (eq-fe-rigid-connection)

**Mean connection** (`kind="mean"`). The reference node follows the mean motion of the nodes, which stay free to deform:

$$
\bar{\boldsymbol u} = \frac{\sum_i w_i\boldsymbol u_i}{W},\quad
\boldsymbol\theta = \mathbf J^{-1}\sum_i w_i\,\boldsymbol d_i\times\boldsymbol u_i,\quad
\boldsymbol u_r = \bar{\boldsymbol u} + \boldsymbol\theta\times(\boldsymbol x_r - \boldsymbol c),
$$ (eq-fe-mean-connection)

with $W = \sum w_i$, the center $\boldsymbol c = \sum w_i\boldsymbol x_i/W$, $\boldsymbol d_i = \boldsymbol x_i -
\boldsymbol c$ and $\mathbf J = \sum w_i(|\boldsymbol d_i|^2\mathbf I - \boldsymbol d_i\boldsymbol d_i^{\mathsf T})$. A
force on the reference node is spread over the nodes without stiffening them. The weights are equal, the areas of the
facets (`weights="area"`), or given.

**Bond** of two surfaces whose meshes do not match. Each slave node follows the point $\boldsymbol\xi_s$ of the master
facet it projects on, $\boldsymbol u_s = \sum_aN_a(\boldsymbol\xi_s)\boldsymbol u_a$. When the surfaces are a
distance apart, the rotation of the master adds a term that keeps the rigid motions exact.

**Local frame.** A displacement prescribed along an axis $\boldsymbol e'$ is the relation
$\boldsymbol e'\cdot\boldsymbol u_n = v$.

**Limits.** Small rotations. A rigid connection is refused in a planar model, and in axisymmetry except along $y$. These
relations are built with the coordinates of the mesh: {py:meth}`~dyna_jax.model.Structure.with_nodes` keeps their
coefficients, and refuses new coordinates that would change them.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.connection`, {py:meth}`~dyna_jax.model.Setup.bond` and
{py:meth}`~dyna_jax.model.Setup.frame`. Guide: {doc}`/models/supports_and_loads`.
:::

(th-fe-spin)=
## Rotating frame

**Hypotheses.** A part turns at a constant speed $\Omega$ about a fixed axis of unit vector $\boldsymbol e$ through the
point $\boldsymbol P$. The equations are written in the frame that turns with the part: the displacements are small in
this frame, and the loads turn with it.

**Formulation.** The acceleration in the rotating frame has two more terms, the centrifugal and the Coriolis ones. With
the projector $\boldsymbol\Pi = \boldsymbol I - \boldsymbol e\otimes\boldsymbol e$ on the plane of rotation, the
matrix $[\boldsymbol e\times]$ of the cross product, and $m_{ab} = \int\rho N_aN_b\,\dd V$, the equation of motion is
{footcite}`geradin2015,lalanne1998`

$$
\M\,\mathbf a + (\C + \mathbf G)\,\mathbf v + (\K - \K_s)\,\mathbf u = \mathbf f + \mathbf f_\Omega ,
$$ (eq-fe-spin)

$$
\mathbf f_{\Omega,a} = \Omega^2\,\boldsymbol\Pi\sum_b m_{ab}(\boldsymbol x_b - \boldsymbol P),\qquad
\K_{s,ab} = \Omega^2 m_{ab}\,\boldsymbol\Pi,\qquad
\mathbf G_{ab} = 2\Omega\,m_{ab}\,[\boldsymbol e\times] .
$$ (eq-fe-spin-terms)

$\mathbf f_\Omega$ is the centrifugal load. $\K_s$ is the *spin softening*: a point that moves outward feels a larger
centrifugal force. $\mathbf G$ is the gyroscopic matrix. It is skew-symmetric, so it does no work; it splits the double
frequencies of a disc into a forward and a backward mode. In axisymmetry $\mathbf G$ is zero and only the radial
direction softens.

**Limits.**

* The geometric stiffening by the centrifugal stress is not computed. It raises the frequencies of slender blades.
* Beyond the first critical speed $\K - \K_s$ is not positive definite: a static solution exists but is not stable.
  Check that the lowest eigenvalue of $(\K-\K_s, \M)$ is positive.
* Solid and planar cells only, with springs if needed. The central differences, the transient on modes (`modes=`) or
  with the multigrid preconditioner, the harmonic analysis, the reduction, `linearize` and the transient with contact
  refuse a model that turns.
* The gravity must be along the axis: across it, it would turn in this frame.

:::{admonition} In DynaJAX
:class: tip
{py:meth}`~dyna_jax.model.Setup.spin`. {py:meth}`~dyna_jax.model.Structure.stiffness` then returns $\K - \K_s$ and
{py:meth}`~dyna_jax.model.Structure.gyroscopic` returns $\mathbf G$. The frequencies against the speed (Campbell's
diagram) are those of `modal_analysis(K, M, n, C=C + G, settings=modal_settings(symmetric=False))`
({ref}`th-ep-complex`). Without a declared damping, `damping()` is `None`: give `C=G`. Guide:
{doc}`/models/supports_and_loads`.
:::

## Derivatives

The matrices, the loads and the stresses are JAX functions of the coordinates of the nodes, of the parameters of the
materials, of the density and of the thickness. JAX differentiates them directly. The derivative with respect to the
nodes is a shape derivative ({ref}`th-ad-shape`). The pattern of the matrices, the supports, and the coefficients of the
relations are fixed at the build.

## Limits

* Small displacements, rotations and strains.
* Linear cells lock in bending, and when $\nu\to\tfrac12$ except in plane stress.
* Pressures and forces keep the direction of the initial geometry.
* To add a cell type: {doc}`/developer/adding_an_element`.

```{footbibliography}
```
