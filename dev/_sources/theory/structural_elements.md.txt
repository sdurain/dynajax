# Structural elements

Trusses, beams, shells, springs and point masses replace a solid by its line, its surface or its point. They need far
fewer unknowns than solid cells when one or two dimensions of the part are small. Each one is declared by
`formulation=` of {py:meth}`~dyna_jax.model.Setup.elements`. Trusses, beams and shells need a 3D model and an isotropic
material. The symbols are in {ref}`th-notation`.

(th-se-dofs)=
## Rotations as unknowns

A node of a beam or of a shell has three translations and three small rotations $(r_x, r_y, r_z)$ about the global
axes. A node has rotations only if a cell uses them: a beam, a shell, a rotational spring, or a mass with rotary
inertia. The reference node of a rigid connection has them too. A model with rotations refuses contact. All the
elements of this page are linear: displacements **and** rotations are small.

(th-se-truss)=
## Trusses

**Hypotheses.** A straight bar with pinned ends carries a uniform axial force. It has no stiffness in bending.

**Formulation.** With $A$ the area of the section, $L$ the length and $\boldsymbol n = (\boldsymbol x_b - \boldsymbol
x_a)/L$:

$$
\begin{gathered}
\K_e = \frac{EA}{L}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}\otimes\boldsymbol n\boldsymbol n^{\mathsf T}, \\[4pt]
\M_e = \frac{\rho AL}{6}\begin{bmatrix}2 & 1\\ 1 & 2\end{bmatrix}\otimes\mathbf I_3, \\[4pt]
N = \frac{EA}{L}\,\boldsymbol n\cdot(\boldsymbol u_b - \boldsymbol u_a).
\end{gathered}
$$ (eq-se-truss)

$N$ is the normal force, positive in tension. The lumped mass is $\rho AL/2$ at each end.

**Limits.** On trusses, beams and shells the damping of a material is refused, unless every cell of the model has the
same one. Give the damping of the whole structure by {py:meth}`~dyna_jax.model.Setup.damping`.

:::{admonition} In DynaJAX
:class: tip
`formulation="truss"`, `area=`, on `bar2` or `beam2` cells. Guide: {doc}`/elements/beams_and_trusses`.
:::

(th-se-beam)=
## Beams

**Hypotheses.** A slender straight member works in tension, torsion and bending in two planes. A section stays plane,
and it may turn relative to the axis: this is the shear deformation of Timoshenko. Without it, the beam is that of
Euler and Bernoulli {footcite}`przemieniecki1968`. The section is constant along the cell and described in its
principal axes: area $A$, second moments $I_y = \int z^2\,\dd A$ and $I_z = \int y^2\,\dd A$, torsion constant $J$ of
Saint-Venant, shear factors $k_y$, $k_z$. The axis goes through the centroid (no offset).

**Local axes.** $\boldsymbol e_1$ goes from the first node to the second. $\boldsymbol e_2$ is the part of the vector
`orientation` orthogonal to $\boldsymbol e_1$, and $\boldsymbol e_3 = \boldsymbol e_1\times\boldsymbol e_2$. With
$\mathbf R$ the matrix of rows $\boldsymbol e_1, \boldsymbol e_2, \boldsymbol e_3$, the stiffness in global axes is
$\mathbf T^{\mathsf T}\K_l\mathbf T$, where $\mathbf T$ holds $\mathbf R$ four times on its diagonal.

**Stiffness.** Tension and torsion are linear interpolations, of stiffness $EA/L$ and $GJ/L$ with $G = E/(2(1+\nu))$.
In each bending plane, the deflection is cubic and the rotation quadratic, and the two are linked so that they solve the
equations of the beam exactly {footcite}`friedman1993`. For the plane $(x, y)$, on $(v_1, r_{z1}, v_2, r_{z2})$:

$$
\begin{gathered}
\phi = \frac{12EI_z}{k_yGAL^2}, \\[4pt]
a = \frac{EI_z}{(1+\phi)L^3}, \\[4pt]
\K_b = a\begin{bmatrix}
12 & 6L & -12 & 6L\\
6L & (4+\phi)L^2 & -6L & (2-\phi)L^2\\
-12 & -6L & 12 & -6L\\
6L & (2-\phi)L^2 & -6L & (4+\phi)L^2
\end{bmatrix} .
\end{gathered}
$$ (eq-se-beam-bending)

The plane $(x, z)$ takes $I_y$ and $k_z$; the signs of the rotations change, because $r_y = -\dd w/\dd x$ there.
Without a shear factor $\phi = 0$: this is the Euler-Bernoulli beam.

One cell is therefore exact in statics for a beam loaded at its nodes, and it does not lock, however slender it is. In
dynamics the mass is not exact: several cells are needed per half wave of a mode.

**Mass.** The consistent mass integrates the same shape functions, with the rotary inertia of the section, by 4 Gauss
points. In torsion the polar inertia is $\rho(I_y + I_z)$. The lumped mass puts half of the mass, and half of the
rotary inertia of the section, at each end.

**Section forces.** $(N, V_2, V_3, T, M_2, M_3)$ are the actions of the part beyond the cut on the part before it, in
the local axes. They come from $\mathbf f_l = \K_l\mathbf u_l$: its last six entries at the second end, the opposite of
its first six at the first end.

**Limits.** Two-node cells only. The only distributed load is the gravity, which puts half of the weight of a cell on
each of its nodes, without moments: take several cells for a beam under its own weight. Spread any other distributed
load on the nodes. The central differences refuse the beams.

:::{admonition} In DynaJAX
:class: tip
`formulation="beam"`, `area=`, `inertia_y=`, `inertia_z=`, `torsion=`, `shear_y=`, `shear_z=`, `orientation=`. Without
`shear_y` and `shear_z` the beam is rigid in shear. The section forces are in `resultants` of
{py:class}`~dyna_jax.model.StressState`. Guide: {doc}`/elements/beams_and_trusses`.
:::

(th-se-shells)=
## Shells

**Hypotheses.** The theory of Reissner and Mindlin: a fibre through the thickness $t$ stays straight, and turns
independently of the middle surface. The material is homogeneous, isotropic and in plane stress. The nodes are on the
middle surface (no offset).

**Formulation.** The strain of the shell is split into membrane $\boldsymbol\varepsilon_m$, curvature
$\boldsymbol\kappa$ and transverse shear $\boldsymbol\gamma$. Each one gives its resultant:

$$
\mathbf N = t\,\mathbf D\boldsymbol\varepsilon_m,\qquad \mathbf M = \frac{t^3}{12}\,\mathbf D\boldsymbol\kappa,\qquad
\mathbf Q = k\,t\,G\,\boldsymbol\gamma,\qquad k = \tfrac56 ,
$$ (eq-se-section)

with $\mathbf D$ the plane-stress stiffness of the material. The element is the minimum of the energy

$$
\Pi_{\text{int}} = \frac12\int_S\left(\boldsymbol\varepsilon_m^{\mathsf T}\,t\,\mathbf D\,\boldsymbol\varepsilon_m
+ \boldsymbol\kappa^{\mathsf T}\,\frac{t^3}{12}\,\mathbf D\,\boldsymbol\kappa
+ k\,t\,G\,\boldsymbol\gamma^{\mathsf T}\boldsymbol\gamma\right)\dd S
+ \Pi_{\text{drill}} .
$$ (eq-se-shell-energy)

**Locking.** In pure bending of a thin shell the transverse shear must vanish. The plain shape functions cannot do it,
and the element becomes far too stiff. Each element below avoids it by an *assumed strain*: the shear is
interpolated from a few points where it can vanish.

**Drilling.** A flat shell has no stiffness against a rotation about its normal. A small penalty ties this rotation
$r_n$ to the mean rotation of the membrane, after Hughes and Brezzi {footcite}`hughes1989`. For a cell of area $A_e$
with $n$ nodes:

$$
\begin{gathered}
\Pi_{\text{drill}} = \frac12\,d\,t\,G\,\frac{A_e}{n}\sum_{a=1}^{n}
\left(r_{n,a} - \tfrac12(v_{,x} - u_{,y})_a\right)^2, \\[4pt]
d = 10^{-2}\ \text{by default (}\texttt{drilling=}\text{)} .
\end{gathered}
$$ (eq-se-drilling)

### Flat cells: quad4 and tri3

In the plane of the cell, with $\boldsymbol n$ its normal, a point at the height $z$ moves by
$(u + z\,r_y,\ v - z\,r_x,\ w)$. The strains are

$$
\begin{gathered}
\boldsymbol\varepsilon_m = \begin{bmatrix}u_{,x}\\ v_{,y}\\ u_{,y} + v_{,x}\end{bmatrix}, \\[4pt]
\boldsymbol\kappa = \begin{bmatrix}r_{y,x}\\ -r_{x,y}\\ r_{y,y} - r_{x,x}\end{bmatrix}, \\[4pt]
\boldsymbol\gamma = \begin{bmatrix}w_{,x} + r_y\\ w_{,y} - r_x\end{bmatrix} .
\end{gathered}
$$ (eq-se-flat-strains)

* **quad4** takes the MITC4 shear {footcite}`dvorkin1984`: the shear along each direction is sampled at the middles of
  two edges and interpolated between them. The rule has 2 x 2 points. A warped quad4 is computed on its mean plane, and
  its corners are tied to it by rigid arms; the build logs a WARNING beyond 5 % of warping.
* **tri3** takes the discrete shear gap {footcite}`bletzinger2000`, averaged over the three orders of its nodes, so that
  the result does not depend on the first one. Its shear factor is relaxed on coarse meshes {footcite}`krysl2022`:

$$
k = \frac56\,\frac{t^2}{t^2 + \alpha h^2},\qquad h^2 = 2A_e,\qquad \alpha = \tfrac{5}{18} .
$$ (eq-se-krysl)

### Curved cells: quad8 and tri6

The geometry is a solid reduced to its surface {footcite}`ahmad1970`. With $\boldsymbol d_a$ the unit normal of the cell
at its node $a$ and $z\in[-t/2, t/2]$:

$$
\boldsymbol x = \sum_a N_a(\boldsymbol x_a + z\,\boldsymbol d_a),\qquad
\boldsymbol u = \sum_a N_a(\boldsymbol u_a + z\,\boldsymbol r_a\times\boldsymbol d_a) .
$$ (eq-se-degenerated)

* The in-plane strains are sampled on lines where they can vanish, which avoids the membrane locking. The idea is that
  of MITC8 and MITC6 {footcite}`bucalem1993,lee2004`, but neither element is one of them: the sampled fields differ.
* The shear of the quad8 is sampled at the points of MITC8 {footcite}`bathe1986`, except at the centre, where it is the
  mean of two Gauss points. The shear of the tri6 is that of the plate MITC7 {footcite}`brezzi1989`, with an internal
  rotation that is condensed in the cell.
* Two points through the thickness, each with its own metric, take the curvature of the section into account. The rule
  has 3 x 3 points on the quad8 and 7 on the tri6.

### Mass and stresses

**Mass.** $\rho t$ on the translations and $\rho t^3/12$ on the rotations. The rotation about the normal takes the
inertia $d\,\rho t^3/12$, which keeps the modes of the drilling penalty above those of the shell. The lumped mass
uses the shares of {eq}`eq-fe-lumped`.

**Stresses.** They are given at three heights, $z = -t/2, 0, t/2$: $\boldsymbol\varepsilon_m + z\boldsymbol\kappa$ in
the plane, no normal stress, and a parabolic shear $\tfrac32\,\mathbf Q/t\,(1 - (2z/t)^2)$. On a curved cell each height
has its own metric, so the strain is not exactly linear in $z$.

**Limits.**

* No laminate, no orthotropic material, no offset.
* Refused with contact and with the central differences.
* A strip of quad8 or tri6 that is one cell wide and twists, or whose section is curved, gives wrong results: take
  three cells across. The build logs a WARNING when $b^2\kappa/t$ is large, with $b$ the width and $\kappa$ the
  curvature.
* A shell that shares nodes with a solid passes it no moment: the joint is a hinge. A bond joins them
  ({ref}`th-fe-connections`).

:::{admonition} In DynaJAX
:class: tip
`formulation="shell"`, `thickness=`, `drilling=`, on planar cells of a 3D mesh. The resultants $(N_{11}, N_{22}, N_{12},
M_{11}, M_{22}, M_{12}, Q_1, Q_2)$ are in `resultants` of {py:class}`~dyna_jax.model.StressState`. Guide:
{doc}`/elements/shells`. Benchmarks of MacNeal and Harder {footcite}`macneal1985` and of NAFEMS:
{doc}`/verification/verification`.
:::

(th-se-discrete)=
## Springs and point masses

**Springs.** Between two nodes, or from a node to the ground, with the stiffness `axial` along the line of the nodes and
`x`, `y`, `z` along the global axes {footcite}`bathe1996`:

$$
\K_s = k\,\boldsymbol n\boldsymbol n^{\mathsf T} + \operatorname{diag}(k_x, k_y, k_z),\qquad
\K_e = \begin{bmatrix}\K_s & -\K_s\\ -\K_s & \K_s\end{bmatrix} .
$$ (eq-se-spring)

To the ground, $\K_e = \operatorname{diag}(k_x, k_y, k_z)$: `axial` needs two nodes. The rotational stiffnesses act in
the same way on the rotations.

**Point masses.** $m\,\mathbf I_3$ on the translations and $\operatorname{diag}(I_x, I_y, I_z)$ on the rotations, in the
consistent and in the lumped mass.

**Limits.** The springs have no damping of their own, and the inertias have no products.

:::{admonition} In DynaJAX
:class: tip
`formulation="spring"` and `formulation="point_mass"`. Guide: {doc}`/elements/springs_and_masses`.
:::

## Derivatives

Every element of this page is a closed-form JAX function of its node coordinates, of its section and of its material.
JAX differentiates it directly, and so every analysis built on it. The checks of the build (an orientation
parallel to the axis, a warped cell) use fixed numbers and carry no derivative.

```{footbibliography}
```
