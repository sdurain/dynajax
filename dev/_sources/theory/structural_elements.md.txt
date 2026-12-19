# Structural elements

Beside the continuum cells of {doc}`finite_elements`, DynaJAX computes the elements of structural theories: trusses,
three-dimensional Timoshenko beams, Reissner-Mindlin shells (flat facets and curved cells), springs and point
masses. They carry rotational degrees of freedom, have no isoparametric reference of the solid kind, and are each
written as one function of one cell, in pure JAX, mapped over the cells of a block by `jax.vmap`. The notation is that
of {ref}`th-notation`; generalized strains are Voigt vectors defined below.

All these elements are declared by {py:meth}`~dyna_jax.model.Setup.elements` with a `formulation=` (`"truss"`,
`"beam"`, `"shell"`, `"spring"`, `"point_mass"`) on the cells of a 3D model, with an isotropic material.

(th-se-dofs)=
## Rotational degrees of freedom

A node has 3 translations, and 3 small rotations $(r_x, r_y, r_z)$ about the global axes only if a cell turns it (a
beam, a shell, a rotational spring, a rotary inertia); the rotations that no cell turns are absent from the dof
numbering, and a free rotation without any stiffness is refused when the model is built. The rotations are small
(infinitesimal) in every element of this page: the elements are linear.

(th-se-truss)=
## Trusses

**Hypotheses.** A straight bar of section $A$ that carries a uniform axial force, pinned at its two nodes. With
$\boldsymbol n = (\boldsymbol x_b - \boldsymbol x_a)/L$:

$$
\mathbf K = \frac{EA}{L}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}\otimes\boldsymbol n\boldsymbol n^{\mathsf T},
\qquad
\mathbf M = \frac{\rho AL}{6}\begin{bmatrix}2 & 1\\ 1 & 2\end{bmatrix}\otimes\mathbf I_3,
\qquad
N = \frac{EA}{L}\,\boldsymbol n\cdot(\boldsymbol u_b - \boldsymbol u_a),
$$ (eq-se-truss)

the lumped mass $\rho AL/2$ on each translation, $N > 0$ in tension. The truss moves its translations only.

(th-se-beam)=
## Three-dimensional Timoshenko beams

**Physical problem.** A slender straight member in tension, torsion and bending in two planes, with the shear
deformation of its section (Timoshenko) or without it (Euler-Bernoulli) {footcite}`przemieniecki1968`.

**Hypotheses.** Two nodes, six dofs per node, small displacements and rotations; constant section described in its
principal axes (no product of inertia, no offset): area $A$, second moments $I_y = \int z^2\,\mathrm dA$ and
$I_z = \int y^2\,\mathrm dA$, Saint-Venant torsion constant $J$ (`torsion`, not the polar moment), shear factors
$k_y, k_z$ (`shear_y`, `shear_z`; omitted, the beam is rigid in shear: Euler-Bernoulli). $G = E/(2(1+\nu))$.

**Local frame.** $\boldsymbol e_1 = (\boldsymbol x_b - \boldsymbol x_a)/L$; $\boldsymbol e_2$ the part of the
`orientation` vector $\boldsymbol v$ orthogonal to $\boldsymbol e_1$, normalized (Gram-Schmidt); $\boldsymbol e_3 =
\boldsymbol e_1\times\boldsymbol e_2$. A vector $\boldsymbol v$ within `PARALLEL` = $10^{-8}|\boldsymbol v|$ of the
axis is refused. The rotation $\mathbf R$ has the rows $(\boldsymbol e_1, \boldsymbol e_2, \boldsymbol e_3)$ and the
global stiffness is $\mathbf K_g = \mathbf T^{\mathsf T}\mathbf K_l\mathbf T$, $\mathbf T = \operatorname{blockdiag}
(\mathbf R, \mathbf R, \mathbf R, \mathbf R)$.

**Governing equations and discretization.** The axial and torsion parts are linear interpolations: $EA/L$ and
$GJ/L$ times $\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$. In each bending plane, the deflection and the section
rotation are interpolated by the **interdependent shape functions of Friedman and Kosmatka** {footcite}`friedman1993`:
cubic for the deflection and quadratic for the rotation, coupled through the shear parameter so that they solve the
homogeneous Timoshenko equations exactly. The element is therefore **exact in statics for a constant section loaded
at its nodes**, and free of shear locking at any slenderness. With

$$
\phi = \frac{12EI}{kGAL^2},\qquad a = \frac{EI}{(1+\phi)L^3},\qquad
\mathbf K_b = a\begin{bmatrix}
12 & 6L & -12 & 6L\\
6L & (4+\phi)L^2 & -6L & (2-\phi)L^2\\
-12 & -6L & 12 & -6L\\
6L & (2-\phi)L^2 & -6L & (4+\phi)L^2
\end{bmatrix}
$$ (eq-se-beam-bending)

on $(v_1, r_{z1}, v_2, r_{z2})$ with $I_z$, $k_y$, and on $(w_1, r_{y1}, w_2, r_{y2})$ with $I_y$, $k_z$ and the
signs $\operatorname{diag}(1, -1, 1, -1)$, because in the plane $(x, z)$ the rotation is $r_y = -\mathrm dw/\mathrm dx$.
$\phi = 0$ (no shear factor) gives the Euler-Bernoulli stiffness.

**Mass.** Consistent: $\frac{\rho AL}{6}\begin{bmatrix}2&1\\1&2\end{bmatrix}$ in tension, $\frac{\rho(I_y+I_z)L}{6}
\begin{bmatrix}2&1\\1&2\end{bmatrix}$ in torsion (polar moment $J_0 = I_y + I_z$), and in each bending plane
$\int_0^L(\rho A\,\mathbf N^{\mathsf T}\mathbf N + \rho I\,\mathbf T^{\mathsf T}\mathbf T)\,\mathrm dx$ with the
interdependent deflection and rotation functions $\mathbf N$, $\mathbf T$, integrated by a 4-point Gauss-Legendre
rule, exact for these degree-6 integrands ($\phi = 0$: Euler-Bernoulli with rotary inertia). **Lumped** (a choice of
this library): $\rho AL/2$ on each translation, and on the rotations of each node the diagonal of
$\mathbf R^{\mathsf T}\operatorname{diag}(\rho J_0L/2,\ \rho I_yL/2,\ \rho I_zL/2)\,\mathbf R$: each rotation receives
a share of the inertia of the section, never of the mass of the bending (exact for a beam along a global axis).

**Section forces.** $\mathbf f = \mathbf K_l\mathbf u_l$ at both ends, exact without distributed load:
$(N, V_2, V_3, T, M_2, M_3)$ in the local axes, the action of the part beyond a cut on the part before it.

**Properties.** $\mathbf K_l$ is symmetric positive semi-definite with the six rigid motions as kernel; the mass is
symmetric positive definite for $\rho > 0$.

(th-se-shells)=
## Shells: Reissner-Mindlin theory

**Physical problem.** Thin and moderately thick curved structures in membrane, bending and transverse shear.

**Hypotheses** (both families). The theory of Reissner and Mindlin: straight fibres through the thickness $t$ that
rotate independently of the middle surface; small displacements and rotations; no offset; an isotropic material,
with the plane-stress tangent $\mathbf C$ of the law ({doc}`constitutive_laws`) and its transverse shear modulus
$\mathbf G$; for a homogeneous linear law the section is integrated exactly,

$$
\mathbf N = t\,\mathbf C\boldsymbol\varepsilon_m,\qquad \mathbf M = \frac{t^3}{12}\,\mathbf C\boldsymbol\kappa,\qquad
\mathbf Q = k\,t\,\mathbf G\boldsymbol\gamma,\qquad k = \tfrac56\ (\texttt{SHEAR\_FACTOR}) .
$$ (eq-se-section)

**Weak form.** The stationarity of the strain energy of the middle surface $S$,

$$
\Pi_{\text{int}} = \frac12\int_S\left(\boldsymbol\varepsilon_m^{\mathsf T}t\mathbf C\boldsymbol\varepsilon_m
+ \boldsymbol\kappa^{\mathsf T}\frac{t^3}{12}\mathbf C\boldsymbol\kappa
+ \boldsymbol\gamma^{\mathsf T}kt\mathbf G\boldsymbol\gamma\right)\mathrm dA
+ \Pi_{\text{drill}},
$$ (eq-se-shell-energy)

plus the drilling penalty below, gives
$\mathbf K = \int(\mathbf B_m^{\mathsf T}t\mathbf C\mathbf B_m + \mathbf B_b^{\mathsf T}\tfrac{t^3}{12}\mathbf C
\mathbf B_b + \mathbf B_s^{\mathsf T}kt\mathbf G\mathbf B_s)\,\mathrm dA$ + penalty. The difficulty is **locking**:
interpolated naively, the transverse shear (and, on curved cells, the membrane strain) cannot vanish in pure bending
of a thin shell, and the element becomes far too stiff. Each element below removes it by an *assumed strain* field.

### Flat facets: quad4 and tri3

* **Frame.** Newell's normal $\boldsymbol n = \boldsymbol S/|\boldsymbol S|$, $\boldsymbol S = \sum_a(\boldsymbol x_a
  - \boldsymbol c)\times(\boldsymbol x_{a+1} - \boldsymbol c)$; axis 1 the global $x$ projected (the first edge when
  $x$ is within `PARALLEL` = $10^{-3}$ of the normal), axis 2 $= \boldsymbol n\times\boldsymbol e_1$.
* **Kinematics.** At the height $z$: $(u + z\,t_y,\ v - z\,t_x,\ w)$ in the frame; generalized strains
  $\boldsymbol\varepsilon_m = (u_{,x};\ v_{,y};\ u_{,y} + v_{,x})$, $\boldsymbol\kappa = (t_{y,x};\ -t_{x,y};\
  t_{y,y} - t_{x,x})$, $\boldsymbol\gamma = (w_{,x} + t_y;\ w_{,y} - t_x)$; stiffness points: 2 x 2 Gauss (quad4), the
  centroid (tri3).
* **Warped quad4.** Computed on its mean plane, its projected corners tied to the nodes by rigid arms along
  $\boldsymbol n$ (a corner at height $-h$ moves by $\boldsymbol u - h\,\boldsymbol r\times\boldsymbol n$), so that the
  six rigid motions strain no cell; a WARNING is written beyond 5 % of warping.
* **Transverse shear of the quad4: MITC4** {footcite}`dvorkin1984`. The covariant transverse shear strains are sampled
  at the four edge midpoints, interpolated linearly along the other direction, and pushed to the frame by the inverse
  Jacobian.
* **Transverse shear of the tri3: DSG3** {footcite}`bletzinger2000` (discrete shear gaps), **averaged over the three
  cyclic orders of the nodes** (so that it does not depend on the first node), with **Krysl's relaxed shear factor**
  {footcite}`krysl2022`
  $$
  k = \frac56\,\frac{t^2}{t^2 + \alpha h^2},\qquad h^2 = 2A,\qquad \alpha = \frac{5/6}{3} .
  $$ (eq-se-krysl)
* **Drilling rotation.** A flat shell has no stiffness about its normal: a penalty ties $t_z$ to the rotation of the
  membrane at each node, after Hughes and Brezzi {footcite}`hughes1989` (simplified),
  $$
  \Pi_{\text{drill}} = \frac12\,\texttt{drilling}\cdot t\,\frac{G_{11} + G_{22}}{2}\cdot\frac{A}{n}\sum_{a=1}^{n}
  \left(t_{z,a} - \tfrac12(v_{,x} - u_{,y})_a\right)^2,\qquad \texttt{drilling} = 10^{-2}\ \text{by default}.
  $$ (eq-se-drilling)
  Too weak a penalty lets twisted surfaces deform too much; too strong, it stiffens coarse curved meshes; the
  docstring of `dyna_jax/elements/shell.py` gives the sensitivity measured on the twisted beam and the pinched
  hemisphere of MacNeal and Harder {footcite}`macneal1985`.
* **Rank.** With `drilling` > 0 the stiffness has rank 18 on a quad4 (kernel: the 6 rigid motions) and 11 on a tri3,
  whose constant shear leaves one more zero-energy motion inside a cell, which does not propagate to its neighbours.
* **Mass.** $\rho t$ on the translations, $\rho t^3/12$ on the two fibre rotations, and `drilling` $\cdot\rho t^3/12$
  (clipped to $[10^{-6}, 1]$) on the normal rotation, i.e. $\frac{\rho t^3}{12}(\mathbf I - (1 - d)\boldsymbol n
  \boldsymbol n^{\mathsf T})$: the inertia of the drilling motion keeps the modes of the penalty alone near
  $\omega^2 = 12G/(\rho t^2)$, above those of the plate. Lumped: the shares $\int N_a\,\mathrm dA$.

### Curved cells: quad8 and tri6

* **Degenerated solid** {footcite}`ahmad1970`: $\boldsymbol x = \sum_a N_a(\boldsymbol x_a + z\,\boldsymbol d_a)$,
  $\boldsymbol u = \sum_a N_a(\boldsymbol u_a + z\,\boldsymbol r_a\times\boldsymbol d_a)$, $z\in[-t/2, t/2]$, the
  director $\boldsymbol d_a$ the unit normal of the cell's own surface at node $a$ (no averaging between cells, so each
  cell stays a function of its own nodes); the six rigid motions strain no cell, whatever its shape.
* **In-plane strains assumed against membrane locking.** The covariant components are sampled on lines where they can
  vanish (the idea of MITC8 and MITC6 {footcite}`bucalem1993,lee2004`), at every height of the fibre, carried as
  tensors to the points of the rule; the mean over the cell equals the compatible mean at each height, which the
  membrane and bending patch tests need on distorted meshes. The quad8 keeps the $\eta^2$ part of
  $\varepsilon_{\xi\xi}$ and drops the $\xi\eta^2$ part. **Neither element is MITC8 nor MITC6.**
* **Transverse shear.** Quad8: sampled at the points of MITC8 {footcite}`bathe1986`, except at the centre, where the
  mean of two Gauss points replaces the centre value. Tri6: the shear of the plate element MITC7 of Brezzi, Bathe and
  Fortin {footcite}`brezzi1989` (tangential values on the edges and cell means), with a rotation bubble that vanishes on
  the edges and is **condensed statically** in the cell.
* **Thickness.** Two Gauss heights $z/t = \pm 1/(2\sqrt3)$, each with its own metric, so that the curvature of the
  section counts; a thickness of twice the radius of curvature or more is refused. Stiffness rules: 3 x 3 Gauss
  (quad8), Radon's 7 points (tri6); the reduced 2 x 2 rule of the quad8 (8 zero-energy motions) is refused.
* **Drilling** as above with $\boldsymbol r\cdot\boldsymbol d - \tfrac12\boldsymbol d\cdot\operatorname{curl}
  \boldsymbol u$; a curved cell carries the out-of-plane moments by itself and depends little on `drilling`.
* **Mass** $\rho t$ and $\rho t^3/12$ about the directors; lumped by the shares $\int N_a^2\,\mathrm dA$ of Hinton,
  Rock and Zienkiewicz {footcite}`hinton1976`, positive at each node.

**Stresses.** Three layers ($z = -t/2, 0, t/2$): in-plane strain $\boldsymbol\varepsilon_m + z\boldsymbol\kappa$,
$\sigma_{33} = 0$, transverse shear parabolic, $\tfrac32\,\mathbf Q/t\,(1 - (2z/t)^2)$; resultants
$(N_{11}, N_{22}, N_{12}, M_{11}, M_{22}, M_{12}, Q_1, Q_2)$; the nodes take the middle layer.

**Verification.** The patch tests and the shell problems of MacNeal and Harder {footcite}`macneal1985`, the
Scordelis-Lo roof and the NAFEMS shell benchmarks are in the verification suite ({doc}`/verification/verification`).

(th-se-discrete)=
## Springs and point masses

* **Springs** (`formulation="spring"`, cells `spring`, `bush` of two nodes, `spring1`, `bush1` to the ground):
  $\mathbf K_s = k\,\boldsymbol n\boldsymbol n^{\mathsf T} + \operatorname{diag}(k_x, k_y, k_z)$ on the relative
  displacement $\boldsymbol u_b - \boldsymbol u_a$ (`axial`, `x`, `y`, `z`), the element matrix
  $\begin{bmatrix}\mathbf K_s & -\mathbf K_s\\ -\mathbf K_s & \mathbf K_s\end{bmatrix}$ ($\mathbf K_s$ alone to the
  ground); rotational stiffnesses $\operatorname{diag}(k_{rx}, k_{ry}, k_{rz})$ on $\boldsymbol r_b - \boldsymbol r_a$,
  uncoupled from the translations; axes are the global ones {footcite}`bathe1996`.
* **Point masses** (`formulation="point_mass"`): $m\mathbf I_3$, or $\operatorname{diag}(m, m, m, I_x, I_y, I_z)$
  with rotary inertias (no product of inertia), the same consistent and lumped.

:::{admonition} Differentiability
:class: dj-differentiable
Every element of this page is a closed-form JAX function of its node coordinates and of its values (section,
thickness, `drilling`, spring rates, masses, material), so that the stiffness, the mass and every analysis built on
them are differentiable in these values and, through {py:meth}`~dyna_jax.model.Structure.with_nodes`, in the shape,
to any order. The frames (Newell's normal, the beam axes, the directors of the curved cells) are computed in JAX and
differentiated with the rest. The cell types and the refusal tests (an orientation parallel to the axis, the warping,
the thickness against the curvature) are host checks on the build values and carry no derivative.
:::

## Limits

* Small displacements and rotations only.
* Shells: isotropic homogeneous material only (no laminate, no orthotropy), no offset; refused with contact, damping by
  region, central differences; a strip one cell wide that twists or whose section is curved is wrong (three cells
  across are needed; the build warns); shells sharing nodes with solids transmit the translations only (a hinge), the
  bonds of {doc}`finite_elements` tie them properly.
* Beams: `beam3` (a quadratic beam) is not computed; deck orientations and sections are not read; refused in planar
  models, with central differences and with damping by region.
* No contact on a model with rotational dofs.

## Implementation and examples

* Files: `dyna_jax/elements/beam.py` (`frame`, `beam_stiffness`, `beam_mass`, `lumped_mass`, `section_forces`),
  `dyna_jax/elements/shell.py` (`frame`, `operators`, `stiffness_matrix`, `mass_matrix`, `strain_and_stress`,
  `resultants`), `dyna_jax/elements/discrete.py` (springs, point masses).
* Public entries: {py:meth}`~dyna_jax.model.Setup.elements` (`formulation=`, `thickness=`, `drilling=`, `area=`,
  `inertia_y=`, `inertia_z=`, `torsion=`, `shear_y=`, `shear_z=`, `orientation=`), and the API module pages of
  `dyna_jax.elements.beam`, `dyna_jax.elements.shell`, `dyna_jax.elements.discrete`.
* Examples: {doc}`/user_guide/elements`, {doc}`/examples/01_modal_plate`, {doc}`/examples/03_harmonic_beam_1d`,
  {doc}`/verification/verification` (shell benchmarks).

```{footbibliography}
```
