# The elements: the functions of one cell

The long texts of the docstrings of the modules of `dyna_jax.elements`: the methods, their limits and their sources.

## beam.frame

``(R, L)`` of one cell of nodes ``x_e`` [2, d]: L = |x_b - x_a|, and with ``orientation`` v [3] the rotation
R [3, 3] of rows (e1, e2, e3), e1 = (x_b - x_a) / L, e2 = (v - (v . e1) e1) / |...|, e3 = e1 x e2 (a beam); without
``orientation`` the unit vector e1 [d] alone (a truss). Differentiable in ``x_e`` and ``orientation`` for a length
and a part of v orthogonal to the axis that are not zero (a ``where`` keeps the gradient finite at zero, where the
frame is undefined: `model.Setup` refuses such cells).

## beam.section_forces

The section forces of a beam at its two ends [2, 6], (N, V2, V3, T, M2, M3) in its local axes (the force and
the moment of the part beyond the cut on the part before it, see the module): f = ``local`` T u_e (``local`` the
local stiffness, ``rotation`` R, ``u_e`` [12] the global displacements and rotations of the two nodes), -f[:6] at
the first node, f[6:] at the second.

## contact.coulomb

Coulomb's friction of the pairs by the radial return (see the module): ``trial`` [p, d], the trial force -k e
of each pair (stuck); ``limit`` [p], mu N >= 0, the radius of its disc. Returns the tangential force t [p, d]
and whether each pair slides [p] (|t*| >= mu N, an open pair or one without friction included). Differentiable in
both (also at t* = 0: the norm is taken where it is positive only). A limit that is not a number (a friction NaN,
a traced value under ``jax.vmap``) slides, its force NaN: the case fails, where ``|t*| >= NaN``, False, held it
stuck by its trial force.

## contact.projection

The point is ``ref.shape_functions(xi)[0] @ y``, on a node within `SNAP`; differentiable in ``y`` and ``x`` (see the
module). It is the limit of `ITERATIONS` iterations, converged to round-off for a point near the facet (measured:
see `ITERATIONS`), not certainly for a point far from a curved facet, whose derivative (that of the stationarity) is
then approximate.

One point and one facet: ``jax.vmap`` maps it over pairs, or over the facets of a surface.

## discrete.spring_matrix

The element matrix of a spring [m d, m d], node-major: [[K_s, -K_s], [-K_s, K_s]] for two nodes ``x_e`` [2, d]
(`_stiffness`), K_s alone for a spring to the ground, ``x_e`` [1, d] (``axial`` is then refused by `Setup`: no
direction). ``rotations`` [3]: the rotational stiffnesses about the global axes, a model with
rotations: the matrix is then of 6 dofs per node, K_s = diag(K_translation, k_rx, k_ry, k_rz).

## materials.orthotropic_elastic

Orthotropic linear elasticity in the axes x, y, z of the material, those of ``eps``:
``psi = 1/2 e . S^-1 e + 2 (G_xy eps_xy^2 + G_yz eps_yz^2 + G_xz eps_xz^2)``, e = (eps_xx, eps_yy, eps_zz), with
the compliance of the normal strains (`_normal_compliance`). The axes of the material are those of the mesh, or
those of a frame: the kernels of `solid` take ``frame=`` R [3, 3], the axes of the material as its
columns in the global axes, and evaluate the law on R^T eps R (``model.Setup.assign(..., frame=)``);
its stress and tangent in the global axes are those of the
automatic differentiation, R sigma_m R^T and the rotated C. The law is in `_ANISOTROPIC`

    S = [[ 1 / Ex,      -nu_xy / Ex, -nu_xz / Ex],
         [-nu_xy / Ex,   1 / Ey,     -nu_yz / Ey],
         [-nu_xz / Ex,  -nu_yz / Ey,  1 / Ez    ]]

and the shear moduli of the engineering shear strains, sigma_ij = G_ij gamma_ij, gamma_ij = 2 eps_ij (i != j).
No normal strain couples with a shear one.

**The Poisson ratios are defined by the strains**: ``nu_ij = -eps_j / eps_i`` under a stress sigma_i alone, i the
loaded axis, the first letter of the pair. The other ratio of a pair follows from the symmetry of S, ``nu_ji =
nu_ij E_j / E_i``; it is the smaller one when E_j < E_i, so that these three are not all the larger of their pair.
Some solvers and data sheets give, under the same names xy, yz, xz, the ratio with the second axis loaded, p_ij
= -eps_i / eps_j under sigma_j: they convert by ``nu_ij = p_ij E_i / E_j``. With Ex = Ez = 2.0 GPa, Ey = 1.7 GPa
and p = 0.15 for the three pairs: nu_xy = 0.15 x 2.0 / 1.7 = 0.176471, nu_yz = 0.15 x 1.7 / 2.0 = 0.1275, nu_xz =
0.15 (Ex = Ez: the two readings agree on xz).

The constants of a deck (``exchange.DeckData.materials``) keep the convention of their file. An Ansys material
gives the ratios of this law under the labels PRXY, PRYZ, PRXZ (nu_xy = PRXY), and the ratios with the second
axis loaded under NUXY, NUYZ, NUXZ (p_ij: nu_xy = NUXY EX / EY); an isotropic one gives its one ratio under
either label. An Abaqus ``ELASTIC, TYPE=ENGINEERING CONSTANTS`` gives E1, E2, E3, nu_12, nu_13, nu_23, G12, G13,
G23 in this order, its ratios in the convention of this law (the axes 1, 2, 3 being x, y, z: note nu_13 before
nu_23). Without the conversion, the stiffness of the pad of the pin-disc deck (Ex = Ez = 2.0 GPa, Ey = 1.7 GPa,
NUij = 0.15) misses that of Ansys by 6.3e-3.

With Ex = Ey = Ez = E, the three ratios nu and the three G = E / (2 (1 + nu)), it is `isotropic_elastic` (to the
round-off). The stiffness is positive definite when the moduli are positive, ``1 - nu_xy nu_yx > 0`` (and the
same for yz and xz) and ``1 - nu_xy nu_yx - nu_yz nu_zy - nu_xz nu_zx - 2 nu_yx nu_zy nu_xz > 0``:
``model.Setup.material`` refuses a material that breaks them (`_orthotropic_refusal`), the law itself does not
check. In a planar model z is the normal to the plane: plane strain keeps eps_zz = 0, plane stress condenses
eps_zz (`plane_stress`, exact here: sigma_zz couples with the normal strains alone; with a frame too, whose axes
in plane keep z as their third one). In axisymmetry the third direction is the hoop one: its axes come from a
frame (``Setup.assign(..., frame=)``), which says which of x, y, z is the hoop direction.

## materials.plane_stress

The law ``density`` under plane stress (sigma_zz = d psi / d eps_zz = 0), as a density of eps [3, 3]
that ignores its zz entry, with the same parameters.

eps_zz is eliminated by one Newton step on ``d psi / d eps_zz = 0`` from eps_zz = 0 (`_plane_stress_strain`),
which is exact for a density quadratic in eps (a linear law): its tangent is then the Schur complement of C
on zz, ``E / (1 - nu^2)`` for the isotropic law. A nonlinear law would need the iteration. The condensation
leaves sigma_xz and sigma_yz to the law: they vanish with eps_xz = eps_yz = 0 for a law that couples no shear
with a normal strain (`isotropic_elastic`, `orthotropic_elastic` in the global axes).

## materials.principal

Principal values of the symmetric tensors ``t`` [..., 3, 3] -> [..., 3], from the largest to the smallest
(sigma_1 >= sigma_2 >= sigma_3), by ``jnp.linalg.eigvalsh`` (which reads the lower triangle).

Differentiable where the three values are distinct. Where two are equal (a uniaxial or a zero stress), they
are not differentiable: JAX then returns a finite value, the derivative along one eigenvector picked in the
double eigenspace, which is not a gradient.

## materials.von_mises

Von Mises equivalent of the symmetric tensors ``s`` [..., 3, 3] -> [...]: ``sqrt(3/2 dev(s) : dev(s))``,
|sigma| in simple tension, sqrt(3) tau in pure shear.

The square root is safe: the gradient is finite everywhere, so that a sum or a smoothed maximum of von Mises
over a field never gives NaN. It is ``3/2 dev(s) / vm``, of norm sqrt(3/2), and zero where the computed
deviator is exactly zero (a zero stress, a hydrostatic one whose trace / 3 rounds back to its diagonal). Von
Mises has a kink at a hydrostatic stress, as |x| at 0: near one, the gradient keeps its norm and follows the
direction of the deviator, round-off included.

## shell.corner_determinants

det(J) at the corners of the cells ``coords`` [n_cells, n, 3] projected on their mean planes, [n_cells, n]
(NumPy, used to check meshes on the host), relative to the size of the cell (the mean of |x_a - c|^2): positive at
every corner for a convex quad4 (det J is then positive everywhere) and a tri3 of non-zero area. For a curved cell
(n = 8, 6), at its nodes then at its points [n_cells, n + n_points]: the area elements of its surface projected on
its mean plane (that of int n dA), positive when its normal turns by less than 90 degrees from the mean one.

## shell.frame

``(R, y)`` of one cell of nodes ``x_e`` [n, 3]: the rotation R [3, 3] of rows (e1, e2, n) and the coordinates
[n, 2] of the nodes along e1, e2 from node 0 (the cell projected on its mean plane, see the module). Differentiable
in ``x_e`` for a cell of non-zero area (`model.Setup` refuses the others); where the normal crosses the global x
(`PARALLEL`), the axes 1 and 2 jump (the resultants change of axes, not the stiffness of an isotropic law).

## shell.frames

The axes [n_points, 3, 3] of one cell of nodes ``x_e`` [n, 3] at its points (`REFERENCES`), the rows (e1, e2,
n): those of its `resultants`. The same at every point of a flat cell (`frame`); those of the surface at each point
of a curved one: n its normal, e1 the global x projected on its tangent plane, or dx / dxi where the global x is
normal to it (`PARALLEL`).

## shell.mass_matrix

The mass of one cell of nodes ``x_e`` [n, 3] in the global axes, [6 n, 6 n]: int N_a N_b dA times rho t on the
translations and rho t^3 / 12 (1 - (1 - d) n n^T) on the rotations, n the normal and d = ``drilling`` between 1e-6
and 1 (see the module). With ``lumped``, the diagonal [6 n], positive: int N_a dA times the diagonal of
these densities, exact for a cell normal to a global axis (an inclined one mixes the inertia of its normal rotation
with the others, and the modes of the penalty come back lower: take the consistent mass).

On a curved cell the rotations of two nodes turn the fibre about their own directors: rho t^3 / 12 ((d_a . d_b) 1 -
d_b d_a^T + d d_a d_b^T); its lumped mass shares the mass of the cell as int N_a^2 dA (the row sums, `nodal_areas`,
are negative or zero at the corners), n the director of each node.

## shell.resultants

The stress resultants [n_points, 8] of one cell at its points (`RESULTANTS`), per unit length, in its frame, for
the displacements ``u_e`` [6 n]: the membrane forces N = t C eps (N11 > 0 in tension), the moments M = t^3 / 12 C
kappa (M11 > 0 stretches the top, the side of the normal, along axis 1), the transverse shear forces Q = k t G
gamma.

On a curved cell, in the axes of each point (`frames`), N and M are those of the equilibrium of the section: the
integrals of sigma n(z) dl(z) and of z times it over the fibre, per unit length of the surface of the nodes (the
section opens or closes with the curvature), by the two Gauss heights; N12 and M12 the means of the two off-diagonal
terms, which differ by M / R.

## shell.stiffness_matrix

The stiffness [6 n, 6 n] of one cell of nodes ``x_e`` [n, 3] in the global axes, of section tangents ``C``, ``G``
(`tangents`): int (B_m^T t C B_m + B_b^T t^3/12 C B_b + B_s^T k t G B_s) dA, plus the penalty ``drilling`` t (G_11 +
G_22) / 2 times A / n sum_a (tz_a - (v,x - u,y)_a / 2)^2. Symmetric; with ``drilling`` > 0 of rank 18 for a quad4
(its kernel: the 6 rigid motions) and 11 for a tri3, whose constant shear leaves one more motion without energy: two
triangles that share an edge have 6 (the motion does not pass from a cell to the next).

A curved cell (quad8, tri6) has the same energy, its in-plane part int B^T C B dA dz summed over the two Gauss
heights of the thickness (`_layer`), the bubble of a tri6 eliminated (`_condensed`; it has no mass); its kernel is
the 6 rigid motions.

## shell.strain_and_stress

Strain and stress of one cell at its points and `LAYERS`, [n_points, 3, 3, 3] each (bottom, middle, top, then
the tensor in the global axes), for the displacements ``u_e`` [6 n] and the law ``density`` of ``parameters``.

In the frame of the cell the in-plane strain is eps + z kappa and the stress that of the law with sigma_33 = 0
(eps_33 is that of the law); the transverse shear stress is that of the equilibrium, 3/2 Q / t (1 - (2 z / t)^2):
3/2 Q / t in the middle, zero on the two faces, and the shear strain the one that the law gives it, not the
kinematic one of the theory (constant through the thickness). On a curved cell the in-plane strain is that of each
layer, whose fibres are longer or shorter than those of the middle (not linear in z: larger on the inner side).

## solid.material_tangent

Tangent C [3, 3, 3, 3] of the law ``density`` at the displacement gradient ``grad_u`` [3, 3], with the
``parameters`` of the law (``E, nu`` for the default), in the global axes.

``frame`` [3, 3] (None: the global axes): the axes of the material as columns; the law reads R^T eps R, and C is
the Hessian of that density, the tangent of the material axes turned to the global ones (C_ijkl = R_ia R_jb R_kc
R_ld C_m,abcd, by the automatic differentiation).

## solid.nodal_volumes

Their sum is the volume of the cell, the integral of det J by its rule: exact for the default rule of every cell of
this library, curved or in axisymmetry too. In plane it is per unit thickness (the caller applies the thickness). A
corner of a quadratic cell takes a share of opposite sign or none (on an affine cell: hex20 -V/8, quad8 -V/12, tet10
-V/20, tri6 0). They are the row sums of the consistent mass of a unit density (`mass_matrix`), the shape functions
summing to one.

## solid.stiffness_matrix

Stiffness [d n, d n] of one cell from its geometry, for a linear law ``density`` and its ``parameters``
(``E, nu`` for the default; d = ``dN_dx.shape[-1]``).

A linear law has the same tangent everywhere: it is evaluated once, at zero strain. A planar cell
uses its in-plane block; ``hoop`` [n_points, n_nodes] (N_a / r, axisymmetric) adds the terms of the
hoop strain, which acts on the radial component 0. ``mean`` [n_nodes, 3] (a solid cell; `_mean_gradients` of
its geometry) gives the stiffness of the mean dilatation (the module): with P_q[a, i] = (mean[a, i] -
dN_a/dx_i (q)) / 3, the change of the dilatation of point q by u_ai, the full stiffness gains the terms of P I
in the strain, through C : I and I : C : I.

``frame`` [3, 3]: the axes of the material (`material_tangent`; None: the global axes), the tangent evaluated once;
[n_points, 3, 3], those of each point, one tangent per point (`_point_stiffness`).

## solid.strain_and_stress

Strain and stress of one cell at its points, [n_points, 3, 3] each, for nodal displacements ``u_e``
[n_nodes, d]: eps = sym(grad u) completed to 3x3 (`_displacement_gradient`: eps_zz = 0 in plane, the hoop
strain with ``hoop`` in axisymmetry, the dilatation of the mean with ``mean`` [n_nodes, 3], a solid cell),
then sigma = d psi / d eps with ``density``, the law of 3D, and its ``parameters`` (the gradient of psi(sym(G))
at G = eps, the one whose Hessian is `material_tangent`).

Under ``hypothesis="plane_stress"``, eps_zz is the one that makes sigma_zz vanish, by the step of the
condensed law (`materials.plane_stress`): the strain gains its zz entry, the stress has none. ``density`` is
then the law before its condensation. eps is the tensor strain (eps_xy = gamma_xy / 2).

``frame`` [3, 3] or [n_points, 3, 3]: the axes of the material, the same at every point or those of
each, the law read on R^T eps R (`material_tangent`); the strain and the stress returned stay in the global axes (in
those of the material: R^T eps R and R^T sigma R). Under plane stress the zz strain that makes sigma_zz vanish is
that of the material axes, which keep z.

## solid.strain_energy

Strain energy of one cell from its geometry (`geometry`) for nodal displacements ``u_e`` [n_nodes, d]:
the sum over its points of ``psi(eps(u)) dV``, with the law ``density`` and its ``parameters``, eps that of the
mean dilatation with ``mean`` [n_nodes, 3] (a solid cell). Its Hessian in ``u_e`` is `stiffness_matrix` (same
geometry, law, ``hoop`` and ``mean``); `model.Structure.strain_energy` sums it over the cells. ``frame`` [3, 3]
or [n_points, 3, 3]: the axes of the material (`material_tangent`; None: the global axes).

## surface.area_vectors

Their sum is the vector area ``int n dS``, and ``sum_a x_a . A_a`` is ``int x . n dS``.

The rule of each facet type integrates ``A_a`` exactly (see the module). Over a closed skin, to round-off:
``sum x_a . A_a`` is ``d`` times the volume it encloses (the area per unit thickness in plane), 3 times the
volume of revolution in axisymmetry; the vector areas sum to zero in 3D and in plane, but not in
axisymmetry, where the radial components sum to the integral of div e_r = 1 / r over the volume, ``2 pi``
times the area of the section (the axial ones to zero).

The facet has a non-zero area at its points (the face of a cell of positive Jacobian): `geometry` and
`segment.geometry` divide by it.
