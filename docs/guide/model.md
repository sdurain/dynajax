# The model: tree, structure, mesh

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## Mesh.from_deck

Computational mesh of a file read by ``dyna_jax.exchange.read_deck``.

Nodes keep the order of ``deck.node_ids``; blocks of the same type are merged, types in
their order of first appearance. File ids become 0-based indices and are kept in
`node_ids` and `cell_ids`; node and element sets keep their names. Every element block of
the deck becomes cells: drop the types you do not want at reading time with
``read_deck(..., skip_elements=...)``, which reports them. The surfaces of the deck
(``DeckData.surfaces``, rows (element id, face)) become `facet_sets` of the same names, rows
(cell, side), the sides -1 and -2 of a surface element (the faces of a shell) included; the faces that are
no face of a cell of the mesh are left out, at INFO level on the logger ``dyna_jax.model.mesh``: the faces
of an element absent from the mesh (``skip_elements``), a side that the element does not have
(``DeckData.check`` lists them). Instances,
frames, assemblies, units, materials and the unsupported cards stay in the deck. Nodes that belong to no
cell are kept (indices stay those of the file order); ``Setup.build`` drops them (no dof).

The mesh keeps the formulation that the file gives its hexahedra (the element type of each block,
``ElementBlock.source_type``, and its options, ``ElementBlock.options``: an Ansys SOLID185 under its
default KEYOPT(2) = 0 is in mean dilatation, B-bar); ``Setup.build`` says at INFO level the cells whose
declared ``integration=`` is not that one, or that dyna_jax has no such formulation.
Nothing of a computation depends on it.

## Mesh.boundary

The skin of the mesh: the facets that one cell only owns, and with ``groups`` the facets between
two groups, as a `Boundary` (NumPy, on the host).

A solid cell gives its faces (tri3, quad4; tri6, quad8 for tet10 and hex20), a planar cell its edges
(line2; line3 for tri6 and quad8): the faces of ``exchange.FACES`` (corners, outward normal), then
the mid-side nodes of the quadratic cells, so that every facet is a cell of the VTK type it names.
wedge15 gives the corners of its faces only (tri3, quad4, also beside a hex20 or a tet10); the cells
outside ``exchange.FACES`` (masses, springs, beams) give none. In a mesh that holds solid cells, the
planar cells (shells, rigid surfaces of a 3D deck) are surfaces themselves and give none either: their faces are
the sides -1 and -2 of a facet set.

A facet is matched with the facets of the other cells by its distinct corners: the face of a collapsed
cell (repeated nodes, a hex8 written as a wedge) keeps its type and its nodes, a quad with a repeated
corner meets the triangle of its neighbour, and a facet with fewer distinct corners than a triangle
(a segment in 2D) has no area and is dropped. A facet is kept when one cell only owns it; a facet
that more than two cells share (a non-manifold mesh) is dropped.

``groups``: one integer label per cell [n_cells] (global cell order), e.g. the part of each cell; the
facets between two cells of different labels are then kept too, once on each side, each with the
node order of its own cell (outward of it): every group is a closed surface of its own (when no
facet is shared by more than two cells). The facets between two cells of the same label are
dropped. A boolean mask is two labels: a set of cells and the rest.

Returns
-------
`Boundary`: ``facets`` {facet type: nodes [f, n]}, ``cell`` [n_facets] (the owning cell, global cell
order) and ``side`` [n_facets] (its face number, the index in ``exchange.FACES[cell type]``), the
facets numbered type by type like `cells`, by cell then side within a type. Empty (no facet type)
for a mesh without a cell of ``exchange.FACES``.

## Mesh.with_degree

The same mesh with cells of degree ``degree``: 2, quadratic cells (hex8 -> hex20, tet4 -> tet10,
quad4 -> quad8, tri3 -> tri6), or 1, linear cells (the reverse). Its edges are straight in both directions.
Degree 2 is the choice for bending: linear solid cells (hex8, tet4) lock, far too stiff in a slender
beam (a hex8 cantilever of 4 x 1 x 1 cells gives 0.28 of Timoshenko's deflection, a hex20 one 10 x 1 x 1 cells
0.98).

Degree 2: one node at the middle of every edge of a linear cell, shared by the cells around the edge. An edge
that a quadratic cell of the mesh already has keeps its middle node, so that a mesh of mixed degrees is
repaired: no middle node is left free. The new nodes come after the others, in the order of their edges (the
two corner indices, the smaller first, in lexicographic order), at the mean of the two corners; a node set
gains the new nodes of the edges whose two corners belong to it, and the file ids (`node_ids`) continue from
the largest. Where the quadratic cells around an edge disagree on its middle node (nodes not merged), the
first of them in the cell order gives it. A mesh where an edge of a cell is the diagonal of a quadrilateral
face of another (tetrahedra beside a hexahedron, a triangle on its face) is refused: a hex20 or quad8 face has
no node at the middle of its diagonal. A mesher that puts the middle nodes of a curved boundary on the curve
moves the new nodes afterwards (``meshes/disc.py`` does).

Degree 1: the corners of every quadratic cell. The middle nodes that no cell uses any more are removed, and
only them (a node of no cell stays); the other nodes keep their order, renumbered without gaps, and the node
sets and the file ids follow them (a node set may become empty).

In both directions the cells keep their order, and the element sets, the facet sets (a face keeps its number,
``exchange.FACES``) and the cell ids follow them; the formulation of the file's cells (`from_deck`) is
dropped, as the cells are not those of the file any more. The cells of one type are one block: when two blocks
become one type and a block of another type lies between them (``quad4``, ``tri3``, ``quad8`` to degree 2), the
cells of the later block move up behind the earlier one, their sets and ids with them. A mesh already of degree
``degree`` is returned as it is; a cell type other than these eight, the discrete cells (springs and point
masses) and the two-node trusses and beams (``bar2``, ``beam2``), which it keeps as they are (their nodes are
corners: a beam along an edge of a quadratic cell meets it at its corners only), is refused. This mesh does not
change (frozen).

## Structure.with_nodes

The same structure on new node coordinates [n_nodes, 3] (differentiable in ``nodes``); a planar
structure reads their first two columns, and also takes [n_nodes, 2]. The contact pairs and their
parent coordinates stay those found by the build; their gaps, normals and weights follow ``nodes``,
without the checks of the build: a change of shape that makes a slave node enter its master gives a
negative initial gap (a contact force at zero displacement), not an error. The loads of the pressures and of
the gravity follow ``nodes`` too (the areas and normals of the facets, the volumes of the cells). The named
values do not change. The connections (``Setup.connection``) keep the arms and the weights of the build, the
bonds (``Setup.bond``) the weights and the offsets: not only the derivative, the displacements would be wrong on
a mesh where their nodes have moved from their reference node, or from the point of the master that they follow.
Such coordinates are refused (build the model again on the moved mesh), and traced ones (``jax.grad``,
``jax.jit``), which cannot be compared, said at WARNING level; likewise the directions of a cylindrical frame
(``Setup.frame``), which stay those of the build: coordinates that turn its nodes about its axis are refused, a
move along the radius or the axis taken. The limit of the thickness of the quad8 and tri6
shells (twice their radius of curvature) is that of ``nodes``, checked here and on the values given later; on
traced ones it is not checked, said at WARNING level. The axes of a material in a cylindrical frame
(``Setup.assign(..., frame=)``) are those of the points of its cells on ``nodes``: they follow them, a
derivative of shape included (the check of the build, that no point is on the axis, is not made again: a point
moved exactly onto it gives NaN, to the round-off a direction of the round-off, finite and arbitrary).

## Structure.stiffness

Stiffness K on the free dofs, with the named values (optional and partial); use ``jax.vmap`` over
independent values. With linear relations (`Setup.constraint`, a support driven by a force) the free dofs
are the independent ones q (u = T q + u_0, `DofMap`): K is T^T K T, assembled cell by cell. The cells of a spin
(``Setup.spin``) give K - K_s, softened by the
centrifugal forces of their displacements, K_s = speed^2 m (x) Pi (m_ab = int rho N_a N_b dV, Pi = I - e e^T the
projection across the axis e): the stiffness in their rotating frame, whose modes are those of that frame
without the Coriolis forces (`gyroscopic` for them), positive definite below the first critical speed only; the
elastic stiffness is that at ``{"<spin>.speed": 0.0}``. Differentiable in the values and the coordinates
(`with_nodes`).

## Structure.mass

Mass M on the free dofs, on the pattern of K, with the named values (optional and partial; the materials
need ``rho``): consistent, the integral of rho N_a N_b over each cell by the full rule of its block; or with
``lumped=True`` lumped, diagonal (its other entries of the pattern zero), each node the sum of a share of the
mass of its cells: for the linear cells (hex8, tet4, quad4, tri3) the row sums of their consistent mass, rho int
N_a dV; for the quadratic ones (hex20, tet10, quad8, tri6), whose row sums are zero or negative at their
corners, its diagonal rho int N_a^2 dV scaled to the mass of the cell (Hinton, Rock and Zienkiewicz), positive.
Both carry the mass of every cell exactly: rho t A in plane (t the thickness), rho int 2 pi r dA in axisymmetry
(the whole revolution), rho V in 3D. ``.diagonal()`` gives the lumped masses on the free dofs. With linear
relations, T^T M T on the independent dofs (`stiffness`): the lumped one T^T M_L T, diagonal when no slave has
two masters, else its other entries those of the masters sharing a slave. The lumped mass of a shell takes the
same shares, on its translations and its rotations. That of shells inclined
on the global axes mixes the small inertia of their normal rotation with the two others
(`elements.shell.mass_matrix`): the modes of a thick one (a / t = 10) then have spurious frequencies below its
first; take the consistent mass for the modes of shells. Differentiable in the values and the coordinates
(`with_nodes`); use ``jax.vmap`` over independent values.

## Structure.load

The load on the free dofs [n_free], with the named values (optional and partial): the forces, the
pressures and the gravity of the declarations (``Setup.force``, ``Setup.pressure``, ``Setup.gravity``), and
the term -K_fp u_p of the imposed displacements (the dofs of ``Setup.displacement``), so that the
equilibrium without contact is K u_f = f (``linalg.factorize(K).solve(f)``, ``reduction.reduce(basis, f)``);
the loads on prescribed dofs go to the reactions. The contact is no load: `analysis.static_analysis` solves
it. With linear relations, T^T (f - K u_0) on the independent dofs (`stiffness`): the force of a support
driven by one (``z_force``) on its master, the lift u_0 of the right-hand sides of `Setup.constraint`.

A pressure p loads node a of its facets with -p t A_a, A_a = int N_a n dS (`elements.surface.area_vectors`,
n outward of the cell of the facet: a positive pressure pushes towards the matter), p and the thickness t
(in plane; 1 otherwise) those of the cell of each facet. A gravity g loads node a of its cells with
rho t g V_a, V_a = int N_a dV (`elements.solid.nodal_volumes`), rho of the material of each cell; each node of a
shell with rho t g int N_a dA, of a truss or a beam with rho A L g / 2, a diagonal load (the consistent one of a
beam adds the moments +-rho A g L^2 / 12 at its ends, omitted: the distributed loads on beams are the task
T06.3). In axisymmetry, both carry 2 pi r: they are the loads of the whole revolution. Linear in p, g, rho and
t; differentiable in the coordinates (`with_nodes`). A spin (``Setup.spin``) loads node a of its
cells with the centrifugal force of the reference, speed^2 Pi sum_b m_ab (X_b - P) (m_ab = int rho N_a N_b dV,
Pi = I - e e^T, P the point of the axis): exact for the isoparametric cells, quadratic in the speed.

## Structure.strain_energy

Strain energy W(u) of the nodal displacements ``u`` [n_nodes, d], on every dof (the prescribed ones
included): the sum over the cells of the integral of psi(eps(u)), with the law and the formulation of each
block and the named values (optional and partial).

The cells of a spin (``Setup.spin``) add the potential of the centrifugal forces of their
displacements, -speed^2 / 2 int rho |Pi u|^2 dV (Pi = I - e e^T, by the full rule), so that the Hessian is K -
K_s and the gradient the internal force in their rotating frame: W is not positive there beyond the first
critical speed.

Its Hessian in the free dofs is `stiffness` (``jax.hessian`` of ``W(dofmap.expand(u_f))``); its gradient in
``u`` is the internal force on every dof: on the free ones ``K u_f`` plus the coupling to the displacements
of the prescribed dofs, on the prescribed ones the reactions. Differentiable in the values, ``u`` and the
coordinates (`with_nodes`); use ``jax.vmap`` over independent fields.

## Structure.contact_state

`ContactState` (gap, pressure, force, energy, traction, slip, status, normal, tangential) of the nodal
displacements ``u`` [n_nodes, d] (prescribed dofs included), for the declared contacts: the gaps and pressures
of the pairs (`contact_nodes`; `contact_pairs` those of one contact), the contact forces on every node (-grad
E_c without friction) and the energy of the pairs, their tangential tractions, plastic slips, statuses and
normal and tangential forces (N), with the named values (optional and partial: the
penalty, the friction, the given gaps, the rigid bodies, E, the thickness). It has no history: one increment
from rest to ``u`` (with friction, the slips from none: the whole tangential motion is seen at once).
Differentiable in the values, ``u`` and the coordinates (`with_nodes`); use ``jax.vmap`` over independent
fields. A contact of method ``"augmented"`` or ``"lagrange"`` has its multipliers at rest, zero: the law of the
penalty at ``u`` (an augmented equilibrium, whose gaps are about zero, and a Lagrange one, whose gaps are zero,
carry their pressures in ``StaticResult.contact``); a contact of method ``"lagrange"`` has no energy. A contact
with a drive (``Setup.contact(..., drive=)``) slides steadily where it is closed, as in a static analysis (the
state of an instant of a transient analysis, whose pairs may stick, is ``TransientResult.contact``).

## Structure.stress_state

`StressState` (stress and strain [n_nodes, 3, 3] at the nodes, and per block at the quadrature points)
of the nodal displacements ``u`` [n_nodes, d] (prescribed dofs included), with the law, the values and the
formulation that assemble K: at each point the strain completed to 3x3 and sigma = d psi / d eps
(`elements.solid.strain_and_stress`), taken to the nodes of each cell
(`elements.ReferenceElement.extrapolation`) and averaged over the cells around each node, across parts,
elements declarations and materials (`model.stress`).

Differentiable in the values, ``u`` and the coordinates (`with_nodes`); use ``jax.vmap`` over independent
fields. Under ``jax.jit``, the fields that the caller does not use are not computed.

    state = structure.stress_state(result.displacement[-1])

``frame``: the axes of the components of the tensors, None (the default) the global axes of the mesh, or
``"material"`` the axes of the material of each cell (``Setup.assign(..., frame=)``; the global
ones for a cell without a frame): at each point R^T sigma R and R^T eps R, R the axes of its cell (its columns
x_m, y_m, z_m; a cylindrical frame gives the radial, hoop and axial components at each point of the rule), and
at the nodes the mean of these, as for the global axes. Where the cells around a node have other axes (two
plies at 0 and 90 degrees; a cylindrical frame turns by the angle of a cell from one to the next), the mean at
that node mixes their components: read the points (``point_stress``) there.

    fibres = structure.stress_state(u, frame="material").point_stress[0][..., 0, 0]    # sigma along x_m

## Structure.gyroscopic

The gyroscopic matrix G on the free dofs, on the pattern of K, with the named values (optional and partial):
the Coriolis forces 2 rho speed e x v of the cells that spin (``Setup.spin``), assembled from G_e =
2 speed m (x) [e x], m_ab = int rho N_a N_b dV the scalar consistent mass of each cell (with linear relations
T^T G T). Antisymmetric (G^T = -G: it does no work, v . G v = 0); zero without a spin, in axisymmetry (the
model has no hoop dof) and on the cells of no spin. The motion in the rotating frame of the spins is

    M a + (C + G) v + (K - K_s) u = f + f_c       (K - K_s: `stiffness`, f + f_c: `load`)

which `analysis.transient_analysis` integrates. Its complex modes (a Campbell diagram over the speed: the
forward and backward whirls split by it) are those of ``analysis.modal_analysis(K, M, n, C=C + G,
settings=analysis.modal_settings(symmetric=False))``: G is not symmetric. Differentiable in the values (the
speed, the axis, rho...) and the coordinates (`with_nodes`); use ``jax.vmap`` over independent values::

    G = structure.gyroscopic({"disc.speed": 300.0})
    modes = dj.analysis.modal_analysis(structure.stiffness({"disc.speed": 300.0}), structure.mass(), 6, C=G,
                                       settings=dj.analysis.modal_settings(symmetric=False))

## ContactState

The contact of a displacement field: `Structure.contact_state`, ``StaticResult.contact`` and ``TransientResult.contact``
(the same fields for a structure and a reduced model, but ``force``).

The fields per pair [n_pairs, ...] hold the pairs of the contacts in their order of declaration: ``state[name]`` is the
state of the pairs of the contact ``name`` alone (``state["rub"].normal.sum()`` its normal force; below),
``Structure.contact_pairs(name)`` the slice of its pairs, ``Structure.contact_nodes`` the slave node of each pair.

* ``gap``: [n_pairs], the normal gap of each pair (negative: penetration). On a slave surface of a solid that is
  quadratic (tri6, quad8) or faces a quadratic master, the mean of the gap field over its facets, weighted by the
  positive basis (see the module)
* ``pressure``: [n_pairs], kappa <-g> (zero where the pair is open); with the multipliers L of method ``"augmented"``,
  <L - k g> / w (w = k / kappa the weight of the pair), the gap then about zero where it is closed; on the quadratic
  facets of a solid, the value at the slave node of the pressure field whose coefficients in the positive basis are
  those of the pairs (at a middle node, a share of those of the corners of its edge: see the module)
* ``force``: [n_nodes, d], the contact forces on the nodes, -grad E_c without friction, (dg/du)^T N + (de/du)^T t with
  it (slave and master nodes; their sum is zero for a deformable master; with a rigid master, minus the force on the
  rigid); a reduced model gives them at its kept nodes [n_kept, d] (``reduced.nodes``), the pairs of ``normal`` and
  ``tangential`` being the same as those of the structure
* ``energy``: scalar, E_c: the elastic energy of the springs of the pairs, N^2 / (2 k) per pair, plus |t|^2 / (2 k) with
  friction (the work dissipated by sliding is not in it); N and t those of the law with the multipliers of method
  ``"augmented"``
* ``traction``: [n_pairs, d], the tangential traction of each pair, t / w (w its weight: the pressure is N / w), on the
  slave (opposed to its elastic slip); zero without friction; on the quadratic facets of a solid the field at the slave
  node, as the pressure
* ``slip``: [n_pairs, d], the plastic slip of each pair at the end of the increment (the state of the friction: the
  tangential motion of the slave relative to the master where it last slid); without friction its tangential motion.
  Relative to the matter of a rigid master moved by its values (its point, its angle), in the global axes and along the
  master at its current orientation
* ``status``: [n_pairs] int32, the index of the status of each pair in `STATUSES`: `OPEN` (0), `STUCK` (1) or `SLIDING`
  (2) (a closed pair without friction slides); with the multipliers of method ``"augmented"``, closed where its normal
  force is positive. Counted by ``np.bincount(status, minlength=3)``. Observed in a transient analysis (``observe=``),
  an integer keeps its dtype with ``throw=True`` (the default); with ``throw=False`` it comes back as floats, NaN at the
  instants that a failed case did not reach (``np.asarray(x).astype(int)`` where the case succeeded:
  `analysis.transient_analysis`)
* ``normal``: [n_pairs], the normal force of each pair, in force units (N): N = k <-g> = w pressure on the linear facets
  (w the weight of the pair), positive in compression, zero where the pair is open; the multiplier of the pair at the
  solution of method ``"lagrange"``, <L - k g> with those of method ``"augmented"``. The force of the pair on its slave
  along the normal of the master, whose sum over the pairs of a contact,
  ``normal[structure.contact_pairs(name)].sum()``, is its normal force (the normal component of the sum of ``force``
  over its slave nodes on a plane master). On the quadratic facets of a solid, the force of the pair in the positive
  basis (not the field at its node, as the pressure: a middle node takes a share of the force of its corners), its sum
  still the normal force; in large sliding, the share of the pair facing the master. The same for a structure and its
  reduced model; differentiable
* ``tangential``: [n_pairs, d], the tangential force of each pair on its slave, t (opposed to its elastic slip; the
  traction times the weight on the linear facets), zero without friction and where the pair is open; its sum over the
  pairs of a contact the friction force on the slave
* ``contacts``: static (no leaf: hashed by ``jax.jit``, not mapped by ``jax.vmap``), the names of the contacts and the
  slices of their pairs, what ``state[name]`` reads

## StressState

The stresses and strains of a displacement field: `Structure.stress_state`.

* ``stress``: [n_nodes, 3, 3], the Cauchy stress (small strains) at the nodes: the extrapolation of the point values of
  each cell to its nodes, averaged over the cells that touch the node, across parts and materials (no average per part
  in this version: the jump of stress at an interface of two materials is smoothed); zero at a node of no cell. A shell
  gives its **middle layer** (the membrane stress and the transverse shear: no bending, which is in the layers of
  ``point_stress``), averaged with the solid cells that share the node
* ``strain``: [n_nodes, 3, 3], the tensor strain (eps_xy = gamma_xy / 2) at the nodes, by the same average
* ``point_stress``: one [n_cells, n_points, 3, 3] per block of cells (the cells of one elements declaration, one law and
  one type, in the order of `Structure.topology.cells`), at the quadrature points of `Structure.topology.references`;
  then one [n_cells, n_points, 3, 3, 3] per block of shells (the first blocks of `Structure.topology.discrete`), the
  axis 2 the layers bottom (z = -t/2), middle and top (+t/2) along the normal of the cell, in global axes, at the points
  of `elements.shell.REFERENCES` (4 for a quad4, 1 for a tri3, 9 for a quad8, 7 for a tri6; the normal of a curved cell
  is that of each point)
* ``point_strain``: the same for the strain
* ``resultants``: one entry per block, the continuous blocks (`Structure.topology.cells`) then the discrete ones
  (`Structure.topology.discrete`); None for a continuous block and a point mass; for a block of springs [n_cells, d] the
  force that the spring exerts on its first node, in global axes: K_s (u_b - u_a) for two nodes (towards the second node
  when it is stretched), -K_s u_a for a spring to the ground; for a block of trusses [n_cells, 1] the normal force N,
  positive in tension (`elements.beam.axial_force`); for a block of beams [n_cells, 2, 6] the section forces (N, V2, V3,
  T, M2, M3) at their two ends, in the local axes of each cell: the force and the moment that the part beyond the cut
  (towards the second node) exerts on the part before it (`elements.beam.section_forces`; N > 0 in tension; a cantilever
  clamped at its first node under a tip force P e2 has V2 = P and M3 = P L there), exact without a distributed load on
  the beam; for a block of shells [n_cells, n_points, 8] (N11, N22, N12, M11, M22, M12, Q1, Q2) per unit length, in the
  frame of each cell (`elements.shell.frame`: axis 1 the global x projected on the cell, or its first edge where x is
  its normal, axis 3 the normal; those of each point on a curved cell, `elements.shell.frames`, ``jax.vmap`` over the
  coordinates of the cells; M11 > 0 stretches the top along axis 1), at the index that the block has in
  ``point_stress``. The springs, masses, trusses and beams are left out of the stress and strain at the nodes (their
  average counts the continuous cells and the shells), and have no entry in ``point_stress`` and ``point_strain``.

Planar models: index 2 is z (plane strain: eps_zz = 0, sigma_zz = nu (sigma_xx + sigma_yy) for the isotropic law; plane
stress: sigma_zz = 0, eps_zz from the law) or the hoop direction theta (axisymmetric: eps_tt = u_r / r, sigma_tt); x, y
are r, z in axisymmetry.

The axes are the global ones, but with ``Structure.stress_state(u, frame="material")``: then the continuous
cells give R^T sigma R and R^T eps R, R the axes of the material of each cell (those of ``Setup.assign(..., frame=)``;
the identity, the global axes, for a cell without a frame), at the points and at the nodes (the mean of these tensors
over the cells of the node: across two frames, a mean of tensors in different axes); the shells and the resultants stay
as above. In axisymmetry the axes of a cylindrical frame are (r, hoop, axis): index 1 is then the hoop direction.
