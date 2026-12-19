# Setup: the declarations

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## Setup.material

Define the material ``name``: the parameters of its law and its density ``rho`` (optional: the mass and
the gravity need it), each a number or one value per cell [n_cells], and the Rayleigh damping of its cells,
``damping_mass`` (1/s) and ``damping_stiffness`` (s), numbers >= 0 (below). It gives the material to no cell:
`assign` does (one material on many components is defined once). The laws (`elements.materials`):

- ``law=None``, ``"isotropic_elastic"``: ``E`` and ``nu``;
- ``"orthotropic_elastic"``: ``Ex``, ``Ey``, ``Ez``, ``nu_xy``, ``nu_yz``, ``nu_xz``, ``G_xy``, ``G_yz``,
  ``G_xz``, in the axes x, y, z of the material: the global ones, or those of the frame of its assignment
  (``assign(name, cells, frame=)``: x is then x_m, the first axis of the frame; in a cylindrical
  frame x the radial direction, y the tangential (hoop) one, z the axis). The Poisson ratios are defined by
  the strains, ``nu_ij = -eps_j / eps_i`` under a stress sigma_i alone, i the loaded axis (the first letter),
  in the axes of the material: in a cylindrical frame ``nu_xy`` is the ratio of the hoop strain to the radial
  one under a radial stress; a table that gives the ratio with the second axis loaded, p_ij = -eps_i / eps_j
  under sigma_j, converts by ``nu_ij = p_ij E_i / E_j``. G_ij are the shear moduli of the engineering shear
  strains. A material whose stiffness is not positive definite is refused, here on its numbers, at each
  `assign` on the field of its cells, by the build on every cell it takes (a field: those of its
  assignments, of the parts of the tree that name it, or the cells that remain), and wherever values are
  given and not traced (`elements.materials.orthotropic_elastic` says the conditions). The solid cells and
  the plane models take it (z the normal to the plane: plane strain, or plane stress by its condensation on
  eps_zz; a frame in plane keeps z an axis of the material); an axisymmetric model takes it with a frame only
  (its third direction is the hoop one, not z: `assign`).

**The damping of its cells** (which
the author asked on 15/12): ``damping_mass`` alpha and ``damping_stiffness`` beta, Rayleigh's C = alpha M + beta K
on every cell that the material takes (`assign`, the tree, a deck), M and K those of the analysis; each
**adds** to the damping of the whole structure (`damping`): C = C_global + sum over the materials of their C.
A keyword not given is no value and no damping (every law takes both); two components of one steel damped
otherwise are two materials::

    setup.material("disc", E=130e9, nu=0.21, rho=7110.0, damping_mass=13.0, damping_stiffness=1e-6)
    setup.assign("disc", cells="DISC")
    setup.damping(mass=1.5, stiffness=1e-7)            # every cell, on top of the disc's

Every parameter is a named value ``"<name>.<parameter>"`` (``"disc.E"``, ``"disc.damping_mass"``), swept by
``jax.vmap`` and ``jax.grad``.

**The cells of a material** are given by `assign`: ``setup.assign(name, cells=["MASS", "BASE"])``.
A model with one material and no ``assign`` gives it every cell; once a model has an ``assign``, cells
without material are refused.

## Setup.assign

Give the material ``material`` (defined by `material`) to ``cells``: a region of cells, or a list of them
(a part path, an element set, ``(kind, name)``, numbers). Defining and assigning are two commands: one
material on thirty components is defined once and assigned in one line::

    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.material("aluminium", E=77e9, nu=0.32, rho=2760.0)
    setup.assign("steel", cells=["MASS", "BASE", "SCREW_1"])
    setup.assign("aluminium", cells="LAME")

The order of precedence is: an explicit assignment, then the material that the product tree gives to a part
(said at INFO level), then the assignment of a deck (``"<material>@deck"``). Two assignments never overlap
(an error that names both). **Once a model has an ``assign``, no material takes the cells that remain**: cells
without material are refused by the build, which lists them by part, and a material defined and assigned to
nothing is said at WARNING level. A model of one material and no ``assign`` gives it to every cell.

Parameters
----------
material : str
    Name of a material already defined by `material`.
cells : str or list
    Cell region(s) that take the material.
name : str, optional
    Name of this assignment (default ``"<material>@cells"``). A second ``assign`` of a material without
    ``name=`` replaces the first (said at INFO level): give a list of regions to assign several, or distinct
    names to keep several.
frame : str, optional
    Name of a frame (`frame`) whose axes are those of the material on these cells:
    its law reads the strain in them, R^T eps R, R the
    axes x_m, y_m, z_m as columns. An anisotropic law only (``"orthotropic_elastic"``; refused on another,
    the same in every axis). One material in two directions is two assignments::

        setup.frame("fibres", axes=[[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])     # x_m at theta from x
        setup.frame("hoop", shape="cylindrical", origin=(0.0, 0.0, 0.0), axis="z")
        setup.assign("carbon", cells="SKIN", frame="fibres", name="skin")
        setup.assign("carbon", cells="WOUND", frame="hoop", name="wound")    # x_m radial, y_m hoop, z_m axial

    A rectangular frame: x_m the first row of its ``axes``, y_m the part of the second orthogonal to it, z_m =
    x_m x y_m (Gram-Schmidt); in plane x_m the first row, y_m = z x x_m, z_m the normal to the plane (in
    axisymmetry, the hoop direction). A cylindrical frame: at each point of the rule of the stiffness of each
    cell (the axes turn across a cell), x_m the radial direction from its axis, y_m = axis x x_m, z_m the axis
    (z in plane); in axisymmetry the axis of revolution (its ``origin`` x = 0), x_m the radius, y_m the hoop
    direction, z_m the axis. **In axisymmetry the two differ**: the identity rectangular frame puts Ey along
    the axis and Ez along the hoop, the cylindrical one Ey along the hoop and Ez along the axis (the
    displacements of a wound tube of the composite of the tests differ by 16 %). **Its numbers become the named
    values** of the structure,
    ``"<frame>.axes"`` [d, d] (rectangular), ``"<frame>.origin"`` [d] and, in 3D, ``"<frame>.axis"`` [3]
    (cylindrical; none in axisymmetry), which ``jax.grad`` and ``jax.vmap`` sweep (the angle of the fibres:
    ``{"fibres.axes": ...}``), and the points of the cells follow `Structure.with_nodes`. Given values are
    checked as at the declaration (orthonormal and right-handed axes, a nonzero axis, no point of a cell on
    the axis), traced ones are not: zero or parallel rows give NaN. A frame that a displacement, a force or an
    initial velocity names too serves both, with the numbers of its declaration: the axes of their components
    are numbers of the build, so that it has no named value, and one given or traced is refused (give the
    assignments a frame of their own, of the same numbers, to sweep them). Refused by the build: a frame not
    declared, one of axes per node, a point of a cell on the axis of a cylindrical one. `Structure.stress_state`
    gives the stresses in these axes with ``frame="material"``.

## Setup.elements

What ``cells`` compute (a region; None: every cell), for the declaration ``name``: their ``formulation``,
``"solid"`` for solid cells
(their default: a solid cell that no declaration covers is a solid), and for planar cells, which need one,
``"plane_strain"`` or ``"plane_stress"`` (``thickness``, a value, 1.0 by default) or ``"axisymmetric"``
(none; x is the radius, >= 0); in a 3D model the planar cells are shells, ``"shell"`` (below). The declarations
do not overlap; the material of the cells is declared by `material`.

``integration`` is the quadrature rule of their stiffness: ``"full"`` (None, written ``"full"``), ``"bbar"``
(the mean dilatation of the hex8, below) or ``"reduced"``, the 2x2x2 Gauss rule of the hex20 (3x3x3 in full) and
the 2x2 rule of the quad8 (3x3). It serves the stiffness, the strain energy, the internal forces, the lifting of
the imposed displacements, the hoop terms and the stresses at the points; the mass, the nodal volumes of the
gravity and ``cell_volume`` keep the full rule. ``"reduced"`` is refused on hex8 and quad4 (one point: spurious
zero-energy modes, and dyna_jax has no stabilization) and on a declaration without hex20 nor quad8; its tet10,
tri6, tet4 and tri3 cells keep their one rule, said at INFO level.

Its limits (``tests/test_reduced_integration.py``): a hex20 alone, a row or a column of hex20 one cell across
(1 x 1 x n cells, as a screw of one cell across), or a quad8 alone, has spurious zero-energy modes under the
reduced rule, which a support does not hold (a singular stiffness, zero frequencies): the build says these
cells at WARNING level (another cell across a facet in fewer than two of their directions, none in 2D), and
the full rule suits them; and a hex20 with curved edges integrates the internal forces of a linear field to
the square of its curvature only (the full rule exactly).

``"bbar"`` is the mean dilatation of the hex8 (the B-bar method): the 2x2x2 rule of full integration, the
dilatation tr(grad u) of each point replaced by its mean over the cell (the shear and the deviatoric strain
those of the point). It serves the stiffness, the strain energy, the internal forces, the lifting and the
stresses at the points, whose pressure is then one per cell; the mass, the gravity and ``cell_volume`` are
those of full integration. It passes the patch test, lifts the volumetric locking of the hex8 as nu tends
to 0.5, and leaves no spurious mode (``tests/test_bbar.py``); in bending it stays as stiff as the full rule
(shear locking). It is refused on a declaration that holds other cells than hex8 (give ``cells=`` the hex8
only).

**Springs and point masses** (``spring``, ``bush``, ``spring1``, ``bush1`` and ``mass`` cells, which the readers
give from COMBIN14, MASS21, CELAS, CONM2, SPRING, MASS...: no material, no ``integration=``): see
`elements.discrete`. ``formulation="spring"`` with ``axial`` (the stiffness along the line of the two nodes,
distinct nodes), ``x``, ``y``, ``z`` (along the global axes, any spring: the frame of a bush of a file is not
read), at least one, each a number or one value per cell >= 0, a named value only if given; a spring of one
node is tied to the ground. ``formulation="point_mass"`` with ``mass``, a translation mass (the same on
every component). In a plane model the values are those of the model computed (no thickness), in axisymmetry
those of the whole revolution. Translations only. A declaration takes one kind of cells, and every discrete
cell needs one.

**Trusses and beams** (``bar2`` and ``beam2`` cells, two nodes, which the readers give from the truss, rod, bar
and beam cards of the decks, `elements.beam`): the formulation decides what they compute, not
their type (a ``bar2`` of a deck may carry a bending section: a beam). In a 3D model only,
their cells of an isotropic material (E, nu, rho; ``law=None``), no ``integration=`` (None or ``"full"``); each
value a number or one per cell, > 0, the named value ``"<name>.<keyword>"``:

- ``formulation="truss"``: ``area`` A; a bar in tension and compression along its two nodes, three dofs per
  node (it gives its nodes no rotation);
- ``formulation="beam"``: ``area``, ``inertia_y`` (int z^2 dA, the bending in the local plane (x, z)),
  ``inertia_z`` (int y^2 dA), ``torsion`` (the torsion constant J of Saint-Venant), the optional shear factors
  ``shear_y``, ``shear_z`` (k, the shear area k A; without them Euler-Bernoulli, rigid in shear) and
  ``orientation``, required, a vector [3] (the named value ``"<name>.orientation"``) that sets the local plane
  (x, y): e1 from the first node to the second, e2 the part of the orientation orthogonal to e1, e3 = e1 x e2;
  refused here when it is parallel to the axis of a cell (`elements.beam.PARALLEL`). Different orientations:
  several declarations. A 3D Timoshenko beam with six dofs per node (its nodes get the rotations: ``rx=``,
  ``ry=``, ``rz=`` of `displacement`, `force` and `initial_velocity`). Its section forces (N, V2, V3, T, M2, M3)
  at its two ends, and the normal force of a truss: ``Structure.stress_state(u).resultants``.

Refused: another formulation, a cell of zero length (<= 1e-12 of the size of the mesh), cells of another kind
in the declaration; at the build, a
material of another law, a damping of their material when the other cells are damped otherwise (the damping
of the structure takes them); by central
differences, the beams (`analysis.transient_settings`). The orientations and sections of the decks are not
read (the model data are declared in code).
Example: ``setup.elements("legs", cells="PID_1", formulation="beam", area=4e-3, inertia_y=1.2e-5,
inertia_z=1.2e-5, torsion=2.4e-5, shear_y=0.85, shear_z=0.85, orientation=(1.0, 0.0, 0.0))``.

**Shells** (the planar cells of a 3D model, the surfaces of the decks: S4, S3, CQUAD4, CTRIA3, SHELL181, and
the quadratic S8R, STRI65, CQUAD8, CTRIA6, `elements.shell`):
``formulation="shell"`` with ``thickness`` (required, no default: a
number or one per cell, > 0, the named value ``"<name>.thickness"``) and ``drilling``, the coefficient of the
penalty of the rotation about the normal, a fraction of the transverse shear stiffness (> 0, 1e-2 by default,
`elements.shell.DRILLING`; ``"<name>.drilling"``; give 0.1, on a fine mesh, to a thick surface that twists by
more than about 0.02 / thickness per unit length, as a blade, or of radius below about 20 thicknesses loaded out
of its plane, as a hook: `elements.shell`; nothing to change for quad8 and tri6). Six dofs per node, membrane
and bending of Reissner-Mindlin, small displacements; the surface of the nodes is the middle one (no offset).
``quad4`` and ``tri3`` are flat facets: a quad4 out of its plane is computed on its mean plane
(said at WARNING level by the build beyond 5 % of its size). ``quad8`` and ``tri6`` follow the curvature of
the surface, as long as their middle nodes are on it: ``mesh.with_degree(2)`` leaves them at the middles of the
straight edges, to move onto a curved surface (said at WARNING level). On a mesh in z = 0, the
first shell makes the model 3D: declare the shells before the displacements and the loads (see the module).

Which cell: on a flat plate none of the four locks, the error does not grow as the plate thins (clamped, a / t
from 100 to 10 000: 1.2 % in 8 x 8 quad4, 0.5 % in 8 x 8 x 2 tri3 and tri6, 0.2 % in 4 x 4 quad8). A thin curved
shell bent without extension wants a finer mesh, of cells near parallelograms. Take ``quad8`` where the mesher
can, on a curved shell above all; in triangles, ``tri6`` is closer than ``tri3`` with the same nodes on
supported plates and on a roof carried by its membrane, ``tri3`` on the coarse meshes of clamped plates and of
pinched shells. A strip of quad8 or tri6 that twists, as a blade, or whose section is curved, as a gutter, wants
at least three cells across its width: a single one is wrong, however fine along it (said at WARNING level).

`pressure` loads the shells by their faces, `gravity` by rho t g; ``Structure.stress_state(u)`` gives the
stresses of the three layers (``point_stress``) and the ``resultants``.

With solid cells, the shared nodes transmit the translations only: a solid does not stiffen the rotations of
the shell, so a line of shared nodes is a hinge (embed a row of shells in the solid, or wait for the rigid
couplings, to transmit a moment). Refused: another ``integration=`` than ``"full"`` (the
rules of the shell are its own); at the build, a material that is not isotropic (its axes in the shell: T03.4), a
non-convex quad4, a quad8 or a tri6 that folds, a cell of zero area, a thickness of twice the radius of
curvature of a quad8 or a tri6 (also on the new coordinates of ``Structure.with_nodes``), a middle node that is
a corner of another cell, a contact, a damping of their material when the other cells are damped otherwise;
central differences
(`analysis.transient_settings`). Example::

    setup.elements("skin", cells="SKIN", formulation="shell", thickness=1.5)

## Setup.displacement

A displacement prescribed on the dofs ``x``, ``y``, ``z`` of ``nodes`` (a region): 0 is a support,
another value an imposed displacement; a number or one value per node [n_nodes]. ``rx``, ``ry``, ``rz``: a
rotation imposed (radians, small, about the global axes; 0 a clamp in rotation), on nodes that have rotations
(the nodes of the springs with ``rx``... and of the masses with an inertia: `elements`; refused in a planar
model and, by the build, on a node that none turns). A dof that an earlier
displacement prescribes stays with it (the build says so at INFO level). ``phase``: the phase of the imposed
displacement in a harmonic analysis (radians, a number or one value per node; None: in phase, no named
value), an excitation by the base; a static and a transient analysis ignore it (see the module).

Example: ``setup.displacement("shaker", nodes="BASE", x=0.0, y=0.0, z=1e-3, phase=0.0)``.

**A support driven by a force**: ``x_force``, ``y_force``, ``z_force`` (N, a number, the named value
``"<name>.z_force"``) in place of ``x``, ``y``, ``z``: the nodes of the region move together along that
component, one unknown for all of them, pushed by that total force (a bench that presses a part by a force,
where the model would impose a descent). The build writes it as the linear relations of `constraint`, each
node equal to the first node of the region (by number, its master), and the force on that master: the descent
is in the displacements of every result, the same at each node of the region
(``result.displacement[nodes, 2]``); ``jax.grad`` and ``jax.vmap`` take the force. With ``x=0.0, y=0.0``
beside it, the nodes are held in x and y. With ``phase``, a number, the phase of the force (and of the
displacements beside it) in a harmonic analysis. A component given both ways is refused, and so is a node of the
region whose dof along it is prescribed by another displacement or the slave of a relation (by the build).
Its equivalent in three lines, the master ``ref`` one node of the region, ``rest`` the others::

    setup.displacement("ends", nodes, x=0.0, y=0.0)
    setup.constraint("ends_z", [(rest, "z", 1.0), (ref, "z", -1.0)])   # each node of rest: u_z = u_z(ref)
    setup.force("press", ref, z=-202.07)

**In a frame**: ``frame``, the name of a `frame` (declared before or after). The components ``x``, ``y``, ``z``
and ``rx``, ``ry``, ``rz`` are then along the axes of the frame at each node: a support normal to an inclined
face, a radial interference, a hub that turns by an angle::

    setup.frame("bore", shape="cylindrical", origin=(0.0, 0.0, 0.0), axis="z")
    setup.displacement("fit", nodes="BORE", x=0.01, y=0.0, frame="bore")     # radial 0.01, no turn
    result.reactions                                                         # in global components

Each component given is the equation e . u = v at each node, e the axis and v the value (the named values
``"fit.x"``... do not change), a linear relation of `constraint` eliminated master-slave: exact in every
analysis. The reactions are in global components, as those of the other supports: at a node that a frame and a global
displacement hold, their sum. **Several displacements on one node**: the global ones hold their dofs, then the
frames, in the order of their declarations, the directions that are left; a direction held already is said at
INFO level, and its values must agree with those that hold it (two walls that meet, a support declared twice):
refused otherwise, here and in every computation (values traced by ``jax.jit`` or ``jax.vmap`` are not
compared: the directions that hold give the motion). Refused: a node whose dofs follow others by a rigid
`connection` or a `constraint` (hold what it follows), ``x_force``, ``y_force`` and ``z_force`` in a frame.

## Setup.force

The declaration ``name``: forces along ``x``, ``y``, ``z`` and moments about the axes ``rx``, ``ry``, ``rz``
(N m, on the nodes that have rotations, as `displacement`) on ``nodes`` (a region): on each node (a
number, or one value per node
[n_nodes]), or with ``total=True`` a number split equally over the nodes. The components on prescribed
dofs are reactions; a force whose dofs are all prescribed is refused (by the build). ``phase``: the phase of
the force in a harmonic analysis (radians, a number or one value per node, a number with ``total=True``;
None: in phase, no named value); a static and a transient analysis ignore it (see the module). ``frame``: the
name of a `frame`, along whose axes at each node the components are (a torque by tangential forces; with
``total=True`` the force is split equally, then turned at each node: the sum of its components, not their
resultant).

Example: ``setup.force("side", nodes="TIP", y=0.5, total=True, phase=jnp.pi / 2)``; a torque M on a shaft of
radius R: ``setup.force("torque", nodes="RIM", y=M / R, total=True, frame="shaft")``.

## Setup.pressure

The declaration ``name``: a pressure ``p`` normal to ``facets`` (a region), positive towards the matter
(negative: a suction): a
number, or one value per cell [n_cells], the value of the cell of each facet. Its load follows the facets,
curved ones too: -p t int N_a n dS on node a, n outward of the cell of the facet (`Structure.load`). On shells,
the facets are the cells themselves: a part or an element set of shells gives their positive face (side -1,
its normal n by the right-hand rule on the order of their nodes: p > 0 pushes along -n), and a node set the
shells that it holds; the negative face is the side -2 of a facet set or of rows (cell, side). In
plane, t is the thickness of that cell; in axisymmetry, the load of the whole revolution. ``phase``: its phase
in a harmonic analysis (radians, a number or one value per cell; None: in phase, no named value); a static
and a transient analysis ignore it (see the module).

## Setup.spin

The declaration ``name``: the solid or planar ``cells`` (a region; None: every cell) turn steadily at the
angular velocity ``speed`` (rad/s, a number, signed: the right-hand rule about ``axis``) about the axis of
direction ``axis`` through ``point``, and the model is computed **in their rotating frame**: the centrifugal load of the reference configuration in
`Structure.load`, the spin softening in `Structure.stiffness` (K - K_s, K_s >= 0: the centrifugal force of the
displacements themselves) and in the internal forces, the Coriolis forces by `Structure.gyroscopic` (G, G^T =
-G) in the transient analyses: M a + (C + G) v + (K - K_s) u = f + f_c. With e the unit axis, Pi = I - e e^T
and m_ab = int rho N_a N_b dV the consistent mass of a cell (whatever the mass of an analysis):

    f_c,a = speed^2 Pi sum_b m_ab (X_b - point)     K_s = speed^2 m (x) Pi      G = 2 speed m (x) [e x]

* in 3D, ``axis`` is ``"x"``, ``"y"``, ``"z"`` or a nonzero vector [3] (normalized at each use), needed;
  ``point`` a vector [3], the origin by default;
* in a plane model the axis is z, the normal of the plane: leave ``axis`` out (or ``"z"``: no value);
  ``point`` a vector [2];
* in axisymmetry the axis is that of the model (y, at x = 0): ``axis`` and a ``point`` other than the origin
  are refused (the build, and a point value given to a computation); the model has no hoop dof: G = 0, the
  radial component alone is softened.

Its values ``"<name>.speed"`` (a number), ``"<name>.axis"`` (3D) and ``"<name>.point"`` (always, a vector [d])
are swept by ``jax.vmap`` (the frequencies against the speed: a Campbell diagram with the complex modes) and
derived by ``jax.grad``; they are the same at every increment and instant (refused on a path: a speed that
varies, the Euler force, is not computed), and rho enters K: refused on a static path too. ``speed = 0`` is the
structure at rest, ``stiffness({"<name>.speed": 0.0})`` the elastic stiffness.

The build checks: the materials of the cells have ``rho``; the spins are disjoint; their cells are solid or
planar cells (springs among them are left as they are, massless; point masses, trusses, beams and shells
refused); **no node joins a cell of a spin to a cell of another spin or of none** (two frames that turn
differently do not join: put the whole body in the spin, or model the interface by a contact with the drive of
its master in the fixed frame, ``Setup.contact(..., drive="rotation")``; a spring of one node is a support in
the frame of its node, a spring of two nodes joins two nodes of one frame), **nor a relation**: the terms of a
`constraint`, the facets of a `bond`, the nodes and the reference of a `connection` are in one frame (a node of
no cell with a mass, a pilot, takes the frame of the first spring or relation that reaches it, so that a chain
through pilots is checked too); a `gravity` on cells of a spin is along its axis (to 1e-10 of it): across it,
it turns at -speed in the rotating frame, a load of one period per turn and not a static one. The build checks
the declared values: an axis or a gravity given to a computation, traced or swept (``"<name>.axis"``,
``jax.vmap``), is not checked.

**The loads given turn with the body**: the forces, the pressures and the displacements on its nodes are fixed
in its rotating frame (a force of the fixed frame on a turning body is a load that turns, not computed). The
Coriolis forces need ``scheme="generalized-alpha"`` (the default) or a solver of Diffrax: central differences
are refused (their Coriolis forces at the half step are unstable at their stable step). With
``mass="lumped"`` the inertia M a is lumped while f_c, K_s and G keep the consistent m_ab: the discrete
rotating frame is no longer that of a rigid rotation (an error of the size of the lumping, of the mesh). Beyond
the first critical speed, where K - K_s is no longer positive definite, the conjugate gradient of the statics
fails with a message naming it, but the factorization returns the unstable equilibrium without a word (its
pivots are not counted): check the lowest eigenvalue of ``stiffness()`` when the speed is high.

Not computed: the stiffening by the centrifugal prestress (the geometric stiffness: the frequencies of a thin
disc turning fast are underestimated, and a body free to turn about the axis is unstable without it: hold it),
a speed that varies, a transient analysis with contact, central differences, the harmonic and
linearized analyses, a reduced model, the modal transient.

    setup.spin("disc", speed=2 * np.pi * 50.0, axis="z")       # 3000 rpm, about z through the origin
    K = structure.stiffness({"disc.speed": 300.0})             # softened

## Setup.rigid

A rigid body, the master of a `contact` by its name, of ``shape``:

* ``"plane"`` (the default): the plane through ``point`` [d] with the ``normal`` [d] that points out of the
  rigid side, towards the slave (normalized where it is used); a line in a planar model;
* ``"sphere"``: the sphere of centre ``point`` [d] and ``radius`` (a positive number), the slave outside it;
  a circle in a planar model (a rigid cylinder; in axisymmetry a sphere when the centre is on the axis);
* ``"cylinder"``, in 3D: the infinite cylinder of axis ``axis`` through ``point`` [3] and of ``radius`` (a
  positive number), the slave outside it (a bolt in a hole, a shaft, a roller). ``axis``: ``"x"``, ``"y"``,
  ``"z"`` or a nonzero vector [3] (normalized at each use), as the ``axis`` of `contact`. In a planar model
  it is refused: the circle of ``shape="sphere"`` is the rigid cylinder there.

Its numbers are values: ``"<name>.point"`` and ``"<name>.normal"``, ``"<name>.radius"``, or ``"<name>.axis"``
and ``"<name>.radius"``. A rigid is fixed when its values do not vary; it moves exactly by its values
(``values=`` of an analysis, a load path, ``jax.vmap``, ``jax.grad``): the contact follows them, the friction
drags the slave by the translation of its point from its declared value and by its rotation (below), and
``drive="rotation"`` of the contact turns the matter of a shaft about its axis when given that axis and its
point as its own ``axis=`` and ``centre=`` (values of the contact, not of the rigid: ``centre=None`` is the
origin). Against a sphere or a cylinder the slave nodes are in small sliding (their gap linearized at their
initial position: `model.contact`), and ``sliding="large"`` is refused. Its name is no region name,
so that a master is never ambiguous.

**The rotation of the rigid**:

* ``angle``: None, the rigid does not turn (no named value); or a number in radians, the value
  ``"<name>.angle"``: the rigid is turned by it about ``rotation_axis`` through its ``point`` (right-hand rule:
  positive counterclockwise seen from the tip of the axis), **from its orientation at the angle 0, that of
  ``normal`` or ``axis``**: ``angle=0.3`` tilts the plane already at the start. On a path the angle is linear
  between two instants: a constant angular velocity;
* ``rotation_axis``, in 3D, with ``angle``: ``"x"``, ``"y"``, ``"z"`` or a nonzero vector [3] (normalized at
  each use), the value ``"<name>.rotation_axis"``. In a planar model the rotation is about z (left out, or
  ``"z"``: no value); in an axisymmetric one the build refuses the angle. A rotation about an axis that is not
  through the point is this one and the translation of the point.

The contact sees the turned plane or cylinder (a sphere is the same), and the friction the motion of its matter:
the matter under a slave node at X moves by d(X) = p - p0 + (R R0^T - I)(X - p0), p and R the point and the
rotation of its values, p0 and R0 those declared. A pair that slides is dragged along it, against the three
shapes, after any number of turns. A pair that sticks follows it exactly, at any angle, **on a plane only**:

* **a body that a roller or a ball feeds by friction is the case of** ``Setup.contact(..., drive="rotation")``
  (``omega=``, ``axis=``, ``centre=``), not of an angle. Against a sphere or a cylinder the contact is in small
  sliding: a slave stuck while the rigid turns under it by a is taken along the tangent plane of its initial
  position by rho sin(a), not by the arc rho a (rho its distance to the centre or the axis): 1 % less at 0.245
  rad, 16 % at 1 rad, back beyond pi / 2, with a friction that does not exist (the drive takes it by rho a);
  its gap is off by |u|^2 / (2 rho) too. A WARNING says it beyond 0.245 rad. A slave that slides or stays while
  the rigid turns under it has no such limit;
* the deformable bodies are in small rotations: a block stuck on a table that turns by theta strains by
  theta^2 / 2. Keep to small angles the bodies that the rigid takes along.

The friction of an increment is along the chord of the motion of the matter in it, half the angle of the
increment ahead of its velocity at the slave: take a path whose increments turn the rigid by little (0.1 rad:
5 % of the friction force across the velocity), never one increment for a large angle (a WARNING beyond 0.2
rad, in the steps of every scheme). The motion is that from the declared values: an analysis from rest starts at
the declared angle, one that goes on from a `TransientState` at the angle of this state (a WARNING otherwise:
the pairs see the jump as a slip). These WARNINGs, and that of `linearize` (pairs that slide under the angle are
linearized stuck: give a drive), read the values: **there is none under** ``jax.jit``, ``jax.vmap``,
``jax.grad`` **nor in** ``doe.run``, where they are not known; run one case outside them first.

The ``drive`` of a contact is in the global axes: the angle does not turn it, and its motion is added to that of
the rigid. A static analysis at constant speed without end (a brake) is that of ``drive="rotation"``, not of an
angle.

    setup.rigid("bolt", shape="cylinder", point=(0.0, -1.3, 0.0), axis="z", radius=15.0)   # mm
    setup.contact("bearing", slave="S_Hole", master="bolt", method="augmented")
    setup.rigid("table", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), angle=0.0, rotation_axis="z")
    setup.contact("grip", slave="BOTTOM", master="table", friction=0.8)
    transient_analysis(setup.build(), None, {"time": t, "table.angle": 2.0 * t})                # 2 rad/s
    setup.rigid("ramp", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), angle=0.1, rotation_axis="y")

## Setup.contact

A contact, in small or large ``sliding``, of the ``slave`` facets (a region) against ``master``: the name of
a `rigid` (declared before or after), or a region of facets that shares no node with the slave. ``penalty`` is
dimensionless (the stiffness of a pair is penalty E / h, E of the master, the mean of Ex, Ey and Ez for an
orthotropic material, h the size of the slave facets): a number, or one value per node [n_nodes], that of each
slave node; None (the default), that of the ``method``:
`model.contact.PENALTY` (10) for ``"penalty"`` and ``"augmented"``, `model.contact.LAGRANGE_PENALTY` (1) for
``"lagrange"``, where it is only the scale of the complementarity functions. The facets are the
segments of a planar mesh (line2, line3) or the faces of a solid one: tri3 and quad4 (tet4, hex8), tri6 and
quad8 (tet10, hex20; the integral of N over these is zero or negative at their corners, so their pairs take
the weights of a positive basis and the mean of the gap field over the slave facets: `model.contact`). The
contacts keep their order of declaration (the order of their pairs).

``method``: ``"penalty"`` (the default), the law of the pairs alone: a closed pair penetrates its master by
its pressure over penalty E / h (h / penalty times the strain of the contact zone); or ``"augmented"``, the
augmented Lagrangian: the same law plus a multiplier per pair (its normal force, and with friction its
tangential force), updated by `analysis.static_analysis` until the penetration of every closed pair (and the
elastic slip of every stuck one) is below ``contact_tol`` times h: the exact contact to that tolerance,
whatever the penalty, which sets the speed of the updates only (each one divides the penetration by about 1
+ penalty; with the defaults, 1 to 3 updates of an equilibrium each, and an equilibrium at the converged
multipliers). On the quadratic faces of a solid (tri6, quad8) the test sees the displacements that alternate
between corners and middle nodes poorly: take ``contact_tol=1e-8`` there (`analysis.static_analysis`). In an
implicit transient the contact forces are within ``contact_tol`` of the largest one too, at every step and
whatever the penalty (`analysis.transient_settings`: give 1e-8 where relations tie its nodes together). Or
``"lagrange"``, Lagrange multipliers: the normal force of each pair (and with friction its tangential force)
unknowns of the equilibrium with the displacements, so that a closed pair has no penetration and a stuck one no
slip, to the round-off (`analysis.static_analysis`: a semi-smooth Newton, each step a sparse factorization of
the bordered system on the host, on the GPU with a WARNING); the penalty is then only the scale of the
complementarity functions of the pairs, which changes the Newton steps and not the solution (1 by default:
with friction, larger ones take more steps). In a time step keep it at most about 1e4: the forces of the pairs
are those of their law at their gaps, whose round-off it multiplies (with relations or friction, beyond 1e4 off
by about 1e-11 to 1e-9 times it of the largest force, silent: a column tied on two feet 5 mm apart at 1 ms,
3.6e-7 at 1e4 and 5.2e-3 at 1e8; the tangential force of a tied square sliding, 6.6e-6 at 1e4 and 7.5e-4 at 1e6;
at 1e8 the bordered matrix of a stiff one is singular, said).
In small sliding only (with ``sliding="large"`` it is
refused: take ``"augmented"``), and a structure with a contact of method ``"lagrange"`` takes its other contacts
by ``"lagrange"`` or ``"penalty"`` (all in its bordered system; ``"augmented"`` or large sliding beside it is
refused by the build). A static choice, with every friction; the multipliers of ``"augmented"`` and
``"lagrange"`` are history, carried along a load path (the start of each increment). ``to_mapping`` writes
``method`` when it is not ``"penalty"``.

``gap``: None, the gap of the geometry (the build refuses a slave node that has entered its master); or **the
initial gap of each slave node in the declared configuration** (negative for an interference), which replaces
the gap of the geometry and lifts that refusal, given as:

- a number, or one value per node of the mesh [n_nodes] (only those of the slave nodes count);
- one value per slave node [n_slave], the nodes of the slave facets **sorted by number** (``np.unique`` of
  their nodes; after the build, ``structure.contact_nodes[structure.contact_pairs(name)]`` when every slave
  node has a pair);
- a function of their coordinates, ``gap(x)`` with x [n_slave, d] in that order (d = 2 in plane, 3 in 3D),
  that gives [n_slave] (or a number), called once here, on the host (NumPy).

The named value ``"<name>.gap"`` stays a number or one value per node [n_nodes] (the forms per slave node are
put on their nodes, 0 elsewhere): ``values=`` of the analyses, ``jax.vmap`` and ``jax.grad`` take it so. It is
the offset gap - g0, g0 the gap of the geometry computed from the node coordinates and the declared values of
the rigid master (``"<rigid>.point"``, ``"<rigid>.normal"``, ``"<rigid>.angle"`` of `rigid`): moving the rigid
by its values still moves the contact by as much. The offset stays with the slave node. Its derivative with
respect to the shape (``Structure.with_nodes``) is zero: g0 follows the coordinates, so that the initial gap
stays the given one. The build says g0 at INFO level (the summary of each contact, below).

``friction``: None, without friction (no named value); or a number >= 0 (0.0 included), or one value per node
[n_nodes] (>= 0 on the slave nodes), Coulomb's coefficient mu of each slave node, the value
``"<name>.friction"`` (``jax.vmap`` and ``jax.grad`` sweep it): the tangential stiffness of a pair is its
normal one, and its tangential force is bounded by mu times its normal force (`model.contact`). A rigid master
drags the slave by its rigid motion: the translation of its point (``"<rigid>.point"`` from its declared value)
and its rotation (``"<rigid>.angle"``, `rigid`). A static choice: with friction on a contact,
`analysis.static_analysis` solves the equilibrium of the structure by a damped Newton and BiCGStab (its tangent
is not symmetric where pairs slide). The friction is history: along a load path its state, the plastic slip of
each pair, goes from an increment to the next; without a path, one increment from rest.

``sliding``: ``"small"`` (the default), the pairs and the closest points of the master fixed at the build, on
the initial coordinates; or ``"large"``, between two meshed surfaces (refused against a rigid, which its values
move: a plane is followed exactly, a sphere or a cylinder in small sliding): at the start of each increment
the master facets near each slave node are searched again from the displacements of the previous one, and in
each evaluation the closest point is projected again on the current configuration x + u, so that the slave
slides as far as the increments take it, with the normal and the friction of where it is (`model.contact`,
"Large sliding"). The bodies stay in small strains (small rotations). A static choice: the equilibrium is then
solved by the damped Newton and BiCGStab, also without friction. An increment slides a slave by less than a
facet of its master: farther than the facets found around it at its start, the analysis raises (increase the
number of increments). ``to_mapping`` writes ``sliding`` when it is ``"large"``.

``drive``: None, the matter of the master stays with it; or **the velocity V of the matter of the master
along its mesh**, a vector [d] or one vector per node [n_nodes, d] (the value ``"<name>.drive"``, that of the
slave node of each pair, which ``jax.vmap`` and ``jax.grad`` sweep and a path varies in time): the master is
a belt, or a disc that turns about its axis without its mesh turning (``drive="rotation"`` below), in small
perturbations. The matter moves by D(t) = the integral of V along the master, so that the relative motion of a
pair is u_s - u_m(xi) - D (the motion of a rigid master by its values likewise, added to D); only its part along
the master counts (I - n n, n the normal of the pair). It needs ``friction=`` (it acts through Coulomb's
friction alone) and small sliding (in large sliding it is not in dyna_jax). In a static analysis a closed pair whose drive along the
master PV is not zero slides steadily: its tangential force is mu N PV / |PV|, the limit of Coulomb's law under
a matter that keeps moving (`analysis.static_analysis`); in a transient analysis D is integrated over each step,
h (V_n + V_n+1) / 2 (exact for a path linear in time), into the anchor of the slip of each pair
(`analysis.transient_analysis`). **The sign**: the friction force on the slave is +mu N PV / |PV|, along the
drive: the matter of the master drags the slave with it (and the slave pushes it back). Reversing V reverses the
friction, and with it the complex modes of the sliding equilibrium (`analysis.linearize`, its complex eigenvalue
analysis: this sign checked against the thesis of the pin-disc).

``drive="rotation"``: **the master turns about an axis** (a disc, a wheel, a drum), its matter at the velocity
V = omega a x (x - c) at the slave node x of each pair, a the unit vector of ``axis`` and c the point
``centre``: the law of a drive given as a field, without writing the field.

- ``omega``: the angular velocity in rad/s, a number, the value ``"<name>.omega"`` (``jax.vmap`` and
  ``jax.grad`` sweep it, a path varies it in time). **Its sign gives the sense, by the right-hand rule about
  ``axis``**: positive counterclockwise seen from the tip of the axis. A disc turning clockwise seen from +z at
  200 rpm is ``omega=-2 pi 200 / 60`` with ``axis="z"``: V = (2 pi 200 / 60) (y, -x, 0) about the origin.
- ``axis``: in 3D ``"x"``, ``"y"``, ``"z"`` or a nonzero vector [3] (normalized at each use), the value
  ``"<name>.axis"`` (a vector [3]). In plane the rotation is about z, the normal of the plane: ``axis`` is
  left out (or ``"z"``), and V = omega (-(y - c_y), x - c_x). Refused in axisymmetry (by the build).
- ``centre``: a point of the axis [d] (None: the origin), the value ``"<name>.centre"``.

x is the position of the slave node in the coordinates of the structure (``Structure.with_nodes`` moves it),
at the slave node of each pair as a field is read: the same drive as the field omega a x (x - c) to the
round-off. ``omega``, ``axis`` and ``centre`` are refused without ``drive="rotation"``; ``to_mapping`` writes
``drive="rotation"`` and the three values.

The build says what each contact took, at INFO level on the logger ``dyna_jax.model.structure``, and
``print(structure)`` shows it: the pairs, the slave and the master facets (those that a closest point lies
on), the largest distance from a slave node to its closest point, the gap of the geometry g0, the given gap,
the stiffness of a pair k (force per length), the method, the friction, the sliding and the drive
(`model.contact`, "The summary of a contact").

## Setup.initial_velocity

The velocity of ``nodes`` (a region) along ``x``, ``y``, ``z`` (and the angular velocities ``rx``, ``ry``,
``rz``, rad/s, of the nodes that have rotations, as `displacement`) at the start of a transient analysis, each a
number or one value per node [n_nodes], the named values ``"<name>.x"``...: ``jax.vmap`` and ``jax.grad``
sweep them. The dofs that no initial velocity gives start at rest. A dof that an earlier initial velocity
gives stays with it, and a prescribed dof moves as its displacement imposes: both are left out, said by the
build at INFO level (an initial velocity that gives no free dof is refused). In axisymmetry x is the radial
velocity. The nodes of a rigid `connection` follow its reference node: give it the velocity too, or they start
at rest (a WARNING of the build).

``frame``: the name of a `frame`, along whose axes at each node the components are (a rotor at the speed omega:
a field omega r along ``y``, the tangential direction of a cylindrical frame). Two initial velocities at one
node then give it directions at right angles, which add up, or the same one, which the first declaration holds;
others are refused. At a node that a `displacement` holds in a frame, the velocity along its directions is that
of the displacement: the part of the initial velocity (global or not) across them is taken.

## Setup.damping

The damping of **the whole structure**, with no name and no region:
``mass`` (1/s) and ``stiffness`` (s), numbers >= 0,
Rayleigh's damping C = mass M + stiffness K on every cell (the springs and the point masses included), M and K
those of the analysis (its mass consistent or lumped), and ``ratio``, the modal damping ratio of every mode
(zeta, without unit, a number >= 0). The named values are ``"damping.mass"``, ``"damping.stiffness"`` and
``"damping.ratio"``, also when not given (``jax.vmap`` and ``jax.grad`` sweep them); no other declaration is
named ``damping``. A second call replaces the first (one INFO line). On a region alone, the damping ratio of a
mode of circular frequency omega is mass / (2 omega) + stiffness omega / 2: the stiffness term damps the high
frequencies, the mass term the low ones. A static analysis takes none.

**The damping of a component** is that of its material:
``setup.material("lining", ...,
damping_stiffness=2e-6)`` (`material`). **The damping of the structure adds to those of the materials**: C =
C_global + sum of the C of the materials, each C = sum over the cells of (alpha_c M_c + beta_c K_c) assembled
on the pattern of K; it is symmetric and positive semidefinite, and a cell takes alpha_c = alpha_global +
the ``damping_mass`` of its material (0 for one that has none)::

    setup.material("lining", E=2e9, nu=0.25, rho=2500.0, damping_stiffness=2e-6)
    setup.assign("lining", cells="PAD")
    setup.damping(mass=1.5, stiffness=1e-7)            # every cell, on top of the lining's
    setup.damping(ratio=0.02)                           # or a ratio on every mode (a second call replaces)

**A modal damping ratio** ``ratio``
is the damping known per mode (identified in a test) rather than per cell. An analysis that integrates the
modes takes it beside Rayleigh's terms, C_r = Phi^T C Phi + diag(2 zeta omega_j) on the modes Phi normalized
by the mass: the transient of ``transient_settings(modes=n)``. It is no matrix of cells
(``Structure.damping()`` leaves it out), so that the analyses on every dof (the transient without ``modes``,
the harmonic analysis, ``linearize``, ``reduction.reduce``) refuse a ratio that is not zero::

    setup.damping(ratio=0.02)                                       # 2 % on every mode
    settings = dj.analysis.transient_settings(modes=30)
    motion = dj.analysis.transient_analysis(setup.build(), {"damping.ratio": 0.05}, {"time": t},
                                            settings=settings)

## Setup.constraint

A linear relation between dofs, sum_i c_i u_i = v, exact: eliminated master-slave (Felippa, *Introduction
to Finite Element Methods*, ch. 8-9), for every
analysis (static with or without contact, the modes on the matrices, transient implicit and explicit, the
reduced model).

``terms``: a list of at least two terms ``(nodes, component, coefficient)``; ``nodes`` a region of nodes
(`model._regions`), ``component`` a letter of ``"xyz"`` (``"xy"`` in plane), ``coefficient`` a finite nonzero
number. **The first term is the dof that the equation determines, its slave**; the others are its masters.
Each region gives one node, or several; the regions of several nodes give the same nodes, and the equation is
then written at each of them, the regions of one node common to all::

    setup.constraint("skew", [("EDGE", "x", 1.0), ("EDGE", "y", -1.0)])       # u_x = u_y at each node
    setup.constraint("drive", [("TOP", "z", 1.0), ("HANDLE", "z", -1.0)])    # each node of TOP: u_z(HANDLE)

``value``: v, a number or one value per node [n_nodes] (that of the node of the slave of each equation), the
named value ``"<name>.value"`` (``jax.vmap``, ``jax.grad``, a load path and an implicit transient path take
it). The coefficients are descriptors, frozen at the build (they make the elimination T, a constant of the
host). A node that a relation names keeps its dofs along the components it names even in no cell (a reference
node), its other dofs dropped.

Refused here: fewer than two terms, a component unknown or ``"z"`` in plane, a coefficient zero or not finite,
two regions of several nodes that differ (the pairing of the nodes of two sets is not a relation: one equation
per pair of nodes; two surfaces are tied by `bond`), a first term of one node with another of several (its dof
would be the slave of every equation: make the region the first term), a dof twice in one equation (e.g. the
node of a one-node term among those of the region: leave it out of the region). Refused by the build: a slave
prescribed by a displacement (prescribe its master, or remove the relation), a dof slave of two equations,
slaves that the equations do not determine (dependent equations, or a cycle of slaves; singular to round-off
too), a free dof that no cell reaches through the relations (no stiffness). The build says at INFO level its
equations and slaves, the initial velocities given on slaves (left out: a slave follows its masters), and the
components of a force on a node of no cell that no relation names (left out).

## Setup.connection

The declaration ``name``: the nodes of a region tied to one reference node:
linear relations of `constraint` written at the build from the
coordinates, exact in every analysis, in small rotations.

``nodes``: a region of nodes (those of the facets of a region of facets); ``reference``: a region of **one**
node, not among them, in no cell if you like (`Mesh.with_points` adds such a point). It is where a force, a
moment or a displacement is applied to the region (`force`, `displacement`, with ``rx``, ``ry``, ``rz``): the
connection has no value of its own. Its initial velocity is the one to give, with ``"rigid"``: the nodes
follow it, whatever velocity they are given (a WARNING of the build when it has none).

``kind="rigid"`` (the default): the nodes follow the rigid motion of the reference node, u_i = u_r + theta_r x
(x_i - x_r), and the rotations of those that have some equal its own, theta_i = theta_r; the reference node
then has the three rotations (a node of no cell gets them from the connection; the region stiffens them). A
region entirely tied is a rigid body: its cells have no energy and its mass and inertia go to the reference
node. The reference node of a connection may be among the nodes of another one (a chain: it follows, with its
rotations). ``kind="mean"``: the reference node follows the mean motion of the nodes, weighted by ``weights``:
u_r = u + theta x (x_r - c), c the centre of the weights, u their mean displacement and theta the rotation of
least squares of the weighted cloud, theta = J^-1 sum w_i d_i x u_i, J = sum w_i (|d_i|^2 I - d_i d_i^T),
d_i = x_i - c (a scalar in plane); the force and the moment of the reference node spread over the nodes without
stiffening them (the transpose of the same relations), their resultant the force and their moment about the
reference node the moment. Prescribe the reference node (``displacement``, any of its components) and the mean
motion of the nodes is imposed: each equation then takes a dof of the nodes as its slave, which ties all of
them together, a dense block of (3 n)^2 nonzeros in K for n nodes (26 millions for 1681 nodes; a WARNING above
5 millions): for a large face, impose the motion by ``"rigid"``, which has no such block.

Every relation holds whatever the order of the declarations: the rigid connections take their slaves first,
the mean ones among the dofs that remain, knowing the equations before them: two imposed mean motions on faces
with a common edge, or on a face and a part of it, hold together; they are refused only where their equations
are dependent (the same face twice).

``components``: the components tied, a string of ``"xyz"`` (``"xy"`` in plane) and the rotations ``"rx"``,
``"ry"``, ``"rz"`` (``"xyzrxry"``), or a list of names; None: every translation, and the rotations (of the nodes
that have some for ``"rigid"``; of the reference node for ``"mean"``, which then takes the rotation theta of the
cloud and can be loaded by a moment). ``"mean"`` reads the translations of the nodes alone, even where they turn
(beams, shells): nodes on one line, the straight edge of a shell, do not give it the rotation about this line,
and it is refused there unless ``components="xyz"`` with the reference node at their centre (``"rigid"`` takes
such an edge, by the rotations of its nodes). ``"mean"`` with ``components="xyz"`` leaves the reference node its
translations (a model with rotations has no contact yet: this keeps a model without rotations). ``weights``
(``"mean"`` only): None (equal weights), ``"area"`` (w_i = int N_i dS over the facets of the region: a region of
facets, or nodes, by name or by number, whose skin facets are taken; the corners of a quad8 face weigh
negatively, those of a tri6 face nothing), or one value per node [n_nodes] (positive on the region); a
descriptor, frozen at the build like the arms x_i - x_r: ``Structure.with_nodes`` refuses coordinates that move
the nodes from their reference node.

**Small rotations**: the relations are linear.

Example::

    mesh = mesh.with_points("RP", [[1.0, 0.05, 0.05]])
    setup.connection("grip", nodes="TOP", reference="RP")                # the face TOP follows RP rigidly
    setup.connection("load", nodes="x1", reference="TIP", kind="mean")   # a force on TIP spreads over x1

Refused here: a ``kind`` other than ``"rigid"``, ``"mean"``; a ``reference`` of several nodes or among
``nodes``; components unknown, repeated, ``"z"`` or a rotation in plane; ``weights`` with ``"rigid"``, not
positive on the region, or ``"area"`` without facets or with nodes on none of them. Refused by the build,
naming the connection: ``"rigid"`` in a planar model (the rotation of the reference node about z has no dof
there yet: take ``"mean"``) and in axisymmetry but along y (``components="y"``); rotations tied on nodes that
have none; ``"mean"`` whose nodes are aligned or at one point when its rotation is needed; a motion of the
reference node that the nodes leave free (``"rigid"`` on aligned nodes or on one node, a rotation left out of
``components``: hold it by a `displacement`); a node of the region of a ``"rigid"`` connection prescribed
along a component that it ties, slave of a `constraint`, or tied by a rigid connection of another reference
node (leave it out of ``nodes``, ``np.setdiff1d``: it follows one rigid motion); rigid connections whose
reference nodes follow each other in a loop; a force or a displacement along a component that a reference
node of no cell does not have; a node out of z = 0 in plane.

## Setup.bond

Two surfaces whose meshes do not match, tied: each node of the ``slave`` facets follows the point of the
``master`` facets that it projects on in the initial configuration, u_s = sum_a N_a(xi_s) u_a, exactly (the
relations of `constraint`, eliminated),
in every analysis, on the CPU and the GPU::

    setup.bond("glue", slave="PAD_BACK", master="PLATE_FRONT")          # the finer mesh on the slave side

``name`` names the declaration. ``slave``, ``master``: two regions of facets (the rule of `pressure`: a facet
set, the skin of a part, the facets of a node set), each of one facet type (segments of a planar mesh, faces
of solids or of shells, linear or quadratic), without common node. **Take the finer mesh as the slave**
(two shells: below): the nodes of a master finer than its slave move between those of the slave. ``components``:
the components tied, a string of letters of ``"xyz"`` (``"xy"`` in plane), None (the default): all; ``"z"`` ties
the direction z and lets the surfaces slide along the others.

**The nodes**: none is moved. A node apart from the master keeps its offset e and turns with the surfaces, u_s =
sum_a N_a u_a + theta x e (theta their rotation, at the first order), so that the rigid motions of the
assembly have no energy and the forces keep their moment. A node beyond a free edge of the master is tied to
that edge when it is at less than 10 % of the master's facet **and** at less than half the distance to the next
slave node (two meshes of one circle: the nodes of one are outside the polygon of the other), so that the edge
of the master is read at the nearest row of slave nodes; a farther one is **not tied**: the part of the slave
that overhangs stays free, said at WARNING level with the count (those that another bond ties are not counted).
A node tied from farther than half the size of its facets (and, with shells, than 1.5 times their half
thicknesses) is said at WARNING level too, a wrong pairing probably.

**Shells** are tied by their middle surfaces, meshed where they are: two skins glued on each other half the sum
of their thicknesses apart, a skin on a solid half its thickness off the face. theta is then read at the nodes
of the shells (each of two shells turns its half of e), and the two bend as one section (a cantilever as the
beam of the whole thickness to 1e-3; a curved interface to the error of its facets). Clamp both at a support:
one alone holds half of the section (the same strip bends 8 to 15 % more). A shell tied along a line of nodes
alone is on a hinge there (WARNING).

**Which of two shells is the slave**: meshes of about the same size, or the coarser one, its facets up to 1.7
times as long as the distance between the nodes of the master (2.7 times between two quadratic shells); longer,
the two bend too much (WARNING). A slave **finer** than its master **locks where thin skins are held at both
ends** (a clamped panel), and nothing says it: 6 cells of the master on 10 of the slave between the clamps
give 0.86, 0.53 and 0.07 of the work of the beam at t / L = 0.02, 0.005 and 0.001 (exchanged: 0.91 at each).
There take about 16 cells of the master between supports and a slave at most 1.6 times finer (0.97 and more), or
exchange the two.

**Several bonds, supports and relations at the same node**: every equation holds, whatever the order of the
declarations. Where the dof of a slave node is prescribed, the slave of another relation or of another bond, its
equation eliminates a dof of the master instead (INFO): a displacement imposed on the slave face pulls the
master. An equation that the others give for surfaces in contact is left out (a support across the bond, four
blocks around an edge): an offset does not lock the interface of a clamped model. Where several could be left
out (a face that a connection carries, beside supports of the other one), all hold in the least squares: the
reactions that the equilibrium does not separate are those of the smallest forces of the bond; apart, where
their combinations would read many more dofs than those picked, the round-off picks them (WARNING). Refused by
the build: masters whose meshes differ along their common edge where the same slave nodes follow them (they
would be locked there: declare one bond for both, ``slave=[...]``, ``master=[...]``, each node then follows the
nearest one alone); and, here and in every computation, the prescribed displacements of the two faces that the
bond cannot join (an opening of 0.25 % of them may pass, of 2 % where an end deforms). Traced values
(``jax.jit``, ``jax.vmap``, ``jax.grad``) cannot be compared: there, nothing says that they do not agree, and
the surfaces part where the equation left out does not hold.

**Limits.** The transfer of the forces is node to surface: across meshes that do not match a uniform stress is
not exact at the interface (the measures are in the decision). The weights and the offsets are those of the
build: `Structure.with_nodes` refuses coordinates that move a slave node off its point, or turn or stretch the
facets under an offset (a translation is right, and a uniform scale without shells). The rotations of a beam or
of a spring at a tied node are not tied (WARNING): an element held there alone is on a hinge. Thin hex8 bend
too little, bonded or not (cells 2.5 times as long as thick: 0.56 of the beam; under a finer slave the bonded
blocks stay between the two meshes, 0.62): hex20, or a shell, where bending counts. With a contact, the explicit
transient refuses slaves of several masters (`constraint`). A slave face of more than about 2 000 nodes entirely
prescribed is refused (a dense factorization): prescribe the master, or exchange the two.

## Setup.frame

A local frame, the axes x', y' (and z' in 3D) of the components of the `displacement`, `force` and
`initial_velocity` declarations that name it (``frame=name``), or of the material of the assignments that name
it (``assign(material, cells, frame=name)``: its axes x_m, y_m, z_m), of ``shape``:

* ``"rectangular"`` (the default): ``axes``, the axes of the frame as rows, in global components: [d, d], the
  same at every node, or [n_nodes, d, d], one set per node of the mesh (the normals of a curved face: only
  those of the nodes used are read). Orthonormal to 1e-10 and right-handed (refused otherwise);
* ``"cylindrical"``: x' the radial direction at each node, y' the tangential one, axis x radius (right-hand
  rule: positive counterclockwise seen from the tip of the axis), z' the axis. ``origin`` [d], a point of the
  axis (None: the origin of the coordinates), and in 3D ``axis``, ``"x"``, ``"y"``, ``"z"`` or a nonzero vector
  [3]; in plane the axis is z. A node on the axis has no radial direction: refused where its radial or
  tangential component is given (the axial one alone is taken). Refused for the components of a node in an
  axisymmetric model, whose x and y are the radius and the axis already (the direction of revolution is not in
  it); there, the frame of a material (x_m the radius, y_m the hoop direction, z_m the axis: ``origin`` on the
  axis of revolution, x = 0).

The rotations ``rx``, ``ry``, ``rz`` (small) and their moments are along the same axes. The axes of the
components are numbers of the build, not named values: no derivative with respect to them. Those of a
cylindrical frame are those of the coordinates of the build too: `Structure.with_nodes` refuses coordinates
that turn its nodes about the axis (build again), and says at WARNING level that the derivative with respect to
traced ones leaves it out. **The axes of a material are named values**: a frame that an assignment names gives
the structure ``"<name>.axes"``, or ``"<name>.origin"`` and (in 3D) ``"<name>.axis"`` (`assign`); one that a
displacement, a force or an initial velocity names too serves both with the numbers of its declaration, and
has no named value (one given or traced is refused, saying why: declare two frames of the same numbers to
sweep the axes of the material). In axisymmetry a cylindrical frame is that of a material only (its axis the
axis of revolution).

A frame that no declaration names does nothing. Its name is no region name. The frames that
`exchange.read_deck` reads (``DeckData.frames``, the nodes that they are for in ``node_frames``) are declared by
``setup.frame(name, axes=deck.frames[name]["axes"])``.

    setup.frame("ramp", axes=[[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])           # z' normal to the ramp
    setup.displacement("slide", nodes="RAMP", z=0.0, frame="ramp")
    setup.frame("shaft", shape="cylindrical", axis="z")
    setup.force("torque", nodes="RIM", y=M / R, total=True, frame="shaft")

## Setup.build

The `model.Structure` of these declarations, once (host work: the checks of the whole model, the blocks of
cells by elements declaration, law and type, the dof numbering, the sparse pattern, the contact pairs, the
geometry). It keeps a frozen copy of the declarations: declaring in this setup afterwards changes nothing in
it. Its named values, ``structure.values``, are those declared here, and every computation takes them,
optional and partial: the loads of the forces, pressures and gravities too (``structure.load()``).

The checks of the whole model (an error names the declaration to fix): a formulation for every planar cell, an
axisymmetric formulation alone, a material for every cell (the cells without one listed by part) and declared,
its stiffness positive definite on every cell it takes (a field), the frame of each assignment that names one
(declared, of axes that do not change from node to node, for an anisotropic law, its axis off the points of the
cells; an orthotropic cell of an axisymmetric model has one), rho for the cells of a gravity and no gravity along
the radius x in axisymmetry, the rigid master of each contact declared (and no drive by rotation in
axisymmetry), a slave node of each bond that projects on its master, the frames of the displacements, forces and
initial velocities declared, a force, a pressure and a gravity on at least one free dof, an initial velocity on
at least one free dof that no earlier one gives, every body held by its displacements when there is a contact,
the slave nodes outside their master at the start (a contact without ``gap=``), the Jacobians of the cells. Said
at INFO level: the summary of each contact and of each bond (what its pairing took, `Setup.contact`,
`Setup.bond`), the material assigned to nothing that takes the cells that remain (when a tree or another
material is there), a material given to no cell, the dofs that two displacements prescribe (the first one holds
them), the dofs of an initial velocity that an earlier one gives or a displacement prescribes (left out), the
nodes in no cell (dropped from the model), the cells of no damping; and, for a mesh read from a file
(`Mesh.from_deck`), the cells whose integration here is not the formulation that the file gives them (an Ansys
SOLID185 hex8 is in mean dilatation: ``setup.elements(name, cells, integration="bbar")``).

## Setup.to_mapping

The declarations as plain data (strings, numbers, lists, dicts), for JSON or YAML: ``{"schema":
SCHEMA, "declarations": [{"kind", "name", the descriptors given, "values"}, ...]}`` (`SCHEMA`), in their
order. A material writes its law and values and no cells: ``{"kind": "assign", "name", "material", "cells",
"values": {}}`` gives it cells (an assignment of a deck ends with ``"@deck"``), and ``"frame"`` the axes of its
material, only when given. The damping of the structure is ``{"kind": "damping", "name": "damping",
"values": {...}}``. A region is written as given:
a name, ``{"kind": kind, "name": name}`` for ``(kind, name)``, a list,
or numbers (lists of integers: they are those of this mesh); the ``terms`` of a constraint as a list of
``{"nodes": region, "component", "coefficient"}``; a connection writes its ``kind`` as ``"tie"`` (the key
``"kind"`` is the declaration's), only when it is ``"mean"``, its ``components`` and ``weights`` (a list) only
when given. The formulation and the integration of an elements declaration are always written (``"solid"`` and
``"full"`` included); the modal damping ratio of the damping (``"ratio"``) only when it is not zero
(`from_mapping` takes 0 without it); likewise the components of a bond only when given (without them, all)
and the ``frame`` of a displacement, a force and an initial velocity (its name). A frame writes its
``shape`` and its ``axes`` (lists, one set per node of this mesh included), or
its ``origin`` and ``axis`` (those of the axes of a material too: their named values are made by the build).
A spin writes its cells only when given (without them, every cell), its ``axis`` among the values in 3D and as
``"z"`` in plane when given. The values are numbers or lists (fields).

## Setup.from_deck

The setup that a model file declares: ``deck`` read by ``exchange.read_deck(path, ..., setup=True)``
(`exchange.DeckData`, its field ``setup``), on
``mesh`` (None: ``Mesh.from_deck(deck)``; else a mesh made from it, ``with_sets`` or ``with_degree``, whose
sets keep the names of the deck) and ``tree`` (optional).

It declares each declaration of the model data of the file, then, for ``step=k`` (an index of
``deck.setup["steps"]``), the supports and loads of step k, without the model declarations that step k makes
inactive. ``step=None`` takes the step of a file that has one (said at INFO level, with its name), none for a
file without step, and is refused for a file of several steps (a step chosen for the user would choose its
supports and loads): give ``step=``. A field by id of the file (``{"ids", "values"}``) becomes the array of
the size of the mesh, through ``mesh.node_ids`` or ``mesh.cell_ids`` (zero elsewhere: only the entries of the
region count). Each declaration goes through the checks of `Setup`: an error is raised again prefixed by the
place of its card (``model.inp:17643: displacement 'displacement_3': ...``). Refused: a deck read without
``setup=True``, a schema other than ``exchange.SETUP_SCHEMA``, a kind of declaration that `Setup` has not.

The path of the step stays in the deck, for its analysis::

    deck = dj.exchange.read_deck("bolt.inp", units="mm", setup=True)
    setup = dj.model.Setup.from_deck(deck, step=0)
    result = dj.analysis.static_analysis(setup.build(), None, deck.setup["steps"][0]["path"])
