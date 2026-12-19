"""Contact of a planar or solid structure: pairing on the host, differentiable forces and state, the analysis hook.

    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))      # the line y = 0, the slave above it
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    setup.contact("joint", slave="BOTTOM", master="TOP")               # a deformable master
    setup.contact("fit", slave="BORE", master="PIN", gap=-0.01)        # a given gap: an interference
    setup.rigid("ball", shape="sphere", point=(0.0, 0.0, 10.0), radius=10.0)   # in 3D: a rigid sphere
    setup.rigid("bolt", shape="cylinder", point=(0.0, 0.0, 0.0), axis="z", radius=15.0)   # an infinite cylinder
    setup.rigid("table", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), angle=0.0, rotation_axis="z")   # it turns
    setup.contact("drag", slave="PAD", master="DISC", friction=0.3)    # Coulomb's friction, mu = 0.3
    setup.contact("rub", slave="PAD", master="TRACK", friction=0.3, drive=V)   # the matter of the track moving at V
    setup.contact("rub", slave="PAD", master="TRACK", friction=0.3, drive="rotation", omega=-20.94, axis="z")
                                                    # a disc turning clockwise seen from +z, V = omega z x (x - 0)
    setup.contact("slide", slave="SHOE", master="RAIL", sliding="large")   # searched again at each increment
    setup.contact("seat", slave="LID", master="BODY", method="augmented")  # the exact contact, to contact_tol
    setup.contact("lock", slave="KEY", master="SLOT", method="lagrange")   # exact: multipliers, unknowns (host)
    structure = setup.build()                       # the pairs, found once; print(structure): what they took
    state = structure.contact_state(u)              # ContactState(gap, pressure, force, energy, traction, slip,
                                                    # status, normal, tangential)
    state.normal[structure.contact_pairs("touch")].sum()    # the normal force of a contact, in N
    state.status == dj.model.SLIDING                # the statuses by name: OPEN, STUCK, SLIDING
    result = dj.analysis.static_analysis(structure, {"touch.penalty": 50.0})     # result.contact: the same

Node-to-facet penalty contact, without or with Coulomb's friction, in one pass, in small or large sliding, its law
alone or augmented by multipliers, or its multipliers unknowns of the equilibrium (Lagrange) (decision
``docs/decisions/2026-11-20-penalty-contact-small-sliding.md``, its declaration by ``Setup.contact``: decision
``docs/decisions/2026-11-21-setup-api.md``; the given gap, the hook, the 3D, the rigid sphere, the friction, the
augmented Lagrangian and the Lagrange multipliers: decisions ``docs/decisions/2026-11-24-contact.md``,
``2026-11-25-contact-3d-and-rigid-sphere.md``, ``2026-11-25-coulomb-friction.md``,
``2026-11-25-augmented-lagrangian.md`` and ``2026-11-25-lagrange-multipliers.md``; the quadratic facets of a solid:
``2026-11-25-contact-quadratic-facets.md``; large sliding: ``2026-11-25-large-sliding.md``; the rigid cylinder:
``2026-12-04-rigid-cylinder.md``):

* **Surfaces.** The slave and the master are regions of facets (``Setup.contact``, the rule of `model._regions`: a
  facet set, the skin facets of a part or an element set, the skin facets whose nodes all belong to a node set), of
  one facet type each, in the node order of `Mesh.boundary`: segments (line2, line3) of a planar mesh, triangles
  and quadrilaterals of a solid one, linear (tri3, quad4: the faces of tet4 and hex8 cells) or quadratic (tri6,
  quad8: the faces of tet10 and hex20 cells, curved or not; their weights below). The master is a deformable surface
  or a rigid body (``Setup.rigid``):
  - a plane through ``"<rigid>.point"`` with the unit normal ``"<rigid>.normal"`` (normalized), pointing out of the
    rigid side, towards the slave (a line in plane; in axisymmetry (r, z), a normal (0, +-1) is a plane
    z = constant and any other line a rigid cone, a cylinder for a normal (+-1, 0));
  - a sphere of centre ``"<rigid>.point"`` and radius ``"<rigid>.radius"``, the slave outside it (a circle in
    plane: a rigid cylinder; in axisymmetry a sphere when its centre is on the axis, r = 0, a torus otherwise);
  - in 3D, an infinite cylinder of axis ``"<rigid>.axis"`` (normalized) through ``"<rigid>.point"`` and of radius
    ``"<rigid>.radius"``, the slave outside it (a bolt in a hole, a shaft, a roller).
  A rigid with an angle (``Setup.rigid(..., angle=, rotation_axis=)``, ``"<rigid>.angle"``) is turned by it about the
  axis ``"<rigid>.rotation_axis"`` through its point (about z in plane), from the orientation of its normal or of its
  axis (`_rodrigues`, `_values_of`; decision ``docs/decisions/2026-12-13-rigid-rotation.md``): everywhere below its
  normal and its axis are the turned ones.
* **Pairing, on the host, once.** Each node of the slave facets (each of their points on the quadratic facets of a
  solid, below) is paired with the closest point of the master surface, on the initial coordinates: the parent
  coordinates xi of that point on its master facet (`elements.contact.projection`, the one projection of the
  library, run in JAX on the CPU on the candidate facets of each slave node, those whose bounding ball comes within
  the distance of the nearest master node, found by ``scipy.spatial.cKDTree``: a search without loss; xi put on a
  node of the facet within `elements.contact.SNAP`) are fixed, as are the pairs. A facet of no size (coincident
  nodes) or, in 3D, of no area is refused. A node whose projection is outside every nearest facet gets no pair when
  it is beyond the master: its closest point on a free edge of the master surface (the end of a line of segments, an
  edge of one facet only; nodes that coincide count as one; on a quadratic facet the curved edge, read in the parent
  coordinates of the closest point) and the node out of the surface across that edge. Otherwise (a convex corner or
  fold inside the surface, or on the line of a free edge) it is paired with the facet it faces most. Where a master
  facet collapses at the closest point (a corner of two coincident nodes), its normal is that of its centre. A node
  that has entered the master initially is refused, unless the contact has a given gap. Every slave node is paired
  with a rigid master.
* **Gap.** Against a deformable master, g = (x_s + u_s - y(xi) - u_m(xi)) . n, with x the initial coordinates, y(xi)
  and u_m(xi) the point of the master facet and its displacement interpolated by the facet's shape functions at
  xi, and n the outward unit normal of the master facet at xi (the tangent turned clockwise in plane, t_xi x t_eta
  in 3D, `elements.surface`); n and xi do not depend on u (small sliding): g is affine in the displacements.
  Against a rigid master, g = g_r(x_s) + u_s . n_r(x_s), the gap and the outward normal of the rigid at the initial
  position of the slave node, with its values read at each use: exact in the values (a rigid moved or resized by
  its values moves the contact exactly), affine in u as every pair. That is exact for a plane, g = (x_s + u_s -
  point) . n; against a sphere, g_r = |x_s - centre| - radius and n_r = (x_s - centre) / |x_s - centre|, below
  the exact |x_s + u_s - centre| - radius (the norm is convex) by about |u_t|^2 / (2 rho), second order in the
  displacement u_t along the sphere (rho the distance to the centre); against a cylinder, the same with d = x_s -
  point taken across the axis a (unit): d_perp = d - (d . a) a, g_r = |d_perp| - radius, n_r = d_perp / |d_perp|,
  below the exact gap by about |u_theta|^2 / (2 rho), u_theta the displacement around the axis (exact along it). The
  exact form would make the set of admissible positions, outside a ball or a cylinder, nonconvex, and the tangent
  indefinite: its term k <-g> / rho (I - n n) of a turning normal, at the initial penetration delta of a sphere moved
  by its values, reaches c delta / R of the tangential stiffness of K (0.25 for Hertz's delta = a^2 / R at c = 100),
  where the conjugate gradient of the analysis fails (decisions
  ``docs/decisions/2026-11-25-contact-3d-and-rigid-sphere.md`` and ``2026-12-04-rigid-cylinder.md``). A rigid moved
  into the slave gives a negative initial gap: a force at zero displacement, not an error. g, n and the weights below
  are computed in JAX from the node coordinates and the values, so they follow `Structure.with_nodes` (shape
  derivatives, xi held) and are differentiable and vmappable in the values.
* **A given gap** (``Setup.contact(..., gap=)``, the value ``"<contact>.gap"``, a number or one per node, negative
  for an interference; given per slave node or as a function of their coordinates, it is put on their nodes by
  ``Setup.contact``) replaces the initial gap of the geometry: g = (g_geometry - g0) + gap, g0 the gap of the geometry
  at u = 0 with the declared values of the rigid master (those of its ``Setup.rigid``, its angle included). At u = 0
  and the declared
  values, g = gap exactly; a rigid moved by its values moves the contact by as much; g0 follows the node coordinates
  (`Structure.with_nodes`), so that the initial gap stays the given one: its derivative with respect to the shape is
  zero. The refusal of initial penetrations does not apply.
* **Law** (`elements.contact`): E_c = sum_i 1/2 k_i <-g_i>^2, k_i = kappa_i w_i, kappa_i = c E_i / h_i.
  w_i = sum over the slave facets of the integral of N_i dS is the consistent weight of the node (in plane dS per
  unit thickness, times the thickness of the cell of the facet, a value; 2 pi r in axisymmetry; the area in 3D): the
  contact forces of a uniform penetration are the nodal loads of a uniform pressure (L/2 and L/2 on a line2, L/6,
  2L/3, L/6 on a straight line3, A/3 at each corner of a tri3, A/4 on a parallelogram quad4, all positive; in
  axisymmetry a facet on the axis weighs nothing, and so does the corner on the axis of a line3 along r). h_i is the
  size of the slave facets at the node: their harmonic mean weighted by the integrals of N_i ds (without the measure
  of axisymmetry), the size of a facet being its length (a segment), the side of the square of its area (a
  quadrilateral) or of the right isosceles triangle of its area (a triangle, half a square): the cell size on a
  uniform mesh, quadrilaterals or the triangles cut from them alike. E_i is Young's modulus of the cell of the
  master facet (of a slave facet holding the node for a rigid master), and c the dimensionless penalty
  ``"<contact>.penalty"`` (a number, or one value per node: that of each slave node). The pressure of a pair is
  kappa_i <-g_i>.
* **Quadratic facets of a solid** (tri6, quad8 slave facets; decision
  ``docs/decisions/2026-11-25-contact-quadratic-facets.md``): the integral of N_a over such a facet is zero (tri6) or
  -A/12 (quad8) at its corners, so the weights above would give no stiffness or a negative one, and the nodal gaps
  with positive weights instead (A/6 and A/12) do not carry a uniform pressure (the corners open). The pairs are
  still one per slave node, but their law takes:
  - **a positive basis** (`_positive_basis`): N^_i = N_i + alpha (N_m + N_m') at a corner i (m, m' the middle
    nodes of its two edges), (1 - 2 alpha) N_m at a middle node, alpha = 1/4 on a tri6 (the quadratic Bernstein
    basis) and 3/8 on a quad8 (the smallest alpha that makes every N^ nonnegative): a partition of unity,
    nonnegative, so that the weight w_i = int N^_i dS over the slave facets is positive on any facet, curved or
    warped (A/6 at every node of a flat tri6; A/6 at the corners and A/12 at the middle nodes of a flat quad8);
  - **the mean gap at points** (`_averaged`): the points of the slave facets (the quadrature points of a rule,
    `_points_rule`: that of the facet against a rigid master, 9 or 7 points; against a deformable one, 36 or 28
    points, which sample the master across the edges of its facets) are paired with the master as the nodes of the
    linear facets are (the closest point, small sliding, no pair beyond a free edge, an initial penetration refused
    without a given gap); the gap of pair i is the mean of their gaps weighted by N^_i: g_i = sum_P N^_i(P) dS_P g_P
    / w_i, w_i that sum over the paired points. A uniform penetration then gives the slave the nodal loads of a
    uniform pressure, p int N_j dS (zero or negative at the corners), and the master the loads of that pressure at
    the points: a uniform pressure on a plane interface is exact, with coincident meshes or a rigid master; a gap
    field nonnegative over the facets gives nonnegative gaps (no force before the contact). A slave node whose
    facets have no paired point gets no pair (beyond the master);
  - kappa_i = c E_i / h_i with h_i the mean of the sizes of the slave facets weighted by N^_i ds, E_i the mean of E
    of the master cells of the paired points weighted by N^_i dS (of the slave cells for a rigid master).
  ``ContactState.gap`` and a given gap are these means g_i; ``ContactState.pressure`` is the pressure field
  sum_i kappa_i <-g_i> N^_i at the slave node of each pair: kappa_i <-g_i> at a corner, (1 - 2 alpha) p_m +
  alpha (p_i + p_j) at a middle node m of corners i, j (the coefficients p of the positive basis are not values at
  the nodes: near the border of a contact zone they overshoot). A linear slave surface of a solid (tri3, quad4)
  against a quadratic master is integrated at points too, its basis N itself (positive): its nodes alone would give
  the master no load at its middle nodes (a uniform pressure off by 6 % on coincident meshes, by 14 to 34 % on
  non-coincident ones).
* **Friction** (``Setup.contact(..., friction=)``, the value ``"<contact>.friction"``: Coulomb's coefficient mu >= 0,
  a number or one value per node, that of the slave node of each pair; decision
  ``docs/decisions/2026-11-25-coulomb-friction.md``). The law of a pair is `elements.contact.coulomb`, the penalty
  of its tangential motion that of its normal one, k = kappa w. The relative motion r of a slave node (of a point)
  to the master is u_s - u_m(xi) against a deformable master, and u_s - (point - declared point) against a rigid one:
  a rigid moves by the translation of its ``"<rigid>.point"`` from its declared value (a normal or a radius tilts or
  resizes it without dragging the slave), and by its rotation (below). Its tangential part goes through the projector I
  - n n, n the normal of the gap (no tangent basis, which would have singular directions). The **state** of the contacts
  is the plastic slip s [p, d] of each pair (zero at rest), and the elastic slip of a pair e = (I - n n)(r - s) (on the
  quadratic facets of a solid, the mean over its points of (I - n_P n_P)(r_P - s), weighted by the basis as its gap).
  The tangential force t of the pair is the radial return of the trial force -k e on the disc of radius mu N, N = k
  <-g>; an open pair has none. At the end of each increment of the analysis, the state becomes s + e + t / k: unchanged
  where the pair sticks, increased along the trial force where it slides (back on the disc), and moved to the current
  position where it is open (it sticks again where it closes). In small sliding xi and the normal of a deformable master
  stay those of the build; the normal of a rigid follows its values. The forces of the pairs are (dg/du)^T N + (de/du)^T
  t (the work of N and t on the gap and the elastic slip, both affine in u), no energy's gradient: the tangent of the
  analysis is not symmetric where pairs slide (BiCGStab and a damped Newton, `analysis.static_analysis`).
  ``ContactState`` gives the tangential traction t / w [p, d] (as the pressure is N / w; the field at the nodes on
  quadratic facets), the slip s at the end of the increment [p, d] and the status of each pair (`STATUSES`: open,
  stuck where |t*| < mu N, sliding otherwise). A contact without friction has the same fields: no traction, the slip
  e of its pairs (r - s from s = 0: their tangential motion) and its closed pairs sliding. Without a path, one
  increment from rest: the friction sees the whole motion at once.
* **A rigid that turns** (``Setup.rigid(..., angle=, rotation_axis=)``; decision
  ``docs/decisions/2026-12-13-rigid-rotation.md``). R the rotation of its values and R_0 that of its declared ones, Q =
  R R_0^T (`_since`) turns its matter about its point since the declared values: the matter that was at X moves by c +
  (Q - I)(X - x_0), x_0 the declared point and c its translation, and the motion of a slave node relative to the master
  is u_s minus that (`_relative`). A pair that sticks holds to the matter where it was anchored, which keeps turning
  with the rigid: the plastic slip is a vector **of the matter**. The state of a pair is therefore [p, d + d^2]
  (`_rest_slips`): its slip s at the orientation Q_a of the rigid when it last slid (or was open), and Q_a - I. With Q_i
  = Q Q_a^T its rotation since, the elastic slip is (I - n n)(u_s - c - Q_i s - (Q_i - I)(X - x_0)) (`_anchored`,
  `_tangential`; at each point on quadratic facets): that of a slave moved in the frame of a rigid at rest, to
  round-off, at any angle. (n stays that of the initial position X: a pair that sticks to a sphere or a cylinder while
  it turns by a is carried along its tangent plane by rho sin(a), not by the arc rho a: `_lagging`, a WARNING beyond
  `CARRIED`.) Where the pair slides or is open, it is anchored again at the orientation of the end of the
  increment (`_settled`), its slip plus the motion (Q_i - I)(X - x_0) of the matter under it, along the master: their
  part along n (1 - cos of the angle of the increment in the motion, its sine in the elastic slip that turned) leaves
  the place where the two touch and is dropped, or the anchors of a slave held on a spinning shaft would reach its axis
  after some turns and its friction vanish. The trial force of an increment is along the chord of that motion: it leads
  the velocity at the slave by half the angle of the increment. The state depends on the declared orientation, not on
  the path taken from it: a transient analysis starts from a static equilibrium at any angle with its forces.
  ``ContactState.slip`` is in the global axes, along the master.
* **The drive** (``Setup.contact(..., friction=, drive=)``, the value ``"<contact>.drive"``: the velocity V of the
  matter of the master along its mesh, a vector [d] or one per node [n_nodes, d], that of the slave node of each pair;
  small sliding; step S of the plan ``docs/plans/2026-11-27-pin-disc.md``, decision
  ``docs/decisions/2026-11-27-pin-disc.md``; or a master that turns, ``drive="rotation"``, V = omega a x (x - c) at the
  slave node x of each pair, its values ``"<contact>.omega"``, ``"<contact>.axis"`` (3D) and ``"<contact>.centre"``:
  `_velocity`, decision ``docs/decisions/2026-12-02-contact-rotation-drive.md``). The matter of the master moves by D =
  the integral of V while its mesh stays (an eulerian description of a belt or of a turning disc, in small
  perturbations), so that the relative motion of a pair is r - D and its elastic slip (I - n n)(r - s - D): D is folded
  into the anchor s of the plastic slip, which a transient analysis moves by h (V_n + V_n+1) / 2 at each step
  (`_dragged`, `_driven`: exact for a path linear in time; in the global axes, also against a rigid that turns, whose
  motion adds to it) and which stays bounded (the radial return brings it back
  where the pair slides). A static analysis has no time: there, a closed pair whose drive along the master PV (P =
  I - n n, the mean over its points on quadratic facets) is not zero (above `STILL` times |V|) slides steadily,
  **t = mu N PV / |PV|** (``steady``, the hooks `_STEADY_PAIRS`, `_STEADY_AUGMENTED_PAIRS` and `_STEADY_EXACT` that
  `analysis.static_analysis` takes when a contact has a drive): the limit of the radial return as D grows, exact, where
  a large slip in one increment would only come close. The update s + e + t / k is unchanged, so that a transient
  analysis that starts from that equilibrium has the forces of the statics at its start (the anchor at -t / k of the
  pair, its trial force on the disc) and stays there. The other pairs (no drive along the master, an open pair) keep
  Coulomb's law. The energy of a transient analysis counts the friction against the matter, |t . (s_n+1 - s_n -
  Delta D)|, and the work of the drive, t . Delta D.
* **Large sliding** (``Setup.contact(..., sliding="large")``, two meshed surfaces; decision
  ``docs/decisions/2026-11-25-large-sliding.md``). The bodies stay in small strains; the kinematics of the contact
  are those of the current configuration x + u, so that a slave slides as far as the increments take it:
  - **the pairs**: every slave node (every point of the slave facets, where they have points) is a pair, also beyond
    the master at the build (it may slide onto it; a slave that faces no master facet at all is not refused); its
    closest point in the declared configuration gives its initial gap g0 (a given gap is the offset gap - g0, which
    stays with the slave node as it slides; beyond a free edge, g0 is measured to the plane of the facet there, the
    surface extended: the given gap is then the gap to that extension) and the cell whose E sets its penalty; the
    initial penetrations are refused where it faces the master, as in small sliding;
  - **the search**, at the start of each increment from the displacements of the previous one (at rest for the
    first), on the host and without gradient (`_search`, ``scipy.spatial.cKDTree``, a ``jax.pure_callback``): for
    each slave node or point, the master facets whose centre lies within the distance of the nearest master node
    plus twice the largest circumradius R of the facets (every facet that may hold the closest point, and those it
    reaches sliding by R), the `_CANDIDATES` nearest (8 for segments, 16 for the facets of a solid); they are in the
    state of the increment;
  - **the contact point**, at each evaluation of the residual (`_reach`): the projection on every candidate without
    gradient, the nearest kept (among those within `GAP_TOLERANCE` of it, the one it projects inside, then the one it
    faces most: the rule of the build), then the projection on that facet with its derivative
    (`elements.contact._stationary`: the xi found, no iteration again; the tangent and the adjoint keep dxi/du). The
    gap is (x - y(xi)) . n with the normal n of that facet (continuous from a facet to the next); beyond a free edge
    of the master (the rule of small sliding, `_beyond_free`) it is the distance |x - y(xi)|: open;
  - **the direction of the forces** (`_direction`): the smoothed normal m, the normals of the facets at each master
    node averaged over those that meet there at less than 30 degrees (`_FEATURE`; a sharper edge is a corner of the
    geometry, its facets not averaged) and interpolated on the facet; on a sharp edge the direction from the closest
    point. The normal force of a pair acts along m (`_slid`: the virtual work of its gap is m . (v_s - v_m)), not along
    the gradient of the gap: the facet normals jump from a facet to the next, and a slave node at such a kink (the
    valley that the slave presses into a deformable master, the edge between two facets on a line of symmetry) is
    pushed to the edge from both sides, without equilibrium (measured: a hex8 block pressed on a hex8 plate, its nodes
    on those of the plate, no equilibrium in 400 Newton steps with the facet normals; 3 with m). The forces are thus
    not the gradient of an energy, their tangent not symmetric: the analysis takes the damped Newton and BiCGStab of
    the friction, also without friction;
  - **the friction**, measured from the contact point of the previous increment (its facet and xi, in the state,
    moved with the master) and the elastic slip there, e0 = -t / k: e = (I - m m)(x - y0 + e0), its force the work of
    that slip (variational, m turning with the master); at the end of the increment the state takes the new contact
    point, its -t / k and the plastic slip s + e + t / k (the sum of the slips, `ContactState.slip`; s the tangential
    motion without friction);
  - **the check**, at the equilibrium of each increment (`_check`): a slave node or point closed, or open within the
    size of its facet, whose closest point lies on an edge of its facet that another facet shares, none of its
    candidates, raises: the slave slid farther than the facets found around it at the start of the increment
    (increase the number of increments: an increment slides a slave by less than a facet of its master; measured,
    half and three quarters of a facet pass, three facets raise).
* **The augmented Lagrangian** (``Setup.contact(..., method="augmented")``, `METHODS`; decision
  ``docs/decisions/2026-11-25-augmented-lagrangian.md``). The pairs keep the law above, with multipliers: per pair a
  normal force L_N and, with friction, a tangential one L_T [d] (`_Multipliers`, forces as N and t). They shift the
  law: the gap by -L_N / k, so that N = <L_N - k g> (`_shifted`), and the anchor of the elastic slip by L_T / k inside
  the projector (the plastic slip plus L_T / k in small sliding, the elastic slip at the previous contact point minus
  L_T / k in large sliding: `_kinematics`), so that the trial force of the radial return is L_T, projected on the
  tangent plane, minus k e. `analysis.static_analysis` updates them, L <- (N, t) of the law at the equilibrium of the
  previous ones (`_uzawa`), until their change over k h (`_scales`) is below its ``contact_tol``: at the fixed point
  L = (N, t), a closed pair has no penetration (g = 0) and a stuck one no elastic slip (exact stick), whatever k,
  which sets the speed of the updates only (the penetration divided by about 1 + c at each one). In an implicit time
  step the updates also stop on the forces and work with the penalty raised to the stiffness of the step
  (`_stiffened`, `_lowered`; decision ``docs/decisions/2026-12-14-augmented-transient.md``). The multipliers are
  history: at the end of an increment they take the forces of the law there, the start of the next one, and the
  tangential ones carry the friction force, the plastic slip becoming s + e + L_T / k (unchanged where the pair sticks
  exactly). ``ContactState`` reports the gap g itself, the pressure <L_N - k g> / w, the statuses and the energy of
  the law with the multipliers (closed where its force is positive).
* **Lagrange multipliers** (``Setup.contact(..., method="lagrange")``, small sliding; decision
  ``docs/decisions/2026-11-25-lagrange-multipliers.md``). The multipliers of the pairs (`_Multipliers`) are unknowns of
  the equilibrium, beside the displacements and the local kinematics w of the pairs (`_Rows`: per pair its gap and,
  with friction, its elastic slip from the plastic slip of the start of the increment, a vector of the tangent plane
  [d]; the multipliers as many, its normal force and its tangential force [d]): w = w0 + G u (`_local`, affine in u),
  and per pair the complementarity functions C = lam - (N, t) of the law with the multipliers lam themselves
  (`_closure`): lam_N - <lam_N - k g> and lam_T minus the radial return of P lam_T - k e on the disc of radius mu
  <lam_N - k g>, P the projector of the pair (I - n n, the mean over its points on the quadratic facets of a solid).
  At their root a closed pair has g = 0 and a stuck one e = 0, a sliding one lam_T on the rim against its slip: the
  exact contact, whatever k, the penalty of the pair, which only scales C (`LAGRANGE_PENALTY` by default). A pair of
  no weight has no multiplier. `analysis.static_analysis` solves them with the displacements by a semi-smooth Newton
  on the bordered system, factorized on the host (on the GPU too, with a WARNING: decision
  ``2026-11-28-device-choice.md``); the multipliers of an increment start the next one, the plastic slip becomes s
  + e + lam_T / k (s + e: the slip of the increment), as with the augmented Lagrangian. ``ContactState`` reports the
  gap, the pressure lam_N / w and the traction lam_T / w (the law at the root gives back its multipliers), the
  statuses of the law, and no energy (the pairs have no spring: lam_N g = 0). The other contacts of a structure with
  such a contact are pairs of the same system (method ``"penalty"``, small sliding: their multipliers the forces of
  their law, C = lam - (N, t) without multipliers); ``"augmented"`` or large sliding beside it is refused by the
  build (`_check_methods`).

**The summary of a contact** (`_summary`; decision ``docs/decisions/2026-12-02-contact-rotation-drive.md``): what the
pairing of each contact took, which ``Setup.build`` says at INFO level on the logger ``dyna_jax.model.structure`` and
``print(structure)`` shows: its method, penalty, friction, sliding and drive; its pairs and the slave facets (the slave
nodes without pair); its master (a rigid, or the facets of its region and those that a closest point lies on), the
largest distance from a slave node (point) to its closest point at the pairing; the gap of the geometry g0 of the pairs
and the given gap, min and max; the stiffness k = kappa w of a pair, min and max (force per length).

**The hook of the analysis** (decision ``docs/decisions/2026-11-24-contact.md``, "The private hook of contact"):
`analysis.static_analysis` sees the contact of a structure through `_hook` (None without contact), a `_Hook` of
global functions (static arguments of its compiled equilibrium, so that a new value compiles nothing again):

* ``rest(structure, params) -> state``: the state at rest, the start of the first increment;
* ``forces(structure, params, u, state) -> [n_nodes, d]``: the contact forces on the nodes, given the state at the
  start of the increment (the residual subtracts them on the free dofs, the reactions take them on the prescribed
  ones);
* ``update(structure, params, u, state) -> state``: the state at the end of the increment, at its equilibrium u;
* ``bound(structure, params, z, state) -> [n_nodes, d]``: a symmetric bound of |H| z for a nodal field z >= 0, H the
  Jacobian of -forces in u, given the state at the start of the increment (added to |K| z in the round-off floor of
  the linear solvers);
* ``energy(structure, params, u, state) -> scalar``, or None: the potential whose gradient is -forces, when there is
  one (given the state: the multipliers of the augmented Lagrangian); its tangent is then symmetric (the conjugate
  gradient of `analysis.static_analysis`); None: its tangent may be non-symmetric (BiCGStab and a damped Newton
  there);
* ``trial(structure, params, u, state, at) -> [n_nodes, d]``, or None: forces affine in u whose root, from the start
  of an increment, is its predictor, their closed pairs those at the nodal displacements ``at`` (None: the predictor
  is the tangent of ``forces`` at the start);
* ``check(structure, params, u, state) -> [n_nodes, d]``, or None: the equilibrium u of an increment itself, raising
  at run time where it is not valid for the state of its start (large sliding: a pair stranded on an edge);
* ``uzawa(structure, params, u, state) -> multipliers``, or None: with multipliers (the state a `_Lagrange`, its
  ``multipliers`` the unknowns), their update at the equilibrium u of the previous ones, the map of the outer fixed
  point of `analysis.static_analysis` (None: no multipliers, one root find per increment);
* ``scales(structure, params) -> (scale, weight)``, or None: of the shapes of the multipliers, the scale sqrt(k) of
  the unknown of that fixed point (L / scale) and the weights of its test (the penetration over h);
* ``bordered``, or None: with Lagrange multipliers, the pairs seen by the bordered system of the analysis (`_Bordered`,
  global functions): ``rows(structure)`` their local rows (`_Rows`, host), ``local(structure, params, u, state)`` the
  local kinematics w [n_rows], ``closure(structure, params, w, lam, at=None)`` the complementarity functions [n_rows]
  (with ``at``, their trial: the pairs closed at ``at`` taken stuck), ``scale(structure, params)`` the scale of the rows
  (k), ``start(structure, state)`` and ``held(structure, state, lam)`` the multipliers of the state [n_rows] and the
  state with given multipliers.

**The rows of the pairs and their law** (step C of the plan ``docs/plans/2026-11-27-pin-disc.md``, decision
``docs/decisions/2026-11-27-pin-disc.md``). In small sliding on the linear facets (line2, tri3, quad4: `_LINEAR`, the
slave and a meshed master), the motion of each pair relative to its master is constant rows of the nodal
displacements, r = G u (`_Pairs.rows`: the slave node 1 and the nodes of its master facet minus their shape functions
at the xi of the build; the slave alone against a rigid, whose motion comes from its values): G of the structure
is `_relative_rows` (host, ``scipy.sparse`` on the dofs), `_moved` in JAX. The law of the pairs, `_pair_law(structure,
params, r, state, steady)`, is local: the gap and the elastic slip of each pair from its own r (`_pair_motion`), its
normal and tangential forces (`_laws`, the methods and the drive included), its force on r (their work) and its state
at the end of the increment; its tangent is block diagonal (`_pair_tangent`, d forward derivatives), and so is its
derivative in the drives of the pairs (`_pair_damping`: the damping of the slip of `analysis.linearize`). The hooks of a
structure whose pairs are all rows (`_on_rows`) take it: the nodal forces G^T times its forces (the pullback of
`_moved`), the trial, the update, the multipliers and the `ContactState` its own; the frictionless hooks keep their
energy (-grad E_c, E_c at r = G u). The quadratic facets of a solid (whose points are shared between pairs), a line3 and
large sliding keep the pullback of their kinematics in u (`_kinematics`: the same local kinematics and laws). The
reduced model takes the same law at G B q (step R1).

The frictionless penalty in small sliding (`_PENALTY`, when no contact of the structure has friction nor large
sliding) has no state (``()``) and is an energy: forces = -grad E_c, update the identity, bound every pair taken
closed. With friction or large sliding on one contact at least (`_PAIRS`), the state is per contact the plastic slips
[p, d] in small sliding (a contact without friction carries them, unused; [p, d + d^2] against a rigid that turns,
`_rest_slips`) and a `_Slide` in large sliding, the forces
those of the pairs, the update the radial return (and in large sliding the contact points and the search of the next
increment), the bound every pair taken closed and stuck plus the coupling of the sliding ones, the check that of large
sliding, and there is no energy. Its trial takes the pairs closed
or touching (g <= 0) stuck (`_stuck_forces`, the elastic trial of the radial return), whose root starts the Newton
steps of an increment: the tangent of ``forces`` at rest has no pair (g = 0 is open), and from its predictor, through
the master, every pair slid and the damped Newton crawled back (measured on a block pressed and dragged at once: up to
208 steps, against 35 from the stuck trial). With a contact of method ``"augmented"`` the hooks are `_AUGMENTED` (an
energy, when no contact has friction nor large sliding) and `_AUGMENTED_PAIRS`, the same functions with a state
`_Lagrange` (the state of the pairs above and the multipliers) and ``uzawa`` and ``scales``. `Structure.contact_state`
has no history: it is one increment from rest (the state at rest given to `_state`; in large sliding its candidates
searched at the displacements asked; the multipliers zero, so that it gives the law of the penalty at the displacements
asked: the pressures of an augmented equilibrium are those of ``StaticResult.contact``). The load path carries the
state from an increment to the next through the arguments of the root find. With a contact of method ``"lagrange"``,
the hook is `_EXACT`: the functions of `_PAIRS` but the trial and the check, its state a `_Lagrange` (the plastic slips
and the multipliers of the contacts of method ``"lagrange"``), and ``bordered``.

In a static analysis every body must be held by its displacements (``Setup.displacement``) or its springs to the
ground (``spring1``, ``bush1``; `_unheld`, which the build runs and `analysis.static_analysis` raises: the three
rigid-body modes of a body in plane, one in axisymmetry, six in 3D): the contact does not hold a body, the static
analysis needs K invertible on the free dofs. A transient analysis takes a free body, its mass holds it (a block
thrown onto the ground).
"""
from __future__ import annotations

import dataclasses
from functools import cached_property, partial
from typing import Any, Callable, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_static
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from dyna_jax import _messages as _say
from dyna_jax.elements import segment, surface
from dyna_jax.elements import contact as law
from dyna_jax.elements import reference as _reference
from dyna_jax.elements.materials import _root
from dyna_jax.linalg import _devices
from dyna_jax.model._values import take, take_vectors
from dyna_jax.model._regions import close_names
from dyna_jax.model.mesh import _facet_blocks

#: Default dimensionless penalty c of ``Setup.contact`` (kappa = c E / h), for the methods ``"penalty"`` and
#: ``"augmented"``.
PENALTY = 10.0
#: Default penalty c of a contact of method ``"lagrange"``, the scale k = c E / h w of the complementarity functions of
#: its pairs (it changes the Newton steps, not the solution): with c = 1, k is about the stiffness of the cells at the
#: pair (decision ``docs/decisions/2026-11-25-lagrange-multipliers.md``: measured with friction, at most 6 and 7
#: factorizations per increment on 696 cases in plane and in 3D, against 26 and 12 at c = 10, 43 at c = 100).
LAGRANGE_PENALTY = 1.0
#: In a time step, the stiffness of the pairs of a contact of method ``"augmented"`` is raised to at least this times
#: the stiffness with which their nodes resist a motion in the step, inertia included (`_stiffened`; decision
#: ``docs/decisions/2026-12-14-augmented-transient.md``): an update of the multipliers then divides the error of the
#: contact forces by at least 1 + this, whatever the declared penalty and the time step. Without friction, then with
#: it: the Newton of an equilibrium with friction stalls on the borders between stuck, sliding and open pairs under a
#: stiff penalty (as that of the Lagrange multipliers, `LAGRANGE_PENALTY`): measured on blocks thrown on a plane and
#: on an elastic base, it fails at 100 and 10 where the default penalty passes, and at 0.3 as rarely as before.
STEP_PENALTY = 100.0
STEP_PENALTY_FRICTION = 0.3
#: In a time step, the scale k of the pairs of a contact of method ``"lagrange"`` (its penalty, which does not move the
#: solution) is raised to at least this times the stiffness with which their nodes resist a motion in the step
#: (`_stiffened`; decision ``docs/decisions/2026-12-15-contact-small-steps.md``): a gap off by g is a force off by
#: about that resistance times g, which the test of the semi-smooth Newton reads on the complementarity functions, k g;
#: the test weighs them by the resistance over k, at most the inverse of this. Raised only where the resistance is
#: more than this inverse times k (steps below about a fifth of the explicit stable step): the steps of main keep their
#: Newton iterates.
STEP_LAGRANGE = 0.01
#: The least compliance of a node along the normal of its pair in `_resistances`, relative to that of its softest axis:
#: a node held along the axis that the normal follows to round-off is not taken as infinitely stiff.
_OBLIQUE = 1e-2
#: The ``contact_tol`` from which a transient analysis no longer warns of contact nodes tied together (`_tied`).
TIED_TOL = 1e-8
#: The most rows (a pair without friction one, with friction d) of a group of pairs whose slave nodes relations tie
#: together and whose coupled compliance a time step bounds by its eigenvalues (`_tied_groups`, `_coupled`); a group
#: beyond it is said (`_tied`). The column on two feet of the tests: 2 rows.
TIED_ROWS = 64
#: An eigenvalue of the coupled compliance of a group of tied pairs at most this times the largest: a combination of
#: their forces that moves nothing (their split is not unique: it stays that of the start), out of the bound
#: (`_coupled`).
TIED_NULL = 1e-10
#: An entry of T (`DofMap._transform`) at most this ties no node to a free dof (`_tied`, `_tied_groups`).
_TIED_ENTRY = 1e-9
#: Relative to the size of the mesh: the initial penetration refused, equal distances to two facets, a facet of no
#: size or area, a closest point on a free edge of the master and a node beyond it, coincident nodes.
GAP_TOLERANCE = 1e-9
#: The shapes of a rigid master (``Setup.rigid(..., shape=)``) and the values of each, after ``"point"``, in their
#: order (that of `_rigid`): the cylinder in 3D only.
SHAPES = {"plane": ("normal",), "sphere": ("radius",), "cylinder": ("axis", "radius")}
#: The values of a shape that are directions: those that the rotation of a rigid (``Setup.rigid(..., angle=)``) turns.
_DIRECTIONS = ("normal", "axis")
#: The status of a pair, `ContactState.status` its index here: open (g >= 0), stuck (|t*| < mu N), sliding.
STATUSES = ("open", "stuck", "sliding")
#: The statuses of `STATUSES` by name, the values of `ContactState.status`: ``state.status == SLIDING``.
OPEN, STUCK, SLIDING = (STATUSES.index(name) for name in ("open", "stuck", "sliding"))
#: The linear facet types, whose pairs in small sliding are the rows of G (`_Pairs.rows`, `_relative_rows`) and take
#: the law of the pairs (`_pair_law`), when the slave and a meshed master are of these types.
_LINEAR = ("line2", "tri3", "quad4")
#: The drive of a pair along its master, |PV|, is zero at most this times |V| (a drive along the normal, its tangential
#: part the round-off of the projector): in a static analysis the pair then keeps Coulomb's law (`_moving`).
STILL = 1e-9
#: The rotation of a rigid master in one increment (radians) above which the analyses say that the friction of its
#: sliding pairs is off its direction (`_coarse_turn`): half this angle, 10 % of the force across the velocity.
TURN = 0.2
#: The angle (radians) that a curved rigid master turns under a pair that sticks to it above which the analyses say
#: that its slave lags (`_lagging`): it is carried along its tangent plane by rho sin(a), 1 % less than the arc rho a.
CARRIED = 0.245
#: The sliding of a contact (``Setup.contact(..., sliding=)``): ``"small"``, its pairs and their parent coordinates
#: fixed at the build; ``"large"``, its candidate facets searched again at each increment and its contact points
#: projected again at each evaluation of the residual, between two meshed surfaces.
SLIDINGS = ("small", "large")
#: The methods of a contact (``Setup.contact(..., method=)``): ``"penalty"``, the law of the pairs alone (a penetration
#: of about the pressure over kappa); ``"augmented"``, the same law whose multipliers are updated until the penetration
#: is below ``contact_tol`` of the analysis (`analysis.static_analysis`), the exact contact to that tolerance;
#: ``"lagrange"``, the multipliers unknowns of the equilibrium with the displacements (a semi-smooth Newton on the
#: bordered system, factorized on the host), the exact contact to the round-off, in small sliding.
METHODS = ("penalty", "augmented", "lagrange")
#: In large sliding, the candidate master facets kept for each slave node or point by the search (`_search`), by the
#: dimension of the facets (segments in plane, facets of a solid in 3D): the nearest centres within the reach of the
#: search, at most this many (one shape of the compiled residual whatever the mesh).
_CANDIDATES = {1: 8, 2: 16}
#: In large sliding, two master facets that meet at a node are smoothed there (`_normal_field`: the normal of the gap
#: their mean) when their normals (at their centres) make an angle below 30 degrees, this its cosine; above, the edge
#: is sharp (a corner of the geometry): each facet keeps its own normal there.
_FEATURE = float(np.cos(np.radians(30.0)))
#: The share alpha of the function of each middle node of a quadratic facet of a solid added to each of the two
#: corners of its edge (`_positive_basis`): the smallest that makes the basis nonnegative (decision
#: ``docs/decisions/2026-11-25-contact-quadratic-facets.md``).
_SHARE = {"tri6": 0.25, "quad8": 0.375}
#: The rule of the points of a slave facet of a solid against a deformable master (`_points_rule`): the Gauss rule of
#: this order per direction on a quadrilateral, the rule of the triangle on the triangles of this subdivision of each
#: side (a linear slave facet has points against a quadratic master only).
_DENSE = {"quad8": 6, "tri6": 2, "quad4": 6, "tri3": 3}
#: Slave nodes projected at once by the pairing (`_closest`): the compiled projection has one shape per facet type and
#: number of candidates, whatever the mesh.
_CHUNK = 256
#: Node-edge distances computed at once by `_beyond` (its temporaries: a few times 8 D bytes each).
_PRODUCT = 1 << 22
#: A facet collapses at a parent point where its length or area element is below this times that of its centre
#: (`_closest`: its normal is taken at the centre).
_COLLAPSED = 1e-8
#: Bounds of sum |N_a| over the parent domain (the facet lies in the ball of radius this times the largest distance
#: of its nodes to their centre), by facet type: the Lebesgue constants of the shape functions (measured on a grid:
#: 1, 1.25, 1, 1, 5/3, 3), with a margin.
_BULGE = {"line2": 1.0, "line3": 1.3, "tri3": 1.0, "quad4": 1.0, "tri6": 1.7, "quad8": 3.1}


@register_static
@dataclasses.dataclass(frozen=True)
class _Contacts:
    """The contacts of a `ContactState` (static: hashed by ``jax.jit``, no leaf under ``jax.vmap``): ``pairs``, per
    contact in its order of declaration ``(name, start, stop)``, the slice of its pairs on the pair axis."""

    pairs: tuple

    @classmethod
    def of(cls, structure) -> "_Contacts":
        """Those of ``structure``: its contacts in their order of declaration, the slices of
        `Structure.contact_pairs`."""
        slices = ((name, structure.contact_pairs(name)) for name in structure.contacts)
        return cls(tuple((name, pairs.start, pairs.stop) for name, pairs in slices))

    @property
    def names(self) -> tuple:
        return tuple(name for name, _, _ in self.pairs)

    def __repr__(self) -> str:
        return "{" + ", ".join(f"{name!r}: pairs {start}:{stop}" for name, start, stop in self.pairs) + "}"


#: The fields of a `ContactState` per pair and their trailing axes after the pair axis ([..., n_pairs] and [...,
#: n_pairs, d]): what ``state[name]`` slices.
_PER_PAIR = {"gap": 0, "pressure": 0, "traction": 1, "slip": 1, "status": 0, "normal": 0, "tangential": 1}


class ContactState(NamedTuple):
    """The contact of a displacement field: `Structure.contact_state`, ``StaticResult.contact`` and
    ``TransientResult.contact`` (the same fields for a structure and a reduced model, but ``force``).

    The fields per pair [n_pairs, ...] hold the pairs of the contacts in their order of declaration:
    ``state[name]`` is the state of the pairs of the contact ``name`` alone (``state["rub"].normal.sum()`` its normal
    force; below), ``Structure.contact_pairs(name)`` the slice of its pairs, ``Structure.contact_nodes`` the slave node
    of each pair.

    gap : [n_pairs], the normal gap of each pair (negative: penetration). On a slave surface of a solid
        that is quadratic (tri6, quad8) or faces a quadratic master, the mean of the gap field over its facets,
        weighted by the positive basis (see the module)
    pressure : [n_pairs], kappa <-g> (zero where the pair is open); with the multipliers L of method ``"augmented"``,
        <L - k g> / w (w = k / kappa the weight of the pair), the gap then about zero where it is closed; on the
        quadratic facets of a solid, the value at the slave node of the pressure field whose coefficients in the
        positive basis are those of the pairs (at a middle node, a share of those of the corners of its edge: see the
        module)
    force : [n_nodes, d], the contact forces on the nodes, -grad E_c without friction, (dg/du)^T N + (de/du)^T t
        with it (slave and master nodes; their sum is zero for a deformable master; with a rigid master, minus the
        force on the rigid); a reduced model gives them at its kept nodes [n_kept, d] (``reduced.nodes``), the pairs
        of ``normal`` and ``tangential`` being the same as those of the structure
    energy : scalar, E_c: the elastic energy of the springs of the pairs, N^2 / (2 k) per pair, plus |t|^2 / (2 k)
        with friction (the work dissipated by sliding is not in it); N and t those of the law with the multipliers of
        method ``"augmented"``
    traction : [n_pairs, d], the tangential traction of each pair, t / w (w its weight: the pressure is N / w), on
        the slave (opposed to its elastic slip); zero without friction; on the quadratic facets of a solid the field at
        the slave node, as the pressure
    slip : [n_pairs, d], the plastic slip of each pair at the end of the increment (the state of the friction: the
        tangential motion of the slave relative to the master where it last slid); without friction its tangential
        motion. Relative to the matter of a rigid master moved by its values (its point, its angle), in the global axes
        and along the master at its current orientation
    status : [n_pairs] int32, the index of the status of each pair in `STATUSES`: `OPEN` (0), `STUCK` (1) or
        `SLIDING` (2) (a closed pair without friction slides); with the multipliers of method ``"augmented"``, closed
        where its normal force is positive. Counted by ``np.bincount(status, minlength=3)``. Observed in a transient
        analysis (``observe=``), an integer keeps its dtype with ``throw=True`` (the default); with ``throw=False`` it
        comes back as floats, NaN at the instants that a failed case did not reach
        (``np.asarray(x).astype(int)`` where the case succeeded: `analysis.transient_analysis`)
    normal : [n_pairs], the normal force of each pair, in force units (N): N = k <-g> = w pressure on the linear
        facets (w the weight of the pair), positive in compression, zero where the pair is open; the multiplier of the
        pair at the solution of method ``"lagrange"``, <L - k g> with those of method ``"augmented"``. The force of the
        pair on its slave along the normal of the master, whose sum over the pairs of a contact,
        ``normal[structure.contact_pairs(name)].sum()``, is its normal force (the normal component of the sum of
        ``force`` over its slave nodes on a plane master). On the quadratic facets of a solid, the force of the pair in
        the positive basis (not the field at its node, as the pressure: a middle node takes a share of the force of
        its corners), its sum still the normal force; in large sliding, the share of the pair facing the master. The
        same for a structure and its reduced model; differentiable
    tangential : [n_pairs, d], the tangential force of each pair on its slave, t (opposed to its elastic slip; the
        traction times the weight on the linear facets), zero without friction and where the pair is open; its sum
        over the pairs of a contact the friction force on the slave
    contacts : static (no leaf: hashed by ``jax.jit``, not mapped by ``jax.vmap``), the names of the contacts and the
        slices of their pairs, what ``state[name]`` reads (task TR1, decision ``2026-12-04-one-transient.md``)
    """

    gap: jax.Array
    pressure: jax.Array
    force: jax.Array
    energy: jax.Array
    traction: jax.Array
    slip: jax.Array
    status: jax.Array
    normal: jax.Array
    tangential: jax.Array
    contacts: Any

    def __getitem__(self, key):
        """``state[name]``: the `ContactState` of the pairs of the contact ``name`` alone (``Setup.contact``), the same
        fields: those per pair sliced on their pair axis (the slice ``Structure.contact_pairs(name)``; their leading
        axes kept: the instants of a transient, the increments of a load path, the cases of ``jax.vmap``), ``force``
        and ``energy`` None (the nodal forces and the energy of every contact together: ``state.force``,
        ``state.energy``). The same on a static and a transient result, inside ``observe=``, on a structure and its
        reduced model, under ``jax.jit`` and ``jax.vmap`` (the slices are static)::

            result.contact["rub"].normal.sum()                   # its normal force, N
            motion.contact["rub"].status                         # [n_t, n_pairs of "rub"]

        Raises KeyError for a name that is not a contact, with the list of the contacts. An integer or a slice indexes
        the tuple of the fields, as for any NamedTuple."""
        if not isinstance(key, str):
            return tuple.__getitem__(self, key)
        for name, start, stop in self.contacts.pairs:
            if name == key:
                pairs = slice(start, stop)
                fields = {field: getattr(self, field)[(..., pairs) + (slice(None),) * trailing]
                          for field, trailing in _PER_PAIR.items()}
                return self._replace(**fields, force=None, energy=None,
                                     contacts=_Contacts(((name, 0, stop - start),)))
        known = list(self.contacts.names)
        raise KeyError(f"ContactState: no contact {key!r} (its contacts: {known})" + close_names(key, known))


class _Rotation(NamedTuple):
    """The drive of a master that turns (``Setup.contact(..., drive="rotation")``): the keys of its values, the angular
    velocity ``"<contact>.omega"``, the axis ``"<contact>.axis"`` (None in plane: about z) and the centre
    ``"<contact>.centre"`` (`_velocity`)."""

    omega: str
    axis: str | None
    centre: str


class _Turn(NamedTuple):
    """The rotation of a rigid master about an axis through its point (``Setup.rigid(..., angle=, rotation_axis=)``):
    the keys of its values, the angle ``"<rigid>.angle"`` (radians) and the axis ``"<rigid>.rotation_axis"`` (None in
    plane: about z), and the rotation R_0 [d, d] of its declared values (NumPy, `_rodrigues`)."""

    angle: str
    axis: str | None
    declared: np.ndarray


class _Pairs:
    """Static (host) data of one contact: the pairs and the slave facets.

    slave [p]: node of each pair; rigid: the name of the rigid master (its values ``"<rigid>.point"`` and those of its
    shape, ``"<rigid>.normal"``, ``"<rigid>.radius"`` or ``"<rigid>.axis"`` and ``"<rigid>.radius"``, give it at each
    use), or None; shape: that of the rigid master (`SHAPES`), or None; declared: the declared values of the rigid
    master, (point, normal), (point, radius) or (point, axis, radius), the normal and the axis turned by its declared
    angle (the gap g0 of a given gap), or None; turn: the `_Turn` of a rigid master that has an angle, or None; points:
    None (the pairs are the slave nodes), or on a slave surface of a solid that is quadratic or faces a quadratic
    master the rows (slave facet, quadrature point) [P, 2] of the points of the slave
    facets paired with the master (the gap of a pair is their mean, `_averaged`); the closest points of the master
    are those of the slave nodes, or of these points: master [P, m], xi [P, k], N [P, m], dN [P, m, k]: the nodes of
    the master facet, the parent coordinates of the closest point (`elements.contact.projection`) and the shape
    functions and their derivatives there (deformable master, None otherwise); cell [P]: the cell whose E sets the
    penalty; facets [f, n]: the slave
    facets (type ``segment.name``: a segment or a facet of a solid cell) and facet_cells [f] their cells (whose
    thickness weighs them); slot [f, n] (nodes) or [P, n] (points): the pair of each node of the slave facets, of
    the facet of each point (p for a node without pair); penalty: the key of its named value
    (``"<contact>.penalty"``, a number or one value per node); gap: the key of the given gap (``"<contact>.gap"``),
    or None (the gap of the geometry); friction: the key of Coulomb's coefficient (``"<contact>.friction"``), or None
    (no friction); drive: the key of the velocity of the matter of the master (``"<contact>.drive"``), a `_Rotation`
    (the keys of the angular velocity, the axis and the centre of a master that turns, ``drive="rotation"``), or None
    (none: `_velocity`);
    removed: the slave nodes without pair; contact: the name of the contact (`Structure.contacts`); master_type: the
    facet type of a meshed master (``segment.name``), None for a rigid one; reach [P]: the distance of each paired
    slave node or point to its closest point on the master at the pairing (the initial coordinates; to a rigid, |g0|),
    NaN for one beyond the master (paired in large sliding), for the summary of the contact (`_summary`).
    method: ``"penalty"`` or ``"augmented"`` (`METHODS`). sliding: ``"small"`` or ``"large"`` (`SLIDINGS`). In large
    sliding, every slave node is a pair (and every point of the slave facets, where they have points), master, xi, N and
    dN are those of the closest points in the declared configuration (the initial gap g0, and the cell whose E sets the
    penalty), and the contact points are found again on the master surface: surface [m, n] its facets, surface_ref their
    reference element, edges [m, c] the edge of each constraint of their parent domain (`elements.contact.projection`,
    its order; the end of a segment), one id per edge of the surface (nodes that coincide count as one), free [m, c]
    whether that edge is free (of one facet only), tolerance the distance of `GAP_TOLERANCE` (a node beyond a free
    edge), around [m, n, K] the facet nodes (flat indices f n + a, -1 for none) at the node of each facet node (nodes
    that coincide count as one: the normals averaged there, `_normal_field`), across [m, c] the facet across each edge
    (-1: free); None in small sliding.
    """

    def __init__(self, *, slave, rigid, shape, declared, master, xi, N, dN, cell, facets, facet_cells, slot,
                 segment_ref, penalty, gap, removed, contact, points=None, friction=None, sliding="small",
                 surface=None, surface_ref=None, edges=None, free=None, tolerance=None, around=None, across=None,
                 method="penalty", drive=None, master_type=None, reach=None, turn=None):
        self.slave, self.rigid, self.shape, self.declared, self.master = slave, rigid, shape, declared, master
        self.xi, self.N, self.dN, self.cell, self.facets, self.facet_cells = xi, N, dN, cell, facets, facet_cells
        self.slot, self.segment, self.penalty, self.gap, self.friction = slot, segment_ref, penalty, gap, friction
        self.removed, self.contact, self.points, self.method, self.drive = removed, contact, points, method, drive
        self.sliding, self.surface, self.surface_ref, self.edges, self.free = sliding, surface, surface_ref, edges, free
        self.tolerance, self.around, self.across, self.master_type = tolerance, around, across, master_type
        self.reach, self.turn = reach, turn
        self.field = None if points is None or _positive_basis(segment_ref) is None else \
            _transposed(segment_ref, facets, np.searchsorted(slave, facets), np.isin(facets, slave))

    @property
    def carriers(self) -> tuple:
        """The slave nodes [P, n] that carry each point (the nodes of its facet), and their shape functions there
        [P, n] (`points`, NumPy); None without points."""
        if self.points is None:
            return None
        return self.facets[self.points[:, 0]], self.segment.N[self.points[:, 1]]

    @cached_property
    def rows(self):
        """The rows of G of these pairs, where their relative motion is constant rows of the nodal displacements
        (small sliding, the pairs the slave nodes of linear facets, `_LINEAR`, against a rigid or a linear master):
        ``(nodes [p, K], weights [p, K])``, the motion of pair i relative to the master r_i = sum_k weights[i, k]
        u[nodes[i, k]], its slave node (weight 1) and the nodes of its master facet (minus their shape functions at the
        xi of the build), the slave node alone against a rigid (whose translation comes from its values, `_pair_motion`)
        (NumPy); None otherwise (large sliding; the points of quadratic facets, shared between pairs; a line3)."""
        if self.sliding != "small" or self.points is not None or self.segment.name not in _LINEAR or \
                self.master_type not in _LINEAR + (None,):
            return None
        one = np.ones((self.slave.size, 1))
        if self.master is None:
            return self.slave[:, None], one
        return np.concatenate([self.slave[:, None], self.master], axis=1), np.concatenate([one, -self.N], axis=1)

    @cached_property
    def support(self) -> np.ndarray:
        """The nodes [p, K] on which the kinematics of each pair (its gap and elastic slip) depend, -1 for none (small
        sliding, NumPy): its slave node and the nodes of its master facet; with points, those of every point of its
        slave facets that it weighs (the nodes of the slave facet and of the master facet of each)."""
        if self.points is None:
            nodes = self.slave[:, None] if self.master is None else np.concatenate([self.slave[:, None], self.master],
                                                                                    axis=1)
            return nodes
        carriers = self.carriers[0]
        per_point = carriers if self.master is None else np.concatenate([carriers, self.master], axis=1)   # [P, K]
        point, column = np.nonzero(self.slot < self.slave.size)                # (point, node of its facet) weighed
        pair = np.repeat(self.slot[point, column], per_point.shape[1])
        node = per_point[point].ravel()
        entries = np.unique(np.stack([pair, node], axis=1), axis=0)            # sorted by pair, then node
        counts = np.bincount(entries[:, 0], minlength=self.slave.size)
        out = np.full((self.slave.size, counts.max()), -1, dtype=np.int64)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        out[entries[:, 0], np.arange(entries.shape[0]) - start[entries[:, 0]]] = entries[:, 1]
        return out


class _Geometry(NamedTuple):
    """Differentiable data of one contact, from the node coordinates: per slave node, or per point (`_Pairs.points`),
    the initial gap and the normal [P, d] (a deformable master; None for a rigid master, computed from its values at
    each use), the coordinates [P, d] (a rigid master; None otherwise); per pair the size h [p] of the slave facets;
    shares, per slave facet the integrals of N_a dS [f, n] (with the measure of the hypothesis, per unit thickness in
    plane: the thickness, a value, weighs them at each use), or per point the weights N^_a dS [P, n] of the positive
    basis on its facet (their sums over the points: the integrals of N^_a dS). In large sliding, the coordinates of the
    slave nodes or points [P, d] too, the gap and the normal of the closest points of the declared configuration (the
    gap g0 of a given gap), and surface [m, n, d] the coordinates of the nodes of the master facets (None otherwise).
    For a master that turns (``drive="rotation"``), slave [p, d] the coordinates of the slave node of each pair (the arm
    of the rotation, `_velocity`; None otherwise)."""

    gap: jax.Array
    normal: jax.Array
    shares: jax.Array
    length: jax.Array
    position: jax.Array
    surface: jax.Array = None
    slave: jax.Array = None


# ---------------------------------------------------------------------------------------- host side
@partial(jax.jit, static_argnums=0)
def _projections(ref, facets, points):
    """`elements.contact.projection` of every point [s, D] on each of its candidate facets [s, k, n, D] of type
    ``ref``: xi [s, k, dim] and outside [s, k]."""
    on_facets = lambda ys, x: jax.vmap(lambda y: law.projection(ref, y, x))(ys)
    return jax.vmap(on_facets)(facets, points)


def _candidates(ref, x, y, tolerance: float) -> tuple:
    """The facets that may hold the closest point of each point (a search without loss): those whose ball (the
    centre c of their nodes, the radius `_BULGE` times the largest |y_a - c|, which holds the facet) comes within the
    distance of the nearest node of the surface (a point of it, so an upper bound of the distance) plus ``tolerance``.
    ``x`` [s, D], ``y`` [m, n, D]: the facet indices [s, k] (sorted, padded with their first), their mask [s, k]."""
    centre = y.mean(axis=1)
    radius = _BULGE[ref.name] * np.linalg.norm(y - centre[:, None], axis=-1).max(axis=1)
    reach = cKDTree(y.reshape(-1, y.shape[-1])).query(x)[0] + tolerance
    found = cKDTree(centre).query_ball_point(x, reach + radius.max())
    lists = [np.sort([f for f in near if np.linalg.norm(x[i] - centre[f]) <= reach[i] + radius[f]]).astype(np.int64)
             for i, near in enumerate(found)]
    width = 1 << int(np.ceil(np.log2(max(len(c) for c in lists))))            # a power of two: few shapes
    index = np.stack([np.pad(c, (0, width - len(c)), mode="edge") for c in lists])
    mask = np.arange(width)[None] < np.array([len(c) for c in lists])[:, None]
    return index, mask


def _normals(tangents, unit: bool = True):
    """The unit normals [..., D] of the tangents [..., k, D] of a facet: the tangent turned clockwise for a segment in
    plane (k = 1, D = 2), t_xi x t_eta for a facet in space (k = 2, D = 3): outward of the cell of a facet of
    `Mesh.boundary`; with ``unit`` False, not normalized (their norm is the length or area element). NumPy or JAX
    arrays, by the module of ``tangents``."""
    xp = np if isinstance(tangents, np.ndarray) else jnp
    if tangents.shape[-2] == 1:
        t = tangents[..., 0, :]
        normal = xp.stack([t[..., 1], -t[..., 0]], -1)
    else:
        normal = xp.cross(tangents[..., 0, :], tangents[..., 1, :])
    return normal / xp.linalg.norm(normal, axis=-1)[..., None] if unit else normal


def _closest(ref, x, y, tolerance: float):
    """Closest points of the master facets ``y`` [m, n, D] to the points ``x`` [s, D]: on the candidate facets of
    each point (`_candidates`), by `_projections` on the CPU, `_CHUNK` points at a time; then on the host. Returns the
    candidates [s, k] and their mask, and on them the parent coordinates [s, k, dim], whether the point is beyond the
    facet, the point, the outward normal, and the shape functions [s, k, n] and their derivatives [s, k, n, dim] at
    the parent coordinates. Where a facet collapses at the parent coordinates (its length or area element below
    `_COLLAPSED` times that of its centre: a corner where two nodes coincide, a hex8 face written with a repeated
    node), the derivatives and the normal are those of the centre of the facet (its normal elsewhere is not
    defined)."""
    index, mask = _candidates(ref, x, y, tolerance)
    pieces = []
    with jax.default_device(_devices.cpu()):        # without the CPU platform, the default device
        for start in range(0, x.shape[0], _CHUNK):
            rows = np.minimum(np.arange(start, start + _CHUNK), x.shape[0] - 1)     # the last chunk padded
            pieces.append([np.asarray(a) for a in _projections(ref, y[index[rows]], x[rows])])
    xi, outside = (np.concatenate(part)[:x.shape[0]] for part in zip(*pieces))
    shape = xi.shape[:2] + (ref.n_nodes,)
    N = ref.shape_functions(xi.reshape(-1, ref.dim)).reshape(shape)
    dN = ref.shape_gradients(xi.reshape(-1, ref.dim)).reshape(shape + (ref.dim,))
    middle = ref.nodes[:ref.dim + 1].mean(axis=0) if _simplex(ref) else np.zeros(ref.dim)    # of the parent domain
    centre = ref.shape_gradients(middle[None])[0]                                          # [n, dim]
    element = np.linalg.norm(_normals(np.einsum("skad,skai->skdi", dN, y[index]), unit=False), axis=-1)
    reference = np.linalg.norm(_normals(np.einsum("ad,skai->skdi", centre, y[index]), unit=False), axis=-1)
    dN = np.where((element <= _COLLAPSED * reference)[..., None, None], centre, dN)
    point = np.einsum("ska,skai->ski", N, y[index])
    normal = _normals(np.einsum("skad,skai->skdi", dN, y[index]))
    return index, mask, xi, outside, point, normal, N, dN


def _free_boundary(ref, facets: np.ndarray, nodes: np.ndarray, tolerance: float) -> tuple:
    """The free boundary of a surface of facets [f, n] of type ``ref``: the edges of one facet only (their corners) on
    a surface in space, the ends of one segment only on a line of segments (each a segment [a, a] of no length), as
    their nodes [e, 2], their outward directions [e, D] (in the plane of their facet, out of it across the edge; along
    the segment, out of its end) and their places [e, 2] (the facet, and the edge i from corner i to corner i + 1, or
    the end j of the segment). The nodes within ``tolerance`` of each other are one (``nodes`` [n_nodes,
    D]: two parts whose nodes coincide without being merged meet on no free edge), and an edge of no length (a facet
    with a repeated corner) is none."""
    one = _coincident(facets, nodes, tolerance)
    if ref.dim == 1:                                                      # the ends of a segment come first
        ends = one[facets[:, :2]]
        vertex, count = np.unique(ends, return_counts=True)
        f, j = np.nonzero(np.isin(ends, vertex[count == 1]))
        out = nodes[facets[f, j]] - nodes[facets[f, 1 - j]]
        return (np.repeat(facets[f, j][:, None], 2, axis=1), out / np.linalg.norm(out, axis=1)[:, None],
                np.stack([f, j], axis=1))
    k = 3 if _simplex(ref) else 4                                         # the corners come first
    a, b = facets[:, :k], np.roll(facets[:, :k], -1, axis=1)              # [f, k]: the edges of each facet
    key = np.sort(np.stack([one[a], one[b]], axis=-1), axis=-1).reshape(-1, 2)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    free = (count[inverse.ravel()] == 1) & (key[:, 0] != key[:, 1])
    f, i = np.divmod(np.flatnonzero(free), k)
    x = nodes[facets[:, :k]]
    normal = np.cross(x, np.roll(x, -1, axis=1)).sum(axis=1)             # the vector area of each facet
    out = np.cross(nodes[b[f, i]] - nodes[a[f, i]], normal[f])
    out = out * np.where(np.sum((x[f].mean(axis=1) - nodes[a[f, i]]) * out, axis=1) > 0.0, -1.0, 1.0)[:, None]
    return np.stack([a[f, i], b[f, i]], axis=1), out / np.linalg.norm(out, axis=1)[:, None], np.stack([f, i], axis=1)


def _coincident(facets: np.ndarray, nodes: np.ndarray, tolerance: float) -> np.ndarray:
    """[n_nodes]: for each node of the facets [f, n], the first of the nodes within ``tolerance`` of it (through a
    chain of them), so that nodes that coincide without being merged count as one; the others themselves."""
    used = np.unique(facets)
    pairs = cKDTree(nodes[used]).query_pairs(tolerance, output_type="ndarray")
    _, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                               shape=(used.size, used.size)), directed=False)
    first = np.full(label.max() + 1, used.size)
    np.minimum.at(first, label, np.arange(used.size))
    one = np.arange(nodes.shape[0])
    one[used] = used[first[label]]                                        # the first of the coincident nodes
    return one


def _constraint_corners(ref) -> np.ndarray:
    """[c, 2]: the corners of the facet type ``ref`` (indices of its nodes) at the ends of the edge of each constraint
    of its parent domain, in the order of `elements.contact.projection` (``_domain``: the edge from its vertex c to
    the next one, counter-clockwise; on a segment the constraint at its vertex c, the end (a, a))."""
    domain = law._domain(ref)
    corner = [int(np.flatnonzero(np.all(np.abs(ref.nodes - v) < 1e-12, axis=1))[0]) for v in domain.vertices]
    if ref.dim == 1:
        return np.array([[a, a] for a in corner])
    return np.array([[corner[c], corner[(c + 1) % len(corner)]] for c in range(len(corner))])


def _surface_edges(ref, facets: np.ndarray, nodes: np.ndarray, tolerance: float) -> tuple:
    """The edges of a master surface of facets [m, n] of type ``ref`` for large sliding: [m, c] the id of the edge of
    each constraint of their parent domain (`_constraint_corners`; on a line of segments the end, a node), one id per
    edge of the surface, nodes within ``tolerance`` of each other counted as one (`_coincident`); and [m, c] whether
    it is free (of one facet only; an edge of no length, a facet with a repeated corner, is none)."""
    one = _coincident(facets, nodes, tolerance)
    corners = _constraint_corners(ref)
    a, b = one[facets[:, corners[:, 0]]], one[facets[:, corners[:, 1]]]          # [m, c]
    key = np.sort(np.stack([a, b], axis=-1), axis=-1).reshape(-1, 2)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    ids = inverse.reshape(a.shape)
    return ids.astype(np.int32), (count[ids] == 1) & ((a != b) | (ref.dim == 1))


def _neighbours(facets: np.ndarray, nodes: np.ndarray, edges: np.ndarray, tolerance: float) -> tuple:
    """For large sliding, on a master surface of facets [m, n]: around [m, n, K], for each node of each facet the
    facet nodes at the same node (flat indices f n + a, itself included, -1 after them; nodes within
    ``tolerance`` count as one, `_coincident`); across [m, c], the facet across the edge of each constraint (the ids
    ``edges`` of `_surface_edges`), -1 where it is free (a third facet on an edge is not seen)."""
    m, n = facets.shape
    key = _coincident(facets, nodes, tolerance)[facets].ravel()
    order = np.argsort(key, kind="stable")
    start = np.searchsorted(key[order], key, side="left")
    count = np.searchsorted(key[order], key, side="right") - start
    around = np.full((m * n, int(count.max())), -1, dtype=np.int32)
    for k in range(around.shape[1]):
        has = k < count
        around[has, k] = order[start[has] + k]
    flat, owner = edges.ravel(), np.repeat(np.arange(m), edges.shape[1])
    order = np.argsort(flat, kind="stable")
    start = np.searchsorted(flat[order], flat, side="left")
    count = np.searchsorted(flat[order], flat, side="right") - start
    first, second = owner[order[start]], owner[order[np.minimum(start + 1, flat.size - 1)]]
    across = np.where(count >= 2, np.where(first == owner, second, first), -1).reshape(edges.shape)
    return around.reshape(m, n, -1), across.astype(np.int32)


def _search(name: str, k: int, tolerance: float, points, surface) -> np.ndarray:
    """The search of large sliding, on the host and without gradient: for each point [P, D] (the slave nodes or points
    at the displacements of the start of an increment), the master facets (nodes [m, n, D] at the same displacements,
    of the type named ``name``) whose centre (that of their nodes) lies within the distance of the nearest node of
    the surface plus twice the largest circumradius of the facets R (`_BULGE` times the largest distance of the nodes
    of a facet to its centre) plus ``tolerance``: every facet that may hold the closest point (within the distance
    plus R), and those that the point reaches as it slides by R in the increment (a facet whose centre lies at R from
    a node, a diagonal neighbour on a grid of squares, is not left to the round-off); the ``k`` of them whose centres
    are the nearest (``scipy.spatial.cKDTree``), [P, k] int32, the nearest repeated where there are fewer."""
    points, surface = np.asarray(points), np.asarray(surface)
    centre = surface.mean(axis=1)
    radius = _BULGE[name] * np.linalg.norm(surface - centre[:, None], axis=-1).max()
    reach = cKDTree(surface.reshape(-1, surface.shape[-1])).query(points)[0] + 2.0 * radius + tolerance
    count = min(k, centre.shape[0])
    distance, index = cKDTree(centre).query(points, k=count)
    distance, index = distance.reshape(points.shape[0], count), index.reshape(points.shape[0], count)
    index = np.where(distance <= reach[:, None], index, index[:, :1])            # the nearest is always within
    return np.pad(index, ((0, 0), (0, k - count)), mode="edge").astype(np.int32)


def _simplex(ref) -> bool:
    """Whether the facet type ``ref`` is a triangle (tri3, tri6), not a quadrilateral."""
    return ref.family in (_reference.simplex_linear, _reference.simplex_quadratic)


def _positive_basis(ref):
    """The matrix T [n, n] of the positive basis N^ = T N of a quadratic facet of a solid (tri6, quad8), None for the
    other facet types (whose integrals of N are positive): N^_i = N_i + alpha (N_m + N_m') at a corner i, m and m'
    the middle nodes of its two edges, and N^_m = (1 - 2 alpha) N_m at a middle node, alpha = `_SHARE` of the facet
    type. Its columns sum to 1 (N^ is a partition of unity); with these alpha, N^ >= 0 over the parent domain (on a
    tri6, N^ is the quadratic Bernstein basis lambda_i^2, 2 lambda_i lambda_j)."""
    alpha = _SHARE.get(ref.name)
    if alpha is None:
        return None
    k = 3 if _simplex(ref) else 4                                            # the corners come first
    corners = ref.nodes[:k]
    T = np.eye(ref.n_nodes)
    for m in range(k, ref.n_nodes):
        ends = [(i, j) for i in range(k) for j in range(i + 1, k)
                if np.allclose(0.5 * (corners[i] + corners[j]), ref.nodes[m])]
        T[list(ends[0]), m] = alpha
        T[m, m] = 1.0 - 2.0 * alpha
    return T


def _basis(ref):
    """The functions [q, n] of the pairs at the points of the rule of ``ref``: the positive basis N^ of a quadratic
    facet of a solid (`_positive_basis`), N itself on a linear one (its integrals are positive)."""
    T = _positive_basis(ref)
    return ref.N if T is None else ref.N @ T.T


def _points_rule(ref, deformable: bool):
    """The reference ``ref`` of a slave facet of a solid with the rule of its paired points: against a deformable
    master, a denser rule (`_DENSE`: 6 x 6 Gauss points on a quad8 or a quad4, the 7 points of the tri6 on each of the
    4 triangles of its middle subdivision, the 3 points of the tri3 on each of the 9 of its subdivision in thirds: 36,
    28 and 27 points), whose points sample the master across its facets (the weighted gap integrates a field that has
    a kink at each edge of the master); against a rigid one, the rule of the facet (9 and 7 points)."""
    if not deformable:
        return ref
    if not _simplex(ref):
        points, weights = _reference.gauss_legendre(_DENSE[ref.name], 2)
        return dataclasses.replace(ref, points=points, weights=weights)
    n = _DENSE[ref.name]
    corners = []                                          # the triangles of the subdivision, n^2
    for i in range(n):
        for j in range(n - i):
            corners.append([(i, j), (i + 1, j), (i, j + 1)])
            if i + j < n - 1:
                corners.append([(i + 1, j + 1), (i, j + 1), (i + 1, j)])
    corners = np.array(corners, dtype=float) / n                                 # [n^2, 3, 2]
    lam = np.concatenate([1.0 - ref.points.sum(axis=1, keepdims=True), ref.points], axis=1)   # [q, 3]
    points = np.einsum("qv,tvd->tqd", lam, corners).reshape(-1, 2)
    return dataclasses.replace(ref, points=points, weights=np.tile(ref.weights, n * n) / (n * n))


def _transposed(ref, facets: np.ndarray, pair: np.ndarray, paired: np.ndarray) -> tuple:
    """The entries (rows, columns, weights) of T^T between the pairs, T the matrix of the positive basis
    (`_positive_basis`) of the slave facets [f, n] of type ``ref``, ``pair`` [f, n] the pair of each of their nodes
    where ``paired`` [f, n]: the value of sum_b c_b N^_b at the node of pair a is the sum of weights c_columns over the
    entries of row a (`_field`); a node without pair is no row, and no column."""
    T = _positive_basis(ref)
    i, j = np.nonzero(T)                                                       # T[i, j]: N^_i holds N_j
    rows, columns = pair[:, j].ravel(), pair[:, i].ravel()
    weights = np.broadcast_to(T[i, j], pair.shape[:1] + i.shape).ravel()
    keep = (paired[:, j] & paired[:, i]).ravel()
    entries = np.unique(np.stack([rows[keep], columns[keep]], axis=1), axis=0, return_index=True)[1]
    chosen = np.flatnonzero(keep)[entries]
    return rows[chosen], columns[chosen], weights[chosen]


def _parent_edges(ref) -> tuple:
    """The edges of the parent domain of a facet of a solid, in the order of `_free_boundary` (edge i from corner i to
    corner i + 1): their directions [e, 2] (from corner to corner), outward unit normals [e, 2] and offsets [e] (the
    parent point xi lies on edge i when ``normals[i] . xi`` equals ``offsets[i]``, inside the domain below)."""
    k = 3 if _simplex(ref) else 4
    corners = ref.nodes[:k]
    along = np.roll(corners, -1, axis=0) - corners                          # counter-clockwise
    normals = np.stack([along[:, 1], -along[:, 0]], axis=1)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    return along, normals, np.sum(normals * corners, axis=1)


def _beyond_curved(ref, x, y, xi, point, dN, near, free, tolerance: float) -> np.ndarray:
    """[s] bool: the nodes ``x`` [s, D] beyond a free edge of a master surface of quadratic facets of type ``ref``
    (tri6, quad8, their edges curved): their closest point on one of their nearest facets (``near`` [s, k], among the
    candidates of nodes ``y`` [s, k, n, D], parent coordinates ``xi`` [s, k, 2], points ``point`` [s, k, D] and
    derivatives of the shape functions ``dN`` [s, k, n, 2] there) lies on a free edge of that facet (``free``
    [s, k, e], read in the parent coordinates, within `elements.contact.XI_TOLERANCE`), and the node leaves the
    surface across it by more than ``tolerance``: (x - point) . o, o the unit direction in the tangent plane of the
    facet at the point, normal to the edge, outward (the side of the outward normal of the parent edge)."""
    along, normals, offsets = _parent_edges(ref)
    on = offsets - xi @ normals.T <= law.XI_TOLERANCE                         # [s, k, e]
    T = np.einsum("skad,skai->skid", dN, y)                                    # [s, k, D, 2]: the tangents
    tangent = np.einsum("skid,ed->skei", T, along)                             # [s, k, e, D]: along the edge
    outward = np.einsum("skid,ed->skei", T, normals)                           # the parent outward normal
    out = np.cross(tangent, np.cross(T[..., 0], T[..., 1])[:, :, None])        # in the tangent plane
    out = out * np.where(np.sum(out * outward, -1) < 0.0, -1.0, 1.0)[..., None]
    out = out / np.maximum(np.linalg.norm(out, axis=-1), np.finfo(float).tiny)[..., None]
    leaving = np.einsum("ski,skei->ske", x[:, None] - point, out) > tolerance
    return np.any(near[..., None] & free & on & leaving, axis=(1, 2))


def _beyond(x: np.ndarray, points: np.ndarray, a: np.ndarray, b: np.ndarray, out: np.ndarray,
            tolerance: float) -> np.ndarray:
    """[s] bool: the nodes ``x`` [s, D] beyond a free edge of the master: their closest points ``points`` [s, D]
    within ``tolerance`` of an edge from ``a`` [e, D] to ``b`` [e, D] (of no length: a point) whose outward direction
    ``out`` [e, D] they leave by more than ``tolerance`` ((x - point) . out); by chunks of nodes (at most `_PRODUCT`
    node-edge distances at once)."""
    found = np.zeros(points.shape[0], dtype=bool)
    if a.shape[0] == 0:
        return found
    edge = b - a                                                                  # [e, D]
    length = np.maximum(np.sum(edge * edge, axis=1), np.finfo(float).tiny)
    rows = max(1, _PRODUCT // a.shape[0])
    for start in range(0, points.shape[0], rows):
        chunk = points[start:start + rows, None]
        t = np.clip(np.einsum("sei,ei->se", chunk - a, edge) / length, 0.0, 1.0)
        on = np.linalg.norm(chunk - (a + t[..., None] * edge), axis=-1) <= tolerance
        leaving = (x[start:start + rows] - points[start:start + rows]) @ out.T > tolerance
        found[start:start + rows] = np.any(on & leaving, axis=1)
    return found


def _check_sizes(label: str, which: str, facets: np.ndarray, nodes: np.ndarray, tolerance: float, ref) -> None:
    """Raise when facets [f, n] of type ``ref`` of the ``which`` surface have no size (their nodes within
    ``tolerance``), or, for a facet of a solid cell, no area (its corners on a line: the norm of the vector area of
    their polygon at most ``tolerance`` times its size)."""
    x = nodes[facets]
    size = np.linalg.norm(x - x.mean(axis=1, keepdims=True), axis=-1).max(axis=1)
    flat = np.flatnonzero(size <= tolerance)
    if flat.size:
        raise ValueError(f"{label}: {flat.size} {which} facets have no size (their nodes coincide), e.g. the facets of "
                         f"nodes {facets[flat[:3]].tolist()}: merge the coincident nodes of the mesh")
    if ref.dim == 2:
        corners = x[:, :3 if _simplex(ref) else 4]
        area = 0.5 * np.linalg.norm(np.cross(corners, np.roll(corners, -1, axis=1)).sum(axis=1), axis=-1)
        flat = np.flatnonzero(area <= tolerance * size)
        if flat.size:
            raise ValueError(f"{label}: {flat.size} {which} facets have no area (their corners on a line), e.g. the "
                             f"facets of nodes {facets[flat[:3]].tolist()}: a cell of the mesh is flat")


def _declared(declaration, rigid, cells: dict, nodes: np.ndarray, scale: float, reference) -> _Pairs:
    """The pairs of the contact ``declaration`` of a ``Setup`` (its slave and master facets, rows (cell, side); its
    values, ``"gap"`` among them when given), with ``rigid`` the declaration of its rigid master (None: a region of
    facets); ``cells`` {type: connectivity}, on the initial coordinates ``nodes`` [n_nodes, d] (host, once);
    ``reference(cell_type)`` the reference element of a facet type (one instance per type for every build)."""
    label = f"contact {declaration.name!r}"
    surface_ = _facet_surface(cells, declaration.found["slave"], label, "slave")
    turn = None
    if rigid is not None:                                                                    # checked by Setup.rigid
        shape, given = rigid.given["shape"], rigid.values
        if "angle" in given:
            axis = given.get("rotation_axis")
            turn = _Turn(f"{rigid.name}.angle", None if axis is None else f"{rigid.name}.rotation_axis",
                         _rodrigues(given["angle"], axis))
        master = (shape, _turned(shape, (given["point"], *(given[k] for k in SHAPES[shape])),
                                 None if turn is None else turn.declared))
    else:
        master = _facet_surface(cells, declaration.found["master"], label, "master")
    name, values = declaration.name, declaration.values
    drive = f"{name}.drive" if "drive" in values else \
        _Rotation(f"{name}.omega", f"{name}.axis" if "axis" in values else None, f"{name}.centre") \
        if "omega" in values else None
    return _paired(label, surface_, master, nodes, scale, name, None if rigid is None else rigid.name, "gap" in values,
                   reference, friction="friction" in values, sliding=declaration.given.get("sliding", "small"),
                   method=declaration.given.get("method", "penalty"), drive=drive, turn=turn)


def _facet_surface(cells: dict, rows: np.ndarray, label: str, which: str) -> tuple:
    """(type, nodes [f, n], cells [f]) of the facets ``rows`` (cell, side), in their order: one facet type."""
    blocks = _facet_blocks(cells, rows)
    if len(blocks) > 1:
        raise ValueError(f"{label}: the {which} surface mixes facet types {[kind for kind, _, _ in blocks]}")
    kind, facets, index = blocks[0]
    return kind, facets, rows[index, 0]


class _Nearest(NamedTuple):
    """The closest points of a surface of facets to points [s] (`_nearest_points`): per point the ``facet`` (its
    position in the surface), the parent coordinates ``xi`` [s, dim] there, the shape functions ``N`` [s, n] and their
    derivatives ``dN`` [s, n, dim], the closest ``point`` [s, D], the outward unit ``normal`` [s, D] of the facet,
    ``gap`` (x - point) . normal, ``distance`` |x - point| and ``kept`` (bool: not beyond a free edge of the
    surface); ``candidates`` [s, k] the facets looked at and ``near`` [s, k] those at that distance (the facets of an
    edge or a corner on which the closest point lies)."""

    facet: np.ndarray
    xi: np.ndarray
    N: np.ndarray
    dN: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    gap: np.ndarray
    distance: np.ndarray
    kept: np.ndarray
    candidates: np.ndarray
    near: np.ndarray


def _nearest_points(label: str, x: np.ndarray, ref, facets: np.ndarray, nodes: np.ndarray, scale: float) -> _Nearest:
    """The closest point of the master surface of ``facets`` [m, n] (nodes ``nodes`` [n_nodes, D]) of type ``ref`` to
    each point ``x`` [s, D], on the host, once: the one projection of the library on a surface, for the pairs of a
    contact (`_paired`) and the nodes of a bond (`model._bond`). Among the nearest facets, one that the point
    projects inside, then the most facing one; a point outside all of them is kept unless it is beyond the master: it
    leaves a free edge on which its closest point lies. ``label`` starts the message of a facet without size or area;
    ``scale`` is the size of the mesh (`GAP_TOLERANCE`)."""
    tolerance = GAP_TOLERANCE * scale
    _check_sizes(label, "master", facets, nodes, tolerance, ref)
    index, mask, xi_all, outside, point, normal, N_all, dN_all = _closest(ref, x, nodes[facets], tolerance)
    distance = np.where(mask, np.linalg.norm(x[:, None] - point, axis=-1), np.inf)     # [s, k] candidates
    facing = np.sum((x[:, None] - point) * normal, -1)                         # the gap to each facet
    near = mask & (distance <= distance.min(axis=1, keepdims=True) + tolerance)
    inside = ~outside
    # among the nearest facets: one the node projects inside, then the most facing one
    key = np.where(near, np.where(inside, 4.0 * scale + 1.0, 0.0) + facing, -np.inf)
    choice = np.argmax(key, axis=1)
    rows = np.arange(x.shape[0])
    # outside every nearest facet: beyond the master when it leaves a free edge on which the closest point lies
    kept = inside[rows, choice]
    edges, out, place = _free_boundary(ref, facets, nodes, tolerance)
    beyond = np.flatnonzero(~kept)
    if _positive_basis(ref) is None:                    # straight edges: on the segment between their corners
        kept[beyond] = ~_beyond(x[beyond], point[beyond, choice[beyond]], nodes[edges[:, 0]],
                                nodes[edges[:, 1]], out, tolerance)
    else:                                               # curved edges: in the parent coordinates of the facets
        free = np.zeros((facets.shape[0], 3 if _simplex(ref) else 4), dtype=bool)
        free[place[:, 0], place[:, 1]] = True
        at = index[beyond]
        kept[beyond] = ~_beyond_curved(ref, x[beyond], nodes[facets[at]], xi_all[beyond], point[beyond],
                                       dN_all[beyond], near[beyond], free[at], tolerance)
    return _Nearest(index[rows, choice], xi_all[rows, choice], N_all[rows, choice], dN_all[rows, choice],
                    point[rows, choice], normal[rows, choice], facing[rows, choice], distance[rows, choice], kept,
                    index, near)


def _paired(label: str, surface_: tuple, master: tuple, nodes: np.ndarray, scale: float, contact: str,
            rigid, given: bool, reference, *, friction: bool = False, sliding: str = "small",
            method: str = "penalty", drive=None, turn=None) -> _Pairs:
    """The pairs of the nodes of the slave ``surface_`` (type, facets, cells) against ``master``: the rigid (shape,
    its declared values, turned by its declared angle) named ``rigid`` (its `_Turn` ``turn``, kept in the pairs), or a
    surface (type, facets, cells; rigid None), on the initial coordinates
    ``nodes`` [n_nodes, d], for the contact named ``contact``; ``given``: the contact has a given gap (no refusal of
    initial penetrations); ``friction``: it has Coulomb's friction (its value ``"<contact>.friction"``). The slave
    nodes are paired, or on a surface of a solid that is quadratic, or whose master is, the quadrature points of the
    slave facets (`_Pairs.points`; a pair for every node of a facet that has a paired point). With ``sliding``
    ``"large"`` (a deformable master), every slave node, or point, is a pair, its closest point in the declared
    configuration its initial gap (those beyond a free edge of the master included: they may slide onto it); the
    initial penetrations are refused where the closest point faces the master, as in small sliding. ``method``: that of
    the contact (`METHODS`), kept in the pairs; ``drive``: its drive, kept in the pairs (`_Pairs`: the key of its
    value ``"<contact>.drive"``, a `_Rotation`, or None)."""
    kind, facets, facet_cells = surface_
    ref = reference(kind)
    held = np.unique(facets)
    quadratic = rigid is None and _positive_basis(reference(master[0])) is not None
    integrated = ref.dim == 2 and (_positive_basis(ref) is not None or quadratic)
    if integrated:
        ref = _points_rule(ref, rigid is None)
    # the paired points: the slave nodes, or the quadrature points of the slave facets
    x = np.einsum("qa,fai->fqi", ref.N, nodes[facets]).reshape(-1, nodes.shape[1]) if integrated else nodes[held]
    tolerance = GAP_TOLERANCE * scale
    _check_sizes(label, "slave", facets, nodes, tolerance, ref)
    xi = shape = declared = m_kind = None
    if rigid is not None:
        shape, declared = master
        gap = _rigid(shape, x, declared)[0]
        if integrated:
            cell = np.repeat(facet_cells, ref.n_points)                    # the slave facet of each point
        else:
            holder = np.full(nodes.shape[0], -1)
            first = np.unique(facets.ravel(), return_index=True)[1]     # the first slave facet holding each node
            holder[held] = facet_cells[first // facets.shape[1]]
            cell = holder[held]
        master = N = dN = None
        kept = np.ones(x.shape[0], dtype=bool)
        reach = np.abs(gap)                                  # the distance to the plane, the sphere or the cylinder
    else:
        m_kind, m_facets, m_cells = master
        m_ref = reference(m_kind)
        found = _nearest_points(label, x, m_ref, m_facets, nodes, scale)
        gap, reach, kept = found.gap, found.distance, found.kept
        master, cell = m_facets[found.facet], m_cells[found.facet]
        xi, N, dN = found.xi, found.N, found.dN
    facing_master = kept.copy()                              # the points whose closest point faces the master
    if sliding == "large":
        kept[:] = True                                       # every point: it may slide onto the master
        reach = np.where(facing_master, reach, np.nan)       # beyond the master: no distance to it in the summary
    bad = np.flatnonzero(facing_master & (gap < -tolerance))
    if bad.size and not given:
        where = (f"points of the slave facets have entered the master initially (gap down to {gap[bad].min():.3g}), "
                 f"e.g. on the facets of nodes {facets[np.unique(bad // ref.n_points)[:3]].tolist()}" if integrated else
                 f"slave nodes have entered the master initially (gap down to {gap[bad].min():.3g}), e.g. nodes "
                 f"{held[bad][:5].tolist()}")
        raise ValueError(f"{label}: {bad.size} {where}: the bodies must not overlap at the start (the normal of a "
                         "rigid plane points towards the slave, the slave is outside a rigid sphere or cylinder), "
                         "or give the initial gap (gap=, 0 for surfaces that touch, negative for an interference)")
    if not kept.any():
        raise ValueError(f"{label}: no slave node projects on the master surface (small sliding: the pairs "
                         "are found on the initial coordinates" + ("; on these facets, no point of the slave facets)"
                                                                     if integrated else ")"))
    points = np.stack(np.divmod(np.flatnonzero(kept), ref.n_points), axis=1) if integrated else None
    slave = np.unique(facets[points[:, 0]]) if integrated else held[kept]
    removed = np.setdiff1d(held, slave)
    cell, reach = cell[kept], reach[kept]
    if master is not None:
        master, xi, N, dN = master[kept], xi[kept], N[kept], dN[kept]
    slot = np.full(nodes.shape[0], slave.size)
    slot[slave] = np.arange(slave.size)
    large = {}
    if sliding == "large":
        edges, free = _surface_edges(m_ref, m_facets, nodes, tolerance)
        around, across = _neighbours(m_facets, nodes, edges, tolerance)
        large = dict(sliding=sliding, surface=m_facets, surface_ref=m_ref, edges=edges, free=free,
                     tolerance=tolerance, around=around, across=across)
    return _Pairs(slave=slave, rigid=rigid, shape=shape, declared=declared, master=master, xi=xi, N=N, dN=dN,
                  cell=cell, facets=facets, facet_cells=facet_cells,
                  slot=slot[facets] if points is None else slot[facets[points[:, 0]]], segment_ref=ref,
                  penalty=f"{contact}.penalty", gap=f"{contact}.gap" if given else None, removed=removed,
                  contact=contact, points=points, friction=f"{contact}.friction" if friction else None, method=method,
                  drive=drive, master_type=m_kind, reach=reach, turn=turn, **large)


def _rigid_body_modes(x: np.ndarray, hypothesis) -> tuple:
    """The rigid-body modes [m, d] of a body of nodes ``x`` [m, d] (centred), the rotations scaled by its size, and
    their names: translations x, y and the rotation in plane; the translation along the axis y in axisymmetry;
    translations x, y, z and rotations about x, y, z in 3D."""
    size = max(float(np.abs(x).max()), 1e-300)
    ones, zeros = np.ones(x.shape[0]), np.zeros(x.shape[0])
    if hypothesis == "axisymmetric":
        return [np.stack([zeros, ones], 1)], "the translation along the axis"
    if x.shape[1] == 2:
        return [np.stack([ones, zeros], 1), np.stack([zeros, ones], 1),
                np.stack([-x[:, 1], x[:, 0]], 1) / size], "translations x, y and rotation"
    translations = list(np.eye(3)[:, None, :] * ones[:, None])
    rotations = [np.cross(axis, x) / size for axis in np.eye(3)]            # about x, y, z
    return translations + rotations, "translations x, y, z and rotations about x, y, z"


def _unheld(nodes: np.ndarray, connectivities, held: np.ndarray, hypothesis, relations=None,
            turning=None, alone=None) -> str | None:
    """The message of the first body (cells connected by their nodes) left free by its supports, None when
    they hold every body: ``nodes`` [n_nodes, d], ``held`` [n_nodes, d] the dofs they prescribe (with those of the
    springs to the ground: the build adds them). Its rigid-body modes
    (`_rigid_body_modes`: three in plane, one in axisymmetry, six in 3D) must all move a prescribed dof (the rank of
    their values there). The build keeps it (`Structure.topology.unheld`) and `analysis.static_analysis` raises it:
    the contact does not hold a body, a static equilibrium needs K invertible on the free dofs; a transient analysis
    takes a free body (its mass holds it). With linear relations (``relations``: C [m, n_dofs], `Setup.constraint`;
    ``held`` then also the dofs of the nodes of no cell that no equation names) the bodies stay those of the cells, a
    node of no cell that an equation names is one more, its translations its modes, and the bodies that equations
    link are checked together: the modes of each one, zero elsewhere, must all move a prescribed dof or break an
    equation (the rank of [their values on the prescribed dofs; C times them] their count). A body tied by one
    equation to a held one is not held.

    With rotations (``held`` [n_nodes, 6] and C on 6 dofs per node, `assembly.dofs`) the modes have 6 columns:
    ``turning`` bool [n_nodes] the nodes whose rotations are those of their body (a beam), ``alone`` bool [n_nodes]
    those that have their own three rotations as modes (the reference node of a connection, of no cell or of a solid).
    The rotations of the others (the nodes of rotational springs) are not looked at: the factorization says."""
    d, width = nodes.shape[1], held.shape[1]

    def modes_of(body: np.ndarray) -> tuple:
        """The rigid-body modes of the nodes ``body`` [m, width] each, and their names."""
        x = nodes[body] - nodes[body].mean(axis=0)
        modes, names = _rigid_body_modes(x, hypothesis)
        if width == d:
            return modes, names
        size = max(float(np.abs(x).max()), 1e-300)                      # that of `_rigid_body_modes`
        turns = np.concatenate([np.zeros((3, 3)), np.eye(3) / size])    # the rotations of each of the 6 modes
        return [np.concatenate([m, turning[body][:, None] * t], axis=1) for m, t in zip(modes, turns)], names

    used = np.unique(np.concatenate([conn.ravel() for conn in connectivities]))
    rows = np.concatenate([np.repeat(conn[:, :1], conn.shape[1], axis=1).ravel() for conn in connectivities])
    cols = np.concatenate([conn.ravel() for conn in connectivities])
    n = nodes.shape[0]
    _, label = connected_components(coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)), directed=False)
    if relations is None:
        for body in np.unique(label[used]):
            members = used[label[used] == body]
            modes, names = modes_of(members)
            moved = np.stack([m[held[members]] for m in modes], axis=1)          # [prescribed dofs, modes]
            rank = np.linalg.matrix_rank(moved, tol=1e-8) if moved.size else 0
            if rank < len(modes):
                return _unheld_message(f"a body of {members.size} nodes (e.g. {members[:5].tolist()}) is not held by "
                                       f"its displacements: {len(modes) - rank} of its rigid-body modes ({names}) are "
                                       "free")
        return None
    C = relations.tocoo()
    first = np.full(C.shape[0], -1, dtype=np.int64)
    first[C.row[::-1]] = C.col[::-1] // width                                 # a node of each equation
    named = np.unique(C.col // width)
    members_all = np.union1d(used, named)                       # with the nodes of no cell that an equation names
    _, group = connected_components(coo_matrix((np.ones(rows.size + C.row.size),
                                                (np.concatenate([rows, first[C.row]]),
                                                 np.concatenate([cols, C.col // width]))), shape=(n, n)),
                                    directed=False)
    C = relations.tocsc()
    flat = held.reshape(-1)
    for g in np.unique(group[members_all]):
        members = members_all[group[members_all] == g]
        bodies = [members[label[members] == b] for b in np.unique(label[members])]
        blocks, names = [], "translations"                     # [m_b, d, modes of b] each
        for body in bodies:
            if body.size == 1 and not np.isin(body, used).any():                # a node of no cell: its translations
                blocks.append(np.eye(width)[None, :, :d])
            else:
                modes, names = modes_of(body)
                blocks.append(np.stack(modes, axis=-1))
        own = members[alone[members]] if alone is not None else members[:0]
        count = sum(b.shape[-1] for b in blocks) + 3 * own.size
        order = np.concatenate(bodies)
        whole = np.zeros((order.size, width, count))
        start, at = 0, 0
        for body, b in zip(bodies, blocks):
            whole[at:at + body.size, :, start:start + b.shape[-1]] = b
            start, at = start + b.shape[-1], at + body.size
        size = max(float(np.ptp(nodes[order], axis=0).max()), 1e-300)
        for k, node in enumerate(own):
            whole[np.flatnonzero(order == node)[0], d:, start + 3 * k:start + 3 * k + 3] = np.eye(3) / size
        dofs = (width * order[:, None] + np.arange(width)).ravel()
        whole = whole.reshape(dofs.size, count)
        moved = np.concatenate([whole[flat[dofs]], C[:, dofs] @ whole])      # [prescribed dofs and equations, modes]
        rank = np.linalg.matrix_rank(moved, tol=1e-8) if moved.size else 0
        if rank < count:
            if len(bodies) == 1:
                what = (f"a body of {members.size} nodes (e.g. {members[:5].tolist()}) is not held by its "
                        f"displacements and its linear relations: {count - rank} of its rigid-body modes "
                        f"({names}) are free")
            else:
                what = (f"{len(bodies)} bodies of {members.size} nodes that linear relations link (e.g. "
                        f"{members[:5].tolist()}) are not held by their displacements and those relations: "
                        f"{count - rank} of their {count} rigid-body modes (each body moving alone, a node of no cell "
                        "along its axes) are free")
            return _unheld_message(what)
    return None


def _unheld_message(what: str) -> str:
    return (f"{what}. A static equilibrium needs K invertible on the free dofs, and a contact does not hold a body: "
            "declare a displacement on every body (a symmetry plane, the driven face) or a spring to the ground, "
            "or take a transient analysis (its mass holds a free body)")


# ----------------------------------------------------------------------------------------- JAX side
def _measures(ref, x_e, hypothesis):
    """(dS, ds) [n_points] of one slave facet of nodes ``x_e`` [n, d]: the measure with that of the hypothesis
    (2 pi r in axisymmetry, per unit thickness in plane) and without it (the length or area element alone)."""
    if ref.dim == 1:
        return segment.geometry(ref, x_e, hypothesis)[0], segment.geometry(ref, x_e)[0]
    dS = surface.geometry(ref, x_e)[0]
    return dS, dS


def _geometry(pairs: tuple, nodes, hypothesis) -> tuple:
    """The `_Geometry` of every contact from the node coordinates [n_nodes, d] (differentiable; a planar structure
    reads the first two columns), per unit thickness in plane; at the paired points of the slave facets where they
    have points (`_Pairs.points`), with the positive basis N^ of a quadratic facet (`_basis`) in place of N for the
    weights and the sizes."""
    nodes = jnp.asarray(nodes)
    result = []
    for p in pairs:
        ref = p.segment
        x_all = nodes[:, :ref.dim + 1]
        dS, ds = jax.vmap(lambda xe: _measures(ref, xe, hypothesis))(x_all[p.facets])     # [f, q]
        size = ds.sum(-1)                                                          # length or area [f]
        if ref.dim == 2:                       # the side of the square, or of the right isosceles triangle
            size = jnp.sqrt((2.0 if _simplex(ref) else 1.0) * size)
        if p.points is None:                                                       # the slave nodes
            x = x_all[p.slave]
            plain, shares = ds @ ref.N, dS @ ref.N                                 # integrals of N_a ds, dS > 0
            sizes = size[:, None]
        else:                                                                      # the points of the slave facets
            carriers, N_s = p.carriers
            facet, point = p.points.T
            x = jnp.einsum("Pa,Pai->Pi", N_s, x_all[carriers])
            basis = _basis(ref)[point]                                             # [P, n], N^ >= 0
            plain, shares = ds[facet, point][:, None] * basis, dS[facet, point][:, None] * basis
            sizes = size[facet][:, None]
        position = surface = None
        if p.rigid is not None:
            gap = normal = None
            position = x
        else:
            y = x_all[p.master]                                                    # [P, m, d]
            normal = _normals(jnp.einsum("pak,pai->pki", p.dN, y))
            offset = x - jnp.einsum("pa,pai->pi", p.N, y)
            gap = jnp.sum(offset * normal, -1)
            if p.sliding == "large":
                position, surface = x, x_all[p.surface]
        h = _gather(p, plain) / _gather(p, plain / sizes)
        arm = x_all[p.slave] if isinstance(p.drive, _Rotation) else None
        result.append(_Geometry(gap, normal, shares, h, position, surface, arm))
    return tuple(result)


def _gather(p: _Pairs, values):
    """The sum over the slave facets [f, n], or over the paired points [P, n], of their values per node (and trailing
    axes: [f, n, d] gives [p, d]), for each pair [p]."""
    n = p.slave.size
    rows = values.reshape((p.slot.size,) + values.shape[p.slot.ndim:])
    return jax.ops.segment_sum(rows, p.slot.ravel(), n + 1)[:n]


def _averaged(p: _Pairs, g: _Geometry, values):
    """The values [P] of the slave nodes or of the paired points of one contact (their gaps) as values of its pairs
    [p]: those of the nodes; with points (`_Pairs.points`), their mean over the points weighted by the basis of the
    pairs, sum_P N^_i(P) dS_P v_P / sum_P N^_i(P) dS_P (`_Geometry.shares`)."""
    if p.points is None:
        return values
    return _gather(p, g.shares * values[:, None]) / _gather(p, g.shares)


def _field(p: _Pairs, coefficients):
    """The values [p] at the slave node of each pair of the field sum_b c_b N^_b of its ``coefficients`` [p] (the
    pressures), on the quadratic facets of a solid: (1 - 2 alpha) c_m + alpha (c_i + c_j) at a middle node m of corners
    i and j (a corner without pair adding nothing), c_i at a corner; the coefficients themselves on the other facets
    (whose basis is N)."""
    if p.field is None:
        return coefficients
    rows, columns, weights = p.field
    padded = jnp.concatenate([coefficients, jnp.zeros((1,), coefficients.dtype)])
    return jax.ops.segment_sum(weights * padded[columns], rows, p.slave.size)


def _slave_motion(p: _Pairs, u, absolute: bool = False):
    """The displacements [P, d] of the slave nodes of the pairs, or of the paired points (interpolated by the shape
    functions of their facets), from the nodal displacements ``u`` [n_nodes, d]; with ``absolute``, by the absolute
    values of the shape functions (a bound, for `_bound`)."""
    if p.points is None:
        return u[p.slave]
    carriers, N_s = p.carriers
    return jnp.einsum("Pa,Pai->Pi", np.abs(N_s) if absolute else N_s, u[carriers])


def _rigid(shape: str, position, values):
    """The gaps [p] of the positions [p, d] to a rigid master of ``shape`` and ``values`` (point, then those of
    `SHAPES`: normal; radius; axis and radius), and its unit outward normal there [p, d]: the plane through the point,
    its normal normalized; the sphere of that centre and radius, the normal d / rho with d = position - centre; the
    infinite cylinder of that axis (normalized) through the point and of that radius, the same with d taken across
    the axis, d - (d . a) a. rho = |d| is zero at the centre or on the axis, where the gap is minus the radius and the
    normal zero. NumPy on NumPy arrays (the pairing, on the host), JAX otherwise; differentiable, also at the centre
    and on the axis."""
    xp = np if all(isinstance(a, np.ndarray) for a in (position, *values)) else jnp
    point, *others = (xp.asarray(v) for v in values)
    if shape == "plane":
        normal = others[0] / xp.linalg.norm(others[0])
        return (position - point) @ normal, xp.broadcast_to(normal, position.shape)
    d = position - point
    if shape == "cylinder":
        axis = others[0] / xp.linalg.norm(others[0])
        d = d - (d @ axis)[:, None] * axis
    square = xp.sum(d * d, -1)
    away = square > 0.0
    rho = xp.where(away, xp.sqrt(xp.where(away, square, 1.0)), 0.0)
    return rho - others[-1], xp.where(away[:, None], d / xp.where(away, rho, 1.0)[:, None], 0.0)


def _rodrigues(angle, axis=None):
    """The rotation [d, d] of ``angle`` (radians) about ``axis`` [3] (normalized; right-hand rule), or in plane (None)
    about z: Rodrigues' formula I + sin(angle) A + 2 sin(angle / 2)^2 A^2, A the matrix of a x (.), a the unit axis.
    NumPy on NumPy arrays (the pairing, on the host), JAX otherwise; smooth, also at the angle 0."""
    xp = np if isinstance(angle, np.ndarray) and (axis is None or isinstance(axis, np.ndarray)) else jnp
    sine, lost = xp.sin(angle), 2.0 * xp.sin(0.5 * angle) ** 2                              # 1 - cos(angle)
    if axis is None:
        return xp.stack([xp.stack([1.0 - lost, -sine]), xp.stack([sine, 1.0 - lost])])
    x, y, z = axis / xp.linalg.norm(axis)
    zero = xp.zeros_like(x)
    A = xp.stack([xp.stack([zero, -z, y]), xp.stack([z, zero, -x]), xp.stack([-y, x, zero])])
    return xp.eye(3) + sine * A + lost * (A @ A)


def _turned(shape: str, values: tuple, rotation) -> tuple:
    """The ``values`` of a rigid (point, then those of its ``shape``, `SHAPES`) whose directions (the normal of a plane,
    the axis of a cylinder: `_DIRECTIONS`) are turned by ``rotation`` [d, d] (None: as they are)."""
    if rotation is None:
        return values
    return (values[0], *(rotation @ v if key in _DIRECTIONS else v for key, v in zip(SHAPES[shape], values[1:])))


def _rotation(p: _Pairs, params):
    """R [d, d], the rotation of the rigid master of ``p`` by its values (its ``"<rigid>.angle"`` about its
    ``"<rigid>.rotation_axis"``, `_rodrigues`); None for a rigid without an angle."""
    if p.turn is None:
        return None
    return _rodrigues(params[p.turn.angle], None if p.turn.axis is None else params[p.turn.axis])


def _values_of(p: _Pairs, params) -> tuple:
    """The current values of the rigid master of ``p``: the point, then those of its shape (`SHAPES`), its normal or its
    axis turned by its angle (`_turned`)."""
    values = (params[f"{p.rigid}.point"], *(params[f"{p.rigid}.{key}"] for key in SHAPES[p.shape]))
    return _turned(p.shape, values, _rotation(p, params))


def _since(p: _Pairs, params):
    """Q = R R_0^T [d, d], the rotation of the rigid master of ``p`` from its declared orientation to that of its values
    (`_Turn`); None for a deformable master and a rigid without an angle."""
    return None if p.turn is None else _rotation(p, params) @ p.turn.declared.T


def _rubs(p: _Pairs, params, steps: dict) -> bool:
    """Whether a rigid that turns may drag the slaves of ``p``: an angle and a friction coefficient above zero on one of
    them at the values ``params`` or along the path ``steps`` (its values with a leading axis); True where the
    coefficient is traced (not known)."""
    if p.friction is None or p.turn is None:
        return False
    mu = steps.get(p.friction, params[p.friction])
    if isinstance(mu, jax.core.Tracer):
        return True
    mu = np.asarray(mu)
    return bool(np.any((mu[..., p.slave] if mu.ndim > (p.friction in steps) else mu) > 0.0))


def _turning_values(p: _Pairs, params, steps: dict):
    """The angle [n] and the axis [n, 3] (None in plane) of the rigid master of ``p`` at the n entries of a path
    ``steps`` (n = 1 when neither is on it), in NumPy; None where one is traced."""
    keys = (p.turn.angle,) if p.turn.axis is None else (p.turn.angle, p.turn.axis)
    given = {key: steps.get(key, params[key]) for key in keys}
    if any(isinstance(value, jax.core.Tracer) for value in given.values()):
        return None
    n = max((len(steps[key]) for key in keys if key in steps), default=1)
    values = [np.asarray(value) if key in steps else np.repeat(np.asarray(value)[None], n, axis=0)
              for key, value in given.items()]
    return values[0], (values[1] if len(values) == 2 else None)


def _between(before: tuple, after: tuple) -> np.ndarray:
    """The angles [n] of the rotations from the orientations ``before`` to ``after``, each the angles [n] and the axes
    [n, 3] (None in plane) of a rigid: the difference of the angles about the same axis (the turns counted), the angle
    of the rotation from one to the other where the axis changes (by their quaternions)."""
    axes = [np.ones((len(angle), 1)) if axis is None else axis / np.linalg.norm(axis, axis=1, keepdims=True)
            for angle, axis in (before, after)]
    half = [np.concatenate([np.cos(0.5 * angle)[:, None], np.sin(0.5 * angle)[:, None] * axis], axis=1)
            for (angle, _), axis in zip((before, after), axes)]
    rotation = 2.0 * np.arccos(np.minimum(np.abs(np.sum(half[0] * half[1], axis=1)), 1.0))
    same = np.all(np.abs(axes[1] - axes[0]) < 1e-12, axis=1)
    return np.where(same, np.abs(after[0] - before[0]), rotation)


def _coarse_turn(structure, params, steps: dict, substeps=None, start=None):
    """The WARNING of an analysis whose path turns a rigid by more than `TURN` in one increment under a contact with
    friction (text), or None (also when its values are traced: they are not known). The friction of an increment is
    along the chord of the motion of the matter, half the angle of the increment off its velocity, and a whole turn in
    one is no motion at all: nothing else says it. ``params`` the values, ``steps`` those of the path (a leading axis).
    The increments: from the values ``start`` of the start of the analysis (a dict, the declared values where it has
    none; None: the declared ones) to the entry 0 of the path, then from an entry to the next (a static analysis,
    ``substeps`` None); or the steps of a transient one, ``substeps`` between two entries (a number, or one per
    interval: those that an explicit scheme made), the first from the values ``start`` at which the pairs are anchored
    (None: those of the entry 0) to its own end, beyond the entry 0. The advice is not more increments where the first
    one alone is too large: the rigid is not declared where the path begins."""
    worst, text = TURN * (1.0 + 1e-9), None                                  # 0.2 to round-off is not beyond it
    for p in structure.topology.contacts:
        if not _rubs(p, params, steps):
            continue
        path, first = _turning_values(p, params, steps), _turning_values(p, {**structure.values, **(start or {})}, {})
        if path is None or first is None:
            continue
        n = len(path[0])
        made = None if substeps is None else np.broadcast_to(                        # n = 1: at one angle all along
            np.asarray(substeps if n > 1 else 1.0, dtype=np.float64), (max(n - 1, 1),))
        before, after = [], []
        for value, held in zip(path, first):
            if value is None:
                before, after = (*before, None), (*after, None)
                continue
            end = value[0]
            if made is not None:
                end = end + (value[min(1, n - 1)] - end) / made[0]
                held = value[:1] if start is None else held
            before, after = (*before, np.concatenate([held, value[:-1]])), \
                (*after, np.concatenate([end[None], value[1:]]))
        turned = _between(before, after)                                                              # [increments]
        if made is not None:
            turned[1:] /= made[:n - 1]
        k = int(np.argmax(turned))
        if turned[k] <= worst:
            continue
        alone = k == 0 and not np.any(turned[1:] > TURN * (1.0 + 1e-9))
        worst, at = float(turned[k]), float(before[0][0])
        if made is None:
            where = f"to the entry {k} of the path"
            advice = f"turn it from the declared angle {at:.3g} by more increments (0.1 rad: 5 %), or declare the " \
                "rigid where it starts (Setup.rigid(angle=, rotation_axis=))" if start is None else \
                f"turn it from its angle {at:.3g} in the start by more increments (0.1 rad: 5 %)"
        else:
            where = f"to the entry {k} of the path" if k else f"the first step, from the angle {at:.3g} of its start"
            advice = "begin the path at the orientation of the static that the analysis starts from" \
                if start and p.turn.angle in start else "declare the rigid at the first orientation of the path " \
                f"(Setup.rigid(angle=, rotation_axis=)), or begin the path at the declared angle {at:.3g}"
        text = (f"the rigid {p.rigid!r} turns by {worst:.3g} rad in one increment ({where}, {p.turn.angle!r}) under "
                f"the contact {p.contact!r}: the friction of its pairs that slide is along the chord of the motion of "
                "its matter, off its velocity by half this angle "
                f"({100.0 * np.sin(min(0.5 * worst, 0.5 * np.pi)):.0f} % of the force across it); "
                f"{advice if alone else 'take more increments (0.1 rad: 5 %)'}")
    return text


def _jumped(structure, params, steps: dict, turns, given=None):
    """The WARNINGs of an analysis that goes on from the state of a transient one whose rigids are at another
    orientation than at the first entry of its path: a list of texts, one per rigid (none where a value is traced).
    ``turns`` [n, d, d], the rotations Q of the rigids since their declared values in the state (`_orientations`). A
    transient analysis begins at the state: any jump is said. A static one turns the rigid from there in its first
    increment, as from an entry of a path to the next: ``given``, the names of the values given to it; a rigid whose
    angle is among them is said beyond `TURN` only, one whose angle is not, which goes back to the declared one, as soon
    as it turns."""
    entry, texts = {**params, **{key: value[0] for key, value in steps.items()}}, {}
    turning = [p for p in structure.topology.contacts if p.friction is not None and p.turn is not None]
    for p, Q in zip(turning, () if turns is None else turns):
        now = _since(p, entry)
        if p.rigid in texts or not _rubs(p, params, steps) or \
                any(isinstance(value, jax.core.Tracer) for value in (Q, now)):
            continue
        apart = float(np.linalg.norm(np.asarray(now) - np.asarray(Q))) / np.sqrt(8.0)     # sin(half their angle)
        angle, asked = 2.0 * np.arcsin(min(apart, 1.0)), given is not None and p.turn.angle in given
        if apart <= 1e-7 or (asked and angle <= TURN * (1.0 + 1e-9)):
            continue
        if given is None:
            texts[p.rigid] = (
                f"the rigid {p.rigid!r} is {angle:.3g} rad from its orientation in the TransientState start at the "
                f"first instant of the path ({p.turn.angle!r}): the pairs of the contact {p.contact!r} see this jump "
                "as a slip at once, with its friction and its energy; begin the path at the angle of the state")
        elif not asked:
            texts[p.rigid] = (
                f"{p.turn.angle!r} is not given: the rigid {p.rigid!r} goes back from its orientation in the "
                f"TransientState start to its declared one, by {angle:.3g} rad in the first increment, which drags the "
                f"pairs of the contact {p.contact!r}: give it the angle of the state in values to leave it there")
        else:
            texts[p.rigid] = (
                f"the rigid {p.rigid!r} turns by {angle:.3g} rad in the first increment, from its orientation in the "
                f"TransientState start ({p.turn.angle!r}), under the contact {p.contact!r}: the friction of its pairs "
                "that slide is along the chord of the motion of its matter, off its velocity by half this angle "
                f"({100.0 * np.sin(0.5 * angle):.0f} % of the force across it); take more increments from the angle of "
                "the state (0.1 rad: 5 %)")
    return list(texts.values())


def _orientations(structure, params):
    """The rotations Q [n, d, d] since their declared values of the rigids that turn under the n contacts with friction
    (`_since`), or None without one: what the state of a transient analysis keeps for `_jumped`."""
    turns = [_since(p, params) for p in structure.topology.contacts if p.friction is not None and p.turn is not None]
    return jnp.stack(turns) if turns else None


def _lagging(structure, params, steps: dict, state):
    """The WARNING of an analysis where pairs stick to a curved rigid, a cylinder or a sphere, that has turned under
    them by more than `CARRIED` since they were anchored (text), or None (also when a value is traced). Their normal is
    that of the initial position of the slave (small sliding): the matter takes them along their tangent plane by rho
    sin(a), not by the arc rho a, and back beyond a = pi / 2. ``state`` that of the hook at the end of the increments,
    with a leading axis for the entries of the path ``steps``, or that of the last one alone (no leading axis). The
    pairs that slide or are open are anchored at the end of each increment: a = 0. The angle a is that about the
    surface, from the normal now to the normal of the matter where the pair was anchored, turned with it (zero where a
    sphere spins about the normal)."""
    worst, text = CARRIED, None
    contacts = structure.topology.contacts
    curved = [p.shape in ("sphere", "cylinder") and _rubs(p, params, steps) for p in contacts]
    if not any(curved):                                                 # nor a state, where no contact has friction
        return None
    for p, g, s, seen_here in zip(contacts, structure.contact_geometry, _split(state)[0], curved):
        if not seen_here:
            continue
        turning = _turning_values(p, params, steps)
        position = _per_pair(p, g, g.position)
        values = [(key, steps.get(key, params[key]))
                  for key in (f"{p.rigid}.point", f"{p.rigid}.axis") if key in params]
        if turning is None or any(isinstance(x, jax.core.Tracer) for x in (s, position, *(v for _, v in values))):
            continue
        position, held = np.asarray(position), np.asarray(s)
        held, d = held if held.ndim == 3 else held[None], position.shape[1]
        n = len(held)                                                                  # the entries of the path seen

        def seen(value, on_path):
            value = np.asarray(value)
            return value[-n:] if on_path else np.broadcast_to(value, (n, *value.shape))

        angle, axis = (None if v is None else seen(v if len(v) > 1 else v[0], len(v) > 1) for v in turning)
        R = np.asarray(jax.vmap(_rodrigues, in_axes=(0, None if axis is None else 0))(angle, axis))
        Q, held = R @ p.turn.declared.T, held[..., d:].reshape(n, -1, d, d)                         # held: Q_a - I
        trace = np.einsum("kij,kpij->kp", Q, held) + np.trace(Q, axis1=1, axis2=2)[:, None]         # of Q Q_a^T
        far = np.argwhere(trace < 2.0 * np.cos(CARRIED) + d - 2)
        if not len(far):
            continue
        point, *along = (seen(value, key in steps) for key, value in values)
        a = np.empty(len(far))
        for start in range(0, len(far), 100_000):                                                # the memory bounded
            k, i = far[start:start + 100_000].T
            x, since = position[i] - point[k], Q[k] @ np.swapaxes(held[k, i] + np.eye(d), 1, 2)
            now = then = x
            if along:                                      # a cylinder: its axis now, and where the pair was anchored
                line = np.einsum("kij,kj->ki", R[k], along[0][k])
                line = line / np.linalg.norm(line, axis=1, keepdims=True)
                was = np.einsum("kji,kj->ki", since, line)
                now, then = (x - np.sum(x * v, axis=1, keepdims=True) * v for v in (line, was))
            then = np.einsum("kij,kj->ki", since, then)
            cosine = np.sum(now * then, axis=1) / (np.linalg.norm(now, axis=1) * np.linalg.norm(then, axis=1))
            a[start:start + 100_000] = np.arccos(np.clip(cosine, -1.0, 1.0))
        k = far[np.argmax(a), 0]
        if a.max() > worst:
            worst = float(a.max())
            many = int(np.sum((far[:, 0] == k) & (a > CARRIED)))
            where = f"the entry {k} of the path" if held.shape[0] > 1 else "the end"
            text = (f"{many} pairs of the contact {p.contact!r} stick to the rigid {p.shape} {p.rigid!r}, which has "
                    f"turned under them by up to {worst:.3g} rad since they stuck ({where}, {p.turn.angle!r}): the "
                    "contact, in small sliding, carries them along their tangent plane by rho sin(a), not along the "
                    f"arc rho a ({100.0 * (1.0 - np.sin(worst) / worst):.2g} % less; backwards beyond pi / 2, with a "
                    "friction that is not there); for a body that a roller or a wheel feeds, give the contact "
                    "drive='rotation' (omega=, axis=, centre=) in place of the angle of the rigid")
    return text


def _slid_by_turning(structure, params, start: dict, steps: dict, status):
    """The WARNING of `analysis.linearize` about a static equilibrium whose pairs slide under the rotation of a rigid
    without a drive (text), or None (also when a value is traced): they are linearized stuck, as every pair that slides
    without a drive. ``params`` the values of the equilibrium, ``start`` those given to the static analysis and
    ``steps`` those of its path (a leading axis), ``status`` [n_pairs] the statuses of its last increment."""
    if isinstance(status, jax.core.Tracer):
        return None
    for p in structure.topology.contacts:
        if p.drive is not None or not _rubs(p, params, {}):
            continue
        sliding = int(np.sum(np.asarray(status[structure.contact_pairs(p.contact)]) == SLIDING))
        path = _turning_values(p, {**structure.values, **start}, steps)
        first = _turning_values(p, structure.values, {})
        if not sliding or path is None or first is None:
            continue
        before, after = [], []
        for value, held in zip(path, first):
            both = None if value is None else np.concatenate([held, value])[-2:]
            before, after = (*before, None if both is None else both[:1]), (*after, None if both is None else both[1:])
        turned = float(_between(before, after)[0])
        if turned > 1e-9:
            return (f"{sliding} pairs of the contact {p.contact!r} slide under the rotation of the rigid {p.rigid!r} "
                    f"({p.turn.angle!r}, {turned:.3g} rad in the last increment) and are linearized stuck, as every "
                    "pair that slides without a drive: K_T is symmetric, that of a rigid that stops there, its modes "
                    "have no growth rate from the sliding; for those of a steady rotation give the contact "
                    "drive='rotation' (omega=, axis=, centre=) in place of the angle, and linearize the static "
                    "equilibrium of the drive")
    return None


class _Anchor(NamedTuple):
    """The anchors of the pairs of one contact at the current values (`_anchored`): ``slip`` [p, d] (global axes) and
    ``turned`` [p, d, d] (None but against a rigid that turns): Q_i - I, Q_i the rotation of the rigid since the pair i
    last slid or was open. The anchor of the pair i at the initial position X of its slave node (of one of its points)
    is the matter of the master at X + c + slip_i + (Q_i - I) (X - x_0), c the translation of the rigid (`_translation`)
    and x_0 its declared point."""

    slip: jax.Array
    turned: Any


def _anchored(p: _Pairs, params, s) -> _Anchor:
    """The `_Anchor` of the pairs of one contact in small sliding from their state ``s`` (`_rest_slips`): the plastic
    slips themselves [p, d], or against a rigid that turns [p, d + d^2] the slip of each pair when it last slid (or was
    open) and Q_a - I, the rotation of the rigid from its declared orientation (`_since`) then: both are taken by the
    rotation since, Q_i = Q Q_a^T, with the matter of the rigid."""
    Q = _since(p, params)
    if Q is None:
        return _Anchor(s, None)
    d = Q.shape[0]
    turned = jnp.einsum("ij,pkj->pik", Q, s[:, d:].reshape(-1, d, d) + jnp.eye(d))
    return _Anchor(jnp.einsum("pij,pj->pi", turned, s[:, :d]), turned - jnp.eye(d))


def _rest_slips(p: _Pairs, d: int):
    """The state of the pairs of one contact in small sliding at rest: no plastic slip, [p, d] zeros; against a rigid
    that turns [p, d + d^2] (`_anchored`: the anchors at the declared orientation, Q_a - I = 0)."""
    return jnp.zeros((p.slave.size, d if p.turn is None else d + d * d))


def _per_pair(p: _Pairs, g: _Geometry, vectors):
    """The ``vectors`` [P, d] of the slave nodes of one contact, or with points their means over those of each pair
    [p, d] (`_averaged`)."""
    return vectors if p.points is None else jax.vmap(partial(_averaged, p, g), in_axes=1, out_axes=1)(vectors)


def _along(p: _Pairs, g: _Geometry, params, vectors):
    """The part of the ``vectors`` [p, d] of the pairs of one contact along the master, (I - n n) v, n the unit normal
    of each pair (`_normal`; with points the mean over those of the pair, `_per_pair`, normalized)."""
    normal = _per_pair(p, g, _normal(p, g, params))
    if p.points is not None:
        normal = normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)
    return vectors - jnp.sum(vectors * normal, -1, keepdims=True) * normal


def _carried(p: _Pairs, g: _Geometry, turned):
    """(Q_i - I) (X_i - x_0) [p, d]: the motion that the rotations ``turned`` (Q_i - I [p, d, d] of `_Anchor`, or one
    [d, d]) of the rigid give to the matter at the slave node X_i of each pair (with points, the mean of its points)."""
    arm = _per_pair(p, g, g.position) - p.declared[0]
    return arm @ turned.T if turned.ndim == 2 else jnp.einsum("pij,pj->pi", turned, arm)


def _settled(p: _Pairs, g: _Geometry, params, s, slips, sliding):
    """The state of the pairs of one contact in small sliding at the end of an increment, from that of its start ``s``
    and their plastic slips there ``slips`` [p, d] (`_slips`, global axes): these; against a rigid that turns, those of
    a pair that sticks stay on the matter where it was anchored, and a pair that slid or is open (``sliding`` [p]) is
    anchored at the orientation of the rigid there, its slip plus the motion of the matter under it (`_carried`), along
    the master (`_along`). Their part normal to the master is left out, 1 - cos of the angle of the increment in the
    motion and its sine times the elastic slip in the slip that turned with the matter: kept, either would bring the
    anchors of a slave that stays on a spinning cylinder to its axis, turn after turn, and the friction would vanish."""
    if p.turn is None:
        return slips
    Q, d = _since(p, params), slips.shape[1]
    anchor = _anchored(p, params, s)
    stays = jnp.einsum("pji,pj->pi", anchor.turned + jnp.eye(d), slips)
    moves = _along(p, g, params, slips + _carried(p, g, anchor.turned))
    return jnp.where(sliding[:, None], jnp.concatenate(
        [moves, jnp.broadcast_to((Q - jnp.eye(d)).ravel(), (slips.shape[0], d * d))], axis=1),
        jnp.concatenate([stays, s[:, d:]], axis=1))


def _motion(p: _Pairs, u):
    """The motion [P, d] of the slave nodes of the pairs of one contact, or of its paired points, relative to the point
    of the master facet they face, for the nodal displacements ``u`` [n_nodes, d] (small sliding: linear in u, its
    rows those of the build); against a rigid master the motion of the slave alone (the translation of the rigid comes
    from its values, `_pair_motion`). Where the pairs are rows (`_Pairs.rows`), G u, r_i = sum_k weights[i, k]
    u[nodes[i, k]]; otherwise (the points of quadratic facets, a line3) the slave motion (`_slave_motion`) minus the
    displacement of the master facet interpolated by its shape functions at xi."""
    if p.rows is not None:
        nodes, weights = p.rows
        return jnp.einsum("pk,pki->pi", weights, u[nodes])
    motion = _slave_motion(p, u)
    return motion if p.rigid is not None else motion - jnp.einsum("pa,pai->pi", p.N, u[p.master])


def _moved(structure, u):
    """r = G u [n_pairs, d] (`_relative_rows`): the motions of the pairs of every contact of ``structure`` relative to
    their masters (`_motion`, the pairs in their order of `ContactState`), for the nodal displacements ``u`` [n_nodes,
    d], in JAX; its pullback (``jax.vjp``) is G^T, the nodal forces of forces on the pairs. Raises where a contact is
    not rows (`_check_rows`)."""
    _check_rows(structure)
    return jnp.concatenate([_motion(p, u) for p in structure.topology.contacts])


def _check_rows(structure) -> None:
    """Raise for the first contact of ``structure`` whose pairs are not rows (`_Pairs.rows`: large sliding, the points
    of quadratic facets, a line3), with the reason: G (`_relative_rows`, `_moved`) and the law of the pairs
    (`_pair_law`) take the linear facets in small sliding."""
    for p in structure.topology.contacts:
        if p.rows is None:
            why = "sliding='large'" if p.sliding == "large" else \
                f"facets {p.segment.name} against {p.master_type or 'a rigid'}"
            raise ValueError(f"contact {p.contact!r}: its pairs are not constant rows of the displacements ({why}): "
                             f"the relative motion r = G u of the pairs holds in small sliding on the linear facets "
                             f"{list(_LINEAR)}")


def _relative_rows(structure):
    """G, the motion of the pairs relative to their masters as rows of the nodal displacements, r = G u (host,
    ``scipy.sparse.csr_matrix`` [n_pairs d, n_nodes d]): the row d i + j is the component j of the pair i (the pairs of
    the contacts in their order, as `ContactState`), the column d a + j the component j of the node a (every dof, free
    and prescribed: u of the lifting included); the rows of each pair `_Pairs.rows`, its slave node 1 and the nodes of
    its master facet minus their shape functions at the xi of the build (the slave alone against a rigid master, whose
    translation is in the law of the pairs, from its values: `_pair_motion`). Constant (small sliding): the same G for
    every value and every configuration (`Structure.with_nodes` keeps xi). Raises for a contact whose pairs are not
    rows (large sliding, quadratic facets: `_check_rows`)."""
    _check_rows(structure)
    d, n = structure.dofmap.dofs_per_node, structure.dofmap.n_nodes
    rows, columns, values, first = [], [], [], 0
    for p in structure.topology.contacts:
        nodes, weights = p.rows
        pair = first + np.arange(p.slave.size)
        shape = nodes.shape + (d,)
        rows.append(np.broadcast_to((d * pair)[:, None, None] + np.arange(d), shape).ravel())
        columns.append((d * nodes[..., None] + np.arange(d)).ravel())
        values.append(np.broadcast_to(weights[..., None], shape).ravel())
        first += p.slave.size
    return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                      shape=(d * first, d * n))


def _on_rows(structure) -> bool:
    """Whether the pairs of every contact of ``structure`` are rows (`_Pairs.rows`: small sliding, linear facets): its
    hooks then take the law of the pairs at r = G u (`_pair_law`), the nodal forces G^T times its forces."""
    contacts = structure.topology.contacts
    return bool(contacts) and all(p.rows is not None for p in contacts)


def _translation(p: _Pairs, params):
    """The translation [d] of the rigid master of ``p`` by its values, its ``"<rigid>.point"`` from the declared one (a
    rigid moves by it: decision ``docs/decisions/2026-11-25-coulomb-friction.md``); 0 for a deformable master. Its
    rotation is in the anchors (`_anchored`)."""
    if p.rigid is None:
        return 0.0
    return jnp.asarray(params[f"{p.rigid}.point"]) - p.declared[0]


def _gap(p: _Pairs, g: _Geometry, params, r):
    """The gaps [p] of the pairs of one contact from the motions ``r`` [P, d] of their slave nodes or points relative
    to the master (`_motion`), affine in r (small sliding): against a deformable master, the gap at rest plus r . n;
    against a rigid one, the gap and the normal of the rigid at the initial position of the slave node with its
    current values (r the motion of the slave alone); with a given gap, the gap of the geometry minus g0 (the gap at
    u = 0 with the declared values of a rigid master, or the initial gap of a deformable one), plus the given gap;
    with points (`_Pairs.points`), these at the paired points, and the pair their mean (`_averaged`), the given gap
    added to it."""
    if p.rigid is None:
        gap = g.gap + jnp.sum(r * g.normal, -1)
        declared = g.gap
    else:
        at_rest, normal = _rigid(p.shape, g.position, _values_of(p, params))
        gap = at_rest + jnp.sum(r * normal, -1)
        declared = _rigid(p.shape, g.position, p.declared)[0] if p.gap is not None else None
    if p.gap is None:
        return _averaged(p, g, gap)
    return _averaged(p, g, gap - declared) + take(params[p.gap], p.slave)


def _gaps(p: _Pairs, g: _Geometry, u, params):
    """The gaps [p] of the pairs of one contact for the nodal displacements ``u`` [n_nodes, d] (`_gap` of `_motion`)."""
    return _gap(p, g, params, _motion(p, u))


def _relative(p: _Pairs, g: _Geometry, u, params) -> tuple:
    """The motion [P, d] of the slave nodes of the pairs, or of the paired points, relative to the master, for the
    nodal displacements ``u``: minus the motion of the point of the master facet they face (deformable master), or
    minus the motion of the matter of the rigid master by its values (the translation of its ``"<rigid>.point"`` from
    the declared one, `_translation`, and its rotation since the declared values, `_since`); and the outward unit normal
    of the master there [P, d] (that of the gap)."""
    r, Q = _motion(p, u) - _translation(p, params), _since(p, params)
    if Q is not None:
        r = r - (g.position - p.declared[0]) @ (Q - jnp.eye(Q.shape[0])).T
    return r, _normal(p, g, params)


def _normal(p: _Pairs, g: _Geometry, params):
    """The outward unit normal of the master [P, d] at the slave nodes of the pairs, or at the paired points (that of
    the gap): of the master facet (deformable), of the rigid at the initial position with its current values."""
    return g.normal if p.rigid is None else _rigid(p.shape, g.position, _values_of(p, params))[1]


def _pair_motion(p: _Pairs, g: _Geometry, params, r, anchor, turned=None) -> tuple:
    """The local kinematics of the pairs of one contact in small sliding, ``(gap [p], elastic slip [p, d])``, from the
    motions ``r`` [P, d] of their slave nodes or points relative to the master (`_motion`) and the anchors ``anchor``
    [p, d] of their elastic slips (the plastic slips, shifted by the tangential multipliers of method
    ``"augmented"``): the gap (`_gap`) and the tangential part of the relative motion minus the anchor, (I - n n)(r -
    c - a), c the translation of a rigid master by its values (`_translation`); ``turned`` [p, d, d], the rotation of a
    rigid that turns since each pair was anchored (`_Anchor`): the anchor is then a + turned_i (X - x_0); with points
    (`_Pairs.points`), its mean over the points of each pair weighted by the basis of the pairs (as the gap,
    `_averaged`), each point with its own normal (`_tangential`). Affine in r; where the pairs are rows, pair i depends
    on r_i alone."""
    gap = _gap(p, g, params, r)
    return gap, _tangential(p, g, r - _translation(p, params), _normal(p, g, params), anchor, turned)


def _tangential(p: _Pairs, g: _Geometry, r, n, anchor, turned=None):
    """(I - n n)(r - a) [p, d] of the pairs of one contact, r [P, d] the relative motion of the slave nodes or of the
    paired points, n [P, d] the normals there and a [p, d] the anchor of each pair, with ``turned`` [p, d, d] plus
    turned_i (X - x_0) at the initial position X of each node or point (`_Anchor`: x_0 the declared point of the rigid);
    with points (`_Pairs.points`), the mean over the points of each pair weighted by the basis of the pairs (as the gap,
    `_averaged`): linear in r - a, and in a alone, -P a, P the mean of the projectors I - n n of the points of the
    pair."""
    if p.points is None:
        d = r - anchor
        d = d if turned is None else d - _carried(p, g, turned)
        return d - jnp.sum(d * n, -1, keepdims=True) * n
    padded = jnp.concatenate([anchor, jnp.zeros((1, anchor.shape[-1]), anchor.dtype)])
    d = r[:, None] - padded[p.slot]                                    # [P, n, d]: the pair of each node of its facet
    if turned is not None:
        turned = jnp.concatenate([turned, jnp.zeros((1,) + turned.shape[1:], turned.dtype)])
        d = d - jnp.einsum("Paij,Pj->Pai", turned[p.slot], g.position - p.declared[0])
    d = d - jnp.sum(d * n[:, None], -1, keepdims=True) * n[:, None]
    return _gather(p, g.shares[..., None] * d) / _gather(p, g.shares)[:, None]


def _moving(p: _Pairs, g: _Geometry, params, V=None) -> tuple:
    """The steady sliding of the pairs of a contact with a drive (small sliding): ``(direction [p, d], moving [p])``,
    the unit direction PV / |PV| of the drive V of each pair along the master (P = I - n n, the mean over its points
    on the quadratic facets of a solid, `_tangential`) and whether it is not zero, |PV| > `STILL` |V| (a drive along
    the normal leaves Coulomb's law to the pair); the direction is zero where it is. Differentiable in V and in the
    normal (a rigid turned by its values) where it moves. ``V`` [p, d]: the drive of the pairs, None: that of the
    values (`_velocity`); given, the derivative of the steady sliding in it (the damping of the slip,
    `_pair_damping`)."""
    V = _velocity(p, g, params) if V is None else V
    n = _normal(p, g, params)
    along = _tangential(p, g, jnp.zeros_like(n), n, -V)                       # P V
    size, scale = _length(along), _length(V)
    moving = size > STILL * scale
    return jnp.where(moving[:, None], along / jnp.where(moving, size, 1.0)[:, None], 0.0), moving


def _velocity(p: _Pairs, g: _Geometry, params):
    """The drive V [p, d] of the pairs of one contact with a drive, at the slave node of each pair, with the values
    ``params``: its value ``"<contact>.drive"`` there (a vector, or a field [n_nodes, d] read there); for a master that
    turns (a `_Rotation`), omega a x (x - c) at the slave nodes x (``g.slave``), a the unit vector of the axis and c the
    centre, in plane omega (-(y - c_y), x - c_x) (the rotation about z). Differentiable in the values and the
    coordinates."""
    if not isinstance(p.drive, _Rotation):
        return take_vectors(params[p.drive], p.slave)
    omega, centre = jnp.asarray(params[p.drive.omega]), jnp.asarray(params[p.drive.centre])
    arm = g.slave - centre
    if p.drive.axis is None:                                              # in plane, about z
        return omega * jnp.stack([-arm[:, 1], arm[:, 0]], axis=-1)
    axis = jnp.asarray(params[p.drive.axis])
    return omega * jnp.cross(axis / jnp.linalg.norm(axis), arm)


def _driving(structure) -> bool:
    """Whether a contact of ``structure`` has a drive (``Setup.contact(..., drive=)``)."""
    return any(p.drive is not None for p in structure.topology.contacts)


def _dragged(structure, start, end, h) -> tuple:
    """Per contact the motion D of the matter of its master over a step of size ``h`` [p, d], h (V(start) + V(end)) /
    2 at the slave node of each pair (`_velocity`; exact for a drive linear in time over the step), ``start`` and
    ``end`` the values at the two ends; None for a contact without a drive."""
    out = []
    for p, g in zip(structure.topology.contacts, structure.contact_geometry):
        if p.drive is None:
            out.append(None)
            continue
        out.append(0.5 * h * (_velocity(p, g, start) + _velocity(p, g, end)))
    return tuple(out)


def _driven(structure, params, state, dragged):
    """The state of a hook (`_PAIRS`, `_AUGMENTED_PAIRS`, `_EXACT`: per contact the plastic slips [p, d], or a
    `_Lagrange` of them and the multipliers) with the anchors of the contacts with a drive moved by the matter of
    their master, s + D (``dragged``, `_dragged`): the elastic slip (I - n n)(r - s - D) of the next equilibrium, at the
    values ``params``, is measured from where the matter took the anchor (the transient analysis, at each step). The
    drive is in the global axes: against a rigid that turns, D goes to those of the slips of the state (`_anchored`)."""
    def moved(p, s, D):
        if p.turn is None:
            return s + D
        d = D.shape[1]
        back = jnp.einsum("pji,pj->pi", _anchored(p, params, s).turned + jnp.eye(d), D)
        return s.at[:, :d].add(back)

    pairs, multipliers = _split(state)
    pairs = tuple(s if D is None else moved(p, s, D) for p, s, D in zip(structure.topology.contacts, pairs, dragged))
    return pairs if multipliers is None else _Lagrange(pairs, multipliers)


# --------------------------------------------------------------------------------------- large sliding
class _Slide(NamedTuple):
    """The state of a contact in large sliding, from an increment to the next (the hook `_PAIRS`): per slave node or
    point (`_Pairs.points`) its candidate master facets [P, k] (`_search` at the displacements of the start of the
    increment) and its contact point at the end of the previous increment, the master facet [P] and the parent
    coordinates there [P, dim] (at rest, its closest point); per pair its elastic slip there [p, d] (-t / k, zero at
    rest: the friction of the increment is measured from that point, `_slid`) and its plastic slip [p, d] (the sum of
    the slips of the increments: `ContactState.slip`)."""

    candidates: jax.Array
    facet: jax.Array
    xi: jax.Array
    elastic: jax.Array
    slip: jax.Array


class _Slid(NamedTuple):
    """The kinematics of a contact in large sliding at a displacement (`_slid`): per pair its gap [p] and elastic slip
    [p, d] (differentiable) and its share [p] (the weight of its points not beyond a free edge of the master over the
    weight of all its points; 1 for a slave node, whose gap is positive beyond); per slave node or point its contact
    point, the facet [P] (int) and xi [P, dim], whether it is closed [P], the point x [P, D] and the nodes of its facet
    y [P, n, D] (the edge check, `_stranded`)."""

    gap: jax.Array
    elastic: jax.Array
    share: jax.Array
    facet: jax.Array
    xi: jax.Array
    closed: jax.Array
    x: jax.Array
    y: jax.Array


def _searched(p: _Pairs, g: _Geometry, u):
    """The candidate master facets [P, k] (int32) of the slave nodes or points of the contact ``p`` in large sliding,
    at the nodal displacements ``u``, without gradient: `_search` on the host (``jax.pure_callback``, one call per case
    under ``jax.vmap``), k = `_CANDIDATES` of the dimension of the master facets."""
    sg = jax.lax.stop_gradient
    points = sg(g.position + _slave_motion(p, u))
    surface = sg(g.surface + u[p.surface])
    k = _CANDIDATES[p.surface_ref.dim]
    return _devices.callback("the search of the candidate facets of large sliding (SciPy's k-d tree)",
                             partial(_search, p.surface_ref.name, k, p.tolerance),
                             jax.ShapeDtypeStruct((points.shape[0], k), jnp.int32), points, surface,
                             vmap_method="sequential")


def _frame(ref, y, xi) -> tuple:
    """The point [P, D], the unit outward normal [P, D] and the tangents [P, dim, D] (the rows dy/dxi_j) of the facets
    of nodes ``y`` [P, n, D] of type ``ref`` at the parent coordinates ``xi`` [P, dim], in JAX; where a facet collapses
    at xi (its length or area element below `_COLLAPSED` times that of its centre), the normal of its centre (as
    `_closest`)."""
    N, dN = ref.shape_functions(xi), ref.shape_gradients(xi)
    middle = ref.nodes[:ref.dim + 1].mean(axis=0) if _simplex(ref) else np.zeros(ref.dim)
    rows = jnp.einsum("pad,pai->pdi", dN, y)
    centre = jnp.einsum("ad,pai->pdi", ref.shape_gradients(middle[None])[0], y)
    element = jnp.linalg.norm(_normals(rows, unit=False), axis=-1)
    collapsed = element <= _COLLAPSED * jnp.linalg.norm(_normals(centre, unit=False), axis=-1)
    return jnp.einsum("pa,pai->pi", N, y), _normals(jnp.where(collapsed[:, None, None], centre, rows)), rows


def _reach(p: _Pairs, g: _Geometry, u, candidates) -> tuple:
    """In large sliding, the contact point of each slave node or point of ``p`` at the nodal displacements ``u``: its
    closest point on the master among its ``candidates`` [P, k], chosen without gradient (the projection on each;
    the nearest, among those within `_Pairs.tolerance` of it the one it projects inside, then the one it faces most:
    the rule of the pairing of the build), then the projection on that facet with its derivative
    (`elements.contact._stationary`: the xi found, no iteration again). Returns the facet [P] (int), xi [P, dim], the
    point x [P, D] and the nodes of the facet y [P, n, D], current (x + u), differentiable in u and the coordinates."""
    ref, sg = p.surface_ref, jax.lax.stop_gradient
    x = g.position + _slave_motion(p, u)
    surface = g.surface + u[p.surface]
    ys, xs = sg(surface)[candidates], sg(x)                                      # [P, k, n, D], [P, D]
    xi_all, outside = jax.vmap(jax.vmap(lambda y, z: law.projection(ref, y, z), in_axes=(0, None)))(ys, xs)
    point, normal, _ = _frame(ref, ys.reshape((-1,) + ys.shape[2:]), xi_all.reshape(-1, ref.dim))
    offset = xs[:, None] - point.reshape(ys.shape[:2] + point.shape[-1:])
    distance = jnp.linalg.norm(offset, axis=-1)
    facing = jnp.sum(offset * normal.reshape(offset.shape), -1)
    near = distance <= distance.min(axis=1, keepdims=True) + p.tolerance
    bonus = 2.0 * jnp.max(jnp.abs(facing), axis=1, keepdims=True) + 1.0           # inside first, then facing
    choice = jnp.argmax(jnp.where(near, jnp.where(outside, 0.0, bonus) + facing, -jnp.inf), axis=1)
    rows = jnp.arange(choice.shape[0])
    facet = candidates[rows, choice]
    y = surface[facet]
    xi = jax.vmap(lambda y, z, w: law._stationary(ref, y, z, w))(y, x, xi_all[rows, choice])
    return facet, xi, x, y


def _beyond_free(p: _Pairs, facet, xi, x, point, rows):
    """[P] bool, without gradient: the slave points ``x`` [P, D] beyond a free edge of the master in large sliding (as
    in small sliding, `_beyond` and `_beyond_curved`): their contact point ``point`` [P, D] (``xi`` [P, dim] on the
    ``facet`` [P], tangents ``rows`` [P, dim, D] there) on a free edge of the facet (`_Pairs.free`; read in the parent
    coordinates within `elements.contact.XI_TOLERANCE`), and the point leaving the surface across it by more than
    `_Pairs.tolerance`, (x - point) . o, o the outward direction in the tangent plane, normal to the edge (along the
    segment, out of its end)."""
    domain, sg = law._domain(p.surface_ref), jax.lax.stop_gradient
    xi, x, point, rows = sg(xi), sg(x), sg(point), sg(rows)
    on = xi @ domain.A.T >= domain.b - law.XI_TOLERANCE                          # [P, c]
    out = jnp.einsum("pdi,cd->pci", rows, domain.A)                              # the parent outward normal
    if p.surface_ref.dim == 2:
        along = jnp.einsum("pdi,cd->pci", rows, np.roll(domain.vertices, -1, axis=0) - domain.vertices)
        inside = jnp.cross(along, jnp.cross(rows[:, 0], rows[:, 1])[:, None])     # in the tangent plane
        out = inside * jnp.where(jnp.sum(inside * out, -1) < 0.0, -1.0, 1.0)[..., None]
    out = out / jnp.maximum(jnp.linalg.norm(out, axis=-1), np.finfo(float).tiny)[..., None]
    leaving = jnp.einsum("pi,pci->pc", x - point, out) > p.tolerance
    return jnp.any(on & jnp.asarray(p.free)[facet] & leaving, axis=1)


def _length(offset):
    """|offset| [P] of the vectors [P, D], differentiable also where it is zero (its derivative 0 there:
    `elements.materials._root`)."""
    return _root(jnp.sum(offset * offset, -1))


def _normal_field(p: _Pairs, surface) -> tuple:
    """The normals of the master surface of the contact ``p`` in large sliding, nodes ``surface`` [m, n, D]: nodal
    [m, n, D], at each node of each facet the mean of the unit normals there of the facets at that node (`_Pairs.
    around`) whose normals at their centres make with that of the facet an angle below 30 degrees (`_FEATURE`: a sharp
    edge, a corner of the geometry, is not smoothed), normalized, differentiable; sharp [m, c] (no gradient), whether
    the edge of each constraint of a facet is sharp or free (`_Pairs.across`). Where a facet collapses at a node, its
    normal there is that of its centre (`_frame`)."""
    ref, sg = p.surface_ref, jax.lax.stop_gradient
    m, n, D = surface.shape
    middle = ref.nodes[:ref.dim + 1].mean(axis=0) if _simplex(ref) else np.zeros(ref.dim)
    at_nodes = _frame(ref, jnp.repeat(surface, n, axis=0), jnp.asarray(np.tile(ref.nodes, (m, 1))))[1]    # [m n, D]
    centre = sg(_frame(ref, surface, jnp.asarray(np.broadcast_to(middle, (m, ref.dim))))[1])           # [m, D]
    around = jnp.asarray(p.around)
    index = jnp.where(around >= 0, around, 0)
    close = (around >= 0) & (jnp.einsum("faki,fi->fak", centre[index // n], centre) >= _FEATURE)
    nodal = jnp.sum(jnp.where(close[..., None], at_nodes[index], 0.0), axis=2)
    across = jnp.asarray(p.across)
    sharp = (across < 0) | (jnp.einsum("fci,fi->fc", centre[jnp.maximum(across, 0)], centre) < _FEATURE)
    return nodal / jnp.linalg.norm(nodal, axis=-1, keepdims=True), sharp


def _direction(p: _Pairs, surface, facet, xi, x, y, offset, facing):
    """The unit direction [P, D] of the contact forces of the slave points ``x`` [P, D] of the contact ``p`` in large
    sliding, their closest points at ``xi`` [P, dim] on the ``facet`` [P] (nodes ``y`` [P, n, D] of the master
    ``surface`` [m, n, D]), ``offset`` x - y(xi) [P, D], ``facing`` [P, D] the normal of the facet there: the
    smoothed normal, the nodal normals of the surface (`_normal_field`) interpolated by the shape functions of the
    facet at xi and normalized, which does not jump from a facet to the next where they meet at a small angle (a kink
    of the faceted surface, or of its deformation: along the facet normals, a slave node on the edge of a valley is
    pushed to the edge from both sides, and has no equilibrium); where the closest point lies on a sharp edge or
    vertex (`_normal_field`, the constraints that hold it: `elements.contact.projection`'s ``outside``), the direction
    of the offset from it, on the side of the facet normal (that normal where the offset is zero), which is the facet
    normal where the closest point reaches the edge and turns around a corner of the geometry."""
    ref, sg = p.surface_ref, jax.lax.stop_gradient
    nodal, sharp = _normal_field(p, surface)
    smooth = jnp.einsum("pa,pai->pi", ref.shape_functions(xi), nodal[facet])
    smooth = smooth / jnp.linalg.norm(smooth, axis=-1, keepdims=True)
    domain = law._domain(ref)
    held = jax.vmap(lambda y, x, xi: law._held(ref, domain, y, x, xi))(sg(y), sg(x), sg(xi))       # [P, c]
    distance = _length(offset)
    side = jnp.where(jnp.sum(offset * facing, -1) < 0.0, -1.0, 1.0)[:, None]
    along = jnp.where((distance > 0.0)[:, None], side * offset / jnp.where(distance > 0.0, distance, 1.0)[:, None],
                      facing)
    corner = jnp.any(held & sharp[facet], axis=1)
    return jnp.where(corner[:, None], along, smooth)


def _slid(p: _Pairs, g: _Geometry, u, params, slide: _Slide, virtual=None, lagrange=None) -> _Slid:
    """The `_Slid` of the contact ``p`` in large sliding at the nodal displacements ``u``, from the state ``slide`` of
    the start of the increment (its candidates, its contact points and elastic slips), on the current configuration
    x + u: the contact point of each slave node or point (`_reach`), its gap (x - y(xi)) . n with the normal n of the
    facet there (continuous from a facet to the next: the most facing of the nearest, around a corner); with a given
    gap, minus its initial gap g0 (`_Geometry.gap`), plus the given gap of the pair; beyond a free edge of the
    master (`_beyond_free`) the distance |x - y(xi)| (positive: open). The elastic slip (I - m m)(x - y_0 + e_0), m
    the direction of the forces (`_direction`: the smoothed normal), y_0 the contact point of the previous increment
    (its facet and xi, moved with the master) and e_0 the elastic slip there: the tangential motion relative to the
    master since the previous increment, plus what it had not slid.
    With points, the mean over those of each pair that are not beyond a free edge, weighted by the basis of the pairs,
    its share the weight of those points over that of all (where none is, the mean of their distances and of their
    slips over all).

    ``virtual`` (nodal displacements, equal to ``u``): the virtual motion v = virtual - u (zero), so that the
    derivative in ``virtual`` is the work of the forces of the pairs (their pullback, `_pair_forces`): the gap is
    written as its value plus m . (v_s - v_m(xi)), so that the normal force of a pair acts along m, which does not
    jump at an edge of the master, and not along the gradient of the gap (the facet normal, which does: a slave node
    on the edge of a valley of the master would be pushed to the edge from both sides, without equilibrium); the
    elastic slip as its value plus its derivative along v (the tangential force is the work of the slip, m turning
    with the master). Their derivatives in ``u`` are those of the forces (a tangent not symmetric).

    ``lagrange`` (method ``"augmented"`` with friction): (the tangential multipliers [p, d], k [p]), the elastic slip
    at the previous contact point shifted by minus the multipliers over the stiffness of each pair (of the whole pair:
    the multipliers are those of the whole pair, `_Multipliers`), inside the projector: its trial force is then the
    share of the pair times the multiplier projected on the tangent plane minus k times the elastic slip
    (`_kinematics`)."""
    ref = p.surface_ref
    facet, xi, x, y = _reach(p, g, u, slide.candidates)
    point, facing, rows = _frame(ref, y, xi)
    offset = x - point
    distance = _length(offset)
    raw = jnp.sum(offset * facing, -1)
    active = ~_beyond_free(p, facet, xi, x, point, rows)

    def slips(w):
        """(x - y_0, m) [P, D] at the nodal displacements ``w``: the relative motion since the contact point of the
        previous increment and the direction of `_direction`, the facets chosen at ``u`` (the derivative of the
        projection kept)."""
        x_w = g.position + _slave_motion(p, w)
        surface_w = g.surface + w[p.surface]
        y_w = surface_w[facet]
        xi_w = jax.vmap(lambda y, z, c: law._stationary(ref, y, z, c))(y_w, x_w, jax.lax.stop_gradient(xi))
        point_w, facing_w, _ = _frame(ref, y_w, xi_w)
        normal = _direction(p, surface_w, facet, xi_w, x_w, y_w, x_w - point_w, facing_w)
        r = x_w - jnp.einsum("pa,pai->pi", ref.shape_functions(slide.xi), surface_w[slide.facet])
        return r, normal

    if virtual is None:
        (r, normal), dots = slips(u), (None, None)
    else:                                                                       # zero, its derivative the work
        delta = virtual - u
        (r, normal), dots = jax.jvp(slips, (u,), (delta,))
        raw = raw + jnp.sum(normal * (_slave_motion(p, delta) - jnp.einsum("pa,pai->pi", ref.shape_functions(xi),
                                                                              delta[p.surface][facet])), -1)
    if p.gap is not None:
        raw = raw - g.gap
    given = take(params[p.gap], p.slave) if p.gap is not None else jnp.zeros(p.slave.size)

    def tangential(d, n, d_dot=None, n_dot=None):
        """(I - n n) d over its last axis, plus its derivative along (d_dot, n_dot) when given."""
        n = n if d.ndim == 2 else n[:, None]
        e = d - jnp.sum(d * n, -1, keepdims=True) * n
        if d_dot is None:
            return e
        n_dot = n_dot if d.ndim == 2 else n_dot[:, None]
        return e + d_dot - jnp.sum(d_dot * n, -1, keepdims=True) * n - (
            jnp.sum(d * n_dot, -1, keepdims=True) * n + jnp.sum(d * n, -1, keepdims=True) * n_dot)

    start = slide.elastic                   # shifted by the tangential multipliers over k (``lagrange``)
    if lagrange is not None:
        start = start - lagrange[0] / jnp.where(lagrange[1] > 0.0, lagrange[1], 1.0)[:, None]
    if p.points is None:
        gap = jnp.where(active, raw + given, distance)
        e = tangential(r + start, normal, *dots)
        return _Slid(gap, e, jnp.ones_like(gap), facet, xi, active & (gap < 0.0), x, y)
    weights = g.shares * active[:, None]                                         # [P, n]
    part = _gather(p, weights)
    some = part > 0.0
    gap = jnp.where(some, _gather(p, weights * raw[:, None]) / jnp.where(some, part, 1.0) + given,
                    _gather(p, g.shares * distance[:, None]) / _gather(p, g.shares))
    share = part / _gather(p, g.shares)
    weights = jnp.where(jnp.concatenate([some, jnp.array([False])])[p.slot], weights, g.shares)
    padded = jnp.concatenate([start, jnp.zeros((1, start.shape[-1]), start.dtype)])
    d = r[:, None] + padded[p.slot]                                              # [P, n, d]
    e = tangential(d, normal, None if dots[0] is None else jnp.broadcast_to(dots[0][:, None], d.shape), dots[1])
    elastic = _gather(p, weights[..., None] * e) / _gather(p, weights)[:, None]
    held = jnp.concatenate([given, jnp.zeros(1)])[p.slot]                        # the given gap at the point
    closed = active & (raw + jnp.sum(g.shares * held, -1) / jnp.sum(g.shares, -1) < 0.0)
    return _Slid(gap, elastic, share, facet, xi, closed, x, y)


def _stranded(p: _Pairs, candidates, slid: _Slid):
    """[P] bool: the slave nodes or points of the contact ``p`` in large sliding, closed or within the size of their
    facet from it (an open one there may be inside the facet across, which was not searched), whose contact point is
    held on an edge of its facet (the projection beyond it, `elements.contact.projection`'s ``outside``) that is not
    free and that none of their other candidate facets shares: the facet across that edge, which may hold the
    closest point, was not found by the search at the start of the increment (the slave slid farther)."""
    ref, sg = p.surface_ref, jax.lax.stop_gradient
    domain = law._domain(ref)
    y, x, xi = sg(slid.y), sg(slid.x), sg(slid.xi)
    held = jax.vmap(lambda y, x, xi: law._held(ref, domain, y, x, xi))(y, x, xi)
    edges = jnp.asarray(p.edges)
    edge = edges[slid.facet]                                                     # [P, c]
    others = jnp.where((candidates == slid.facet[:, None])[..., None], -1, edges[candidates])       # [P, k, c]
    shared = jnp.any(others[:, :, None, :] == edge[:, None, :, None], axis=(1, 3))
    size = jnp.max(jnp.linalg.norm(y - y.mean(axis=1, keepdims=True), axis=-1), axis=1)       # the facet's radius
    near = slid.closed | (_length(x - _frame(ref, y, xi)[0]) <= 2.0 * size)
    return near & jnp.any(held & ~jnp.asarray(p.free)[slid.facet] & ~shared, axis=1)


def _margin(p: _Pairs, g: _Geometry, u):
    """The margin of the search of the contact ``p`` in large sliding at the nodal displacements ``u`` of the search
    (without gradient): R, `_BULGE` times the largest distance of the nodes of a master facet to its centre, the slide
    that the candidates of `_search` cover (it takes the facets within the distance of the nearest node plus 2 R)."""
    surface = jax.lax.stop_gradient(g.surface + u[p.surface])
    return _BULGE[p.surface_ref.name] * jnp.max(_length(surface - surface.mean(axis=1, keepdims=True)))


def _drift(p: _Pairs, g: _Geometry, change, facet, xi):
    """[P], without gradient: a bound of how far each slave node or point of the contact ``p`` in large sliding has
    moved relative to every node of the master by the nodal displacements ``change`` [n_nodes, d] (those since the
    search): |du_s - du_m(xi)| + 2 max_a |du_a - <du>|, du_m(xi) the motion of the master at its contact point
    (``facet`` [P] int, ``xi`` [P, dim]), du_a that of the master nodes and <du> their mean (the second term the
    deformation of the master, and the motion of its parts towards each other). While it stays below R / 2, R the
    margin of the search (`_margin`), the closest point lies on a candidate facet: the nearest master node is then
    within d0 + R / 2 of the slave, d0 its distance at the search, the facet of the closest point has its centre
    within d0 + 3 R / 2 (R holds a facet) and had it within d0 + 2 R at the search, the reach of `_search` (but for
    the cut to its nearest candidates)."""
    change, xi = jax.lax.stop_gradient((change, xi))
    master = jnp.einsum("pa,pai->pi", p.surface_ref.shape_functions(xi), change[p.surface][facet])
    nodes = change[p.surface].reshape(-1, change.shape[-1])
    spread = jnp.max(_length(nodes - nodes.mean(axis=0)))
    return _length(_slave_motion(p, change) - master) + 2.0 * spread


def _penalties(structure, params):
    """kappa [p] of the pairs of every contact: c E / h, c the penalty of the contact (its named value at the slave
    node of each pair), E that of the cell of the pair (`Structure._young`; with points, the mean over the paired
    points of E of their cells, `_averaged`)."""
    E = structure._young(params)
    kappas = []
    for p, g in zip(structure.topology.contacts, structure.contact_geometry):
        kappas.append(law.penalty(take(params[p.penalty], p.slave), _averaged(p, g, E[p.cell]), g.length))
    return kappas


def _stiffnesses(structure, params):
    """k = kappa w [p] of the pairs of every contact, w the consistent weight of each pair: the sum over its slave
    facets of the integral of N_a dS, times their thickness in plane (a value); with points, the integral of N^_a dS
    over the paired points."""
    thickness = structure._cell_thickness(params)
    out = []
    for p, g, kappa in zip(structure.topology.contacts, structure.contact_geometry, _penalties(structure, params)):
        cells = p.facet_cells if p.points is None else p.facet_cells[p.points[:, 0]]
        shares = g.shares if thickness is None else g.shares * thickness[cells][:, None]
        out.append(kappa * _gather(p, shares))
    return out


def _summary(structure, short: bool = False) -> list:
    """What each contact of ``structure`` took, one text per contact (``Setup.build`` says them at INFO level,
    ``print(structure)`` shows them), with its declared values (`Setup.contact`): its method, friction, sliding and
    drive; its pairs, on how many slave facets of which type (the slave nodes without pair); its master, a rigid, or
    the facets of its region and those that a closest point lies on (small sliding: the master facets of the pairs; in
    large sliding those of the declared configuration), and the largest distance from a slave node (point) to its
    closest point at the pairing (`_Pairs.reach`); per pair the gap of the geometry g0 (`_gap` at rest with the
    declared values, before a given gap; the mean over the points on the quadratic facets of a solid) and the given
    gap, min and max; the stiffness k = kappa w of a pair (`_stiffnesses`, force per length: N/m in SI), min and max.
    Host numbers, from the coordinates of the structure (the pairing: those of its build), computed eagerly also
    inside a trace (``jax.ensure_compile_time_eval``: the structure must not be traced). ``short``: one line per
    contact instead, the first line of the journal (task MD7): its pairs, its method if not the penalty, its penalty
    and friction, large sliding, its gap (the given one, and that of the geometry it replaces), its drive."""
    with jax.ensure_compile_time_eval():
        return [pair[short] for pair in _summaries(structure)]


def _summarizable(structure) -> bool:
    """Whether `_summary` reads ``structure``: a structure of `Setup.build` or `Structure.with_nodes` (its named values
    there: not the structure of the pair law alone of a reduced model, `analysis._reduced._light`), whose leaves are
    neither traced (``jax.jit``) nor abstract (`jax.ShapeDtypeStruct`, ``jax.eval_shape``), and whose contacts are not
    batched (``jax.vmap`` of `Structure.with_nodes`: an axis before that of the pairs)."""
    if structure._values is None:
        return False
    if any(isinstance(leaf, (jax.core.Tracer, jax.ShapeDtypeStruct)) for leaf in jax.tree_util.tree_leaves(structure)):
        return False
    return all(np.shape(g.length) == (p.slave.size,)
               for p, g in zip(structure.topology.contacts, structure.contact_geometry))


def _summaries(structure) -> list:
    values = structure._params(None, "summary")
    out = []
    for p, g, k in zip(structure.topology.contacts, structure.contact_geometry, _stiffnesses(structure, values)):
        number = (lambda key: _span(np.asarray(values[key])[p.slave] if np.ndim(values[key]) else values[key]))
        laws = [f"method {p.method!r}", f"penalty {number(p.penalty)}",
                "no friction" if p.friction is None else f"friction {number(p.friction)}", f"{p.sliding} sliding"]
        if isinstance(p.drive, _Rotation):
            axis = "z" if p.drive.axis is None else _vector(np.asarray(values[p.drive.axis]))
            laws.append(f"drive: rotation at omega {float(values[p.drive.omega]):.6g} rad/s about {axis} through "
                        f"{_vector(np.asarray(values[p.drive.centre]))}")
        elif p.drive is not None:
            drive = np.asarray(values[p.drive])
            laws.append(f"drive {_vector(drive)}" if drive.ndim == 1 else
                        f"drive: a field, |V| {_span(np.linalg.norm(drive[p.slave], axis=-1))} at the slave nodes")
        slave = f"{p.facets.shape[0]} {p.segment.name} slave facets"
        lone = f", {p.removed.size} slave nodes without pair (beyond the master)" if p.removed.size else ""
        facing = ~np.isnan(p.reach)                         # large sliding pairs the points beyond the master too
        if not facing.all():
            lone += f", {np.count_nonzero(~facing)} of them beyond the master (paired: large sliding)"
        largest = _number(p.reach[facing].max()) if facing.any() else "none (no pair faces the master)"
        if p.rigid is not None:
            master = f"master: the rigid {p.shape} {p.rigid!r}, the largest distance to it {largest}"
            if p.turn is not None:
                axis = "z" if p.turn.axis is None else _vector(np.asarray(values[p.turn.axis]))
                master += f", turned by {float(values[p.turn.angle]):.6g} rad about {axis} through its point"
            g0 = _rigid(p.shape, g.position, _values_of(p, values))[0]
        else:
            facets = structure.topology.declarations[p.contact].found["master"].shape[0]
            under = np.unique(np.sort(p.master[facing], axis=1), axis=0).shape[0]
            master = (f"master: {facets} {p.master_type} facets, {under} of them under a pair; the largest distance "
                      f"from a slave {'point' if p.points is not None else 'node'} to its closest point {largest}")
            g0 = g.gap
        geometry = _span(np.asarray(_averaged(p, g, g0)))
        gaps = f"gap of the geometry {geometry}"
        given = None if p.gap is None else _span(np.asarray(take(values[p.gap], p.slave)))
        if given is not None:
            gaps += f", replaced by the given gap {given}"
        out.append((f"contact {p.contact!r}: {', '.join(laws)}\n"
                    f"  {p.slave.size} pairs on {slave}{lone}\n"
                    f"  {master}\n"
                    f"  {gaps}\n"
                    f"  stiffness of a pair {_span(np.asarray(k))} (force per length)",
                    _headline(p, values, geometry, given)))
    return out


def _headline(p, values, geometry: str, given: str | None) -> str:
    """The line of a contact in the journal (`_summary` with ``short``)."""
    without = f" ({_say.count(p.removed.size)} slave nodes without pair)" if p.removed.size else ""
    parts = [_say.counted(p.slave.size, "pair") + without]
    if p.method != "penalty":
        parts.append(f"method {p.method!r}")
    number = (lambda key: _span(np.asarray(values[key])[p.slave] if np.ndim(values[key]) else values[key]))
    parts.append(f"penalty {number(p.penalty)}")
    if p.friction is not None:
        parts.append(f"friction {number(p.friction)}")
    if p.sliding != "small":
        parts.append(f"{p.sliding} sliding")
    parts.append(f"gap {geometry}" if given is None else f"given gap {given} (geometry {geometry})")
    if isinstance(p.drive, _Rotation):
        axis = "z" if p.drive.axis is None else _axis(np.asarray(values[p.drive.axis]))
        parts.append(f"drive {float(values[p.drive.omega]):.3g} rad/s about {axis}")
    elif p.drive is not None:
        drive = np.asarray(values[p.drive])
        parts.append(f"drive {_vector(drive)}" if drive.ndim == 1 else "drive: a field")
    if p.rigid is not None:
        parts.append(f"on the rigid {p.shape} {p.rigid!r}")
    return f"contact {p.contact!r}: {', '.join(parts)}"


def _number(value) -> str:
    return f"{float(value):.3g}"


def _span(values) -> str:
    """``"a"`` for a number or equal values, ``"a to b"`` otherwise (their min and max), 3 digits."""
    values = np.asarray(values, dtype=np.float64)
    low, high = (float(values.min()), float(values.max())) if values.size else (0.0, 0.0)
    return _number(low) if _number(low) == _number(high) else f"{_number(low)} to {_number(high)}"


def _vector(value) -> str:
    return "(" + ", ".join(f"{float(v):.6g}" for v in value) + ")"


def _axis(value) -> str:
    """An axis of rotation in the line of a contact (`_headline`): ``"z"``, ``"-x"``... along a coordinate axis, else
    its vector."""
    value = np.asarray(value, dtype=np.float64)
    length = float(np.linalg.norm(value))
    for i, name in enumerate("xyz"[:value.size]):
        for sign in (1.0, -1.0):
            if length > 0.0 and np.allclose(value / length, sign * np.eye(value.size)[i], rtol=0.0, atol=1e-12):
                return name if sign > 0 else "-" + name
    return _vector(value)


def _shifted(gap, k, multipliers):
    """The gaps [p] of the law of the pairs: ``gap`` itself, or with the multipliers of a contact of method
    ``"augmented"`` (a `_Multipliers`) the gap minus the normal multiplier over the stiffness ``k`` [p] of each pair
    (where k > 0), so that the normal force of the law, k <-(g - L / k)>, is <L - k g>."""
    if multipliers is None:
        return gap
    return gap - multipliers.normal / jnp.where(k > 0.0, k, 1.0)


def _energy(structure, params, u, state=()):
    """E_c(params, u), the contact energy of the nodal displacements ``u`` [n_nodes, d] given the ``state`` of the hook
    (``()``, or a `_Lagrange`: the multipliers of the contacts of method ``"augmented"``): the ``energy`` of the hook
    (`ContactState.energy` for the user), sum 1/2 k <-g>^2 over the pairs, sum 1/(2 k) <L - k g>^2 = 1/2 k <-(g - L /
    k)>^2 where they have a multiplier L; ``params``: the named values, merged."""
    multipliers = _split(state)[1] or (None,) * len(structure.topology.contacts)
    pieces = zip(structure.topology.contacts, structure.contact_geometry, _stiffnesses(structure, params), multipliers)
    return sum(law.energy(_shifted(_gaps(p, g, u, params), k, m), k) for p, g, k, m in pieces)


# ---------------------------------------------------------------------------------------- the hook
class _Hook(NamedTuple):
    """The contact seen by `analysis.static_analysis`: global functions (see the module, "The hook of the
    analysis"), static arguments of its compiled equilibrium."""

    rest: Callable
    forces: Callable
    update: Callable
    bound: Callable
    energy: Callable | None
    trial: Callable | None = None
    check: Callable | None = None
    uzawa: Callable | None = None
    scales: Callable | None = None
    bordered: Any = None
    steady: bool = False


class _Multipliers(NamedTuple):
    """The multipliers of the pairs of a contact of method ``"augmented"`` or ``"lagrange"``, forces as those of the
    law: normal [p] and, with friction, tangential [p, d] (None without), the normal and tangential forces of the
    pairs at their last update (`_uzawa`; zero at rest), or the solution of the bordered system of the increment
    (``"lagrange"``, `_BORDERED`: the start of the next increment). Those of the whole pair: in large sliding, where
    a pair whose points are partly beyond a free edge of the master takes the share of its weight that is not
    (`_Slid.share`), its forces are its share times those of its multipliers (`_laws`), and an update divides them
    by it (`_updates`), so that the shifts of the law are over the stiffness k of the whole pair and the test of the
    update is |g| / h whatever the share."""

    normal: jax.Array
    tangential: Any


class _Lagrange(NamedTuple):
    """The state of the hooks of a structure with a contact of method ``"augmented"`` (`_AUGMENTED`,
    `_AUGMENTED_PAIRS`) or ``"lagrange"`` (`_EXACT`): ``pairs``, the state of the pairs as without multipliers (``()``
    for `_AUGMENTED`; per contact the plastic slips [p, d] or a `_Slide` for `_AUGMENTED_PAIRS`, the plastic slips for
    `_EXACT`), and ``multipliers``, per contact a `_Multipliers` (methods ``"augmented"`` and ``"lagrange"``) or None
    (method ``"penalty"``): the unknowns of the outer fixed point of `analysis.static_analysis`, or the multipliers of
    the bordered system (the start of the increment, then its solution)."""

    pairs: Any
    multipliers: tuple


def _split(state) -> tuple:
    """(the state of the pairs, the multipliers per contact) of a state of a hook: ``(state, None)`` without a contact
    of method ``"augmented"``."""
    return (state.pairs, state.multipliers) if isinstance(state, _Lagrange) else (state, None)


def _augmented(structure) -> bool:
    """Whether a contact of ``structure`` is of method ``"augmented"``."""
    return any(p.method == "augmented" for p in structure.topology.contacts)


def _tied(structure, contact_tol: float, bounded: bool = True):
    """The WARNING of an implicit transient analysis whose contacts of method ``"augmented"`` have nodes tied together
    by linear relations (a constraint, a bond, a connection) where a time step does not bound their resistance as a
    whole (`_coupled` bounds the groups of tied slave nodes): their names, why and what to do (text); None without, or
    at `TIED_TOL` and below. Not bounded: a contact on the points of quadratic facets (`_Pairs.points`) whose nodes are
    tied, a slave node tied to a master node (their relative motion may then resist much more than either), a group
    of more than `TIED_ROWS` rows; any tied nodes without ``bounded`` (a reduced model, whose step keeps the diagonal
    of its compliance); and the contacts whose nodes are tied to those of the first and of the last. Two nodes are tied
    where they follow one free dof (a column of T with two entries above `_TIED_ENTRY`); the components of one node (a
    support in a frame) tie no node to another."""
    contacts = [p for p in structure.topology.contacts if p.method == "augmented"]
    dofmap = structure.dofmap
    if not contacts or dofmap._relations is None or contact_tol <= TIED_TOL:
        return None
    d = dofmap.dofs_per_node
    T = dofmap._transform()

    def nodes_of(p, sides):
        parts = {"slave": (p.slave, p.carriers and p.carriers[0]), "master": (p.master, p.surface)}
        found = [np.ravel(a) for side in sides for a in parts[side] if a is not None]
        return np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)

    def followed(nodes):
        """(free dof, node) of the nodes, where T reaches it."""
        block = T[(d * nodes[:, None] + np.arange(d)).ravel()].tocoo()
        return np.unique(np.stack([block.col, nodes[block.row // d]])[:, np.abs(block.data) > _TIED_ENTRY], axis=1)

    groups = _tied_groups(structure) if bounded else None
    names = set() if groups is None else set(groups.oversized)
    everything = followed(np.unique(np.concatenate([nodes_of(p, ("slave", "master")) for p in contacts])))
    tying = everything[:, np.bincount(everything[0])[everything[0]] > 1]        # (free dof, node): the dof ties nodes
    tied = np.unique(tying[1])
    unbounded = [p for p in contacts if (p.points is not None or not bounded) and np.isin(
        nodes_of(p, ("slave", "master")), tied).any()]
    if unbounded:                                       # and the contacts whose nodes these tie (no group bounds them)
        own = np.concatenate([nodes_of(p, ("slave", "master")) for p in unbounded])
        reached = tying[1][np.isin(tying[0], tying[0][np.isin(tying[1], own)])]
        names.update(p.contact for p in contacts if np.isin(nodes_of(p, ("slave", "master")), reached).any())
    slaves = followed(np.unique(np.concatenate([nodes_of(p, ("slave",)) for p in contacts])))
    for p in contacts:                                  # a master node and a slave node that follow one free dof
        own = nodes_of(p, ("master",))
        masters = followed(own) if own.size else np.zeros((2, 0), np.int64)
        crossed = np.isin(slaves[0], masters[0]) & ~np.isin(slaves[1], own)
        if crossed.any():
            names.add(p.contact)
            names.update(q.contact for q in contacts if np.isin(nodes_of(q, ("slave",)), slaves[1][crossed]).any())
    if not names:
        return None
    return (f"relations between displacements (a constraint, a bond, a connection) tie nodes of the contacts "
            f"{sorted(names)} of method 'augmented' together where a time step does not bound their resistance as a "
            f"whole (the points of quadratic facets, a slave node to a master node, or a group of more than "
            f"{TIED_ROWS} rows): the contact forces of a step may then be off by much more than "
            f"contact_tol={contact_tol:g} of the largest one; give transient_settings(contact_tol={TIED_TOL:g}), or "
            "take method='lagrange' where the gaps of these nodes are independent")


def _multiplied(structure) -> bool:
    """Whether a contact of ``structure`` has multipliers (method ``"augmented"`` or ``"lagrange"``): its state is then
    a `_Lagrange`."""
    return any(p.method != "penalty" for p in structure.topology.contacts)


def _rest_multipliers(structure) -> tuple:
    """The multipliers at rest: per contact of method ``"augmented"`` or ``"lagrange"`` zeros [p] (and [p, d] with
    friction), None for the others."""
    d = structure.dofmap.dofs_per_node
    return tuple(None if p.method == "penalty" else
                 _Multipliers(jnp.zeros(p.slave.size), None if p.friction is None else jnp.zeros((p.slave.size, d)))
                 for p in structure.topology.contacts)


def _rest(structure, params):
    """The state at rest of the frictionless contact in small sliding: none, ``()``; with a contact of method
    ``"augmented"`` (`_AUGMENTED`), a `_Lagrange` of no state of the pairs and zero multipliers."""
    return _Lagrange((), _rest_multipliers(structure)) if _augmented(structure) else ()


def _forces(structure, params, u, state):
    """The contact forces on the nodes [n_nodes, d], -grad E_c (the penalty has no state but the multipliers of the
    contacts of method ``"augmented"``)."""
    return -jax.grad(_energy, argnums=2)(structure, params, u, state)


def _update(structure, params, u, state):
    """The state at the end of an increment: unchanged (the frictionless penalty has none); with the multipliers of
    method ``"augmented"``, their update at ``u`` (`_uzawa`), the start of the next increment."""
    if not isinstance(state, _Lagrange):
        return state
    return state._replace(multipliers=_uzawa(structure, params, u, state))


def _bound(structure, params, z, state):
    """A bound of |H| z for the Jacobian H of -forces in u and a nodal field ``z`` >= 0, symmetric (the round-off floor
    of the linear solvers of `analysis.static_analysis`): every pair taken closed, with the absolute values of the
    coefficients of its gap, k |n| |n| (with points, those of the mean, `_averaged`); with friction, every pair also
    stuck and the coupling of the sliding ones: (1 + mu) k (a_n + a_t)^2 / 2 with a_n the absolute coefficients of the
    gap and a_t those of the elastic slip (each entry of I - n n is at most 1 in absolute value), since the tangent of a
    pair holds k in its normal and tangential blocks (less where it slides) and mu k in the block of its tangential
    force in its gap (sliding). In large sliding (``state`` the `_Slide` of the contact), the facet of a pair is any
    of its candidates: its master term is `_BULGE` times the largest z on their nodes (a bound of sum |N_a| z_a on
    any of them), and a_n is a_t (no normal: it turns); the smoothed normal couples a pair to the nodes around its
    facet by terms of N alpha / h, small beside k, that the bound leaves out: it bounds the largest entry of |H| z,
    which sets the floor. The multipliers of method ``"augmented"`` change nothing: the tangent of a pair is that of
    the penalty."""
    pairs = _split(state)[0]
    states = pairs if pairs else (None,) * len(structure.topology.contacts)

    def closed(v):
        total = 0.0
        pieces = zip(structure.topology.contacts, structure.contact_geometry, _stiffnesses(structure, params), states)
        for p, g, k, slide in pieces:
            spread = _slave_motion(p, v, absolute=True)
            mu = take(params[p.friction], p.slave) if p.friction is not None else 0.0
            if p.sliding == "large":                # any candidate: sum |N_a| <= _BULGE times the largest of v there
                nodes = jnp.asarray(p.surface)[slide.candidates].reshape(slide.candidates.shape[0], -1)
                spread = spread + _BULGE[p.surface_ref.name] * jnp.max(v[nodes], axis=1)
                along = _averaged(p, g, jnp.sum(spread, -1))
                total = total + 0.5 * jnp.sum((1.0 + mu) * k * (2.0 * along) ** 2)
                continue
            normal = _normal(p, g, params)
            if p.rigid is None:
                spread = spread + jnp.einsum("pa,pai->pi", jnp.abs(p.N), v[p.master])
            across = _averaged(p, g, jnp.sum(spread * jnp.abs(normal), -1))
            if p.friction is None:
                total = total + 0.5 * jnp.sum(k * across ** 2)
            else:
                along = _averaged(p, g, jnp.sum(spread, -1))
                total = total + 0.5 * jnp.sum((1.0 + mu) * k * (across + along) ** 2)
        return total
    return jax.grad(closed)(z)


def _springs(structure, z, stiffnesses, pairing=None):
    """|K_s| z [n_nodes, d] for a nodal field ``z`` >= 0 [n_nodes, d], K_s the stiffness of the springs of every pair
    closed and stuck, normal and tangential: sum over the pairs of k B^T B, B the motion of its slave node relative to
    the point of its master facet, (I, -N_a I) on the slave node and the master nodes (the slave node alone against a
    rigid master), ``stiffnesses`` per contact k [p] (`_stiffnesses`). It bounds the stiffness of the contact at any
    state in the order of symmetric matrices (a pair open has none, a frictionless one k b b^T with b = B^T n, a
    sliding one less than stuck), whatever the normal (a rigid turned by its values), so that z . |K_s| z with z =
    M^-1/2 (lumped) bounds Gershgorin's row sums of M^-1/2 K_s M^-1/2, Weyl's term of the springs in the stable step
    of central differences (`analysis._explicit`); in large sliding the terms of the turning normal, of the order of
    k g / h beside k (the penetration over the size of a facet), are left out. The master facet of a pair is that of
    its pairing at the build (in large sliding the closest point at rest), or with ``pairing`` (per contact None, or
    in large sliding its current master nodes [P, n] and their shape functions at the contact points [P, n]) the one
    given: the check of the stable step as the slaves slide (`analysis._transient_system`). The pairs are slave nodes:
    central differences take the linear cells, whose slave facets have no points (refused otherwise)."""
    pairing = pairing or (None,) * len(structure.topology.contacts)

    def stuck(z):
        total = 0.0
        for p, k, given in zip(structure.topology.contacts, stiffnesses, pairing):
            if p.points is not None:
                raise ValueError(f"the contact {p.contact!r} pairs points of quadratic facets: the bound of its "
                                 "springs takes the pairs of slave nodes (the linear cells of central differences)")
            spread = z[p.slave]
            if p.rigid is None:
                master, N = (p.master, p.N) if given is None else given
                spread = spread + jnp.einsum("pa,pai->pi", jnp.abs(N), z[master])
            total = total + 0.5 * jnp.sum(k[:, None] * spread ** 2)
        return total
    return jax.grad(stuck)(z)


def _springs_term(structure, params, pairing=None):
    """Weyl's term of the contact springs in a bound of omega_max^2 of the lumped model (without gradient): the
    largest of Gershgorin's row sums of M^-1/2 K_s M^-1/2 on the free dofs, M the lumped mass and K_s the springs of
    every pair closed and stuck at the values ``params`` (`_springs`, the master facets of the build or of
    ``pairing``); with linear relations, M_q^-1/2 |T|^T |K_s| |T| M_q^-1/2, M_q = T^T M T (diagonal: central
    differences, the only scheme that takes this term, its room, refuse a contact when it is not,
    `analysis._explicit._related`)."""
    structure, params, pairing = jax.lax.stop_gradient((structure, params, pairing))
    dofmap = structure.dofmap
    if dofmap._relations is not None:         # on T^T M_L T (diagonal: `analysis._explicit._related`), |T| bounds T
        s = 1.0 / jnp.sqrt(structure._lumped_mass(params).diagonal())          # M_q^-1/2 1 on the free dofs
        springs = _springs(structure, dofmap._expand(s, absolute=True), _stiffnesses(structure, params), pairing)
        return jnp.max(s * dofmap._project(springs, absolute=True))
    masses = structure._lumped(params).reshape(-1)                                   # [n_dofs], every dof
    scale = dofmap.expand(1.0 / jnp.sqrt(dofmap.restrict(masses)))              # M^-1/2 1, zero on the held dofs
    rows = scale * _springs(structure, scale, _stiffnesses(structure, params), pairing)
    return jnp.max(dofmap.restrict(rows))


def _kinematics(structure, params, u, state, at=None, multipliers=None) -> tuple:
    """``(motion, (shares, slid))``: per contact (the gaps [p], the elastic slips [p, d]) for the nodal displacements
    ``u`` and the states ``state`` (one per contact: the plastic slips [p, d] in small sliding, both affine in u,
    `_pair_motion` of `_motion`; a `_Slide` in large sliding, `_slid`); per contact the shares [p] of the weights of the
    pairs (1 but in large sliding: `_Slid.share`, without gradient) and the `_Slid` of large sliding (None in small
    sliding). With ``at`` (the nodal displacements of the configuration, equal to ``u``), large sliding at ``at`` with
    the virtual motion ``u`` (`_slid`): its derivative in ``u`` is the virtual work of the forces (`_pair_forces`). With
    ``multipliers`` (per contact a `_Multipliers` or None), the elastic slip of a contact with tangential multipliers
    L_T is measured from an anchor shifted by L_T / k inside the projector (the plastic slip plus L_T / k in small
    sliding, the elastic slip at the previous contact point minus L_T / (k share) in large sliding), so that its trial
    force -k e is L_T, projected on the tangent plane, minus k times its elastic slip; its gap is the gap (the normal
    multiplier is taken by `_laws`)."""
    contacts = structure.topology.contacts
    multipliers = multipliers or (None,) * len(contacts)
    tangential = any(m is not None and m.tangential is not None for m in multipliers)
    stiffnesses = _stiffnesses(structure, params) if tangential else (None,) * len(contacts)
    motion, shares, slid = [], [], []
    for p, g, s, m, k in zip(contacts, structure.contact_geometry, state, multipliers, stiffnesses):
        lagrange = None if m is None or m.tangential is None else (m.tangential, k)
        if p.sliding == "large":
            moved = _slid(p, g, u, params, s, lagrange=lagrange) if at is None else \
                _slid(p, g, at, params, s, virtual=u, lagrange=lagrange)
            motion.append((moved.gap, moved.elastic))
            shares.append(jax.lax.stop_gradient(moved.share))
            slid.append(moved)
        else:
            anchor, turned = _anchored(p, params, s)
            anchor = anchor if lagrange is None else anchor + m.tangential / jnp.where(k > 0.0, k, 1.0)[:, None]
            motion.append(_pair_motion(p, g, params, _motion(p, u), anchor, turned))
            shares.append(None)
            slid.append(None)
    return motion, (shares, slid)


def _laws(structure, params, motion, shares, multipliers=None, steady=False, stiffnesses=None, velocities=None) -> list:
    """Per contact, (k [p], N [p], t [p, d], sliding [p], gap [p]) of its pairs from their ``motion`` (gaps and elastic
    slips, `_kinematics`) and ``shares``: the stiffness (times the share of its weight in large sliding; ``stiffnesses``
    those of `_stiffnesses` computed before, None: computed here), the normal
    force k <-g>, the tangential force of Coulomb's law (`elements.contact.coulomb`, mu the value of the slave node;
    none without friction), whether the pair is on the sliding side of the law (an open pair, and a closed one without
    friction, included) and the gap of the law (closed where negative). With the ``multipliers`` of a contact of method
    ``"augmented"`` (a `_Multipliers`), the gap of the law is shifted by them over the stiffness of the whole pair
    (`_shifted`): N = share <L_N - k g>; its elastic slips are those of `_kinematics` with the same multipliers.
    ``steady`` (the static analysis of a contact with a drive): the pairs of a contact with a drive along their master
    slide steadily, t = mu N PV / |PV| (`_moving`), whatever their elastic slip; ``velocities``, per contact the drives
    V [p, d] of its pairs instead of those of the values (`_pair_damping`), None: those of the values."""
    out = []
    contacts = structure.topology.contacts
    multipliers = multipliers or (None,) * len(contacts)
    velocities = velocities or (None,) * len(contacts)
    stiffnesses = _stiffnesses(structure, params) if stiffnesses is None else stiffnesses
    pieces = zip(contacts, structure.contact_geometry, stiffnesses, motion, shares, multipliers, velocities)
    for p, g, k, (gap, e), share, m, V in pieces:
        gap = _shifted(gap, k, m)
        k = k if share is None else k * share
        N = k * law.penetration(gap)
        if p.friction is None:
            t, sliding = jnp.zeros_like(e), jnp.ones(N.shape, dtype=bool)
        else:
            mu = take(params[p.friction], p.slave)
            t, sliding = law.coulomb(-k[:, None] * e, mu * N)
            if steady and p.drive is not None:
                direction, moving = _moving(p, g, params, V)
                t = jnp.where(moving[:, None], (mu * N)[:, None] * direction, t)
                sliding = sliding | moving
        out.append((k, N, t, sliding, gap))
    return out


def _rest_states(structure, params, at=None):
    """The state at rest of the hook `_PAIRS`, per contact: no plastic slip, zeros [p, d], in small sliding; in large
    sliding a `_Slide`, its candidates searched at rest (or at the nodal displacements ``at``: `Structure.
    contact_state`), its contact points the closest points at rest among the candidates found at rest, no slip. With a
    contact of method ``"augmented"`` or ``"lagrange"`` (`_AUGMENTED_PAIRS`, `_EXACT`), a `_Lagrange` of these and zero
    multipliers."""
    d, n = structure.dofmap.dofs_per_node, structure.dofmap.n_nodes
    out = []
    for p, g in zip(structure.topology.contacts, structure.contact_geometry):
        none = _rest_slips(p, d)
        if p.sliding != "large":
            out.append(none)
            continue
        zero = jnp.zeros((n, d))
        candidates = _searched(p, g, zero)
        facet, xi, *_ = _reach(p, g, zero, candidates)
        out.append(_Slide(candidates if at is None else _searched(p, g, at), facet, xi, none, none))
    return _Lagrange(tuple(out), _rest_multipliers(structure)) if _multiplied(structure) else tuple(out)


class _PairLaw(NamedTuple):
    """The law of the pairs at their relative motions (`_pair_law`). ``force`` [n_pairs, d]: the forces of the pairs
    on their relative motions r, the work of their normal and tangential forces on their gaps and elastic slips, n N +
    (I - n n) t (the nodal forces are G^T force, `_relative_rows`); ``state``: the state of the hook at the end of the
    increment (per contact the plastic slips s + e + t / k, the multipliers of the update); per contact ``motion``,
    the gaps [p] and the elastic slips [p, d] of its pairs, and ``laws``, those of `_laws` (k, N, t, sliding, the gap
    of the law)."""

    force: jax.Array
    state: Any
    motion: list
    laws: list


def _pair_law(structure, params, r, state, steady=False, at=None, stiffnesses=None, velocities=None) -> _PairLaw:
    """The law of the pairs of ``structure`` (every contact in small sliding on linear facets, `_on_rows`) at their
    motions relative to their masters ``r`` [n_pairs, d] = G u (`_relative_rows`, `_moved`), given the state of the
    hook at the start of the increment ``state`` (``()`` or a `_Lagrange` of no slips: the anchors at zero; per contact
    the plastic slips [p, d]; a `_Lagrange` of these and the multipliers), the values ``params`` (merged): one pair at
    a time, its gap and its elastic slip from its own r (`_pair_motion`: the translation of a rigid master from its
    values, the anchor shifted by the tangential multipliers), its normal and tangential forces (`_laws`: the penalty,
    Coulomb's radial return, the multipliers of methods ``"augmented"`` and ``"lagrange"``), its force on r (their
    work, n N + (I - n n) t: the pullback of its kinematics) and its state at the end of the increment (`_slips`, and
    the multipliers of the update, `_updates`). The nodal forces are G^T force: the hooks of a structure whose pairs
    are rows take them (`_pair_forces`, `_stuck_forces`, `_updated`, `_uzawa`, `_state`), and the reduced model takes
    the same law at G B q (step R1 of the plan ``docs/plans/2026-11-27-pin-disc.md``). Its tangent is block diagonal,
    d forward derivatives (`_pair_tangent`). ``steady``: that of `_laws` (the static analysis of a contact with a
    drive). With ``at`` (relative motions [n_pairs, d]), the trial of the predictor instead (`_trials`: the pairs
    closed or touching at ``at`` taken stuck, the forces affine in r). ``stiffnesses``: per contact the stiffnesses
    of its pairs (`_stiffnesses`) computed before (the transient of a reduced model, once per analysis: they read E of
    every cell), None: computed here. ``velocities`` [n_pairs, d]: the drives V of the pairs instead of those of the
    values, read by the steady sliding (`_moving`; the damping of the slip, `_pair_damping`), None: those of the values.
    Raises where a contact is not rows (`_check_rows`)."""
    _check_rows(structure)
    contacts, d = structure.topology.contacts, structure.dofmap.dofs_per_node
    pairs, multipliers = _split(state)
    starts = pairs if pairs else tuple(_rest_slips(p, d) for p in contacts)
    held = [_anchored(p, params, s) for p, s in zip(contacts, starts)]
    listed = multipliers or (None,) * len(contacts)
    stiffnesses = _stiffnesses(structure, params) if stiffnesses is None else stiffnesses
    anchors = [s if m is None or m.tangential is None else s + m.tangential / jnp.where(k > 0.0, k, 1.0)[:, None]
               for (s, _), m, k in zip(held, listed, stiffnesses)]
    ends = np.cumsum([p.slave.size for p in contacts])[:-1]

    def local(x):
        return [_pair_motion(p, g, params, piece, a, turned)
                for p, g, piece, a, (_, turned) in zip(contacts, structure.contact_geometry, jnp.split(x, ends),
                                                       anchors, held)]

    motion, pullback = jax.vjp(local, r)
    shares = (None,) * len(contacts)
    drives = None if velocities is None else jnp.split(velocities, ends)
    laws = _laws(structure, params, motion, shares, multipliers, steady, stiffnesses, drives)
    if at is None:
        forces = [(N, t) for _, N, t, _, _ in laws]
    else:
        forces = _trials(structure, params, motion, shares, local(jax.lax.stop_gradient(at)), multipliers, steady,
                         stiffnesses, drives)
    slips = tuple(_settled(p, g, params, start, _slips(s, e, t, k, m, whole), sliding)
                  for p, g, start, (s, _), (_, e), (k, _, t, sliding, _), m, whole
                  in zip(contacts, structure.contact_geometry, starts, held, motion, laws, listed, stiffnesses)) \
        if pairs else ()
    end = slips if multipliers is None else _Lagrange(slips, _updates(multipliers, laws, shares))
    return _PairLaw(pullback(forces)[0], end, motion, laws)


def _pair_tangent(structure, params, r, state, steady=False, at=None, stiffnesses=None, statuses=False):
    """The tangent of the law of the pairs at their relative motions ``r`` [n_pairs, d] (`_pair_law`, the same
    arguments; with ``at``, that of its trial, affine in r): d force_i / d r_i [n_pairs, d, d], block diagonal (the
    force of a pair depends on its own relative motion only), by one linearization of the law and d forward
    derivatives of it, the component j of every pair at once; minus G^T blockdiag(it) G is the stiffness of the contact
    on the nodal displacements (the Newton steps of the reduced model, on the rows of the pairs: `analysis._reduced`).
    With ``statuses``, ``(tangent, the statuses of the pairs there [n_pairs] int, `_statuses`)``."""
    d = r.shape[-1]

    def force(x):
        found = _pair_law(structure, params, x, state, steady, at, stiffnesses)
        return found.force, found.laws

    _, linear, laws = jax.linearize(force, r, has_aux=True)
    tangent = jnp.stack([linear(jnp.zeros_like(r).at[:, j].set(1.0)) for j in range(d)], axis=-1)
    return (tangent, _statuses(laws)) if statuses else tangent


def _pair_damping(structure, params, r, state, at=None, stiffnesses=None):
    """The damping of the slip of the pairs in steady sliding at their relative motions ``r`` [n_pairs, d] (`_pair_law`
    with ``steady=True``, the other arguments the same; with ``at``, its trial): d force_i / d V_i [n_pairs, d, d], V_i
    the drive of pair i at r fixed (`_velocity`), block diagonal, by one linearization of the law in the drives
    (``velocities`` of `_pair_law`) and d forward derivatives of it, as `_pair_tangent` in r. A transient slides along
    P(V - r'), its friction mu N P(V - r') / |P(V - r')|: this is minus its derivative in r' at r' = 0, mu N / |PV| (P -
    s s^T) for a pair that slides steadily (s = PV / |PV|; P and not I: a normal velocity does not turn the sliding),
    zero in plane (P = s s^T), for an open pair, a still one (|PV| at most `STILL` |V|), a pair without friction or of
    a contact without a drive. C_T = C + G^T blockdiag(it) G (`analysis.linearize`, ``slip_damping=True``). Finite
    where |PV| is small (`_moving` divides by it where it moves, `_length` is safe at zero), its derivatives too."""
    d = r.shape[-1]
    drives = [_velocity(p, g, params) if p.drive is not None else jnp.zeros((p.slave.size, d), r.dtype)
              for p, g in zip(structure.topology.contacts, structure.contact_geometry)]

    def force(V):
        return _pair_law(structure, params, r, state, True, at, stiffnesses, V).force

    _, linear = jax.linearize(force, jnp.concatenate(drives).astype(r.dtype))
    return jnp.stack([linear(jnp.zeros_like(r).at[:, j].set(1.0)) for j in range(d)], axis=-1)


def _statuses(laws) -> jax.Array:
    """The status of every pair [n_pairs] int32 from the ``laws`` of the contacts (`_laws`): the index in `STATUSES`,
    `OPEN`, `STUCK` or `SLIDING` (closed where the gap of the law is negative)."""
    return jnp.concatenate([jnp.where(closing < 0.0, jnp.where(sliding, SLIDING, STUCK), OPEN).astype(jnp.int32)
                            for _, _, _, sliding, closing in laws])


def _rows_law(structure, params, u, state, steady=False, at=None) -> tuple:
    """The law of the pairs (`_pair_law`) at r = G u of the nodal displacements ``u`` (with ``at`` nodal too, its
    trial at G at), and G^T (``force -> [n_nodes, d]``, the pullback of `_moved`): the hooks of a structure whose pairs
    are rows (`_on_rows`)."""
    r, pullback = jax.vjp(lambda v: _moved(structure, v), u)
    found = _pair_law(structure, params, r, state, steady, None if at is None else _moved(structure, at))
    return found, lambda force: pullback(force)[0]


def _pair_forces(structure, params, u, state, steady=False):
    """The contact forces on the nodes [n_nodes, d] of the hook `_PAIRS`, given the states ``state`` at the start of
    the increment: (dg/du)^T N + (de/du)^T t, the work of the normal and tangential forces of the pairs on their gaps
    and elastic slips (with the multipliers of the state, `_AUGMENTED_PAIRS`); ``steady``: that of `_laws`. Where the
    pairs are rows (`_on_rows`), G^T times the forces of the law of the pairs at r = G u (`_pair_law`)."""
    if _on_rows(structure):
        found, transposed = _rows_law(structure, params, u, state, steady)
        return transposed(found.force)
    pairs, multipliers = _split(state)
    motion, pullback, (shares, _) = jax.vjp(lambda v: _kinematics(structure, params, v, pairs, u, multipliers), u,
                                            has_aux=True)
    laws = _laws(structure, params, motion, shares, multipliers, steady)
    return pullback([(N, t) for _, N, t, _, _ in laws])[0]


def _trials(structure, params, motion, shares, chosen, multipliers, steady=False, stiffnesses=None,
            velocities=None) -> list:
    """Per contact the trial forces (N [p], t [p, d]) of its pairs at their ``motion`` (gaps and elastic slips) and
    ``shares`` (`_kinematics`): the pairs closed or touching at the motion ``chosen`` (their gap of the law <= 0) taken
    stuck, N = -k g and t = -k e of the law (with the multipliers of the state, g and e shifted by them, `_laws`), the
    others none: affine in the motion (`_stuck_forces`). ``steady``: the pairs of a contact with a drive along their
    master taken sliding steadily instead, t = mu (-k g) PV / |PV| (`_moving`). ``stiffnesses`` and ``velocities``:
    those of `_laws`."""
    forces = []
    stiffnesses = _stiffnesses(structure, params) if stiffnesses is None else stiffnesses
    pieces = zip(structure.topology.contacts, structure.contact_geometry, stiffnesses, motion, shares, chosen,
                 multipliers or (None,) * len(motion), velocities or (None,) * len(motion))
    for p, g, k, (gap, e), share, (chosen_gap, _), m, V in pieces:
        touching = _shifted(chosen_gap, k, m) <= 0.0
        gap = _shifted(gap, k, m)
        k = k if share is None else k * share
        t = -k[:, None] * e
        if steady and p.drive is not None and p.friction is not None:
            direction, moving = _moving(p, g, params, V)
            t = jnp.where(moving[:, None], (take(params[p.friction], p.slave) * -k * gap)[:, None] * direction, t)
        t = jnp.where(touching[:, None], t, 0.0) if p.friction is not None else jnp.zeros_like(e)
        forces.append((jnp.where(touching, -k * gap, 0.0), t))
    return forces


def _stuck_forces(structure, params, u, state, at, steady=False):
    """The trial of the hook `_PAIRS`: the forces of the pairs that are closed or touching (g <= 0) at the nodal
    displacements ``at``, taken stuck, (dg/du)^T (-k g) + (de/du)^T (-k e) on them at ``u`` (the normal term alone
    without friction), given the states ``state``: affine in u in small sliding, their root that of the elastic trial
    of the radial return where those pairs are closed (the predictor of an increment, `analysis.static_analysis`).
    With the multipliers of the state (`_AUGMENTED_PAIRS`), g and e those of the law, shifted by them (`_laws`).
    ``steady``: the pairs of a contact with a drive along their master taken sliding steadily instead, their
    tangential force mu (-k g) PV / |PV| (`_moving`), affine in u too (`_trials`). Where the pairs are rows, G^T
    times the trial of the law of the pairs (`_pair_law` with ``at``)."""
    if _on_rows(structure):
        found, transposed = _rows_law(structure, params, u, state, steady, at)
        return transposed(found.force)
    pairs, multipliers = _split(state)
    motion, pullback, (shares, _) = jax.vjp(lambda v: _kinematics(structure, params, v, pairs, u, multipliers), u,
                                            has_aux=True)
    chosen = _kinematics(structure, params, jax.lax.stop_gradient(at), pairs, multipliers=multipliers)[0]
    return pullback(_trials(structure, params, motion, shares, chosen, multipliers, steady))[0]


def _slips(s, e, t, k, m, whole):
    """The plastic slip [p, d] of the pairs of one contact in small sliding at the end of an increment (`_updated`):
    s + e + t / k from the plastic slip ``s``, the elastic slip ``e`` and the tangential force ``t`` of the law
    (stiffness ``k``); with the tangential multipliers of methods ``"augmented"`` and ``"lagrange"`` (``m``), s + e +
    L_T / k, k ``whole`` that of the whole pair."""
    if m is None or m.tangential is None:
        return s + e + t * (1.0 / jnp.where(k > 0.0, k, 1.0))[:, None]
    return s + e + m.tangential / jnp.where(whole > 0.0, whole, 1.0)[:, None]


def _updated(structure, params, u, state, steady=False):
    """The states of the hook `_PAIRS` at the end of an increment, at its equilibrium ``u``: per contact, the plastic
    slips s + e + t / k (the radial return: s unchanged where it sticks, t = -k e; moved along the trial force where
    it slides; e = 0 at the next start where it is open, t = 0; a pair of no stiffness keeps s + e); in large sliding
    a `_Slide`, the contact points of ``u``, their elastic slips -t / k, the plastic slips as in small sliding, and
    the candidates of the next increment, searched at ``u``. ``steady``: that of `_laws` (t the force of the steady
    sliding of the pairs with a drive). Where the pairs are rows, the update of the law of the pairs (`_pair_law`).

    With the multipliers of method ``"augmented"`` (`_AUGMENTED_PAIRS`, a `_Lagrange`), the multipliers take the forces
    of the law at ``u`` (`_uzawa`: those of the next increment); where they have tangential multipliers L_T (the
    friction), these carry the tangential force from an increment to the next: the plastic slip is s + e + L_T / k, k
    that of the whole pair (the anchor of the shifted elastic slip, so that the next trial force at the same position
    is t, with no elastic slip at the previous contact point), unchanged where the pair sticks exactly (e = -L_T /
    k)."""
    if _on_rows(structure):
        return _pair_law(structure, params, _moved(structure, u), state, steady).state
    pairs, multipliers = _split(state)
    motion, (shares, slid) = _kinematics(structure, params, u, pairs, multipliers=multipliers)
    laws = _laws(structure, params, motion, shares, multipliers, steady)
    out = []
    pieces = zip(structure.topology.contacts, structure.contact_geometry, pairs, motion, laws, slid,
                 multipliers or (None,) * len(laws), _stiffnesses(structure, params))
    for p, g, s, (_, e), (k, _, t, sliding, _), moved, m, whole in pieces:
        if moved is None:
            out.append(_settled(p, g, params, s, _slips(_anchored(p, params, s).slip, e, t, k, m, whole), sliding))
            continue
        inverse = (1.0 / jnp.where(k > 0.0, k, 1.0))[:, None]
        if m is None or m.tangential is None:
            out.append(_Slide(_searched(p, g, u), moved.facet, moved.xi, -t * inverse, s.slip + e + t * inverse))
        else:
            held = m.tangential / jnp.where(whole > 0.0, whole, 1.0)[:, None]      # the shift of the anchor of the slip
            out.append(_Slide(_searched(p, g, u), moved.facet, moved.xi, jnp.zeros_like(t), s.slip + e + held))
    if multipliers is None:
        return tuple(out)
    return _Lagrange(tuple(out), _updates(multipliers, laws, shares))


def _updates(multipliers, laws, shares) -> tuple:
    """The multipliers of an update: per contact of method ``"augmented"`` the normal and, with friction, the tangential
    forces of its pairs (``laws``, `_laws` with the ``multipliers`` given), over their ``shares`` in large sliding
    (those of the whole pair; zero for a pair of no share, wholly beyond the master); None for the others."""
    out = []
    for m, (_, N, t, _, _), share in zip(multipliers, laws, shares):
        if m is None:
            out.append(None)
            continue
        if share is not None:
            some = share > 0.0
            inverse = jnp.where(some, 1.0 / jnp.where(some, share, 1.0), 0.0)
            N, t = N * inverse, t * inverse[:, None]
        out.append(_Multipliers(N, None if m.tangential is None else t))
    return tuple(out)


def _uzawa(structure, params, u, state, steady=False):
    """The update of the multipliers of the augmented Lagrangian at the nodal displacements ``u``, given the ``state``
    of the hook (`_Lagrange`): the multipliers of the forces of the law there (`_updates`), <L_N - k g> and the
    tangential force of Coulomb's law with the trial L_T - k e; at the fixed point L = F(L) a closed pair has no
    penetration and a stuck one no elastic slip. The outer map of `analysis.static_analysis` (the hook's ``uzawa``);
    ``steady``: that of `_laws` (L_T -> mu <L_N - k g> PV / |PV| for the pairs with a drive)."""
    pairs, multipliers = _split(state)
    if not pairs:                                   # `_AUGMENTED`: the frictionless contacts in small sliding
        pieces = zip(structure.topology.contacts, structure.contact_geometry, _stiffnesses(structure, params),
                     multipliers)
        return tuple(None if m is None else _Multipliers(k * law.penetration(_shifted(_gaps(p, g, u, params), k, m)),
                                                         None)
                     for p, g, k, m in pieces)
    if _on_rows(structure):
        return _pair_law(structure, params, _moved(structure, u), state, steady).state.multipliers
    motion, (shares, _) = _kinematics(structure, params, u, pairs, multipliers=multipliers)
    return _updates(multipliers, _laws(structure, params, motion, shares, multipliers, steady), shares)


def _scales(structure, params) -> tuple:
    """(scale, weight), each per contact a `_Multipliers` of the shapes of the multipliers (None for a contact of
    method ``"penalty"``): the unknown of the outer fixed point of `analysis.static_analysis` is the multiplier over
    its scale sqrt(k) (k the stiffness of its pair; 1 for a pair of no stiffness, whose multipliers stay zero), so that
    the Jacobian of that map minus the identity is symmetric without friction (decision
    ``docs/decisions/2026-11-24-contact.md``); weight 1 / (sqrt(k) h), h the size of the slave facets of the pair, so
    that the weighted change of the unknown in an update, |L - F(L)| / (k h), is the penetration |g| / h of a closed
    pair, the elastic slip |e| / h of a stuck one."""
    d = structure.dofmap.dofs_per_node
    scale, weight = [], []
    for p, g, k in zip(structure.topology.contacts, structure.contact_geometry, _stiffnesses(structure, params)):
        if p.method != "augmented":
            scale.append(None)
            weight.append(None)
            continue
        root = jnp.sqrt(jnp.where(k > 0.0, k, 1.0))
        unit = 1.0 / (root * g.length)

        def across(a):
            return None if p.friction is None else jnp.broadcast_to(a[:, None], (a.size, d))

        scale.append(_Multipliers(root, across(root)))
        weight.append(_Multipliers(unit, across(unit)))
    return tuple(scale), tuple(weight)


def _resistance(p: _Pairs, g: _Geometry, params, compliance):
    """1 / the compliance along the normal [P] of the points of one contact (its slave nodes or its paired points),
    from their ``compliance`` [P, d] along the axes; with friction or in large sliding (the pair slips, its normal
    turns), that of the stiffest of the axes free to move if it is larger. Zero where nothing moves."""
    softest = jnp.max(compliance, axis=-1)
    least = jnp.maximum(jnp.sum(_normal(p, g, params) ** 2 * compliance, -1), _OBLIQUE * softest)
    if p.friction is not None or p.sliding == "large":
        least = jnp.minimum(least, jnp.min(jnp.where(compliance > 0.0, compliance, jnp.inf), axis=-1))
    return jnp.where(softest > 0.0, 1.0 / jnp.where(softest > 0.0, least, 1.0), 0.0)


def _resistances(structure, params, compliance, method: str = "augmented") -> tuple:
    """Per contact of method ``method`` (``"augmented"``, or ``"lagrange"``) the stiffness [p] with which the nodes of
    its pairs resist a change of their gaps (and of their slips) in a time step, None for the others, from the
    ``compliance`` [n_nodes, d] of every dof, zero on the held ones, a lower bound D of (K + A)^-1 in the order of
    symmetric matrices, A the inertia and the damping of the step (`analysis.static._compliance`): `_resistance` of the
    diagonal of b D b^T, b the rows of the slave node (or of its point) alone, as the compliance of the master only adds
    to it, or of the master facet where the slave is held. It bounds the stiffness (G (K + A)^-1 G^T)^-1 seen by the
    pairs, gaps off by g being forces off by at most this times |g|, where no relation ties their nodes together: there
    D is the diagonal alone of the bound, and bounds each node, not their motions together (`_tied`). With points
    (`_Pairs.points`), their mean."""
    out = []
    for p, g in zip(structure.topology.contacts, structure.contact_geometry):
        if p.method != method:
            out.append(None)
            continue
        if p.points is None:
            slave = compliance[p.slave]
        else:
            carriers, N_s = p.carriers
            slave = jnp.einsum("Pa,Pai->Pi", jnp.asarray(N_s) ** 2, compliance[carriers])
        found = _resistance(p, g, params, slave)
        if p.rigid is None:
            master = jnp.einsum("Pa,Pai->Pi", jnp.asarray(p.N) ** 2, compliance[p.master])
            found = jnp.where(found > 0.0, found, _resistance(p, g, params, master))
        out.append(_averaged(p, g, found))
    return tuple(out)


class _TiedGroups(NamedTuple):
    """The groups of the pairs of a method whose slave nodes relations tie together (host, `_tied_groups`): G groups of
    at most P pairs on at most F free dofs, padded. ``contact`` [G, P] the contact of each pair (-1: padding), ``pair``
    [G, P] its index in it, ``dofs`` [G, F] the free dofs that their slave nodes follow (0: padding), ``rows`` [G, P,
    d, F] the rows of T of their slave nodes on these dofs (zeros: padding), ``friction`` [G, P] whether the pair has
    friction (its d rows in the coupled compliance, its normal alone without); ``oversized`` the contacts that have a
    group of more than `TIED_ROWS` rows (not bounded: `_tied` says them)."""

    contact: np.ndarray
    pair: np.ndarray
    dofs: np.ndarray
    rows: np.ndarray
    friction: np.ndarray
    oversized: tuple


def _tied_groups(structure, method: str = "augmented") -> _TiedGroups | None:
    """The `_TiedGroups` of the contacts of method ``method`` of ``structure`` whose pairs are on slave nodes (no
    points): the pairs that follow a free dof in common through the relations, each group with two slave nodes or
    more; None without relation or without such a group (host)."""
    dofmap = structure.dofmap
    contacts = structure.topology.contacts
    if dofmap._relations is None:
        return None
    d = dofmap.dofs_per_node
    slots = [np.stack([np.full(p.slave.size, c), np.arange(p.slave.size), p.slave], axis=1)
             for c, p in enumerate(contacts) if p.method == method and p.points is None]
    if not slots:
        return None
    slots = np.concatenate(slots)
    n_slots, n_free = slots.shape[0], dofmap.n_free
    T = dofmap._transform()[(d * slots[:, 2:3] + np.arange(d)).ravel()].tocoo()
    kept = np.abs(T.data) > _TIED_ENTRY
    graph = csr_matrix((np.ones(kept.sum()), (T.row[kept] // d, n_slots + T.col[kept])), shape=(n_slots + n_free,) * 2)
    label = connected_components(graph, directed=False)[1][:n_slots]
    groups, oversized = [], set()
    for found in np.unique(label):
        members = np.flatnonzero(label == found)
        if np.unique(slots[members, 2]).size < 2:
            continue
        width = sum(1 if contacts[c].friction is None else d for c in slots[members, 0])
        if width > TIED_ROWS:
            oversized.update(contacts[c].contact for c in slots[members, 0])
            continue
        groups.append(members)
    if not groups:
        return None if not oversized else _TiedGroups(*(np.zeros((0, 1), np.int64),) * 3, np.zeros((0, 1, d, 1)),
                                                      np.zeros((0, 1), bool), tuple(sorted(oversized)))
    rows = dofmap._transform().tocsr()
    P = max(m.size for m in groups)
    dof_sets = [np.unique(rows[(d * slots[m, 2:3] + np.arange(d)).ravel()].indices) for m in groups]
    F = max(s.size for s in dof_sets)
    contact = np.full((len(groups), P), -1, np.int64)
    pair = np.zeros((len(groups), P), np.int64)
    dofs = np.zeros((len(groups), F), np.int64)
    dense = np.zeros((len(groups), P, d, F))
    friction = np.zeros((len(groups), P), bool)
    for i, (members, free) in enumerate(zip(groups, dof_sets)):
        contact[i, :members.size], pair[i, :members.size] = slots[members, 0], slots[members, 1]
        dofs[i, :free.size] = free
        block = rows[(d * slots[members, 2:3] + np.arange(d)).ravel()][:, free].toarray()
        dense[i, :members.size, :, :free.size] = block.reshape(members.size, d, free.size)
        friction[i, :members.size] = [contacts[c].friction is not None for c in slots[members, 0]]
    return _TiedGroups(contact, pair, dofs, dense, friction, tuple(sorted(oversized)))


def _coupled(structure, params, free, method: str = "augmented") -> tuple | None:
    """Per contact of method ``method`` the resistance [p] of its pairs whose slave nodes relations tie together
    (`_tied_groups`), zero for the others (None for a contact without such a pair; None without any): that of each
    group as a whole, 1 / the smallest eigenvalue of b T D^-1 T^T b^T above `TIED_NULL` times the largest, b the rows
    of the slave nodes of its pairs (their normals; with friction their d axes), D^-1 the compliance ``free``
    [n_free] of the free dofs (`analysis.static._compliance`, D >= K + A): a combination of their forces that turns the
    body over them (a slender column on two feet) meets the stiffness of its whole inertia, which the diagonal of
    `_resistances` does not see. Without gradient. Decision ``docs/decisions/2026-12-15-contact-small-steps.md``."""
    groups = _tied_groups(structure, method)
    if groups is None or groups.contact.shape[0] == 0:
        return None
    contacts, geometry = structure.topology.contacts, structure.contact_geometry
    d = structure.dofmap.dofs_per_node
    used = np.unique(groups.contact[groups.contact >= 0])
    first = dict(zip(used, np.cumsum([0] + [contacts[c].slave.size for c in used])[:-1]))
    normals = jnp.concatenate([_normal(contacts[c], geometry[c], params) for c in used])
    valid = groups.contact >= 0
    index = np.where(valid, np.vectorize(lambda c: first.get(c, 0))(groups.contact) + groups.pair, 0)
    n = normals[index]                                                                          # [G, P, d]
    normal = jnp.einsum("gpi,gpif->gpf", n, groups.rows)
    rows = jnp.where(groups.friction[:, :, None, None], groups.rows,
                     normal[:, :, None, :] * (np.arange(d) == 0)[None, None, :, None])
    G, P, _, F = groups.rows.shape
    scaled = rows.reshape(G, P * d, F) * jnp.sqrt(free[groups.dofs])[:, None, :]
    eigenvalues = jnp.linalg.eigvalsh(scaled @ jnp.swapaxes(scaled, 1, 2))
    kept = eigenvalues > TIED_NULL * eigenvalues[:, -1:]
    least = jnp.min(jnp.where(kept, eigenvalues, jnp.inf), axis=-1)
    resistance = jax.lax.stop_gradient(jnp.where(jnp.isfinite(least), 1.0 / jnp.where(jnp.isfinite(least), least,
                                                                                         1.0), 0.0))
    out = []
    for c, p in enumerate(contacts):
        if c not in first:
            out.append(None)
            continue
        group, slot = np.nonzero(groups.contact == c)
        out.append(jnp.zeros(p.slave.size, resistance.dtype).at[groups.pair[group, slot]].set(resistance[group]))
    return tuple(out)


def _tied_ratios(structure, params, ratios, coupled) -> tuple:
    """The ``ratios`` of `_stiffened` no larger than the ratio of the stiffness of each pair at ``params`` (the
    penalty raised) to its ``coupled`` resistance (`_coupled`; None: the ratios themselves): each update of the
    multipliers divides the error of a tied group by at least 1 + that ratio, which may be far below 1, so that the test
    of the forces (`analysis.static._multiplied`) reads it."""
    if coupled is None:
        return ratios
    out = []
    for ratio, k, resistance in zip(ratios, _stiffnesses(structure, params), coupled):
        if resistance is None:
            out.append(ratio)
            continue
        tied = resistance > 0.0
        out.append(jnp.minimum(ratio, jnp.min(jnp.where(tied, k / jnp.where(tied, resistance, 1.0), jnp.inf))))
    return tuple(out)


def _step_ratio(p: _Pairs) -> float:
    """`STEP_PENALTY` of a contact, or `STEP_PENALTY_FRICTION`; `STEP_LAGRANGE` for the method ``"lagrange"``."""
    if p.method == "lagrange":
        return STEP_LAGRANGE
    return STEP_PENALTY if p.friction is None else STEP_PENALTY_FRICTION


def _stiffened(structure, params, resistances, stiffnesses=None) -> tuple:
    """``(params, shares, ratios)``: the values with the penalty of every contact that has ``resistances``
    (`_resistances`: of method ``"augmented"``, or ``"lagrange"``) multiplied by the smallest factor >= 1 (without
    gradient) that makes the stiffness k of each of its pairs at least `_step_ratio` times its resistance; per such
    contact the inverse of that factor, and the smallest ratio of k to the resistance after it (at least `_step_ratio`,
    more where the declared penalty is stiff enough); None for the others. Each update of the multipliers then divides
    their error by at least 1 + that ratio, whatever the declared penalty and the time step; `_lowered` gives the
    multipliers of the declared penalty back. For the method ``"lagrange"`` k only scales the complementarity
    functions (the solution does not move): the factor 1 exactly where the ratio holds (the same values, bit for bit).
    ``stiffnesses``: those of the pairs at ``params`` (`_stiffnesses`, None: computed here)."""
    stiffnesses = _stiffnesses(structure, params) if stiffnesses is None else stiffnesses
    params, shares, ratios = dict(params), [], []
    for p, k, held in zip(structure.topology.contacts, stiffnesses, resistances):
        if held is None:
            shares.append(None)
            ratios.append(None)
            continue
        softest = jax.lax.stop_gradient(jnp.max(jnp.where(k > 0.0, held / jnp.where(k > 0.0, k, 1.0), 0.0)))
        factor = jnp.maximum(1.0, _step_ratio(p) * softest)
        params[p.penalty] = params[p.penalty] * factor
        shares.append(1.0 / factor)
        ratios.append(jnp.where(softest > 0.0, factor / jnp.where(softest > 0.0, softest, 1.0), _step_ratio(p)))
    return params, tuple(shares), tuple(ratios)


def _spread(values, multipliers) -> tuple:
    """Per contact ``values``, a scalar (the ratios of `_stiffened`) or per pair [p] (`_extents`), in the shapes of
    the ``multipliers`` (`_Lagrange.multipliers`: normal [p], tangential [p, d])."""
    def spread(value, a):
        value = jnp.asarray(value)
        return jnp.broadcast_to(value.reshape(value.shape + (1,) * (a.ndim - value.ndim)), a.shape)
    return tuple(None if L is None else jax.tree.map(lambda a: spread(value, a), L)
                 for value, L in zip(values, multipliers))


def _extents(structure, params, u=None, motions=None) -> tuple:
    """Per contact [p], the largest magnitude that the local kinematics of each pair sum, whose round-off is of the
    order of the machine epsilon times it: the displacements of its slave and master nodes at the nodal displacements
    ``u`` [n_nodes, d], or its relative motion in ``motions`` [n_pairs, d] (all the pairs, a reduced model:
    `analysis._reduced._motion`); against a rigid master, the position of the slave node from the point of the rigid
    along its normal, |n| . |x - p| (every component of x - p where the rigid turns: its rotation moves the anchors);
    against a deformable one, its gap at rest. With points (`_Pairs.points`), their mean; with a given gap
    (``"<contact>.gap"``, added to the gap of the pair: `_gap`), at least its magnitude (decision
    ``docs/decisions/2026-12-15-contact-small-steps.md``: a pair kept 1 m open by it has gaps of 1 m, whose round-off
    the displacements did not hold, and the Newton of a stiff fall cycled on it, the second review of task T08.9)."""
    out, first = [], 0
    for p, g in zip(structure.topology.contacts, structure.contact_geometry):
        if p.rigid is None:
            rest = jnp.abs(g.gap)
        else:
            arm = jnp.abs(g.position - jnp.asarray(params[f"{p.rigid}.point"]))
            rest = jnp.sum(jnp.abs(_normal(p, g, params)) * arm, -1)
            if _since(p, params) is not None:
                rest = jnp.maximum(rest, jnp.max(arm, -1))
        given = 0.0 if p.gap is None else jnp.abs(take(params[p.gap], p.slave))
        if motions is not None:
            moved = jnp.max(jnp.abs(motions[first:first + p.slave.size]), -1)
            out.append(jnp.maximum(jnp.maximum(_averaged(p, g, rest), moved), given))
            first += p.slave.size
            continue
        if p.rows is not None:
            nodes, weights = p.rows
            moved = jnp.einsum("pk,pki->pi", np.abs(weights), jnp.abs(u[nodes]))
        else:
            moved = _slave_motion(p, jnp.abs(u), absolute=True)
            if p.rigid is None:
                moved = moved + jnp.einsum("pa,pai->pi", np.abs(p.N), jnp.abs(u[p.master]))
        out.append(jnp.maximum(_averaged(p, g, jnp.maximum(rest, jnp.max(moved, -1))), given))
    return tuple(out)


def _lowered(multipliers, image, shares) -> tuple:
    """The multipliers L' with which the law at the declared penalty k gives at the same displacements the forces
    that the multipliers ``multipliers`` L give at the penalty k / s of `_stiffened` (s its ``shares``), ``image`` N
    the update at these displacements and that penalty (`_uzawa`): L' = N + s (L - N). The trial force of a closed
    pair is the same, L' - k g = L - (k / s) g, normal and tangential; an open one stays open and a sliding one
    slides with the same force."""
    def blended(L, N, share):
        return None if L is None else N + share * (L - N)
    return tuple(None if share is None else _Multipliers(blended(L.normal, N.normal, share),
                                                         blended(L.tangential, N.tangential, share))
                 for L, N, share in zip(multipliers, image, shares))


# ----------------------------------------------------------------------------------- Lagrange multipliers
class _Rows(NamedTuple):
    """The local rows of the bordered system of `analysis.static_analysis` (`_BORDERED`), host data: one row per
    component of the local kinematics of a pair, its gap, then with friction its slip [d] (the elastic slip from the
    plastic slip of the start of the increment), and as many multipliers (its normal force, then its tangential force
    [d]); contacts in their order of declaration, pairs in theirs. ``pair`` [n_rows]: the pair of each row (over all the
    contacts); ``component`` [n_rows]: its index in its pair (0 the gap); ``exact`` [n_rows]: whether it is a row of a
    contact of method ``"lagrange"`` (otherwise ``"penalty"``: its multipliers the forces of its law); ``support``
    [n_pairs, K]: the nodes on which the kinematics of each pair depend (`_Pairs.support`), -1 for none."""

    pair: np.ndarray
    component: np.ndarray
    exact: np.ndarray
    support: np.ndarray


def _width(p: _Pairs, d: int) -> int:
    """The rows of each pair of the contact ``p`` (`_Rows`): its gap, and with friction its slip [d]."""
    return 1 if p.friction is None else 1 + d


def _rows(structure) -> _Rows:
    """The `_Rows` of the contacts of ``structure`` (host)."""
    d = structure.dofmap.dofs_per_node
    contacts = structure.topology.contacts
    widths = [_width(p, d) for p in contacts]
    first = np.cumsum([0] + [p.slave.size for p in contacts])
    pair = np.concatenate([np.repeat(np.arange(p.slave.size) + f, m) for p, f, m in zip(contacts, first, widths)])
    component = np.concatenate([np.tile(np.arange(m), p.slave.size) for p, m in zip(contacts, widths)])
    exact = np.concatenate([np.full(p.slave.size * m, p.method == "lagrange") for p, m in zip(contacts, widths)])
    K = max(p.support.shape[1] for p in contacts)
    support = np.concatenate([np.pad(p.support, ((0, 0), (0, K - p.support.shape[1])), constant_values=-1)
                              for p in contacts])
    return _Rows(pair, component, exact, support)


def _rowed(structure, pieces) -> jax.Array:
    """The rows [n_rows] (`_Rows`) of per contact (normal [p], tangential [p, d] or None): the normal alone without
    friction, else per pair the normal and then the tangential components."""
    out = []
    for p, (normal, tangential) in zip(structure.topology.contacts, pieces):
        out.append(normal if p.friction is None else jnp.concatenate([normal[:, None], tangential], axis=1).ravel())
    return jnp.concatenate(out)


def _unrowed(structure, rows) -> list:
    """Per contact (normal [p], tangential [p, d] or None) of the rows [n_rows] (`_rowed` inverted)."""
    d = structure.dofmap.dofs_per_node
    out, start = [], 0
    for p in structure.topology.contacts:
        m = _width(p, d)
        block = rows[start:start + p.slave.size * m].reshape(p.slave.size, m)
        out.append((block[:, 0], None if p.friction is None else block[:, 1:]))
        start += p.slave.size * m
    return out


def _local(structure, params, u, state):
    """The local kinematics w [n_rows] of the pairs at the nodal displacements ``u`` (`_Rows`): their gaps and, with
    friction, their elastic slips from the plastic slips of the ``state`` (`_kinematics`, without multipliers), affine
    in u (small sliding): w = w0 + G u, G the matrix of the bordered system."""
    motion, _ = _kinematics(structure, params, u, _split(state)[0])
    return _rowed(structure, motion)


def _closure(structure, params, w, lam, at=None, steady=False):
    """The complementarity functions C [n_rows] of the pairs at their local kinematics ``w`` and multipliers ``lam``
    (`_Rows`), the forces of the law there taken from the multipliers: C = lam - (N, t), one pair at a time (block
    diagonal). For a contact of method ``"lagrange"``, (N, t) is the law with the multipliers ``lam`` themselves (the
    gap shifted by -lam_N / k, the anchor of the slip by lam_T / k inside the projector, `_laws`): lam_N - <lam_N - k
    g>, zero when g = 0 under a compression or lam_N = 0 apart; lam_T - the radial return of P lam_T - k s on the disc
    of radius mu <lam_N - k g> (P the projector of the pair, s its slip), zero when s = 0 inside the disc or lam_T on
    its rim against the slip; k only scales them. For a contact of method ``"penalty"``, the law without multipliers:
    lam its forces k <-g> and the radial return of -k e (a penalty contact in the bordered system). A pair of no weight
    (k = 0) has lam = 0.

    With ``at`` (local kinematics and multipliers), the trial of the predictor: the pairs closed or touching at ``at``
    (their gap of the law <= 0) taken closed and stuck, N = -k g and t = -k e of the law (the elastic trial of the
    radial return, as `_stuck_forces`), the others open (lam = 0): affine in w and lam.

    ``steady`` (the static analysis of a contact with a drive): the pairs with a drive along their master slide
    steadily, lam_T - mu <lam_N - k g> PV / |PV| (`_laws`), and in the trial t = mu (-k g) PV / |PV|."""
    d = structure.dofmap.dofs_per_node
    contacts = structure.topology.contacts
    stiffnesses = _stiffnesses(structure, params)

    def shifted(w, lam):
        """Per contact the motion of the law (the gap, the slip from the anchor shifted by P lam_T / k) and the
        multipliers (`_Multipliers` of a contact of method "lagrange", None otherwise)."""
        motion, multipliers = [], []
        for p, g, k, (gap, slip), (normal, tangential) in zip(contacts, structure.contact_geometry, stiffnesses,
                                                              _unrowed(structure, w), _unrowed(structure, lam)):
            slip = jnp.zeros((p.slave.size, d)) if slip is None else slip
            if p.method != "lagrange":
                multipliers.append(None)
            else:
                multipliers.append(_Multipliers(normal, tangential))
                if tangential is not None:          # minus P lam_T / k: the anchor shifted (`_kinematics`), u apart
                    n = _normal(p, g, params)
                    shift = tangential / jnp.where(k > 0.0, k, 1.0)[:, None]
                    slip = slip + _tangential(p, g, jnp.zeros_like(n), n, shift)
            motion.append((gap, slip))
        return motion, multipliers

    motion, multipliers = shifted(w, lam)
    if at is None:
        laws = _laws(structure, params, motion, (None,) * len(contacts), multipliers, steady)
        forces = [(N, t) for _, N, t, _, _ in laws]
    else:
        forces = []
        chosen = shifted(*jax.lax.stop_gradient(at))
        for p, g, k, (gap, e), m, (chosen_gap, _), held in zip(contacts, structure.contact_geometry, stiffnesses,
                                                               motion, multipliers, *chosen):
            touching = _shifted(chosen_gap, k, held) <= 0.0
            N = -k * _shifted(gap, k, m)
            t = -k[:, None] * e
            if steady and p.drive is not None and p.friction is not None:
                direction, moving = _moving(p, g, params)
                t = jnp.where(moving[:, None], (take(params[p.friction], p.slave) * N)[:, None] * direction, t)
            t = jnp.where(touching[:, None], t, 0.0) if p.friction is not None else jnp.zeros_like(e)
            forces.append((jnp.where(touching, N, 0.0), t))
    return _rowed(structure, [(normal - N, None if tangential is None else tangential - t)
                              for (normal, tangential), (N, t) in zip(_unrowed(structure, lam), forces)])


def _row_scale(structure, params):
    """The scale [n_rows] of the rows of each pair (`_Rows`), a force per unit length: its stiffness k, that of the
    largest of its contact where it has none (a pair of no weight), 1 for a contact of no stiffness at all."""
    out = []
    for p, k in zip(structure.topology.contacts, _stiffnesses(structure, params)):
        k = jnp.where(k > 0.0, k, jnp.max(k))
        k = jnp.where(k > 0.0, k, 1.0)
        out.append((k, None if p.friction is None else jnp.broadcast_to(k[:, None], (k.size, structure.dofmap.
                                                                                           dofs_per_node))))
    return _rowed(structure, out)


def _start(structure, state):
    """The multipliers [n_rows] (`_Rows`) of the ``state`` (a `_Lagrange`): those of the contacts of method
    ``"lagrange"`` (the previous increment's, zero at rest), zero for the others."""
    d = structure.dofmap.dofs_per_node
    pieces = []
    for p, m in zip(structure.topology.contacts, state.multipliers):
        if p.method == "lagrange":
            pieces.append((m.normal, m.tangential))
        else:
            pieces.append((jnp.zeros(p.slave.size), None if p.friction is None else jnp.zeros((p.slave.size, d))))
    return _rowed(structure, pieces)


def _held(structure, state, lam):
    """The ``state`` (a `_Lagrange`) with the multipliers ``lam`` [n_rows] (`_Rows`) as those of its contacts of method
    ``"lagrange"``."""
    multipliers = tuple(_Multipliers(normal, tangential) if p.method == "lagrange" else m
                        for p, m, (normal, tangential) in zip(structure.topology.contacts, state.multipliers,
                                                              _unrowed(structure, lam)))
    return state._replace(multipliers=multipliers)


class _Bordered(NamedTuple):
    """The pairs seen by the bordered system of `analysis.static_analysis` (the hook's ``bordered``, `_EXACT`): global
    functions (see the module, "The hook of the analysis")."""

    rows: Callable
    local: Callable
    closure: Callable
    scale: Callable
    start: Callable
    held: Callable


_BORDERED = _Bordered(rows=_rows, local=_local, closure=_closure, scale=_row_scale, start=_start, held=_held)


def _check_methods(pairs: tuple) -> None:
    """The build refuses a contact of method ``"lagrange"`` beside one of method ``"augmented"`` or one in large
    sliding: the structure solves all its contacts by the bordered system, which takes the pairs in small sliding of
    methods ``"lagrange"`` and ``"penalty"``."""
    exact = [p.contact for p in pairs if p.method == "lagrange"]
    if not exact:
        return
    for p in pairs:
        if p.method == "augmented":
            raise ValueError(f"contact {p.contact!r}: method='augmented' beside the contact {exact[0]!r} of method "
                             "'lagrange': a structure with Lagrange multipliers solves all its contacts in one "
                             "bordered system, the multipliers of the augmented Lagrangian are updated outside its "
                             "equilibrium; both are the exact contact: declare both 'lagrange', or both 'augmented'")
        if p.sliding == "large":
            raise ValueError(f"contact {p.contact!r}: sliding='large' beside the contact {exact[0]!r} of method "
                             "'lagrange': a structure with Lagrange multipliers solves all its contacts in one "
                             "bordered system, in small sliding; take method='augmented' for "
                             f"{exact[0]!r} (the exact contact to contact_tol, with large sliding)")


#: The message of a pair stranded on an edge in large sliding (`_check`).
_STRANDED = ("static_analysis: in the contact {!r} (sliding='large'), a pair in contact or near it lies on an edge of "
             "its master facet that none of its candidate facets shares: in this increment the slave slid farther than "
             "the facets that the search found around it at the start of the increment, from the previous "
             "equilibrium; increase the number of increments (a load path of smaller steps)")


def _check(structure, params, u, state, message: str = _STRANDED):
    """The equilibrium ``u`` of an increment, raising at run time when, in a contact in large sliding, a slave node or
    point in contact or near it lies on an edge of its master facet that none of its other candidates shares
    (`_stranded`); ``u`` itself without a contact in large sliding (friction alone: nothing evaluated). ``message``
    (the name of the contact in its ``{!r}``): that of the statics, or that of a time step (task T09.7)."""
    if not any(p.sliding == "large" for p in structure.topology.contacts):
        return u
    pairs = _split(state)[0]
    _, (_, slid) = _kinematics(structure, params, u, pairs)
    for p, s, moved in zip(structure.topology.contacts, pairs, slid):
        if moved is not None:
            u = eqx.error_if(u, _stranded(p, s.candidates, moved), message.format(p.contact))
    return u


#: The hook of the frictionless penalty in small sliding: an energy, no state.
_PENALTY = _Hook(rest=_rest, forces=_forces, update=_update, bound=_bound, energy=_energy)
#: The hook of the penalty with Coulomb's friction, or in large sliding: the state per contact (the plastic slips, or
#: a `_Slide`), no energy.
_PAIRS = _Hook(rest=_rest_states, forces=_pair_forces, update=_updated, bound=_bound, energy=None,
               trial=_stuck_forces, check=_check)
#: The hooks of a structure with a contact of method "augmented": those above, their state a `_Lagrange` (the
#: multipliers in it), with the outer map of the multipliers and their scales.
_AUGMENTED = _PENALTY._replace(uzawa=_uzawa, scales=_scales)
_AUGMENTED_PAIRS = _PAIRS._replace(uzawa=_uzawa, scales=_scales)
#: The hook of a structure with a contact of method "lagrange": the state a `_Lagrange` (the plastic slips and the
#: multipliers), the forces and the update of `_PAIRS` given the multipliers, and the functions of the bordered system.
_EXACT = _Hook(rest=_rest_states, forces=_pair_forces, update=_updated, bound=_bound, energy=None, bordered=_BORDERED)
#: The hooks of the static analysis of a structure with a contact with a drive (``steady``): those of `_PAIRS`,
#: `_AUGMENTED_PAIRS` and `_EXACT` whose laws, trials and closures take the steady sliding of the pairs with a drive
#: (`_laws`); module constants, so that the compiled equilibrium is reused.
_STEADY_PAIRS = _PAIRS._replace(forces=partial(_pair_forces, steady=True), update=partial(_updated, steady=True),
                                trial=partial(_stuck_forces, steady=True), steady=True)
_STEADY_AUGMENTED_PAIRS = _STEADY_PAIRS._replace(uzawa=partial(_uzawa, steady=True), scales=_scales)
_STEADY_EXACT = _EXACT._replace(forces=partial(_pair_forces, steady=True), update=partial(_updated, steady=True),
                                bordered=_BORDERED._replace(closure=partial(_closure, steady=True)), steady=True)
_STEADY = {id(_PAIRS): _STEADY_PAIRS, id(_AUGMENTED_PAIRS): _STEADY_AUGMENTED_PAIRS, id(_EXACT): _STEADY_EXACT}


def _hook(structure, steady: bool = False):
    """The `_Hook` of the contacts of ``structure``, None without contact: `_EXACT` when a contact is of method
    ``"lagrange"``; otherwise `_PAIRS` when a contact has friction or is in large sliding, `_PENALTY` otherwise, and
    `_AUGMENTED_PAIRS` or `_AUGMENTED` when a contact is of method ``"augmented"`` (the same object for every structure
    of one kind, so that the compiled equilibrium is reused). With ``steady`` (a static analysis) and a contact with a
    drive, the steady one of these (`_STEADY_PAIRS`, `_STEADY_AUGMENTED_PAIRS`, `_STEADY_EXACT`: a drive needs friction,
    so the hook is one of the three)."""
    contacts = structure.topology.contacts
    if not contacts:
        return None
    if any(p.method == "lagrange" for p in contacts):
        hook = _EXACT
    else:
        paired = any(p.friction is not None or p.sliding == "large" for p in contacts)
        if _augmented(structure):
            hook = _AUGMENTED_PAIRS if paired else _AUGMENTED
        else:
            hook = _PAIRS if paired else _PENALTY
    return _STEADY[id(hook)] if steady and _driving(structure) else hook


def _state(structure, params, u, state=None, steady=False) -> ContactState:
    """`ContactState` of the nodal displacements ``u`` [n_nodes, d] and the contact ``state`` at the start of the
    increment (that of its equilibrium: ``StaticResult.contact``), the slip that at its end (the update of the hook);
    ``state`` None: one increment from rest (`Structure.contact_state`; in large sliding the candidates searched at
    ``u``; the multipliers of methods ``"augmented"`` and ``"lagrange"`` those at rest, zero). Without friction nor
    large sliding (`_PENALTY`, ``state`` ``()``, or `_AUGMENTED`), the forces and the energy of E_c, and the slip of the
    pairs from none. With the multipliers of the state, the pressure is the normal force of the law over the weight,
    <L - k g> / w, the status closed where it is positive, and the energy that of the law, N^2 / (2 k) (+ |t|^2 / (2 k)
    with friction), but for the contacts of method ``"lagrange"``, which have no spring: their energy is zero (L_N g =
    0 at their solution), their pressure L_N / w and their traction L_T / w there (the law at the solution of the
    bordered system gives back its multipliers). ``steady``: the law of the static analysis with a drive (`_laws`):
    the pairs with a drive along their master slide steadily."""
    hook = _hook(structure)
    paired = hook.energy is None
    if state is None:
        state = _rest_states(structure, params, at=u) if paired else hook.rest(structure, params)
    pairs, multipliers = _split(state)
    start = pairs if paired else _split(_rest_states(structure, params))[0]
    if _on_rows(structure):                          # the law of the pairs at r = G u, G^T its forces
        held = start if multipliers is None else _Lagrange(start, multipliers)
        if paired:
            found, transposed = _rows_law(structure, params, u, held, steady)
            force = transposed(found.force)
        else:                                        # an energy: its gradient below
            found = _pair_law(structure, params, _moved(structure, u), held, steady)
        motion, laws = found.motion, found.laws
    elif paired:
        motion, pullback, (shares, _) = jax.vjp(lambda v: _kinematics(structure, params, v, start, u, multipliers), u,
                                                has_aux=True)
        laws = _laws(structure, params, motion, shares, multipliers, steady)
        force = pullback([(N, t) for _, N, t, _, _ in laws])[0]
    else:
        motion, (shares, _) = _kinematics(structure, params, u, start, multipliers=multipliers)
        laws = _laws(structure, params, motion, shares, multipliers, steady)
    if paired:
        energy = None
    else:
        energy, gradient = jax.value_and_grad(lambda v: _energy(structure, params, v, state))(u)
        force = -gradient
    return _described(structure, params, motion, laws, start, multipliers, force, energy)


def _pair_state(structure, params, r, state, steady=False, stiffnesses=None) -> ContactState:
    """`ContactState` of the pairs of ``structure`` (every contact in small sliding on linear facets, `_on_rows`) at
    their motions relative to their masters ``r`` [n_pairs, d] (`_pair_law`, the same arguments: ``state`` the state
    of the hook at the start of the increment, per contact the plastic slips [p, d]), as `_state` gives it for the
    nodal displacements whose G u is ``r``, but ``force``: the forces of the pairs on r [n_pairs, d], whose G^T is the
    nodal force (the reduced model takes it at its kept nodes: `analysis._reduced`), and the energy that of the law
    of the pairs, sum (N^2 + |t|^2) / (2 k) (E_c without friction); ``stiffnesses`` those of `_pair_law`."""
    found = _pair_law(structure, params, r, state, steady, stiffnesses=stiffnesses)
    pairs, multipliers = _split(state)
    starts = pairs if pairs else _split(_rest_states(structure, params))[0]
    return _described(structure, params, found.motion, found.laws, starts, multipliers, found.force, None)


def _described(structure, params, motion, laws, start, multipliers, force, energy) -> ContactState:
    """The `ContactState` of the pairs from their ``motion`` and their ``laws`` (`_kinematics` or `_pair_law`, and
    `_laws`), the states of their start ``start`` (per contact the plastic slips, `_rest_slips`, or a `_Slide`), the
    ``multipliers`` (per contact a `_Multipliers` or None; None without), the contact ``force`` and its ``energy``
    (None: that of the law, sum (N^2 + |t|^2) / (2 k) over the pairs of the contacts that are not of method
    ``"lagrange"``); the normal and tangential forces of the pairs those of their laws, N and t."""
    contacts = structure.topology.contacts
    gaps, pressures, tractions, slips = [], [], [], []
    pieces = zip(contacts, structure.contact_geometry, _penalties(structure, params), motion, laws, start,
                 multipliers or (None,) * len(laws), _stiffnesses(structure, params))
    for p, g, kappa, (gap, e), (k, N, t, sliding, closing), s, m, whole in pieces:
        gaps.append(gap)
        pressures.append(_field(p, kappa * law.penetration(closing)))
        per_area = t * (kappa / jnp.where(k > 0.0, k, 1.0))[:, None]          # t / w, w = k / kappa
        tractions.append(jnp.stack([_field(p, per_area[:, j]) for j in range(t.shape[-1])], axis=-1))
        held = t / jnp.where(k > 0.0, k, 1.0)[:, None] if m is None or m.tangential is None else \
            m.tangential / jnp.where(whole > 0.0, whole, 1.0)[:, None]          # the plastic slip of `_updated`
        anchor = _Anchor(s.slip, None) if isinstance(s, _Slide) else _anchored(p, params, s)
        slip = anchor.slip + e + held
        if anchor.turned is not None:               # from the matter that was under the slave at rest, where it is now
            Q = _since(p, params)
            slip = _along(p, g, params, slip + _carried(p, g, anchor.turned) - _carried(p, g, Q - jnp.eye(Q.shape[0])))
        slips.append(slip)
    if energy is None:
        energy = sum((jnp.sum((N * N + jnp.sum(t * t, -1)) / (2.0 * jnp.where(k > 0.0, k, 1.0)))
                      for p, (k, N, t, _, _) in zip(contacts, laws) if p.method != "lagrange"), jnp.zeros(()))
    return ContactState(jnp.concatenate(gaps), jnp.concatenate(pressures), force, energy,
                        jnp.concatenate(tractions), jnp.concatenate(slips), _statuses(laws),
                        jnp.concatenate([N for _, N, _, _, _ in laws]), jnp.concatenate([t for _, _, t, _, _ in laws]),
                        _Contacts.of(structure))
