"""
3. Shape functions and quadrature
=================================

.. example-meta::
   :level: beginner
   :domain: Finite element basics, Linear elasticity
   :runtime: about 30 s

Inside a cell: the shape functions of the quad4 and quad8 on their parent square, the properties every element
needs, the Gauss rules and the degree they integrate exactly; and why it matters: linear hexahedra lock in
bending, quadratic ones do not, and a reduced rule softens a cell but can leave it without stiffness.
"""

# %%
# Learning objectives
# -------------------
# * Read a reference element: :func:`~dyna_jax.elements.reference_element` and the fields of
#   :class:`~dyna_jax.elements.ReferenceElement` (parent nodes, shape functions, quadrature points and weights).
# * Check the two properties of shape functions: :math:`N_a(\boldsymbol\xi_b) = \delta_{ab}` and
#   :math:`\sum_a N_a = 1`.
# * Know the degree a Gauss rule integrates exactly, and which rule each cell uses.
# * See the locking of linear hexahedra in bending, and what full and reduced integration
#   (``integration="reduced"``) change.
#
# Prerequisites
# -------------
# :doc:`plot_01_fem_in_one_dimension` (shape functions, element stiffness by quadrature) and
# :doc:`plot_02_meshes_and_elements` (cells, their node order, the parent element).
#
# Physical problem
# ----------------
# The steel cantilever of the :doc:`/getting_started/first_steps/plot_01_quickstart`, 1 m long with a square
# section of 0.1 m, clamped at one end and loaded by 1 kN at the other. Meshed with linear hexahedra (hex8) it is
# far too stiff; with quadratic ones (hex20) it is right. The reason is inside the cells: what their shape
# functions can represent, and how their integrals are computed.
import itertools
from math import factorial

import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

# %%
# Mathematical formulation
# ------------------------
# On the parent square :math:`(\xi, \eta) \in [-1, 1]^2` with nodes :math:`(\xi_a, \eta_a)`, the shape functions
# of the quad4 are bilinear, and those of the quad8 (serendipity) quadratic along each edge
# :footcite:`zienkiewicz2013`:
#
# .. math::
#
#    \text{quad4:}\quad N_a = \tfrac14 (1 + \xi_a\xi)(1 + \eta_a\eta), \qquad
#    \text{quad8, corner:}\quad N_a = \tfrac14 (1 + \xi_a\xi)(1 + \eta_a\eta)(\xi_a\xi + \eta_a\eta - 1),
#
# and :math:`N_a = \tfrac12 (1 - \xi^2)(1 + \eta_a\eta)` at the middle of an edge :math:`\xi_a = 0` (likewise in
# :math:`\eta`). The element integrals are computed by **Gauss quadrature**,
# :math:`\int_{-1}^{1} f(\xi)\,d\xi \approx \sum_q w_q f(\xi_q)`: :math:`n` points are exact for polynomials up
# to degree :math:`2n - 1`, and a tensor rule of :math:`n \times n` points up to that degree in each direction.
# The stiffness integrand :math:`\mathbf{B}^{\mathsf T}\mathbf{C}\mathbf{B}\,\det J` of an undistorted quad4 is of
# degree 2 in each direction (2 x 2 points), that of a quad8 of degree 4 (3 x 3 points): these are the **full**
# rules. A **reduced** rule takes one point less per direction.
#
# Model description
# -----------------
# The reference elements first, alone. Then the cantilever, meshed with :math:`n_x` cells along its length and one
# or two across, in hex8 and in hex20 (:meth:`~dyna_jax.model.Mesh.with_degree`), compared with Timoshenko's beam
# :footcite:`timoshenko1970`, :math:`\delta = PL^3/(3EI) + PL/(\kappa G A)`, :math:`\kappa = 5/6`.
#
# Step-by-step implementation
# ---------------------------
# **A reference element.** :func:`~dyna_jax.elements.reference_element` gives the tables of a cell type: its
# parent nodes, its shape functions (``family``, and ``shape_functions(xi)``, ``shape_gradients(xi)`` at any
# points), its quadrature points and weights, and the shape functions and their derivatives at those points
# (``N``, ``dN``), computed once.
quad8 = dj.elements.reference_element("quad8")
print(f"{quad8.name}: dimension {quad8.dim}, {quad8.n_nodes} nodes, "
      f"{quad8.n_points} points")
print("parent nodes:\n", quad8.nodes)
weights = np.asarray(quad8.weights)
print("weights:", np.round(weights, 6), "sum", float(np.sum(weights)))
print("N at the points:", np.shape(quad8.N), " dN:", np.shape(quad8.dN))

# %%
# **The shape functions, drawn.** The corner function of the quad4 is a ruled surface; the corner function of the
# quad8 is negative inside the cell (it must vanish at the middle nodes of its two edges), and its middle-node
# function is a bubble along one edge.
grid = np.linspace(-1.0, 1.0, 81)
xi = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
quad4 = dj.elements.reference_element("quad4")
panels = ((quad4, 0, "quad4, corner node 0"), (quad8, 0, "quad8, corner node 0"),
          (quad8, 4, "quad8, middle node 4"))
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), layout="constrained")
for ax, (element, a, title) in zip(axes, panels):
    values = np.asarray(element.shape_functions(xi))[:, a].reshape(81, 81)
    image = ax.contourf(grid, grid, values, levels=np.linspace(-0.25, 1.0, 11),
                        cmap="viridis")
    ax.plot(*np.asarray(element.nodes).T, "wo", ms=5, mec="k", clip_on=False)
    ax.plot(*np.asarray(element.nodes)[a], "r*", ms=12, clip_on=False)
    ax.set_xlabel("ξ (-)")
    ax.set_ylabel("η (-)")
    ax.set_title(title)
    ax.set_aspect("equal")
fig.colorbar(image, ax=axes, label="shape function N (-)")
plt.show()

# %%
# **Two properties every element needs.** Each :math:`N_a` is 1 at its node and 0 at the others, so the nodal
# values are the values of the field; and the functions sum to 1 everywhere (their derivatives to 0), so a
# rigid translation is represented exactly and strains nothing. Both are checked at the nodes and at 200 random
# points.
rng = np.random.default_rng(0)
random_points = rng.uniform(-1.0, 1.0, (200, 2))
for element in (quad4, quad8):
    at_nodes = np.asarray(element.shape_functions(element.nodes))
    total = np.asarray(element.shape_functions(random_points)).sum(axis=1)
    slopes = np.asarray(element.shape_gradients(random_points)).sum(axis=1)
    kronecker = np.abs(at_nodes - np.eye(len(at_nodes))).max()
    print(f"{element.name}: |N_a(xi_b) - delta_ab| {kronecker:.0e}, "
          f"|sum N - 1| {np.abs(total - 1).max():.0e}, "
          f"|sum dN| {np.abs(slopes).max():.0e}")
    assert kronecker < 1e-14
    assert np.abs(total - 1).max() < 1e-14 and np.abs(slopes).max() < 1e-14

# %%
# **The degree of a rule.** A rule integrates exactly every monomial :math:`\xi^i\eta^j` up to some total degree.
# The script finds it for each cell type by comparing the rule with the exact integrals, over :math:`[-1, 1]^d`
# for the hypercubes and over the unit simplex for the triangles and tetrahedra
# (:math:`\int \xi^i\eta^j = i!\,j!/(i + j + 2)!`). ``reference_element(type, order)`` gives another Gauss rule:
# ``order=2`` on a quad8 or hex20 is its reduced rule.


def exact_degree(element):
    """The largest total degree that the rule of ``element`` integrates exactly."""
    points, weights = np.asarray(element.points), np.asarray(element.weights)
    simplex = element.name.startswith(("tri", "tet"))
    for degree in range(12):
        for powers in itertools.product(range(degree + 1), repeat=element.dim):
            if sum(powers) != degree:
                continue
            rule = np.sum(weights * np.prod(points ** np.array(powers), axis=1))
            if simplex:
                exact = (np.prod([factorial(p) for p in powers])
                         / factorial(degree + element.dim))
            else:
                exact = np.prod([(1 - (-1) ** (p + 1)) / (p + 1) for p in powers])
            if abs(rule - exact) > 1e-12:
                return degree - 1
    return 11


degrees = {}
for name, order in (("quad4", None), ("quad8", None), ("quad8", 2), ("tri3", None),
                    ("tri6", None), ("hex8", None), ("hex20", None), ("hex20", 2),
                    ("tet4", None), ("tet10", None)):
    element = dj.elements.reference_element(name, order)
    degrees[name, order] = exact_degree(element)
    label = f"{name}" + (" (reduced)" if order else "")
    print(f"{label:16s} {element.n_points:3d} points, "
          f"exact to degree {degrees[name, order]}")
assert degrees["quad4", None] == 3 and degrees["quad8", None] == 5       # Gauss 2, 3
assert degrees["tri3", None] == 2 and degrees["tri6", None] == 5   # Radon, 7 points
assert degrees["tet4", None] == 2 and degrees["tet10", None] == 5

# %%
# **The Jacobian.** The same tables integrate over a real cell: with :math:`J_q` the Jacobian of the map at point
# :math:`q`, :math:`\int_{\text{cell}} f\,dA = \sum_q w_q\, f(\boldsymbol\xi_q) \det J_q`. The area of a
# distorted quad4 from its points, against the shoelace formula:
corners = np.array([[0.0, 0.0], [2.0, 0.2], [1.8, 1.5], [0.3, 1.1]])   # anticlockwise
jacobians = np.einsum("qad,ai->qid", np.asarray(quad4.dN), corners)       # dx_i / dxi_d
area = np.sum(np.asarray(quad4.weights) * np.linalg.det(jacobians))
x, y = corners.T
shoelace = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
print(f"area by quadrature {area:.12f}, shoelace {shoelace:.12f}")
assert abs(area - shoelace) < 1e-12         # det J is bilinear: 2 x 2 points are exact

# %%
# **Why it matters: locking.** The cantilever in hex8 and hex20, for several numbers of cells along its length
# (one cell across). Each mesh is a new model: a new build and a new analysis.
L, B, H = 1.0, 0.1, 0.1                              # m
E, nu, P = 210e9, 0.3, 1e3                           # Pa, -, N
I, A, G = B * H**3 / 12, B * H, E / (2 * (1 + nu))
timoshenko = P * L**3 / (3 * E * I) + P * L / (5 / 6 * G * A)


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


def cantilever(nx, across, degree, integration=None):
    """The tip deflection / Timoshenko's, and the number of dofs."""
    mesh = box_mesh(nx, across, across, L, B, H).with_degree(degree)
    root = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
    tip = mesh.nodes_where(lambda x, y, z: np.isclose(x, L))
    setup = dj.model.Setup(mesh.with_sets(node_sets={"root": root, "tip": tip}))
    setup.material("steel", E=E, nu=nu)
    setup.elements("beam", integration=integration)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    setup.force("end", nodes="tip", z=-P, total=True)
    result = dj.analysis.static_analysis(setup.build())
    return -float(result.displacement[tip, 2].mean()) / timoshenko, 3 * mesh.n_nodes


linear = {nx: cantilever(nx, 1, 1) for nx in (4, 8, 16)}
quadratic = {nx: cantilever(nx, 1, 2) for nx in (2, 4, 8)}
for name, study in (("hex8 ", linear), ("hex20", quadratic)):
    for nx, (ratio, dofs) in study.items():
        print(f"{name} {nx:2d} x 1 x 1 cells, {dofs:4d} dofs: "
              f"{ratio:.3f} of Timoshenko")
assert linear[4][0] < 0.3 and linear[16][0] < 0.8    # measured 0.278 and 0.760
assert quadratic[8][0] > 0.97                         # measured 0.976
assert linear[16][1] > quadratic[4][1] and linear[16][0] < quadratic[4][0]

# %%
# A hex8 cell has bilinear displacements in each face: it cannot bend without shearing, and that spurious shear
# strain absorbs the energy the bending should take. The cell locks: 4 cells give 0.28 of the deflection, and 16
# cells, with more dofs than 4 hex20 cells (204 against 168), still only 0.76 against 0.95. The quadratic cell
# bends with straight sections and no spurious shear. The quadrature is not the cause here (the full rules are exact for
# these cells); it is the space of the shape functions.
#
# **Full and reduced integration.** ``integration="reduced"`` integrates the stiffness of hex20 and quad8 cells
# with one Gauss point less per direction (2 x 2 x 2 and 2 x 2). It underestimates the energy of the
# higher-order deformations, which softens the cell. Its risk: a deformation that strains no point at all costs
# no energy, a **spurious zero-energy mode**. Count the zero eigenvalues of the stiffness of one free quad8 (three
# rigid motions in the plane are expected):


def free_quad8_eigenvalues(integration):
    corners = dj.model.Mesh(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
                            {"quad4": np.array([[0, 1, 2, 3]])})
    setup = dj.model.Setup(corners.with_degree(2))
    setup.material("steel", E=1.0, nu=0.3)
    setup.elements("cell", formulation="plane_stress", integration=integration)
    K = np.asarray(setup.build().stiffness().todense())
    return np.linalg.eigvalsh(K)


zero_modes = {}
for integration in ("full", "reduced"):
    eigenvalues = free_quad8_eigenvalues(integration)
    zero_modes[integration] = int(np.sum(eigenvalues < 1e-10 * eigenvalues.max()))
    print(f"one quad8, {integration:7s} integration: "
          f"{zero_modes[integration]} zero eigenvalues")
assert zero_modes == {"full": 3, "reduced": 4}       # one spurious mode

# %%
# The fourth zero eigenvalue is the spurious mode of the 2 x 2 rule on a quad8. In a mesh, neighbouring cells
# usually hold it, but not always: DynaJAX warns at the build for the arrangements where it is known to survive
# (a cell alone, a row of hex20 one cell across), and has no hourglass stabilization. With two cells across the
# cantilever, the reduced rule is safe and closer to the beam:
across = {rule: cantilever(4, 2, 2, rule) for rule in ("full", "reduced")}
for rule, (ratio, dofs) in across.items():
    print(f"hex20 4 x 2 x 2, {rule:7s}: {ratio:.4f} of Timoshenko ({dofs} dofs)")
assert across["full"][0] < across["reduced"][0] < 1.0     # measured 0.965 < 0.984

# %%
# Results and visualization
# -------------------------
# The tip deflection against the number of dofs: the hex8 curve climbs slowly towards 1, the hex20 curve is
# there from the start.
fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
for name, study, marker in (("hex8, full", linear, "s"),
                            ("hex20, full", quadratic, "o")):
    ax.semilogx([d for _, d in study.values()], [r for r, _ in study.values()],
                marker=marker, label=name)
ax.semilogx([across["reduced"][1]], [across["reduced"][0]], "D", color="#c2410c",
            label="hex20, reduced (2 cells across)")
ax.axhline(1.0, color="0.5", lw=1, ls="--")
ax.set_xlabel("number of dofs")
ax.set_ylabel("tip deflection / Timoshenko (-)")
ax.set_title("Cantilever under a tip load: locking of the hex8")
ax.legend()
plt.show()

# %%
# Physical interpretation
# -----------------------
# A finite element is as good as the fields its shape functions can take. Bending needs a displacement that
# varies quadratically along the beam with straight sections: the hex20 has it, the hex8 only by paying a
# spurious shear, which makes it too stiff (shear locking). Quadrature decides how exactly the energy of those
# fields is computed: the full rule is exact on undistorted cells, the reduced rule drops the energy of some
# fields, which relaxes locking and softens the cell, at the risk of a mode without energy.
#
# Common mistakes
# ---------------
# * **Linear hexahedra or tetrahedra in bending**: refine as you will, they converge slowly. Make the mesh
#   quadratic with ``mesh.with_degree(2)``.
# * **Reduced integration on one cell across**: a hex20 or quad8 without neighbours in some direction keeps its
#   spurious mode, and the stiffness is singular. Read the WARNING of the build, keep the full rule there.
# * **A distorted cell**: the rule is exact for an undistorted cell; a strongly distorted one (a large ratio of
#   its sides, an angle near 180 degrees) makes :math:`\det J` vary, and the integrals lose accuracy. A cell turned
#   inside out (:math:`\det J \le 0`) is refused.
#
# Exercises
# ---------
# 1. Plot the shape functions of the tri6 (``reference_element("tri6")``): which are negative, and where?
# 2. Integrate :math:`\xi^4\eta^4` with ``reference_element("quad8", 3)``, then with order 4: which is exact?
# 3. Rerun the locking study with ``nu = 0.0``. Does the hex8 lock less?
#
# Related API and theory
# ----------------------
# * :func:`~dyna_jax.elements.reference_element`, :class:`~dyna_jax.elements.ReferenceElement`,
#   :meth:`~dyna_jax.model.Setup.elements` (``integration="full"``, ``"reduced"``, ``"bbar"``),
#   :meth:`~dyna_jax.model.Mesh.with_degree`.
# * Theory: :doc:`/theory/finite_elements` (shape functions, quadrature, locking). User guide:
#   :doc:`/user_guide/elements` (every cell type and its rule).
# * Next chapter: :doc:`plot_04_materials_as_energies`, the law of the material at each quadrature point.
#
# References
# ----------
# Shape functions and Gauss rules: Zienkiewicz, Taylor and Zhu :footcite:`zienkiewicz2013`, Hughes
# :footcite:`hughes2000`; the cantilever: Timoshenko and Goodier :footcite:`timoshenko1970`.
#
# .. footbibliography::
