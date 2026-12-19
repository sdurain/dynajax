"""
2. Meshes and elements
======================

.. example-meta::
   :level: beginner
   :domain: Finite element basics
   :runtime: about 10 s

An L-shaped bracket meshed with NumPy: nodes, cells and their node order, quadratic cells, sets of nodes, cells
and facets, an Abaqus deck written and read back to the same mesh, and the checks a model makes on its mesh before
any computation.
"""

# %%
# Learning objectives
# -------------------
# * Build a :class:`~dyna_jax.model.Mesh` from arrays: node coordinates, and cells grouped by type.
# * Know the node order of a cell (counter-clockwise, VTK) and why it matters.
# * Make a mesh quadratic with :meth:`~dyna_jax.model.Mesh.with_degree`.
# * Name the regions of a model: node, element and facet sets, with :meth:`~dyna_jax.model.Mesh.nodes_where`,
#   :meth:`~dyna_jax.model.Mesh.cells_where`, :meth:`~dyna_jax.model.Mesh.boundary` and
#   :meth:`~dyna_jax.model.Mesh.with_sets`.
# * Read a mesh from a file: :func:`~dyna_jax.exchange.read_deck` and :meth:`~dyna_jax.model.Mesh.from_deck`.
# * Recognize what :class:`~dyna_jax.model.Setup` and its build refuse, and why.
#
# Prerequisites
# -------------
# :doc:`plot_01_fem_in_one_dimension`: shape functions on segments, and a first :class:`~dyna_jax.model.Setup`.
#
# Physical problem
# ----------------
# A steel bracket, an L of two arms 0.4 m long and 0.2 m wide, will be fixed by its left edge and loaded at the
# end of its lower arm. Before any analysis its geometry has to become a mesh, and the places where it is held
# and loaded have to become named regions of that mesh: this chapter does that, and only that. Chapter 5 loads
# the model.
import tempfile
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

# %%
# Mathematical formulation
# ------------------------
# A cell is the image of a **parent element**, the square :math:`[-1, 1]^2` for a quadrilateral, by the map that
# its own shape functions define from the coordinates of its nodes :footcite:`hughes2000`:
#
# .. math::
#
#    \mathbf{x}(\xi, \eta) = \sum_a N_a(\xi, \eta)\, \mathbf{x}_a, \qquad
#    J = \det \frac{\partial \mathbf{x}}{\partial (\xi, \eta)} > 0 .
#
# The same functions interpolate the displacement (an *isoparametric* element). The order of the nodes of a cell
# says which node is the image of which corner of the parent square. Numbered counter-clockwise, the map keeps
# the orientation and :math:`J > 0`; numbered clockwise, :math:`J < 0` and every integral over the cell changes
# sign. DynaJAX follows the node order of VTK: the corners counter-clockwise, then, for a quadratic cell, the
# middles of the edges in the same order.
#
# Model description
# -----------------
# A grid of 4 x 4 square cells of 0.1 m, from which the 2 x 2 cells of the upper right corner are removed: twelve
# quad4 cells. The nodes of the removed corner that no cell uses any more are dropped and the others renumbered,
# a NumPy step that a mesh made by hand often needs.
#
# Step-by-step implementation
# ---------------------------
# **Nodes and cells.** A mesh is two arrays: the coordinates [n_nodes, 2] (or 3), and for each cell type the node
# indices of its cells, 0-based, [n_cells, nodes per cell].
size, n = 0.4, 4                                     # bracket size (m), cells per side
x, y = np.meshgrid(np.linspace(0.0, size, n + 1), np.linspace(0.0, size, n + 1))
grid = np.stack([x.ravel(), y.ravel()], axis=1)      # node (i, j) is i + (n + 1) j
i, j = (k.ravel() for k in np.meshgrid(np.arange(n), np.arange(n)))
quads = np.stack([i + (n + 1) * j, i + 1 + (n + 1) * j,
                  i + 1 + (n + 1) * (j + 1), i + (n + 1) * (j + 1)], axis=1)
keep = ~((i >= n // 2) & (j >= n // 2))              # remove the upper right corner
used, cells = np.unique(quads[keep], return_inverse=True)   # renumber the nodes in use
mesh = dj.model.Mesh(grid[used], {"quad4": cells.reshape(-1, 4)})
print(f"{mesh.n_nodes} nodes, {mesh.n_cells} cells; coordinates {mesh.nodes.shape}")
first = mesh.cells["quad4"][0]
print("cell 0:", first, "-> corners", mesh.nodes[first, :2].tolist())

# %%
# The coordinates of a planar mesh are completed by :math:`z = 0`: a mesh always has three columns. The cell
# types that DynaJAX knows, with their number of nodes, are in ``dj.exchange.ELEMENT_TYPES``, and the edges (in 2D)
# or faces (in 3D) of each type, by local node numbers, in ``dj.exchange.FACES``: the *side* ``k`` of a cell is
# its ``FACES[type][k]``.
print({name: count for name, count in dj.exchange.ELEMENT_TYPES.items()
       if name in ("quad4", "quad8", "tri3", "tri6", "hex8", "hex20", "tet4", "tet10")})
print("sides of a quad4:", dj.exchange.FACES["quad4"])

# %%
# **The node order.** A drawing with the node numbers: each cell is numbered counter-clockwise from its lower
# left corner. In orange, the local numbers of the nodes of cell 0, the order of its row of ``cells``.


def draw(ax, mesh, title):
    """The cells of a planar mesh with the number of every node."""
    for kind, cells in mesh.cells.items():
        corners = 4 if kind.startswith("quad") else 3
        loop = [0, 4, 1, 5, 2, 6, 3, 7] if kind == "quad8" else list(range(corners))
        for cell in cells:
            outline = mesh.nodes[cell[loop + loop[:1]], :2]
            ax.fill(*outline.T, facecolor="#dbe7ec", edgecolor="#0d5c7a", lw=1)
    for k, (px, py, _) in enumerate(mesh.nodes):
        ax.text(px, py, str(k), fontsize=7, ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
    first = next(iter(mesh.cells.values()))[0]             # the local numbers of cell 0
    centre = mesh.nodes[first, :2].mean(axis=0)
    for local, node in enumerate(first):
        px, py = centre + 0.6 * (mesh.nodes[node, :2] - centre)
        ax.text(px, py, str(local), fontsize=8, color="#c2410c", ha="center",
                va="center", fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)


# %%
# **Quadratic cells.** :meth:`~dyna_jax.model.Mesh.with_degree` adds a node at the middle of every edge, shared by
# the cells around it: quad4 cells become quad8, tri3 become tri6, hex8 become hex20, tet4 become tet10. The new
# nodes come after the old ones, which keep their numbers. The mesh itself never changes (it is frozen): each
# method returns a new mesh.
quadratic = mesh.with_degree(2)
edges = len(mesh.boundary().cell) + (4 * mesh.n_cells - len(mesh.boundary().cell)) // 2
print(f"quad8 mesh: {quadratic.n_nodes} nodes = {mesh.n_nodes} corners + {edges} edges")
assert quadratic.n_nodes == mesh.n_nodes + edges    # one new node per edge
print("cell 0:", quadratic.cells["quad8"][0])
fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.6), layout="constrained")
draw(left, mesh, "quad4 cells, VTK order (counter-clockwise)")
draw(right, quadratic, "the same mesh with_degree(2): quad8")
plt.show()

# %%
# The count of edges uses the skin: each of the :math:`4 \times 12` cell edges is shared by two cells, except the
# edges of the boundary, which belong to one.
#
# **Named sets.** The declarations of a model never use node numbers directly: they name regions. Three kinds,
# each built from the geometry with NumPy:
#
# * node sets, for supports and point loads: :meth:`~dyna_jax.model.Mesh.nodes_where` takes a condition on
#   :math:`(x, y, z)`;
# * element sets, for materials and element properties: :meth:`~dyna_jax.model.Mesh.cells_where` tests the
#   centre of each cell;
# * facet sets, for pressures: rows ``(cell, side)``. :meth:`~dyna_jax.model.Mesh.boundary` gives every facet of
#   the skin, with its nodes, its cell and its side; a condition on the nodes picks some of them.
#
# :meth:`~dyna_jax.model.Mesh.with_sets` returns the mesh with the sets added.
mesh = quadratic
skin = mesh.boundary()
segments = skin.facets["line3"]                       # the edges of quad8 cells
at_tip = np.all(np.isclose(mesh.nodes[segments, 0], size), axis=1)
mesh = mesh.with_sets(
    node_sets={"FIXED": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))},
    element_sets={"ARM": mesh.cells_where(lambda x, y, z: x > size / 2)},
    facet_sets={"TIP": np.stack([skin.cell, skin.side], axis=1)[at_tip]})
print("FIXED nodes:", mesh.node_sets["FIXED"])
print("ARM cells:", mesh.element_sets["ARM"], "-> their nodes",
      mesh.nodes_of(mesh.element_sets["ARM"]).size)
print("TIP facets (cell, side):", mesh.facet_sets["TIP"].tolist())

# %%
# The viewer draws a mesh alone and its sets (:func:`dj.view.scene <dyna_jax.view.scene>` of a mesh,
# :func:`dj.view.figure <dyna_jax.view.figure>` with ``sets=``): the check that a set holds what you meant.
fig, ax = plt.subplots(figsize=(6.0, 4.6), layout="constrained")
dj.view.figure(dj.view.scene(mesh), ax=ax, sets=["FIXED", "ARM"],
               title="The bracket (m): node set FIXED, element set ARM")
plt.show()

# %%
# **A mesh from a file.** A real mesh comes from a mesher, through a file. :func:`~dyna_jax.exchange.read_deck`
# reads the mesh and the named groups of an Abaqus, Nastran, Ansys, UNV or gmsh file, and nothing else: the
# materials, supports and loads are declared in DynaJAX. The script writes the quad4 bracket as an Abaqus deck,
# with the ids that a mesher would give (nodes from 101, elements from 1001), a node set, an element set and a
# surface, then reads it back.
base = dj.model.Mesh(grid[used], {"quad4": cells.reshape(-1, 4)})
lines = ["*Node"]
lines += [f"{101 + k}, {px:.6f}, {py:.6f}" for k, (px, py, _) in enumerate(base.nodes)]
lines += ["*Element, type=CPS4, elset=BRACKET"]
lines += [f"{1001 + c}, " + ", ".join(str(101 + a) for a in cell)
          for c, cell in enumerate(base.cells["quad4"])]
fixed = base.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
lines += ["*Nset, nset=FIXED", ", ".join(str(101 + a) for a in fixed)]
lines += ["*Elset, elset=ARM", ", ".join(
    str(1001 + c) for c in base.cells_where(lambda x, y, z: x > size / 2))]
base_skin = base.boundary()
tip_rows = np.all(np.isclose(base.nodes[base_skin.facets["line2"], 0], size), axis=1)
lines += ["*Surface, type=ELEMENT, name=TIP"]
lines += [f"{1001 + c}, S{s + 1}" for c, s in zip(base_skin.cell[tip_rows],
                                                 base_skin.side[tip_rows])]
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "bracket.inp"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    deck = dj.exchange.read_deck(path, units="m")
for card in deck.unsupported:                       # read, but not taken: never silent
    print(f"not taken: {card.card} x {card.count}: {card.reason}")
from_file = dj.model.Mesh.from_deck(deck)
print("file ids of the first nodes:", from_file.node_ids[:4], "-> indices 0 to 3")
print("sets:", list(from_file.node_sets), list(from_file.element_sets),
      list(from_file.facet_sets))
assert np.allclose(from_file.nodes, base.nodes, atol=1e-12)    # 6 decimals written
assert np.array_equal(from_file.cells["quad4"], base.cells["quad4"])
assert np.array_equal(from_file.facet_sets["TIP"],
                      np.stack([base_skin.cell, base_skin.side], axis=1)[tip_rows])

# %%
# The file ids become 0-based indices in the order of the file, and the mesh keeps the ids
# (``node_ids``, ``cell_ids``) to name a node as the mesher did. The surface ``TIP`` (Abaqus faces S1 to S4)
# becomes a facet set of rows ``(cell, side)``. The reader also reports the card it read but did not take: a
# CPS4 is a plane-stress element, a choice that is declared in DynaJAX, not read.
#
# **What a model checks.** :class:`~dyna_jax.model.Setup` checks the mesh when it is created, each declaration
# when it is made, and the whole model at :meth:`~dyna_jax.model.Setup.build`. Each refusal names what to fix.


def refusal(make):
    """The message of the error that ``make()`` raises, wrapped for the page."""
    try:
        make()
    except ValueError as error:
        return textwrap.fill(str(error), 100, initial_indent="    ",
                             subsequent_indent="    ")
    raise AssertionError("not refused")


def mixed_degrees():
    linear_cell = mesh.cells["quad8"][1:, :4]                  # corners only
    dj.model.Setup(dj.model.Mesh(mesh.nodes, {"quad8": mesh.cells["quad8"][:1],
                                              "quad4": linear_cell}))


def clockwise():
    flipped = base.cells["quad4"][:, ::-1]                     # nodes in reverse order
    setup = dj.model.Setup(dj.model.Mesh(base.nodes, {"quad4": flipped}))
    setup.material("steel", E=210e9, nu=0.3)
    setup.elements("plate", formulation="plane_stress")
    setup.build()


def no_formulation():
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.build()


def unknown_region():
    dj.model.Setup(mesh).displacement("clamp", nodes="LEFT", x=0.0)


for name, make in (("a linear cell beside a quadratic one", mixed_degrees),
                   ("cells numbered clockwise", clockwise),
                   ("planar cells without a formulation", no_formulation),
                   ("a region that does not exist", unknown_region)):
    print(f"{name}:\n{refusal(make)}")

# %%
# A model that passes every check builds, and numbers its degrees of freedom: two per node in a planar model,
# less the prescribed ones.
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3)
setup.elements("plate", formulation="plane_stress", thickness=0.01)
setup.displacement("clamp", nodes="FIXED", x=0.0, y=0.0)
setup.pressure("load", facets="TIP", p=1e6)
structure = setup.build()
print(f"{structure.dofmap.n_dofs} dofs, {structure.dofmap.n_free} free")
assert structure.dofmap.n_free == 2 * (mesh.n_nodes - len(mesh.node_sets["FIXED"]))

# %%
# Results and visualization
# -------------------------
# The drawings above are the results of this chapter: the node numbers of the linear and the quadratic mesh, and
# the sets as the viewer sees them. The quad8 mesh has 53 nodes, the 21 corners of the quad4 mesh and one node on
# each of its 32 edges; the deck read back gives the quad4 mesh, its sets and its surface exactly.
#
# Physical interpretation
# -----------------------
# A mesh is a geometry and a topology: the coordinates say where the matter is, the cells which nodes move
# together. The node order of a cell is not a convention without consequence: it fixes the orientation of the
# map from the parent element, hence the sign of every integral. Quadratic cells cost more nodes (53 against 21
# here) but represent a curved boundary and a bending field far better (chapter 3). Named sets make a model
# independent of the numbering: refine the mesh and the declarations stay the same.
#
# Common mistakes
# ---------------
# * **Cells numbered clockwise**, often after mirroring a mesh: the build refuses them ("non-positive
#   Jacobian"). Reverse the corners of each cell, and for a quadratic cell its middles as well.
# * **File ids taken for indices**: node 101 of a file is index 0 of the mesh. Use ``mesh.node_ids`` to find a
#   node by its file id: ``np.flatnonzero(np.isin(mesh.node_ids, [101, 105]))``.
# * **A linear and a quadratic mesh joined**: an edge with a middle node on one side and none on the other leaves
#   that node free. Make the whole mesh quadratic with ``with_degree(2)``.
# * **Comparing floats exactly** in a set condition: ``x == 0.4`` misses a node at 0.39999999999999997; use
#   ``np.isclose``.
#
# Exercises
# ---------
# 1. Split each quad4 of the bracket into two tri3 cells (``{"tri3": ...}``, counter-clockwise), make the mesh
#    quadratic and count its nodes. Which formula gives the count?
# 2. Add a facet set ``INNER`` for the two edges of the inner corner of the L, with
#    :meth:`~dyna_jax.model.Mesh.boundary`.
# 3. Write the same deck with quadratic cells (Abaqus ``CPS8``, the corners then the middles) and read it back.
#
# Related API and theory
# ----------------------
# * :class:`~dyna_jax.model.Mesh` (:meth:`~dyna_jax.model.Mesh.with_degree`,
#   :meth:`~dyna_jax.model.Mesh.with_sets`, :meth:`~dyna_jax.model.Mesh.nodes_where`,
#   :meth:`~dyna_jax.model.Mesh.cells_where`, :meth:`~dyna_jax.model.Mesh.nodes_of`,
#   :meth:`~dyna_jax.model.Mesh.boundary`, :meth:`~dyna_jax.model.Mesh.from_deck`),
#   :func:`~dyna_jax.exchange.read_deck`, :func:`dj.view.scene <dyna_jax.view.scene>`.
# * User guide: :doc:`/user_guide/mesh`, :doc:`/user_guide/files`, :doc:`/user_guide/elements`. Theory:
#   :doc:`/theory/finite_elements` (the isoparametric map).
# * Next chapter: :doc:`plot_03_shape_functions_and_quadrature`, what happens inside a cell.
#
# References
# ----------
# The isoparametric map and the element node orders are those of the textbooks :footcite:`hughes2000`
# :footcite:`zienkiewicz2013`.
#
# .. footbibliography::
