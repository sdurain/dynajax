"""
Your first finite element problem, step by step
===============================================

.. example-meta::
   :level: beginner
   :domain: Linear elasticity, Finite element basics
   :runtime: about 15 s

A thick steel tube under internal pressure, Lamé's problem: every step of a DynaJAX model (the mesh and its
sets, the declarations, the build, the analysis, the fields of the result) explained, and the radial
displacement, the stresses and the reactions checked against the closed form.
"""

# %%
# The problem
# -----------
# A long tube of inner radius :math:`a` and outer radius :math:`b`, made of an isotropic elastic material
# (Young's modulus :math:`E`, Poisson's ratio :math:`\nu`), carries a pressure :math:`p` on its bore. Far from
# its ends the tube does not stretch along its axis: the problem is one of **plane strain** in a cross-section.
# Lamé solved it in closed form :footcite:`timoshenko1970`: with :math:`c = p a^2 / (b^2 - a^2)`,
#
# .. math::
#
#    u_r(r) = \frac{1+\nu}{E}\, c \left[(1 - 2\nu)\, r + \frac{b^2}{r}\right], \qquad
#    \sigma_r(r) = c \left(1 - \frac{b^2}{r^2}\right), \qquad
#    \sigma_\theta(r) = c \left(1 + \frac{b^2}{r^2}\right),
#
# and :math:`\sigma_z = \nu(\sigma_r + \sigma_\theta) = 2\nu c`. The hoop stress :math:`\sigma_\theta` is largest
# at the bore. These formulas are the reference of every check of this page.
#
# The cross-section has two planes of symmetry, so a quarter of it is enough: the symmetry is written as
# supports on the two cut edges. The units are those of SI (m, N, Pa): DynaJAX converts nothing, so any
# consistent system works.
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

a, b = 0.1, 0.2                      # inner and outer radii (m)
E, nu = 210e9, 0.3                   # steel (Pa, -)
p = 50e6                             # internal pressure (Pa)
c = p * a**2 / (b**2 - a**2)


def lame_ur(r):
    return (1 + nu) / E * c * ((1 - 2 * nu) * r + b**2 / r)


def lame_stresses(r):
    return c * (1 - b**2 / r**2), c * (1 + b**2 / r**2)       # sigma_r, sigma_theta


# %%
# Step 1: the mesh
# ----------------
# DynaJAX has no mesher: a :class:`~dyna_jax.model.Mesh` is made of arrays, the node coordinates and the cells
# grouped by type. A quarter ring is a rectangle in polar coordinates :math:`(r, \theta)`, so the mesh is built
# there, as quad4 cells, then made quadratic with :meth:`~dyna_jax.model.Mesh.with_degree` (quad8 cells: one
# more node at the middle of each edge), and only then mapped to :math:`(x, y)`. The middle nodes are placed
# in :math:`(r, \theta)`, so after the mapping they lie on the arcs: the quad8 cells follow the circular
# boundaries, where straight-edged quad4 cells would cut them.
#
# The cells are numbered counter-clockwise (the VTK order): a cell numbered the other way has a negative
# Jacobian, and DynaJAX refuses it.
nr, nt = 6, 12                       # cells across the wall, cells along the quarter


def rectangle(nx, ny, x0, lx, ly):
    """quad4 cells on [x0, x0 + lx] x [0, ly], node (i, j) numbered i + (nx + 1) j."""
    x = np.linspace(x0, x0 + lx, nx + 1)
    y = np.linspace(0.0, ly, ny + 1)
    nodes = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1).reshape(-1, 2)
    i, j = (k.ravel() for k in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))

    def n(i, j):
        return i + (nx + 1) * j

    quads = np.stack([n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)], axis=1)
    return dj.model.Mesh(nodes, {"quad4": quads})


polar = rectangle(nr, nt, a, b - a, np.pi / 2).with_degree(2)     # (r, theta), quad8
r, theta = polar.nodes[:, 0], polar.nodes[:, 1]
mesh = dj.model.Mesh(np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1),
                     polar.cells)
print(mesh.n_nodes, "nodes,", mesh.n_cells, "cells of type", list(mesh.cells))
print("coordinates:", mesh.nodes.shape, "(a planar mesh is completed by z = 0)")

# %%
# Step 2: the sets
# ----------------
# The declarations of a model act on **named regions** of the mesh: node sets (supports, point loads), element
# sets (materials), facet sets (pressures). :meth:`~dyna_jax.model.Mesh.nodes_where` selects nodes by a
# condition on their coordinates. A facet is a row ``(cell, side)``: the cell, and the number of its edge (in
# 2D) or face (in 3D). :meth:`~dyna_jax.model.Mesh.boundary` gives every facet of the skin of the mesh with its
# cell and side; the bore is the part of the skin at :math:`r = a`.
skin = mesh.boundary()
edges = skin.facets["line3"]                         # the edges of quad8 cells: line3
on_bore = np.all(np.isclose(np.hypot(mesh.nodes[edges, 0], mesh.nodes[edges, 1]), a),
                 axis=1)
mesh = mesh.with_sets(
    node_sets={"x_axis": mesh.nodes_where(lambda x, y, z: np.isclose(y, 0.0)),
               "y_axis": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))},
    facet_sets={"bore": np.stack([skin.cell, skin.side], axis=1)[on_bore]})
print({name: len(nodes) for name, nodes in mesh.node_sets.items()},
      "| bore:", len(mesh.facet_sets["bore"]), "edges")

# %%
# Step 3: the declarations
# ------------------------
# A :class:`~dyna_jax.model.Setup` declares the model on the mesh, one call per line, each naming itself:
#
# * :meth:`~dyna_jax.model.Setup.material`: the law and its parameters. One material and no
#   :meth:`~dyna_jax.model.Setup.assign`: it takes every cell.
# * :meth:`~dyna_jax.model.Setup.elements`: what the cells compute. Planar cells need a ``formulation``;
#   ``"plane_strain"`` takes a thickness of 1 m by default, so the forces and reactions are per metre of tube.
# * :meth:`~dyna_jax.model.Setup.displacement`: a value of 0 is a support. On the edge :math:`y = 0` the
#   symmetry forbids :math:`u_y`; on :math:`x = 0`, :math:`u_x`.
# * :meth:`~dyna_jax.model.Setup.pressure`: positive towards the matter, so a positive :math:`p` on the bore
#   pushes the wall outwards.
#
# Every number becomes a **named value**, ``"<declaration>.<keyword>"``: the analyses read them, and the
# derivatives are taken with respect to them (:doc:`plot_03_first_gradient`).
setup = dj.model.Setup(mesh)
setup.material("steel", E=E, nu=nu)
setup.elements("ring", formulation="plane_strain")
setup.displacement("symmetry_x", nodes="x_axis", y=0.0)
setup.displacement("symmetry_y", nodes="y_axis", x=0.0)
setup.pressure("inside", facets="bore", p=p)

# %%
# Step 4: the build
# -----------------
# :meth:`~dyna_jax.model.Setup.build` checks the whole model once (a formulation for every cell, a material
# for every cell, the Jacobians of the cells, a load on at least one free degree of freedom...), numbers the
# degrees of freedom, and computes the sparsity pattern of the matrices. It gives a
# :class:`~dyna_jax.model.Structure`, which every analysis takes. The 2 dofs per node of a planar model, less
# the prescribed ones, are the unknowns of the problem.
structure = setup.build()
print("named values:", sorted(structure.values))
print(structure.dofmap.n_dofs, "dofs,", structure.dofmap.n_free, "free")

# %%
# Step 5: the analysis
# --------------------
# :func:`~dyna_jax.analysis.static_analysis` solves the equilibrium :math:`\mathbf{K}\mathbf{u} = \mathbf{f}`
# with the declared values. Its result holds the nodal fields: ``displacement`` [n_nodes, 2] (the imposed values
# on the prescribed dofs) and ``reactions`` [n_nodes, 2] (the forces of the supports, zero elsewhere).
result = dj.analysis.static_analysis(structure)
u = np.asarray(result.displacement)
print("displacement:", u.shape, "| largest |u|:", f"{np.abs(u).max() * 1e6:.3f} um")

# %%
# Step 6: the displacement against Lamé
# -------------------------------------
# The radial displacement is the projection of :math:`\mathbf{u}` on the unit radial vector of each node.
# It is compared with Lamé's formula at every node.
x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
radius, angle = np.hypot(x, y), np.arctan2(y, x)
radial = np.stack([np.cos(angle), np.sin(angle)], axis=1)
hoop = np.stack([-np.sin(angle), np.cos(angle)], axis=1)
u_r = np.sum(u * radial, axis=1)
error_u = np.max(np.abs(u_r / lame_ur(radius) - 1))
print(f"u_r at the bore: {u_r[np.isclose(radius, a)].mean() * 1e6:.4f} um, "
      f"Lame {lame_ur(a) * 1e6:.4f} um")
print(f"largest relative error of u_r over the nodes: {error_u:.1e}")
assert error_u < 1e-4               # measured 1.5e-5 with 6 x 12 quad8 cells

# %%
# Step 7: the reactions
# ---------------------
# The reactions are the forces that the supports apply. Cut the quarter along :math:`y = 0`: the supports of
# that edge carry the hoop force of the wall, and the equilibrium of the quarter in :math:`y` says that it
# balances the pressure on the bore, :math:`\int_0^{\pi/2} p\, a \sin\theta\, d\theta = p\,a` per metre. This
# holds for any mesh: the pressure loads and the reactions are in exact balance.
reactions = np.asarray(result.reactions)
hoop_force = -reactions[mesh.node_sets["x_axis"], 1].sum()
print(f"hoop force through the wall: {hoop_force / 1e6:.6f} MN/m, "
      f"p a = {p * a / 1e6} MN/m")
assert abs(hoop_force / (p * a) - 1) < 1e-10      # exact balance, up to round-off

# %%
# Step 8: the stresses
# --------------------
# :meth:`~dyna_jax.model.Structure.stress_state` computes the stresses of a displacement field with the law and
# the formulation that assemble the stiffness: at the quadrature points of each cell, then extrapolated to the
# nodes and averaged over the cells around each node. The result is a full 3 x 3 tensor per node, in the global
# axes (index 2 is :math:`z`); the radial and hoop components follow by projection,
# :math:`\sigma_\theta = \mathbf{t}\cdot\boldsymbol\sigma\,\mathbf{t}`.
state = structure.stress_state(result.displacement)
sigma = np.asarray(state.stress)                      # [n_nodes, 3, 3]
in_plane = sigma[:, :2, :2]
sigma_r = np.einsum("ni,nij,nj->n", radial, in_plane, radial)
sigma_t = np.einsum("ni,nij,nj->n", hoop, in_plane, hoop)
exact_r, exact_t = lame_stresses(radius)
error_t = np.max(np.abs(sigma_t - exact_t)) / p
error_r = np.max(np.abs(sigma_r - exact_r)) / p
bore_hoop = sigma_t[np.isclose(radius, a)].mean()
print(f"hoop stress at the bore: {bore_hoop / 1e6:.2f} MPa, "
      f"Lame {exact_t.max() / 1e6:.2f} MPa")
print(f"largest error over the nodes, as a fraction of p: hoop {error_t:.4f}, "
      f"radial {error_r:.4f}")
print(f"sigma_z: mean {sigma[:, 2, 2].mean() / 1e6:.2f} MPa, "
      f"2 nu c = {2 * nu * c / 1e6} MPa")
assert error_t < 0.02 and error_r < 0.04    # measured 0.010 and 0.026 of p

# %%
# The nodal stresses are less accurate than the displacements: the stress is a derivative of the
# displacement, and its values at the nodes are extrapolated from the quadrature points, where the element
# is most accurate. The largest errors sit at the bore and the outer surface, where the stress varies fastest;
# a finer mesh across the wall reduces them.
#
# Step 9: the profiles through the wall
# -------------------------------------
# Every node gives a point :math:`(r, u_r)` and :math:`(r, \sigma)`; the curves are Lamé's.
rs = np.linspace(a, b, 200)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
left.plot(rs * 1e3, lame_ur(rs) * 1e6, color="0.5", lw=2, label="Lamé")
left.plot(radius * 1e3, u_r * 1e6, "o", ms=3, color="#0d5c7a", label="DynaJAX, quad8")
left.set_xlabel("radius r (mm)")
left.set_ylabel("radial displacement $u_r$ (µm)")
left.set_title("Radial displacement")
left.legend()
exact_r_curve, exact_t_curve = lame_stresses(rs)
right.plot(rs * 1e3, exact_t_curve / 1e6, color="0.5", lw=2, label="Lamé")
right.plot(rs * 1e3, exact_r_curve / 1e6, color="0.5", lw=2)
right.plot(radius * 1e3, sigma_t / 1e6, "o", ms=3, color="#0d5c7a",
           label=r"$\sigma_\theta$, DynaJAX")
right.plot(radius * 1e3, sigma_r / 1e6, "s", ms=3, color="#c2410c",
           label=r"$\sigma_r$, DynaJAX")
right.set_xlabel("radius r (mm)")
right.set_ylabel("stress (MPa)")
right.set_title("Hoop and radial stresses")
right.legend()
plt.show()

# %%
# Step 10: a picture of the field
# -------------------------------
# :func:`dj.view.scene <dyna_jax.view.scene>` gathers a model and its result (the mesh, the fields of each
# step), and :func:`dj.view.figure <dyna_jax.view.figure>` draws one field with Matplotlib (vector in 2D),
# here in an Axes of ours (``ax=``). A field of your own, here the hoop stress, joins the scene through
# ``point_data``. The deformed shape is magnified (the factor is in the title); the viewer has no units, so they
# go in the title.
scene = dj.view.scene(structure, result, point_data={"hoop_stress": sigma_t})
fig, ax = plt.subplots(figsize=(5.0, 4.2), layout="constrained")
dj.view.figure(scene, field="hoop_stress", ax=ax,
               title="Hoop stress (Pa) of the tube under 50 MPa")
plt.show()

# %%
# What to remember
# ----------------
# * A model is a mesh with **named sets**, a :class:`~dyna_jax.model.Setup` of declarations on those sets, and
#   one :meth:`~dyna_jax.model.Setup.build`.
# * Planar cells lie in :math:`z = 0`, are numbered counter-clockwise, and need a ``formulation``.
# * A result holds nodal fields; the stresses come from
#   :meth:`~dyna_jax.model.Structure.stress_state`, in global axes, as full tensors.
# * Check a model on a problem whose answer you know before trusting it on one whose answer you do not.
#
# :doc:`plot_03_first_gradient` differentiates such a model with respect to its named values, and
# :doc:`/learn/index` explains each of these steps in depth.
#
# .. footbibliography::
