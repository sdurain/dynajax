"""
5. Boundary conditions and loads
================================

.. example-meta::
   :level: intermediate
   :domain: Finite element basics, Linear elasticity
   :runtime: about 30 s

A steel block standing on its base, pushed sideways by a pressure, pressed on its top and loaded by its weight:
supports, imposed displacements, forces, pressures and gravity, the reactions and the global balance of forces and
moments checked exactly, a linear constraint, and what in a model is a value and what is fixed at the build.
"""

# %%
# Learning objectives
# -------------------
# * Declare supports and imposed displacements (:meth:`~dyna_jax.model.Setup.displacement`), forces
#   (:meth:`~dyna_jax.model.Setup.force`, per node or ``total=True``), pressures on facets
#   (:meth:`~dyna_jax.model.Setup.pressure`) and gravity (:meth:`~dyna_jax.model.Setup.gravity`).
# * Read the nodal loads (:meth:`~dyna_jax.model.Structure.load`) and the reactions, and check the global balance.
# * Tie degrees of freedom with a linear constraint (:meth:`~dyna_jax.model.Setup.constraint`).
# * Know what can change without a new build (the named values) and what cannot.
#
# Prerequisites
# -------------
# :doc:`plot_02_meshes_and_elements` (sets of nodes and facets) and :doc:`plot_04_materials_as_energies` (a
# material). The weak form of :doc:`plot_01_fem_in_one_dimension`: forces are natural conditions, displacements
# essential ones.
#
# Physical problem
# ----------------
# A steel block 0.4 m wide, 0.2 m high and 10 mm thick (plane stress) stands on a rigid base that holds it. A
# fluid pushes on its left face with a pressure of 2 MPa, a press pushes down on its top with 20 kN, and it carries
# its own weight. What does the base carry, and where? Then: what if the base settles and tilts, and what if a
# rigid plate keeps the top level?
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

W, H, t = 0.4, 0.2, 0.01                             # width, height, thickness (m)
E, nu, rho, g = 210e9, 0.3, 7850.0, 9.81             # steel, gravity (SI)
p, P = 2e6, 20e3                                     # side pressure (Pa), top load (N)

# %%
# Mathematical formulation
# ------------------------
# The weak form of equilibrium, for every virtual displacement :math:`\mathbf{v}` that vanishes where the
# displacement is prescribed, reads :footcite:`hughes2000`
#
# .. math::
#
#    \int_\Omega \boldsymbol\sigma(\mathbf{u}) : \boldsymbol\varepsilon(\mathbf{v})\, dV
#    = \int_\Omega \rho\,\mathbf{g}\cdot\mathbf{v}\, dV
#    + \int_{\Gamma_p} (-p\,\mathbf{n})\cdot\mathbf{v}\, dS + \sum_k \mathbf{F}_k\cdot\mathbf{v}(\mathbf{x}_k),
#
# with :math:`\mathbf{n}` the outward normal. Each load becomes a nodal vector, :math:`f_a = \int \rho g N_a\,dV`
# for gravity and :math:`f_a = -p\int N_a\,\mathbf{n}\,dS` for a pressure: the *consistent* loads. The prescribed
# displacements are eliminated from the unknowns (chapter 6), and the **reactions** are the forces that the
# supports must apply for the equilibrium of the prescribed degrees of freedom,
# :math:`\mathbf{R} = \mathbf{K}_{p\cdot}\mathbf{u} - \mathbf{f}_p`. Taking :math:`\mathbf{v}` a rigid translation
# or rotation in the weak form gives the **global balance**: the reactions and the applied loads have zero
# resultant and zero moment, exactly, whatever the mesh.
#
# Model description
# -----------------
# 8 x 4 quad8 cells in plane stress. Node sets: ``BASE`` (:math:`y = 0`), ``TOP`` (:math:`y = H`), and for the
# constraint the top left corner ``TOP_REF`` and the rest of the top ``TOP_REST``. Facet set: ``LEFT``, the edges
# at :math:`x = 0`.


def rectangle(nx, ny, lx, ly):
    """quad4 cells on [0, lx] x [0, ly], node (i, j) numbered i + (nx + 1) j."""
    x = np.linspace(0.0, lx, nx + 1)
    y = np.linspace(0.0, ly, ny + 1)
    nodes = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1).reshape(-1, 2)
    i, j = (k.ravel() for k in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))

    def n(i, j):
        return i + (nx + 1) * j

    quads = np.stack([n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)], axis=1)
    return dj.model.Mesh(nodes, {"quad4": quads})


mesh = rectangle(8, 4, W, H).with_degree(2)
x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
top = np.flatnonzero(np.isclose(y, H))
corner = top[np.argmin(x[top])]                      # the top left node
skin = mesh.boundary()
on_left = np.all(np.isclose(mesh.nodes[skin.facets["line3"], 0], 0.0), axis=1)
mesh = mesh.with_sets(
    node_sets={"BASE": np.flatnonzero(np.isclose(y, 0.0)), "TOP": top,
               "TOP_REF": [corner], "TOP_REST": top[top != corner]},
    facet_sets={"LEFT": np.stack([skin.cell, skin.side], axis=1)[on_left]})

# %%
# Step-by-step implementation
# ---------------------------
# **The declarations.** A displacement of 0 is a support; the base is held in both directions. ``total=True``
# shares one force equally among the nodes of the region (without it, the value is the force on each node). A
# positive pressure pushes towards the matter: on the left face, along :math:`+x`. The gravity is an acceleration;
# its load uses the density of the material.


def block_setup():
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=nu, rho=rho)
    setup.elements("block", formulation="plane_stress", thickness=t)
    setup.displacement("base", nodes="BASE", x=0.0, y=0.0)
    setup.pressure("fluid", facets="LEFT", p=p)
    setup.force("press", nodes="TOP", y=-P, total=True)
    setup.gravity("weight", y=-g)
    return setup


structure = block_setup().build()
print("named values:", sorted(structure.values))

# %%
# **The nodal loads.** :meth:`~dyna_jax.model.Structure.load` gives the load vector on the free dofs, and
# ``dofmap.expand`` the nodal field. With the values of the press and the weight set to zero (the values are
# optional and partial), only the pressure remains: on a quadratic edge of height :math:`h` its consistent shares
# are :math:`1/6, 2/3, 1/6` of :math:`p\,t\,h`, so a node shared by two edges takes :math:`1/3`. The ``total=True``
# force of the press, in contrast, gives every top node the same share.
pressure_only = structure.dofmap.expand(
    structure.load({"press.y": 0.0, "weight.y": 0.0}))
left = np.flatnonzero(np.isclose(x, 0.0))
left = left[np.argsort(y[left])]
h = H / 4
shares = np.asarray(pressure_only[left, 0]) / (p * t * h)
print("pressure shares up the left face, in p t h:", np.round(shares, 4))
print("(the base node is held: its share goes to the reactions)")
assert np.allclose(shares[1:], [2 / 3, 1 / 3, 2 / 3, 1 / 3, 2 / 3, 1 / 3, 2 / 3, 1 / 6],
                   rtol=1e-12)
press_only = structure.dofmap.expand(structure.load({"fluid.p": 0.0, "weight.y": 0.0}))
print(f"press on each of the {len(top)} top nodes: "
      f"{np.unique(np.round(np.asarray(press_only[top, 1]), 6))} N")

# %%
# **The analysis and the reactions.** ``reactions`` [n_nodes, 2] holds the force of the supports at each
# prescribed dof, zero elsewhere.
result = dj.analysis.static_analysis(structure)
u = np.asarray(result.displacement)
R = np.asarray(result.reactions)
print(f"largest displacement {np.abs(u).max() * 1e6:.2f} um")
print(f"base reaction: Rx = {R[:, 0].sum() / 1e3:.6f} kN, "
      f"Ry = {R[:, 1].sum() / 1e3:.6f} kN")

# %%
# **The global balance.** The applied loads in closed form: the pressure :math:`p\,t\,H` along :math:`+x`, the
# press :math:`P` and the weight :math:`\rho g\, t\, W H` along :math:`-y`; their moments about the origin
# :math:`M = \sum (x F_y - y F_x)`: :math:`-p\,t\,H^2/2` for the pressure, :math:`-\rho g\,t\,H W^2/2` for the
# weight, and :math:`-P\,\bar{x}` for the press, :math:`\bar{x} = W/2` the mean abscissa of the top nodes.
weight = rho * g * t * W * H
force_x, force_y = p * t * H, -P - weight
moment = -p * t * H**2 / 2 - rho * g * t * H * W**2 / 2 - P * x[top].mean()
reaction_moment = np.sum(x * R[:, 1] - y * R[:, 0])
print(f"x: reactions {R[:, 0].sum(): .6f} N, loads {force_x: .6f} N")
print(f"y: reactions {R[:, 1].sum(): .6f} N, loads {force_y: .6f} N")
print(f"moment: reactions {reaction_moment: .6f} N m, loads {moment: .6f} N m")
assert abs(R[:, 0].sum() + force_x) < 1e-9 * P          # exact, up to round-off
assert abs(R[:, 1].sum() + force_y) < 1e-9 * P
assert abs(reaction_moment + moment) < 1e-9 * P * W

# %%
# The balance holds to round-off: it is a property of the consistent loads and of the weak form, not of the
# accuracy of the mesh. It is the first check of any model, and a wrong sign or a forgotten load shows here.
#
# **Imposed displacements, and what is a value.** The base settles by 0.1 mm and tilts by :math:`10^{-4}` rad:
# its prescribed vertical displacement becomes :math:`-\delta + \theta x`, one value per node. No new build: the
# imposed displacement is the named value ``"base.y"``, given to the analysis. The motion of the base is a rigid
# one, so the block follows it rigidly, :math:`\Delta\mathbf{u} = (-\theta y, -\delta + \theta x)`, without any
# new stress: the reactions do not change.
delta, theta = 1e-4, 1e-4
settled = dj.analysis.static_analysis(structure, {"base.y": -delta + theta * x,
                                                  "base.x": -theta * y})
motion = np.asarray(settled.displacement) - u
rigid = np.stack([-theta * y, -delta + theta * x], axis=1)
print(f"added motion against the rigid one: {np.abs(motion - rigid).max():.1e} m")
change = np.abs(np.asarray(settled.reactions) - R).max()
print(f"change of the reactions: {change:.1e} N")
assert np.abs(motion - rigid).max() < 1e-15
assert change < 1e-9 * P

# %%
# The values are optional and partial: give only what changes. The analysis is linear in the loads, so the
# responses of the three loads alone add up to the response of all three (superposition):
alone = {name: dj.analysis.static_analysis(structure, values).displacement
         for name, values in (("fluid", {"press.y": 0.0, "weight.y": 0.0}),
                              ("press", {"fluid.p": 0.0, "weight.y": 0.0}),
                              ("weight", {"fluid.p": 0.0, "press.y": 0.0}))}
total = sum(np.asarray(field) for field in alone.values())
print(f"superposition: {np.abs(total - u).max() / np.abs(u).max():.1e} "
      "of the largest displacement")
assert np.abs(total - u).max() < 1e-9 * np.abs(u).max()      # solver tolerance

# %%
# **A linear constraint.** A rigid plate on the top keeps it level: every top node moves vertically as the top
# left corner does, :math:`u_y(\text{node}) - u_y(\text{corner}) = 0`.
# :meth:`~dyna_jax.model.Setup.constraint` takes a list of terms ``(nodes, component, coefficient)``; the first is
# the *slave*, the dof that the equation determines, written at each node of its region, the others are its
# masters. The equation is eliminated exactly (master-slave), and a force on a slave goes to its master.
setup = block_setup()
setup.constraint("level", [("TOP_REST", "y", 1.0), ("TOP_REF", "y", -1.0)])
levelled = setup.build()
plate = dj.analysis.static_analysis(levelled)
top_uy = np.asarray(plate.displacement[top, 1])
R_plate = np.asarray(plate.reactions)
print(f"spread of u_y over the top: {top_uy.max() - top_uy.min():.1e} m "
      f"(without the plate {u[top, 1].max() - u[top, 1].min():.2e} m)")
print(f"free dofs: {structure.dofmap.n_free} without, "
      f"{levelled.dofmap.n_free} with the plate")
assert top_uy.max() - top_uy.min() < 1e-15
assert abs(R_plate[:, 1].sum() + force_y) < 1e-9 * P     # the balance still holds
assert levelled.dofmap.n_free == structure.dofmap.n_free - (len(top) - 1)

# %%
# **What is static.** The named values (moduli, densities, thicknesses, forces, pressures, accelerations, imposed
# displacements, the right-hand sides of constraints) change without a new build, and ``jax.grad`` and ``jax.vmap``
# take them. Fixed at the build: the regions, which components are prescribed, ``total=``, the formulations and
# laws, the terms and coefficients of a constraint, the shapes of the values. Changing one of them is a new
# :meth:`~dyna_jax.model.Setup.build`, as the levelled top above.
#
# Results and visualization
# -------------------------
# The deformed block, magnified, with the von Mises stress; and the reactions of the base. The nodal reactions
# alternate between the corner and the middle nodes of the quad8 cells: they are nodal forces, the consistent
# shares of a distributed traction (:math:`1/6, 2/3, 1/6` of each edge, as for the pressure above). Divided by the
# length each node carries, :math:`t\int N_a\,ds`, they give the traction that the base applies: a smooth curve.
base = mesh.node_sets["BASE"]
base = base[np.argsort(x[base])]
hx = W / 8
carried = np.where(np.arange(len(base)) % 2 == 1, 2 / 3, 1 / 3) * hx
carried[[0, -1]] = hx / 6                                  # the two ends: one edge each
traction = R[base, 1] / (t * carried)
fig, (top_panel, bottom_panel) = plt.subplots(
    2, 1, figsize=(6.4, 7.0), layout="constrained", height_ratios=[3, 2])
dj.view.figure(dj.view.scene(structure, result), field="von_mises", ax=top_panel,
               title="von Mises stress (Pa), deformed")
bottom_panel.plot(x[base], R[base, 1] / 1e3, "o:", ms=3, color="0.5",
                  label="nodal reaction R_y (kN)")
bottom_panel.plot(x[base], traction / 1e6, "s-", ms=3, color="#0d5c7a",
                  label="traction of the base (MPa)")
bottom_panel.axhline(-force_y / (W * t) / 1e6, color="#c2410c", ls="--", lw=1,
                     label="mean traction (MPa)")
bottom_panel.set_xlabel("x along the base (m)")
bottom_panel.set_ylabel("kN, MPa")
bottom_panel.set_title("Vertical reactions of the base")
bottom_panel.legend()
plt.show()
print(f"traction of the base: {traction[0] / 1e6:.2f} MPa at the left end, "
      f"{traction[-1] / 1e6:.2f} MPa at the right end, "
      f"mean {-force_y / (W * t) / 1e6:.2f} MPa")

# %%
# Physical interpretation
# -----------------------
# The reactions are the only information the model gives about the supports: their resultant balances the loads,
# their distribution says where the base works. The side pressure tends to overturn the block about its right
# edge, so the base pushes harder on the right than on the left, where it carries almost nothing (the block is
# glued to its base; a block free to lift off is a contact problem, :doc:`/user_guide/contact`). The top of the
# deformed block is wavy: the press was declared with ``total=True``, equal shares on the corner and middle nodes,
# which is not a uniform pressure on quad8 cells (see below). A rigid motion of the supports changes the
# displacements and nothing else; a constraint removes degrees of freedom and adds the stiffness of a rigid part
# without meshing it.
assert traction[-1] > 2 * traction[0] > 0                    # measured 12.1 and 1.1 MPa

# %%
# Common mistakes
# ---------------
# * **A uniform traction given as** ``total=True`` **on quadratic cells**: the equal shares are not the
#   consistent ones (:math:`1/6, 2/3, 1/6` per edge); the load is statically right but its distribution is wrong
#   near the edge. Give a traction as a pressure on facets.
# * **The sign of a pressure**: positive towards the matter. A suction is negative.
# * **A body not held**: a static analysis needs supports that stop every rigid motion (two translations and the
#   rotation in plane, six in 3D); otherwise the stiffness is singular.
# * **Gravity without density**: ``gravity`` needs the ``rho`` of the materials, and the build refuses a model
#   without it.
# * **A support on a slave**: a dof cannot be both prescribed and the slave of a constraint; prescribe its master.
#
# Exercises
# ---------
# 1. Give the top load as a pressure on a facet set of the top edges with the same resultant, and compare the
#    stresses under the top with those of ``total=True``.
# 2. Hold the base in :math:`y` only, and in :math:`x` at its left node: compare the horizontal reactions.
# 3. Impose a vertical displacement of the top plate (a displacement of ``TOP_REF``) in place of the press, and
#    find the force it takes in the reactions.
#
# Related API and theory
# ----------------------
# * :meth:`~dyna_jax.model.Setup.displacement`, :meth:`~dyna_jax.model.Setup.force`,
#   :meth:`~dyna_jax.model.Setup.pressure`, :meth:`~dyna_jax.model.Setup.gravity`,
#   :meth:`~dyna_jax.model.Setup.constraint`, :meth:`~dyna_jax.model.Structure.load`,
#   :class:`~dyna_jax.assembly.DofMap`, :class:`~dyna_jax.analysis.StaticResult` (``reactions``).
# * User guide: :doc:`/user_guide/boundary_conditions`. Theory: :doc:`/theory/finite_elements`.
# * Next chapter: :doc:`plot_06_assembly`, the matrices behind these results.
#
# References
# ----------
# The weak form with natural and essential conditions: Hughes :footcite:`hughes2000`; consistent nodal loads:
# Zienkiewicz, Taylor and Zhu :footcite:`zienkiewicz2013`.
#
# .. footbibliography::
