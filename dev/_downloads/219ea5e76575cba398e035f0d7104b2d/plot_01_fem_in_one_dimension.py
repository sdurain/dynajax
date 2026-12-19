"""
1. The finite element method in one dimension
=============================================

.. example-meta::
   :level: beginner
   :domain: Finite element basics, Linear elasticity
   :runtime: about 10 s

A steel rod hanging under its own weight and a load: the finite element method written by hand in a dozen lines of
NumPy (weak form, shape functions, element stiffness, assembly, solve), checked against the exact solution and its
convergence with the mesh, then the same rod in DynaJAX, equal to the hand-written one to round-off.
"""

# %%
# Learning objectives
# -------------------
# * Go from the differential equation of a bar (the strong form) to its weak form, and from the weak form to a
#   linear system :math:`\mathbf{K}\mathbf{u} = \mathbf{f}`.
# * Build the stiffness of one element from its shape functions, assemble the elements, apply a support, solve.
# * Measure how the error decreases when the mesh is refined, and read the slope of a log-log plot.
# * Write the same model with DynaJAX: :class:`~dyna_jax.model.Mesh`, :class:`~dyna_jax.model.Setup`,
#   :func:`~dyna_jax.analysis.static_analysis`.
#
# Prerequisites
# -------------
# Python and NumPy (arrays, ``np.linalg.solve``); the stress and strain of a bar, :math:`\sigma = E\varepsilon`;
# an integral by parts. Nothing of DynaJAX: this chapter is the first.
#
# Physical problem
# ----------------
# A steel rod of length :math:`L = 100` m and cross-section :math:`A = 1` cm² hangs in a shaft from a beam at
# its top. It carries its own weight, a load per unit length :math:`q = \rho g A`, and a load hung at its lower
# end that pulls with a force :math:`P = 1` kN. How much does it stretch, and what is the force in each section?
# The axis :math:`x` points down from the top (:math:`x = 0`) to the free end (:math:`x = L`); :math:`u(x)` is
# the downward displacement of the section at :math:`x`.
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, A = 100.0, 1e-4                   # length (m), cross-section (m^2)
E, rho, g = 210e9, 7850.0, 9.81      # steel (Pa, kg/m^3), gravity (m/s^2)
P = 1e3                              # the load at the free end (N)
q = rho * g * A                      # the weight per unit length (N/m)
print(f"weight of the rod q L = {q * L:.2f} N, end load P = {P} N")

# %%
# Mathematical formulation
# ------------------------
# The equilibrium of a slice :math:`dx` of the rod, with the normal force :math:`N = EA\,u'`, is the **strong
# form**: a differential equation and its two boundary conditions,
#
# .. math::
#
#    \frac{d}{dx}\left(EA\,\frac{du}{dx}\right) + q = 0 \quad\text{on } (0, L), \qquad
#    u(0) = 0, \qquad EA\,\frac{du}{dx}(L) = P.
#
# Its exact solution is :math:`u(x) = \left[q\,(Lx - x^2/2) + P x\right] / (EA)`, with the normal force
# :math:`N(x) = q\,(L - x) + P`. Multiply the equation by a **test function** :math:`v` that vanishes where
# :math:`u` is prescribed (:math:`v(0) = 0`), integrate over the rod, and integrate by parts: the **weak form**
# asks for :math:`u` with :math:`u(0) = 0` such that, for every such :math:`v`,
#
# .. math::
#
#    \int_0^L EA\, u'\, v'\, dx = \int_0^L q\, v\, dx + P\, v(L).
#
# The end load enters by itself, through the boundary term of the integration by parts: a force on a boundary is
# a *natural* condition, a displacement an *essential* one, imposed on the unknowns
# :footcite:`hughes2000`. The finite element method looks for :math:`u` among the piecewise-linear functions of
# a mesh, :math:`u_h(x) = \sum_a N_a(x)\,u_a`, and takes the same functions as test functions (Galerkin). Each
# :math:`N_a` is a "hat": 1 at node :math:`a`, 0 at the other nodes, linear in between. On an element of length
# :math:`h` the weak form gives the element stiffness and load
#
# .. math::
#
#    \mathbf{k}_e = \int_e EA\, \mathbf{B}^{\mathsf T}\mathbf{B}\, dx
#    = \frac{EA}{h}\begin{bmatrix} 1 & -1 \\ -1 & 1\end{bmatrix}, \qquad
#    \mathbf{f}_e = \int_e q\, \mathbf{N}^{\mathsf T} dx = \frac{q h}{2}\begin{bmatrix} 1 \\ 1\end{bmatrix},
#
# with :math:`\mathbf{B} = [-1/h,\ 1/h]` the derivatives of the two shape functions of the element.
#
# Model description
# -----------------
# The rod is cut into :math:`n` elements of equal length, :math:`n + 1` nodes, one unknown per node (the
# displacement :math:`u_a`). The top is a support at node 0, the load :math:`P` a force at the last node, the
# weight a load per unit length on every element. SI units throughout.
#
# Step-by-step implementation
# ---------------------------
# **The shape functions.** On a mesh of four elements, the five hat functions; their sum is 1 everywhere, so a
# constant field is represented exactly.
xs = np.linspace(0.0, L, 401)
nodes_4 = np.linspace(0.0, L, 5)
fig, ax = plt.subplots(figsize=(6.4, 2.8), layout="constrained")
for a in range(5):
    hat = np.interp(xs, nodes_4, np.eye(5)[a])           # 1 at node a, 0 at the others
    ax.plot(xs, hat, label=f"$N_{a}$")
ax.plot(nodes_4, np.zeros(5), "ko")
ax.set_xlabel("x (m)")
ax.set_ylabel("shape function (-)")
ax.set_title("The hat functions of a mesh of four elements")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.3))
plt.show()

# %%
# **The element stiffness, by quadrature.** The integral :math:`\int_e EA\,\mathbf{B}^{\mathsf T}\mathbf{B}\,dx`
# is computed as a finite element code computes it: at the points of a Gauss rule on the parent segment
# :math:`[-1, 1]`, mapped to the element. The product of two constant derivatives needs one point; two are used,
# and the result is the closed form above.
points, weights = np.polynomial.legendre.leggauss(2)
h = 25.0
B = np.array([-1.0 / h, 1.0 / h])
k_quadrature = sum(w * (h / 2) * E * A * np.outer(B, B)   # dx = h/2 dxi
                   for w in weights)
k_closed = E * A / h * np.array([[1.0, -1.0], [-1.0, 1.0]])
print("element stiffness (kN/m):\n", k_quadrature / 1e3)
assert np.allclose(k_quadrature, k_closed, rtol=1e-14)       # exact: constant integrand

# %%
# **Assembly, support and solve.** Each element adds its 2 x 2 stiffness to the rows and columns of its two
# nodes, and its load to their entries of :math:`\mathbf{f}`. The support :math:`u_0 = 0` is applied by removing
# the row and the column of node 0, an *elimination*: the remaining system is the equilibrium of the free nodes.
# Without it :math:`\mathbf{K}` is singular: the rod could move as a whole.


def solve_rod(n):
    """Nodes [n+1] and displacements [n+1] of the rod cut into n linear elements."""
    x = np.linspace(0.0, L, n + 1)
    K, f = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    for e in range(n):
        h = x[e + 1] - x[e]
        dofs = [e, e + 1]
        K[np.ix_(dofs, dofs)] += E * A / h * np.array([[1.0, -1.0], [-1.0, 1.0]])
        f[dofs] += q * h / 2                             # the weight, half to each node
    f[n] += P                                            # the end load
    u = np.zeros(n + 1)
    u[1:] = np.linalg.solve(K[1:, 1:], f[1:])           # node 0 eliminated: u_0 = 0
    return x, u


def exact_u(x):
    return (q * (L * x - x**2 / 2) + P * x) / (E * A)


x4, u4 = solve_rod(4)
print("u at the nodes (mm):", np.round(u4 * 1e3, 6))
print("exact          (mm):", np.round(exact_u(x4) * 1e3, 6))
nodal_error = np.max(np.abs(u4 - exact_u(x4))) / exact_u(L)
print(f"largest nodal error, relative to the elongation: {nodal_error:.1e}")
assert nodal_error < 1e-12            # exact at the nodes, up to round-off

# %%
# The nodal values are **exact**, already with four elements. This is a property of one dimension (with exact
# load integration, the error of the linear elements vanishes at the nodes), not of the method in general:
# between the nodes the displacement is linear where the exact one is a parabola, and the strain is constant per
# element where the exact one varies. The convergence study measures those errors, in two integral norms,
#
# .. math::
#
#    \|u - u_h\|_{L^2} = \Big(\int_0^L (u - u_h)^2\,dx\Big)^{1/2}, \qquad
#    \|u' - u_h'\|_{L^2} = \Big(\int_0^L (u' - u_h')^2\,dx\Big)^{1/2},
#
# divided by the norms of the exact fields, and computed with a four-point Gauss rule per element (exact here:
# the integrands are polynomials of degree 4).
gauss_points, gauss_weights = np.polynomial.legendre.leggauss(4)


def errors(x, u):
    """The L2 errors of the displacement and of the strain, relative to their norms."""
    error_u = error_strain = norm_u = norm_strain = 0.0
    for e in range(len(x) - 1):
        h = x[e + 1] - x[e]
        s = (gauss_points + 1) / 2                       # [0, 1] along the element
        xq = x[e] + s * h
        u_h = u[e] + (u[e + 1] - u[e]) * s
        strain_h = (u[e + 1] - u[e]) / h
        strain = (q * (L - xq) + P) / (E * A)
        error_u += np.sum(gauss_weights * h / 2 * (exact_u(xq) - u_h) ** 2)
        error_strain += np.sum(gauss_weights * h / 2 * (strain - strain_h) ** 2)
        norm_u += np.sum(gauss_weights * h / 2 * exact_u(xq) ** 2)
        norm_strain += np.sum(gauss_weights * h / 2 * strain**2)
    return np.sqrt(error_u / norm_u), np.sqrt(error_strain / norm_strain)


counts = np.array([2, 4, 8, 16, 32, 64])
table = np.array([errors(*solve_rod(n)) for n in counts])
sizes = L / counts
slope_u = np.polyfit(np.log(sizes), np.log(table[:, 0]), 1)[0]
slope_strain = np.polyfit(np.log(sizes), np.log(table[:, 1]), 1)[0]
print(f"slopes: displacement {slope_u:.3f}, strain {slope_strain:.3f}")
assert abs(slope_u - 2) < 0.01 and abs(slope_strain - 1) < 0.01  # measured 2.000, 1.000

# %%
# **The same rod in DynaJAX.** DynaJAX computes in 2D or 3D, and its one-dimensional element is the **truss**:
# two-node ``bar2`` cells declared with ``formulation="truss"`` and a cross-section ``area``, in a 3D model. Its
# stiffness and its weight are those written above. A truss node has three displacements, and a line of trusses
# has no stiffness across its axis: the transverse displacements of every node are held, so that only the axial
# problem remains. The weight is a :meth:`~dyna_jax.model.Setup.gravity` along :math:`+x` (it uses the density
# :math:`\rho` of the material), the end load a :meth:`~dyna_jax.model.Setup.force`.
n = 8
x8 = np.linspace(0.0, L, n + 1)
mesh = dj.model.Mesh(np.stack([x8, 0 * x8, 0 * x8], axis=1),           # nodes [n+1, 3]
                     {"bar2": np.stack([np.arange(n), np.arange(1, n + 1)], axis=1)})
mesh = mesh.with_sets(node_sets={"top": [0], "end": [n], "all": np.arange(n + 1)})
setup = dj.model.Setup(mesh)
setup.material("steel", E=E, nu=0.3, rho=rho)
setup.elements("rod", formulation="truss", area=A)
setup.displacement("axis", nodes="all", y=0.0, z=0.0)       # the axial problem only
setup.displacement("top", nodes="top", x=0.0)
setup.gravity("weight", x=g)
setup.force("mass", nodes="end", x=P)
structure = setup.build()
result = dj.analysis.static_analysis(structure)
u_dynajax = np.asarray(result.displacement[:, 0])
_, u_hand = solve_rod(n)
difference = np.max(np.abs(u_dynajax - u_hand)) / u_hand[-1]
print("named values:", sorted(structure.values))
print(f"DynaJAX against the hand-written solve: {difference:.1e} of the elongation")
assert difference < 1e-12             # the same equations, up to round-off

# %%
# Results and visualization
# -------------------------
# The displacement of the 4-element and 8-element meshes against the exact parabola; the normal force of the
# DynaJAX model, one value per element (``resultants`` of :meth:`~dyna_jax.model.Structure.stress_state`); and
# the convergence of the two errors.
state = structure.stress_state(result.displacement)
normal_force = np.asarray(state.resultants[0])[:, 0]           # one per element
middles = (x8[:-1] + x8[1:]) / 2
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(11.0, 3.6),
                                         layout="constrained")
left.plot(xs, exact_u(xs) * 1e3, color="0.5", lw=2, label="exact")
left.plot(x4, u4 * 1e3, "s--", color="#c2410c", label="4 elements, by hand")
left.plot(x8, u_dynajax * 1e3, "o", color="#0d5c7a", label="8 elements, DynaJAX")
left.set_xlabel("x (m)")
left.set_ylabel("displacement u (mm)")
left.set_title("Displacement")
left.legend()
middle.plot(xs, q * (L - xs) + P, color="0.5", lw=2, label="exact")
middle.stairs(normal_force, x8, baseline=None, color="#0d5c7a", lw=2,
              label="DynaJAX, per element")
middle.set_xlabel("x (m)")
middle.set_ylabel("normal force N (N)")
middle.set_title("Normal force")
middle.legend()
right.loglog(sizes, table[:, 0], "o-", label=f"displacement, slope {slope_u:.2f}")
right.loglog(sizes, table[:, 1], "s-", label=f"strain, slope {slope_strain:.2f}")
right.set_xticks(sizes, [f"{size:.3g}" for size in sizes])
right.minorticks_off()
right.set_xlabel("element length h (m)")
right.set_ylabel("relative L2 error (-)")
right.set_title("Convergence")
right.legend()
plt.show()

# %%
# Physical interpretation
# -----------------------
# The rod stretches by :math:`u(L) = (qL^2/2 + PL)/(EA)`: the end load stretches every section, the weight
# mostly the upper ones, which carry the weight of everything below them. The normal force is largest at the
# top, :math:`N(0) = qL + P`, and that is the reaction of the support; here the weight of the rod is 0.77 of the
# end load. The element forces are constant per
# element (the strain of a linear element is constant) and equal the exact force at the middle of each element:
# there, and at the nodes, the linear element is exact; elsewhere its strain error is of order :math:`h`, which
# the slope 1 of the convergence plot shows, and its displacement error of order :math:`h^2` (slope 2).
reaction = -float(result.reactions[0, 0])
print(f"reaction of the support {reaction:.4f} N, q L + P = {q * L + P:.4f} N")
print(f"elongation {u_dynajax[-1] * 1e3:.4f} mm, exact {exact_u(L) * 1e3:.4f} mm")
assert abs(reaction / (q * L + P) - 1) < 1e-12
assert abs(q * L / P - 0.77) < 0.005               # weight / end load: 0.770
force_error = np.max(np.abs(normal_force - (q * (L - middles) + P))) / P
assert force_error < 1e-12            # exact at the middle of each element
print(f"normal force against N(middle of each element): {force_error:.1e} of P")

# %%
# Common mistakes
# ---------------
# * **No support.** Without :math:`u_0 = 0` the matrix is singular (a rigid motion costs no energy). The same
#   holds for the transverse displacements of a truss line in DynaJAX: leave them free and the factorization of
#   the stiffness fails with ``SingularMatrixError``.
# * **A load lumped at the wrong nodes.** The weight of an element goes half to each of its nodes; putting it all
#   on one node, or forgetting the last half element, changes the solution by an amount that does not vanish
#   as fast as the discretization error.
# * **Trusting nodal exactness elsewhere.** Exact nodal values are a property of linear elements in one
#   dimension. In 2D and 3D the nodal values carry an error too; only a convergence study measures it.
# * **Mixed units.** DynaJAX converts nothing: lengths in m with moduli in Pa and forces in N, or mm with MPa and
#   N, never a mix.
#
# Exercises
# ---------
# 1. Make the cross-section taper linearly, :math:`A(x) = A_0 (1 - x / 2L)`, in ``solve_rod`` (use the area at the
#    middle of each element), and measure the slopes again. Are the nodal values still exact?
# 2. Replace the end load by an imposed displacement of 1 mm at the free end. Which row of the system moves to
#    the right-hand side?
# 3. Write ``solve_rod`` with ``jax.numpy`` in place of NumPy (use ``K.at[...].add(...)`` for the assembly) and
#    differentiate the elongation with respect to :math:`E` with ``jax.grad``. Compare with :math:`-u(L)/E`.
#
# Related API and theory
# ----------------------
# * :class:`~dyna_jax.model.Mesh`, :class:`~dyna_jax.model.Setup` (:meth:`~dyna_jax.model.Setup.elements`
#   with ``formulation="truss"``, :meth:`~dyna_jax.model.Setup.gravity`, :meth:`~dyna_jax.model.Setup.force`),
#   :func:`~dyna_jax.analysis.static_analysis`, :meth:`~dyna_jax.model.Structure.stress_state`.
# * Theory: :doc:`/theory/finite_elements` (the weak form, Galerkin's method), :doc:`/theory/structural_elements`
#   (trusses and beams). User guide: :doc:`/user_guide/elements`.
# * Next chapter: :doc:`plot_02_meshes_and_elements`, the meshes of two and three dimensions.
#
# References
# ----------
# The model problem of this chapter is that of the first chapter of Hughes :footcite:`hughes2000`; Zienkiewicz,
# Taylor and Zhu :footcite:`zienkiewicz2013` derive the weak form and the element matrices in the same way.
#
# .. footbibliography::
