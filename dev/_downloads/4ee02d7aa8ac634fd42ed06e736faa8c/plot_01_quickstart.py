"""
Quickstart: a cantilever in five minutes
========================================

.. example-meta::
   :level: beginner
   :domain: Linear elasticity, Modal analysis, Sensitivity analysis
   :runtime: about 15 s

A steel cantilever, clamped at one end and loaded at the other: its deflection, its first frequencies and the
derivative of its deflection with respect to the Young's modulus, each checked against beam theory. This page
uses five names of DynaJAX: :class:`~dyna_jax.model.Mesh`, :class:`~dyna_jax.model.Setup`,
:func:`~dyna_jax.analysis.static_analysis`, :func:`~dyna_jax.analysis.modal_analysis`, and ``jax.grad``.
"""

# %%
# A mesh
# ------
# DynaJAX has no mesher: a mesh comes from a file (Abaqus, Nastran, Ansys, gmsh...) or from your own arrays.
# Here a box of hexahedra is built with NumPy, then made quadratic (hex20 cells): linear hexahedra lock in
# bending.
import jax
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, B, H = 1.0, 0.1, 0.1                              # length, width, height (m)
nx, ny, nz = 10, 1, 1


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


mesh = box_mesh(nx, ny, nz, L, B, H).with_degree(2)
root = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
tip = np.flatnonzero(np.isclose(mesh.nodes[:, 0], L))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})
print(mesh.n_nodes, "nodes,", mesh.n_cells, "cells")

# %%
# A model
# -------
# A :class:`~dyna_jax.model.Setup` declares the model on the mesh, one call per line. Every number becomes a
# *named value*, ``"<declaration>.<keyword>"``: ``"steel.E"``, ``"end.z"``. The analyses read them, and
# ``jax.grad`` and ``jax.vmap`` vary them.
E, nu, rho = 210e9, 0.3, 7850.0                      # Pa, -, kg/m^3
P = 1e3                                              # N
setup = dj.model.Setup(mesh)
setup.material("steel", E=E, nu=nu, rho=rho)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-P, total=True)    # 1 kN shared by the tip nodes
structure = setup.build()
print(sorted(structure.values))

# %%
# Statics
# -------
# The tip deflection, against Timoshenko's beam, :math:`\delta = PL^3/(3EI) + PL/(\kappa G A)`.
static = dj.analysis.static_analysis(structure)
deflection = -float(static.displacement[tip, 2].mean())
I, A, G = B * H**3 / 12, B * H, E / (2 * (1 + nu))
timoshenko = P * L**3 / (3 * E * I) + P * L / (5 / 6 * G * A)
print(f"tip deflection {deflection * 1e3:.4f} mm, "
      f"beam theory {timoshenko * 1e3:.4f} mm ({deflection / timoshenko - 1:+.2%})")
assert abs(deflection / timoshenko - 1) < 0.03        # 3 % with 10 hex20 cells

# %%
# Modes
# -----
# The three lowest frequencies, against the Euler-Bernoulli cantilever,
# :math:`f_1 = \frac{1.875^2}{2\pi}\sqrt{EI/(\rho A L^4)}`. The square section gives two bending modes of the
# same frequency, one in each direction.
K, M = structure.stiffness(), structure.mass()
modal = dj.analysis.modal_analysis(K, M, 3)
beam = 1.875**2 / (2 * np.pi) * np.sqrt(E * I / (rho * A * L**4))
print("frequencies (Hz):", np.round(np.asarray(modal.frequencies), 2))
print(f"Euler-Bernoulli: {beam:.2f} Hz ({modal.frequencies[0] / beam - 1:+.2%})")
assert abs(modal.frequencies[0] / beam - 1) < 0.03

# %%
# A gradient
# ----------
# The deflection is a function of ``"steel.E"``: ``jax.grad`` differentiates the whole analysis (the assembly,
# the solve) with respect to it. The deflection is proportional to :math:`1/E`, so the derivative is
# :math:`-\delta/E`.


def tip_deflection(young):
    result = dj.analysis.static_analysis(structure, {"steel.E": young})
    return -result.displacement[tip, 2].mean()


slope = jax.grad(tip_deflection)(E)
print(f"d(deflection)/dE = {slope:.6e} m/Pa")
print(f"-deflection / E  = {-deflection / E:.6e} m/Pa")
assert abs(slope / (-deflection / E) - 1) < 1e-8      # exact up to round-off

# %%
# A picture
# ---------
# The deflection along the beam axis (the mean over the nodes of each cross-section) against the
# Euler-Bernoulli curve :math:`w(x) = \frac{P x^2}{6EI}(3L - x)`, not magnified: the units are those
# of the model.
x = np.asarray(mesh.nodes[:, 0])
w = -np.asarray(static.displacement[:, 2])
stations = np.unique(np.round(x, 9))
mean_w = [w[np.isclose(x, s)].mean() for s in stations]
xs = np.linspace(0.0, L, 100)
fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
ax.plot(xs, 1e3 * P * xs**2 * (3 * L - xs) / (6 * E * I), color="0.5", lw=2,
        label="Euler-Bernoulli beam")
ax.plot(stations, 1e3 * np.asarray(mean_w), "o", color="#0d5c7a",
        label="DynaJAX, hex20")
ax.set_xlabel("x (m)")
ax.set_ylabel("deflection (mm)")
ax.set_title("Cantilever under a 1 kN tip load")
ax.legend()
plt.show()

# %%
# Where next
# ----------
# :doc:`plot_02_first_problem` explains each step, :doc:`plot_03_first_gradient` the derivatives, and
# :doc:`/learn/index` is the learning path.
