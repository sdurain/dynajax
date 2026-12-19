"""
Sensitivity analysis: where a cantilever is sensitive
=====================================================

.. example-meta::
   :level: intermediate
   :domain: Sensitivity analysis, Linear elasticity, Modal analysis
   :features: jax.grad
   :runtime: about 15 s

The derivatives of a static deflection and of the first natural frequency of a cantilever with respect to a
Young's modulus and a density *per cell*: maps of sensitivity from one reverse pass each, checked by the identities
of homogeneity (:math:`\\sum_c E_c\\,\\partial J/\\partial E_c = -J`, :math:`\\partial f/\\partial\\rho = -f/(2\\rho)`),
by finite differences, and against the energy distributions of beam theory; and what they cost.
"""

# %%
# Learning objectives
# -------------------
# After this chapter you can
#
# * give a named value as a field, one value per cell, and differentiate an analysis with respect to every
#   entry of it;
# * compute the sensitivity map of a static response and of a natural frequency with ``jax.grad``;
# * check a sensitivity map by an exact identity, by finite differences, and against a closed form;
# * read a sensitivity map physically (strain energy, modal strain energy, modal kinetic energy);
# * compare the cost of one reverse pass with that of finite differences cell by cell.

# %%
# Prerequisites
# -------------
# Chapters 1 to 6 (:doc:`/learn/plot_01_fem_in_one_dimension` to :doc:`/learn/plot_06_assembly`) for the model,
# :doc:`/learn/plot_07_static_analysis` and :doc:`/learn/plot_08_modal_analysis` for the two analyses, and
# :doc:`/learn/plot_10_automatic_differentiation` for ``jax.grad``, the adjoint and the cost of the two modes.

# %%
# Physical problem
# ----------------
# The steel cantilever of chapters 8 to 10 (:math:`1 \times 0.05 \times 0.025` m, clamped, 1 kN at the tip). If
# the steel were a little stiffer, or a little lighter, in one small region, how would its tip deflection and its
# first natural frequency change? The answer, a number per region, tells a designer where to add or remove
# material, and an analyst which parameters a measurement can identify.

# %%
# Mathematical formulation
# ------------------------
# Give each cell :math:`c` its own modulus :math:`E_c` and density :math:`\rho_c`: the stiffness and the mass are
# sums of cell matrices proportional to them, :math:`\mathbf K = \sum_c E_c\,\mathbf K_c^{(1)}` and
# :math:`\mathbf M = \sum_c \rho_c\,\mathbf M_c^{(1)}`.
#
# **The deflection** :math:`J = \mathbf a^{\mathsf T}\mathbf u` under the tip load :math:`\mathbf f = P\mathbf a`.
# By the adjoint formula of chapter 10, with :math:`\boldsymbol\lambda = \mathbf u/P` (the load reads the output),
#
# .. math::
#
#    \frac{\partial J}{\partial E_c} = -\boldsymbol\lambda^{\mathsf T}\frac{\partial\mathbf K}{\partial E_c}
#    \mathbf u = -\frac{2\,U_c}{P\,E_c}, \qquad \sum_c E_c\frac{\partial J}{\partial E_c} = -J,
#
# with :math:`U_c` the strain energy of cell :math:`c`: the map is the distribution of strain energy, and the sum
# is Euler's identity for :math:`J`, homogeneous of degree :math:`-1` in the moduli.
#
# **The frequency** :math:`f = \sqrt\lambda/(2\pi)` of a mass-normalized mode :math:`\boldsymbol\varphi`
# :footcite:`fox1968`:
#
# .. math::
#
#    \frac{\partial\lambda}{\partial E_c} = \boldsymbol\varphi^{\mathsf T}\frac{\partial\mathbf K}{\partial E_c}
#    \boldsymbol\varphi, \qquad
#    \frac{\partial\lambda}{\partial\rho_c} = -\lambda\,\boldsymbol\varphi^{\mathsf T}
#    \frac{\partial\mathbf M}{\partial\rho_c}\boldsymbol\varphi, \qquad
#    \sum_c E_c\frac{\partial f}{\partial E_c} = \frac f2, \quad
#    \sum_c \rho_c\frac{\partial f}{\partial\rho_c} = -\frac f2,
#
# the modal strain energy and the modal kinetic energy of each cell; for a uniform density
# :math:`\mathrm df/\mathrm d\rho = -f/(2\rho)`. These formulas hold for a simple eigenvalue: a repeated one (a
# square section) has no derivative of its modes, which is why the section is rectangular.
#
# **Beam theory** gives the distributions along the axis: the strain energy per unit length of a Timoshenko
# beam under a tip load, :math:`P^2 (L - x)^2/(2EI) + P^2/(2\kappa G A)`; and for the first mode of an
# Euler-Bernoulli beam, a modal strain energy proportional to :math:`\varphi''(x)^2` and a modal kinetic energy
# to :math:`\varphi(x)^2` (chapter 8 gives :math:`\varphi`).

# %%
# Model description
# -----------------
# * Geometry and material: :math:`1 \times 0.05 \times 0.025` m, steel (:math:`E = 210` GPa, :math:`\nu = 0.3`,
#   :math:`\rho = 7850` kg/m\ :sup:`3`), clamped at :math:`x = 0`, :math:`P = 1` kN at :math:`x = L`.
# * Mesh: 40 x 1 x 4 hex20 cells, four layers through the height so that the map shows the fibres.
# * Parameters: ``"steel.E"`` and ``"steel.rho"`` given as fields of 160 values, one per cell.
# * Outputs: the mean tip deflection :math:`J` and the first frequency :math:`f_1` (bending in :math:`z`).

# %%
# Step-by-step implementation
# ---------------------------
#
# The model
# ^^^^^^^^^
# The NumPy box of the previous chapters, four cells through the height.
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, B, H, P = 1.0, 0.05, 0.025, 1e3               # m, N
E, nu, rho = 210e9, 0.3, 7850.0                  # Pa, -, kg/m^3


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


nx, nz = 40, 4
mesh = box_mesh(nx, 1, nz, L, B, H).with_degree(2)
x = mesh.nodes[:, 0]
tip = np.isclose(x, L)
mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                 "tip": np.flatnonzero(tip)})
setup = dj.model.Setup(mesh)
setup.material("steel", E=E, nu=nu, rho=rho)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-P, total=True)
structure = setup.build()
n_cells = structure.n_cells
centres = np.asarray(mesh.cell_centers())        # [n_cells, 3]
print(n_cells, "cells,", 3 * mesh.n_nodes, "dofs")

# %%
# A field of moduli and the sensitivity of the deflection
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# A named value takes a number or a field of the size of the mesh: ``{"steel.E": moduli}`` with ``moduli`` of
# shape [n_cells] gives each cell its modulus. The function below maps the field to the deflection; one
# ``jax.value_and_grad`` returns the deflection and its 160 derivatives (one adjoint solve).
#
# This beam is slender and its cells are thin (6 mm through the height for 25 mm along the axis): the round-off
# of its displacements, about 1e-16 times the condition number of :math:`\mathbf K`, is above the default
# tolerance of the Newton iteration of :func:`~dyna_jax.analysis.static_analysis` (``tol=1e-10``), which then
# stops with "no equilibrium within max_steps": ``tol=1e-9`` is the remedy that its message gives.


def deflection(structure, moduli):
    result = dj.analysis.static_analysis(structure, {"steel.E": moduli}, tol=1e-9)
    return -result.displacement[tip, 2].mean()


moduli = jnp.full(n_cells, E)
sensitivity = jax.jit(jax.value_and_grad(deflection, argnums=1))
start = time.perf_counter()
J, dJ_dE = jax.block_until_ready(sensitivity(structure, moduli))
first = time.perf_counter() - start
start = time.perf_counter()
jax.block_until_ready(sensitivity(structure, moduli))
reverse_time = time.perf_counter() - start
J, dJ_dE = float(J), np.asarray(dJ_dE)
euler = float(np.sum(np.asarray(moduli) * dJ_dE))
print(f"J = {J * 1e3:.4f} mm; dJ/dE: {dJ_dE.shape}, from {dJ_dE.min():.2e} to "
      f"{dJ_dE.max():.2e} m/Pa")
print(f"sum E_c dJ/dE_c = {euler:.6e} m, -J = {-J:.6e} m ({euler / -J - 1:+.1e})")
print(f"value and gradient: first call {first:.2f} s, compiled {reverse_time:.2f} s")
assert abs(euler / -J - 1) < 1e-7                # Euler's identity, measured 2e-9

# %%
# Finite differences, cell by cell
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# A check of three entries (the most sensitive cells) by central differences of relative step 1e-3 on one cell
# at a time: each entry costs two analyses. The compiled analysis is timed to estimate the cost of the whole map.
analysis = jax.jit(deflection)
jax.block_until_ready(analysis(structure, moduli))          # compiled once
checked = np.argsort(dJ_dE)[:3]
start = time.perf_counter()
for c in checked:
    h = 1e-3 * E
    plus = analysis(structure, moduli.at[c].add(h))
    minus = analysis(structure, moduli.at[c].add(-h))
    fd = float(plus - minus) / (2 * h)
    print(f"cell {c:3d} at x = {centres[c, 0]:.4f} m, z = {centres[c, 2]:.5f} m: "
          f"grad {dJ_dE[c]:.6e}, differences {fd:.6e} ({fd / dJ_dE[c] - 1:+.1e})")
    assert abs(fd / dJ_dE[c] - 1) < 1e-3          # FD noise: measured 2e-5 to 1e-4
per_entry = (time.perf_counter() - start) / len(checked)
print(f"finite differences: {per_entry:.2f} s per cell, "
      f"about {per_entry * n_cells:.0f} s for the {n_cells} cells; "
      f"one reverse pass: {reverse_time:.2f} s")

# %%
# The sensitivities of the first frequency
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The first frequency as a function of both fields: the gradient is a dict with the structure of the values, one
# map for the moduli and one for the densities. A frequency derivative needs no derivative of the mode, so it
# costs no more than the modal analysis.


def first_frequency(structure, values):
    K, M = structure.stiffness(values), structure.mass(values)
    return dj.analysis.modal_analysis(K, M, 1).frequencies[0]


fields = {"steel.E": moduli, "steel.rho": jnp.full(n_cells, rho)}
f1, df = jax.jit(jax.value_and_grad(first_frequency, argnums=1))(structure, fields)
f1 = float(f1)
df_dE, df_drho = np.asarray(df["steel.E"]), np.asarray(df["steel.rho"])
sum_E = float(np.sum(E * df_dE)) / (f1 / 2)
sum_rho = float(np.sum(rho * df_drho)) / (-f1 / 2)
print(f"f1 = {f1:.4f} Hz")
print(f"sum E_c df/dE_c / (f/2) - 1 = {sum_E - 1:+.1e}")
print(f"sum rho_c df/drho_c / (-f/2) - 1 = {sum_rho - 1:+.1e}")
assert abs(sum_E - 1) < 1e-7 and abs(sum_rho - 1) < 1e-7    # measured 1e-9, 1e-15

# %%
# With one density for the whole beam, a scalar named value, the derivative is
# :math:`-f/(2\rho)`: the frequency scales as :math:`1/\sqrt\rho`.
df_drho_uniform = float(
    jax.grad(lambda r: first_frequency(structure, {"steel.rho": r}))(rho))
print(f"df/drho = {df_drho_uniform:.6e} Hz m^3/kg, -f/(2 rho) = {-f1 / (2 * rho):.6e} "
      f"({df_drho_uniform / (-f1 / (2 * rho)) - 1:+.1e})")
assert abs(df_drho_uniform / (-f1 / (2 * rho)) - 1) < 1e-7  # measured 2e-9

# %%
# Against beam theory, slice by slice
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Summing each map over the four cells of a slice of the beam gives a distribution along the axis. The deflection
# map is compared with the Timoshenko strain energy integrated over each slice (its formula above, exactly); the
# frequency maps, as shares of their sums, with the integrals of :math:`\varphi''^2` and :math:`\varphi^2` of the
# first Euler-Bernoulli mode. They agree to half a percent of the largest share everywhere but in the clamped slice,
# where the solid is stiffer than the beam (the clamp holds the Poisson contraction, chapter 7) and stores less of
# the modal strain energy than beam theory says.
edges = np.linspace(0.0, L, nx + 1)
slice_of = np.clip(np.searchsorted(edges, centres[:, 0]) - 1, 0, nx - 1)


def by_slice(values):
    return np.bincount(slice_of, weights=values, minlength=nx)


I, A, G = B * H**3 / 12, B * H, E / (2 * (1 + nu))
bending = ((L - edges[:-1]) ** 3 - (L - edges[1:]) ** 3) / (3 * E * I)
shear = np.diff(edges) / (5 / 6 * G * A)
beam_dJ = -(P / E) * (bending + shear)            # -2 U_slice / (P E)
ratio = by_slice(dJ_dE) / beam_dJ
inner = (edges[:-1] > 0.075) & (edges[1:] < 0.9)  # away from the clamp and the load
print(f"deflection map against Timoshenko, 0.075 < x < 0.9: "
      f"{np.abs(ratio[inner] - 1).max():.1e}")
assert np.abs(ratio[inner] - 1).max() < 2e-3      # measured 8e-4

beta = 1.875104 / L
s1 = (np.cosh(1.875104) + np.cos(1.875104)) / (np.sinh(1.875104) + np.sin(1.875104))
xs = np.linspace(0.0, L, 4001)
bx = beta * xs
phi = np.cosh(bx) - np.cos(bx) - s1 * (np.sinh(bx) - np.sin(bx))
curvature = beta**2 * (np.cosh(bx) + np.cos(bx) - s1 * (np.sinh(bx) + np.sin(bx)))


def integral_by_slice(density):
    """The integral of a density sampled on xs over each slice (trapezoids)."""
    trapezoids = np.diff(xs) * (density[1:] + density[:-1]) / 2
    cumulative = np.concatenate([[0.0], np.cumsum(trapezoids)])
    return np.diff(np.interp(edges, xs, cumulative))


strain_share = integral_by_slice(curvature**2)
kinetic_share = integral_by_slice(phi**2)
strain_share /= strain_share.sum()
kinetic_share /= kinetic_share.sum()
share_E = by_slice(df_dE) / df_dE.sum()
share_rho = by_slice(df_drho) / df_drho.sum()
beyond = edges[:-1] > 0.0                         # all slices but the clamped one
gap_E = np.abs(share_E - strain_share)[beyond].max() / strain_share.max()
gap_rho = np.abs(share_rho - kinetic_share).max() / kinetic_share.max()
print(f"frequency maps against Euler-Bernoulli (largest gap / largest share): "
      f"E {gap_E:.1e} beyond the first slice, rho {gap_rho:.1e}")
print(f"clamped slice: E share {share_E[0]:.4f}, beam {strain_share[0]:.4f}")
assert gap_E < 1e-2 and gap_rho < 1e-2           # measured 5.1e-3 and 1.2e-3
assert share_E[0] < strain_share[0]              # measured 0.0913 < 0.0966

# %%
# Results and visualization
# -------------------------
# The sensitivity of the deflection near the clamp, as a field of the cells of the scene (``cell_data=`` of
# :func:`~dyna_jax.view.scene`), normalized as :math:`E_c\,\partial J/\partial E_c / J` (the shares sum to -1).
# The top and bottom layers, where the bending strain is largest, matter most.
scene = dj.view.scene(structure, cell_data={"deflection_share": dJ_dE * E / J})
fig = dj.view.figure(scene, field="deflection_share", camera={"view": "xz"},
                     bounds=(0.0, 0.2, 0.0, B, 0.0, H), annotate=False, size=(6, None),
                     title="E_c dJ/dE_c / J near the clamp (-)")

# %%
# The three maps over the whole beam (the cells in the plane :math:`x, z`, the height magnified), each normalized
# by its output.
i_of = np.clip(np.round(centres[:, 0] / (L / nx) - 0.5).astype(int), 0, nx - 1)
k_of = np.clip(np.round(centres[:, 2] / (H / nz) - 0.5).astype(int), 0, nz - 1)
maps = {"deflection: E dJ/dE / J": dJ_dE * E / J,
        "frequency: E df/dE / f": df_dE * E / f1,
        "frequency: rho df/drho / f": df_drho * rho / f1}
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.4, 5.0), layout="constrained")
for ax, (name, values) in zip(axes, maps.items()):
    grid = np.zeros((nz, nx))
    grid[k_of, i_of] = values
    heights = np.linspace(0.0, H, nz + 1) * 1e3
    image = ax.pcolormesh(edges, heights, grid, cmap="viridis")
    fig.colorbar(image, ax=ax, label="share per cell (-)")
    ax.set_ylabel("z (mm)")
    ax.set_title(name)
axes[-1].set_xlabel("x (m)")
plt.show()

# %%
# The maps summed over each slice, against beam theory: the strain energy of Timoshenko's beam for the deflection,
# the modal strain and kinetic energies of the first Euler-Bernoulli mode for the frequency (shares of their
# sums).
mid = 0.5 * (edges[:-1] + edges[1:])
fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
ax.plot(mid, by_slice(dJ_dE) / dJ_dE.sum(), "o", ms=4, label="deflection, E")
ax.plot(mid, beam_dJ / beam_dJ.sum(), color="C0", lw=1,
        label="Timoshenko strain energy")
ax.plot(mid, share_E, "s", ms=4, label="frequency, E")
ax.plot(mid, strain_share, color="C1", lw=1, label="modal strain energy (beam)")
ax.plot(mid, share_rho, "^", ms=4, label="frequency, rho")
ax.plot(mid, kinetic_share, color="C2", lw=1, label="modal kinetic energy (beam)")
ax.set_xlabel("x (m)")
ax.set_ylabel("share of the slice in the sensitivity (-)")
ax.set_title("Sensitivity maps summed over the slices of the beam")
ax.legend(fontsize=8)
plt.show()

# %%
# Physical interpretation
# -----------------------
# * **The deflection is decided at the root.** The sensitivity to :math:`E` follows the strain energy, which is
#   largest where the moment is largest (at the clamp) and in the outer fibres: stiffening the top and bottom of the
#   root section reduces the deflection most, stiffening the neutral axis near the tip hardly at all. Near the tip
#   the shear energy, uniform along the beam, is all that remains: there the map follows Timoshenko and not
#   Euler-Bernoulli.
# * **The frequency is a balance.** Its sensitivity to the modulus is the modal strain energy (root, outer
#   fibres); its sensitivity to the density is minus the modal kinetic energy (tip, whole section). To raise the
#   first frequency, stiffen the root and lighten the tip: the classic shape of a tapered beam.
# * **The identities are global; the maps are local.** :math:`\sum_c E_c\partial J/\partial E_c = -J` checks every
#   entry together to round-off; finite differences check a few entries to a few digits; beam theory checks the
#   distribution, away from the clamp and the load where the solid is not a beam.
# * **Cost.** The whole map costs one reverse pass, of the order of one analysis. Finite differences would take two
#   analyses per cell: the estimate printed above, which grows with the mesh while the reverse pass does not.

# %%
# Common mistakes
# ---------------
# * **A field of the wrong size.** A field has one value per cell of the mesh (``structure.n_cells``), in the
#   order of the cells; only the entries of the region of the declaration count.
# * **Differentiating the modes of a symmetric section.** With :math:`B = H` the first frequency is double:
#   its derivative warns and is right only along changes that keep the symmetry (a uniform :math:`E`, not a field
#   of cells), and the derivative of a mode is undefined (with Lanczos it fails). Break the symmetry, as here
#   (:math:`B \ne H`), or differentiate a quantity invariant within the pair, such as the sum of the two.
# * **Comparing raw sensitivities of different units.** :math:`\partial J/\partial E_c` (m/Pa) and
#   :math:`\partial J/\partial\rho_c` cannot be compared; normalize as :math:`\theta\,\partial J/\partial\theta/J`
#   (the shares of these maps), or by the uncertainty of each parameter.
# * **Finite differences on a slender model.** Their noise is that of the solver (``tol``) over the step: a check
#   to 1e-4 is a success there, not a failure of the gradient.
# * **The default tolerance on a slender, finely meshed model.** When the Newton iteration stops above ``tol``
#   by round-off, raise ``tol`` (here 1e-9), as its message says.

# %%
# Exercises
# ---------
# 1. Compute the map of the second bending frequency in :math:`z` (mode 3, check its shape) and explain its two
#    regions of high sensitivity to :math:`E`.
# 2. Replace the tip load by the weight of the beam (``Setup.gravity``) and compare the deflection map: does the
#    sensitivity to :math:`\rho_c` vanish now?
# 3. Use the map to remove 20 % of the material where it matters least (scale :math:`E_c` and :math:`\rho_c` by
#    0.8 in the least sensitive cells) and measure the change of :math:`J` and :math:`f_1`: compare with the
#    first-order prediction :math:`\sum_c \partial J/\partial E_c\,\Delta E_c`.
# 4. Differentiate :math:`J` with respect to the coordinates of the nodes (``structure.with_nodes(x)``): a shape
#    sensitivity.

# %%
# Related API and theory
# ----------------------
# * API: :func:`~dyna_jax.analysis.static_analysis`, :func:`~dyna_jax.analysis.modal_analysis`,
#   :class:`~dyna_jax.model.Setup` (named values as fields), :func:`~dyna_jax.view.scene` (``cell_data=``),
#   :func:`~dyna_jax.view.figure`; :doc:`/api/transformations`.
# * User guide: :doc:`/user_guide/differentiation`. Theory: :doc:`/theory/differentiation`,
#   :doc:`/theory/eigenproblems`.
# * Next chapter: :doc:`/learn/plot_12_first_inverse_problem`, gradients put to work.

# %%
# References
# ----------
# Derivatives of eigenvalues and eigenvectors: :footcite:`fox1968`, :footcite:`nelson1976`; algorithmic
# differentiation: :footcite:`griewank2008`; beam theory: :footcite:`timoshenko1970`, :footcite:`geradin2015`.
#
# .. footbibliography::
