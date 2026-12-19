"""
Static analysis: a cantilever, its convergence and its reactions
================================================================

.. example-meta::
   :level: beginner
   :domain: Linear elasticity
   :runtime: about 20 s

The first analysis of the learning path: the equilibrium of a clamped steel beam under a tip load with
:func:`~dyna_jax.analysis.static_analysis`, what its result holds (displacements, reactions, stresses), how the
deflection converges when the mesh is refined (in *h*, the size of the cells, and in *p*, their degree) and why it
does not converge to beam theory, the balance of the reactions, and a load path.
"""

# %%
# Learning objectives
# -------------------
# After this chapter you can
#
# * run a linear static analysis of a :class:`~dyna_jax.model.Structure` and read its
#   :class:`~dyna_jax.analysis.StaticResult` (``displacement``, ``reactions``, ``iterations``);
# * recover stresses with :meth:`~dyna_jax.model.Structure.stress_state` and their von Mises equivalent;
# * check a model by the balance of its reactions and against a closed form;
# * run a convergence study in *h* and in *p* and read it on a log-log plot;
# * tell a discretization error (it vanishes with the mesh) from a modelling error (it does not);
# * follow a load path, several increments of the same analysis.

# %%
# Prerequisites
# -------------
# This chapter uses what chapters 1 to 6 built: the finite element method in one dimension
# (:doc:`/learn/plot_01_fem_in_one_dimension`), meshes and their cells (:doc:`/learn/plot_02_meshes_and_elements`),
# shape functions and quadrature (:doc:`/learn/plot_03_shape_functions_and_quadrature`), materials as energies
# (:doc:`/learn/plot_04_materials_as_energies`), boundary conditions and loads
# (:doc:`/learn/plot_05_boundary_conditions_and_loads`) and the assembly of :math:`\mathbf K` and
# :math:`\mathbf f` (:doc:`/learn/plot_06_assembly`). From Python: NumPy arrays and Matplotlib.

# %%
# Physical problem
# ----------------
# A steel beam of length :math:`L = 1` m and square section :math:`B \times H = 0.1 \times 0.1` m is clamped at
# :math:`x = 0` and carries a downward force :math:`P = 1` kN at :math:`x = L`. We want its deflection, the forces
# that the clamp applies, and the stresses, and we want to know how much to trust them.
#
# Beam theory gives a reference. Timoshenko's beam adds to the bending deflection of Euler and Bernoulli the
# deflection of the shear, with the shear coefficient :math:`\kappa = 5/6` of a rectangle
# :footcite:`timoshenko1970`:
#
# .. math::
#
#    \delta = \frac{P L^3}{3 E I} + \frac{P L}{\kappa G A}, \qquad I = \frac{B H^3}{12}, \quad A = B H,
#    \quad G = \frac{E}{2 (1 + \nu)},
#
# and the bending stress :math:`\sigma_{xx} = M (z - H/2) / I` with the moment :math:`M = P (L - x)`.

# %%
# Mathematical formulation
# ------------------------
# The finite element model of chapters 1 to 6 splits the degrees of freedom into free ones :math:`f` and
# prescribed ones :math:`p` (the clamp, :math:`\mathbf u_p = 0` here). Equilibrium is the linear system on the free
# dofs, and the reactions are what the supports must apply for the prescribed rows to balance:
#
# .. math::
#
#    \mathbf K_{ff}\,\mathbf u_f = \mathbf f_f - \mathbf K_{fp}\,\mathbf u_p, \qquad
#    \mathbf r_p = \mathbf K_{pf}\,\mathbf u_f + \mathbf K_{pp}\,\mathbf u_p - \mathbf f_p .
#
# :func:`~dyna_jax.analysis.static_analysis` solves the first equation (a Newton iteration that, on a linear
# problem, converges in one exact step plus one check: its ``iterations`` is 2) and returns both. The stresses
# follow from the displacement at each quadrature point, :math:`\boldsymbol\sigma = \partial\psi/\partial
# \boldsymbol\varepsilon`, are extrapolated to the nodes of each cell and averaged at the nodes. Their von Mises
# equivalent is :math:`\sigma_{VM} = \sqrt{\tfrac32\,\mathbf s:\mathbf s}`, :math:`\mathbf s` the deviator.
#
# Two errors separate the computed deflection from the reference. The **discretization error** comes from the
# cells: it vanishes as the cells shrink (*h*-refinement) or as their degree rises (*p*-refinement), faster for
# quadratic cells. The **modelling error** comes from the hypotheses: the 3D solid is not a beam, and no mesh
# removes the difference.

# %%
# Model description
# -----------------
# * Geometry: :math:`L \times B \times H = 1 \times 0.1 \times 0.1` m, a box meshed with NumPy.
# * Material: steel, :math:`E = 210` GPa, :math:`\nu = 0.3`, :math:`\rho = 7850` kg/m\ :sup:`3`.
# * Supports: every node of the face :math:`x = 0` held in the three directions (a clamp).
# * Load: :math:`P = 1` kN along :math:`-z`, shared equally by the nodes of the face :math:`x = L`
#   (``total=True``).
# * Cells: hex8 (trilinear) and hex20 (quadratic serendipity), meshes from 5 to 80 cells along the beam.
# * Output: the tip deflection, the mean of :math:`-u_z` over the nodes of the end face.

# %%
# Step-by-step implementation
# ---------------------------
#
# The mesh
# ^^^^^^^^
# DynaJAX has no mesher: a box of hex8 cells is a dozen lines of NumPy, and
# :meth:`~dyna_jax.model.Mesh.with_degree` makes it quadratic (hex20). The node sets ``root`` and ``tip`` name the
# faces that the supports and the load use.
import time

import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, B, H = 1.0, 0.1, 0.1                         # m
E, nu, rho = 210e9, 0.3, 7850.0                 # Pa, -, kg/m^3
P = 1e3                                         # N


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


def cantilever(nx, ny, nz, degree):
    """The mesh and the structure of the clamped beam, hex8 (degree 1) or hex20 (2)."""
    mesh = box_mesh(nx, ny, nz, L, B, H)
    if degree == 2:
        mesh = mesh.with_degree(2)
    x = mesh.nodes[:, 0]
    mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                     "tip": np.flatnonzero(np.isclose(x, L))})
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=nu, rho=rho)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    setup.force("end", nodes="tip", z=-P, total=True)
    return mesh, setup.build()


mesh, structure = cantilever(20, 2, 2, degree=2)
tip = np.isclose(mesh.nodes[:, 0], L)
root = np.isclose(mesh.nodes[:, 0], 0.0)
print(mesh.n_nodes, "nodes,", mesh.n_cells, "hex20 cells,", 3 * mesh.n_nodes, "dofs")

# %%
# The analysis and its result
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
# One call. The result is a named tuple of JAX arrays: ``displacement`` and ``reactions`` have one row per node
# (the imposed values on the prescribed dofs, the support forces on them and zero elsewhere), ``contact`` is None
# without contact, ``iterations`` counts the Newton steps, ``values`` the named values given (none here).
static = dj.analysis.static_analysis(structure)
print("fields:", static._fields)
print("displacement", static.displacement.shape, "reactions", static.reactions.shape,
      "iterations", int(static.iterations), "values", static.values)


def tip_deflection(result, at=tip):
    """The mean downward displacement of the nodes of the end face (m)."""
    return -float(np.asarray(result.displacement)[at, 2].mean())


I, A = B * H**3 / 12, B * H


def timoshenko(poisson):
    """Timoshenko's tip deflection (m), shear coefficient 5/6."""
    shear = E / (2 * (1 + poisson))
    return P * L**3 / (3 * E * I) + P * L / (5 / 6 * shear * A)


deflection = tip_deflection(static)
error = deflection / timoshenko(nu) - 1
print(f"tip deflection {deflection * 1e3:.5f} mm, "
      f"Timoshenko {timoshenko(nu) * 1e3:.5f} mm ({error:+.2%})")
assert int(static.iterations) == 2                  # one exact step and its check
assert abs(error) < 0.02             # 2 %: discretization + modelling

# %%
# The balance of the reactions
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# A model that is in equilibrium returns reactions that balance the loads, in force and in moment. This check
# costs nothing and catches a wrong load (a force applied per node instead of in total, a sign) or a support that
# holds less than intended. The applied forces are rebuilt here from the declaration: :math:`-P/n` on each of the
# :math:`n` nodes of the end face.
reactions = np.asarray(static.reactions)
applied = np.zeros_like(reactions)
applied[tip, 2] = -P / tip.sum()
nodes = np.asarray(mesh.nodes)
force_balance = (reactions + applied).sum(axis=0)
moment_balance = (np.cross(nodes, reactions) + np.cross(nodes, applied)).sum(axis=0)
print("sum of the reactions (N):", np.round(reactions.sum(axis=0), 6))
print(f"force balance {np.abs(force_balance).max():.1e} N, "
      f"moment balance {np.abs(moment_balance).max():.1e} N m")
print("largest reaction off the clamp:", np.abs(reactions[~root]).max(), "N")
assert abs(reactions[:, 2].sum() / P - 1) < 1e-10   # the clamp carries P, to round-off
assert np.abs(force_balance).max() < 1e-9 * P
assert np.abs(moment_balance).max() < 1e-9 * P * L
assert np.abs(reactions[~root]).max() == 0.0        # reactions only where the clamp is

# %%
# Stresses
# ^^^^^^^^
# :meth:`~dyna_jax.model.Structure.stress_state` computes the stress and strain tensors from a displacement
# (prescribed dofs included); :func:`dyna_jax.elements.materials.von_mises` gives the equivalent stress. At
# mid-span, away from the clamp and the load, the bending stress of beam theory holds: :math:`\sigma_{xx} = \pm
# P (L/2)(H/2)/I` on the top and bottom faces.
state = structure.stress_state(static.displacement)
stress = np.asarray(state.stress)                   # [n_nodes, 3, 3], Pa
von_mises = np.asarray(dj.elements.materials.von_mises(state.stress))
mid = np.isclose(nodes[:, 0], L / 2)
top, bottom = mid & np.isclose(nodes[:, 2], H), mid & np.isclose(nodes[:, 2], 0.0)
beam_stress = P * (L / 2) * (H / 2) / I
print(f"sigma_xx at mid-span: top {stress[top, 0, 0].mean() / 1e6:+.6f} MPa, "
      f"bottom {stress[bottom, 0, 0].mean() / 1e6:+.6f} MPa, "
      f"beam {beam_stress / 1e6:.6f} MPa")
print(f"largest von Mises stress {von_mises.max() / 1e6:.3f} MPa "
      f"at x = {nodes[von_mises.argmax(), 0]} m")
assert abs(stress[top, 0, 0].mean() / beam_stress - 1) < 1e-6      # measured 1e-7
assert abs(stress[bottom, 0, 0].mean() / -beam_stress - 1) < 1e-6

# %%
# A convergence study in *h* and in *p*
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Each mesh is a new structure, built and solved (a new mesh is a new program for JAX to compile, which takes
# most of the time printed below).
# The hex8 meshes double the cells in every direction from 10 x 1 x 1 to 80 x 8 x 8; the hex20 meshes go from
# 5 x 1 x 1 to 40 x 4 x 4.
studies = {"hex8": (1, [(10, 1, 1), (20, 2, 2), (40, 4, 4), (80, 8, 8)]),
           "hex20": (2, [(5, 1, 1), (10, 1, 1), (20, 2, 2), (40, 4, 4)])}
start = time.perf_counter()
convergence = {}
for name, (degree, sizes) in studies.items():
    rows = []
    for nx, ny, nz in sizes:
        m, s = cantilever(nx, ny, nz, degree)
        w = tip_deflection(dj.analysis.static_analysis(s), np.isclose(m.nodes[:, 0], L))
        rows.append((3 * m.n_nodes, w))
        print(f"{name:5s} {nx:2d} x {ny} x {nz}: {3 * m.n_nodes:6d} dofs, "
              f"deflection {w * 1e3:.6f} mm")
    convergence[name] = np.array(rows)
print(f"8 meshes in {time.perf_counter() - start:.1f} s")

# %%
# The reference of a discretization error is the exact solution *of the same 3D model*, which no closed form
# gives. It is estimated from the three finest hex20 meshes by Richardson's extrapolation: the successive
# differences shrink by a ratio :math:`r`, and the limit is the finest value plus its last difference divided
# by :math:`r - 1`.
w20 = convergence["hex20"][:, 1]
d1, d2 = w20[2] - w20[1], w20[3] - w20[2]
ratio = d1 / d2
reference = w20[3] + d2 / (ratio - 1)
gap = reference / timoshenko(nu) - 1
print(f"ratio of the differences {ratio:.2f}, "
      f"extrapolated deflection {reference * 1e3:.6f} mm")
print(f"3D model against Timoshenko: {gap:+.3%}")
errors = {name: np.abs(rows[:, 1] / reference - 1)
          for name, rows in convergence.items()}
for name, err in errors.items():
    print(name, "errors:", np.array2string(err, precision=2))
assert 2.0 < ratio < 8.0                            # a converging sequence
assert np.all(np.diff(errors["hex8"]) < 0) and np.all(np.diff(errors["hex20"]) < 0)
assert errors["hex8"][0] > 0.3                      # 10 hex8 cells: 30 % too stiff
assert errors["hex20"][2] < errors["hex8"][3]   # 1863 hex20 dofs beat 19683 hex8 dofs
assert -0.012 < gap < -0.004                        # measured -0.72 %

# %%
# Where the modelling error comes from
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The hex20 deflection converges, but to a value 0.4 to 1.2 % below Timoshenko's (the assert above). The clamp of
# the 3D model holds every node of the root face: it forbids the lateral contraction that the Poisson effect gives
# a bent section, which stiffens the root. Beam theory has no such constraint. A test: the same structure with
# :math:`\nu = 0` (a named value changed, nothing built again), where the clamp restrains nothing more than the
# beam's.
no_poisson = dj.analysis.static_analysis(structure, {"steel.nu": 0.0})
gap0 = tip_deflection(no_poisson) / timoshenko(0.0) - 1
print(f"nu = 0: deflection {tip_deflection(no_poisson) * 1e3:.6f} mm, "
      f"Timoshenko {timoshenko(0.0) * 1e3:.6f} mm ({gap0:+.2e})")
assert abs(gap0) < 2e-4                             # measured 1.4e-5

# %%
# A load path
# ^^^^^^^^^^^
# The third argument of :func:`~dyna_jax.analysis.static_analysis` is a load path: named values with a leading axis
# of increments. The load ``"end.z"`` grows here from a quarter of :math:`P` to :math:`P` in four increments; each
# increment starts from the previous equilibrium and the result stacks them. A linear model gives a deflection
# proportional to the load: the ratio is the same at every increment.
fractions = np.array([0.25, 0.5, 0.75, 1.0])
history = dj.analysis.static_analysis(structure, None, {"end.z": -P * fractions})
path_deflection = -np.asarray(history.displacement)[:, tip, 2].mean(axis=1)
print("displacement of the path", history.displacement.shape,
      "iterations", np.asarray(history.iterations))
print("deflection / load fraction (mm):",
      np.round(path_deflection / fractions * 1e3, 9))
assert np.allclose(path_deflection / fractions, deflection, rtol=1e-9)   # linear

# %%
# Results and visualization
# -------------------------
# The convergence study on a log-log plot: the error against the number of dofs. The dashed line is the modelling
# error of the hex20 limit against Timoshenko's beam, the floor of any comparison with beam theory.
fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
for (name, err), marker in zip(errors.items(), ("s", "o")):
    ax.loglog(convergence[name][:, 0], err, marker + "-",
              label=f"{name}, against the 3D limit")
ax.axhline(abs(gap), color="0.4", ls="--", label="3D limit against Timoshenko")
ax.set_xlabel("number of dofs")
ax.set_ylabel("relative error of the tip deflection (-)")
ax.set_title("Cantilever under a tip load: convergence in h and p")
ax.legend()
plt.show()

# %%
# The von Mises stress on the deformed beam, seen from the side (the displacement magnified so that the largest
# is a tenth of the beam). :func:`~dyna_jax.view.scene` gathers the mesh and the result, and
# :func:`~dyna_jax.view.figure` draws it into a Matplotlib Axes (``ax=``). The stress is largest at the top and
# bottom faces near the root and vanishes along the neutral axis.
fig, ax = plt.subplots(figsize=(6.4, 2.4), layout="constrained")
dj.view.figure(dj.view.scene(structure, static), ax=ax, field="von_mises",
               camera={"view": "xz"}, title="von Mises stress (Pa), 1 kN tip load")
plt.show()

# %%
# The deflection along the axis against the two beam theories (the mean over the nodes of each section).
x = nodes[:, 0]
w = -np.asarray(static.displacement[:, 2])
stations = np.unique(np.round(x, 9))
mean_w = np.array([w[np.isclose(x, s)].mean() for s in stations])
xs = np.linspace(0.0, L, 200)
G = E / (2 * (1 + nu))
bending = P * xs**2 * (3 * L - xs) / (6 * E * I)
fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
ax.plot(xs, 1e3 * bending, color="0.6", lw=2, label="Euler-Bernoulli")
ax.plot(xs, 1e3 * (bending + P * xs / (5 / 6 * G * A)), "k--", lw=1, label="Timoshenko")
ax.plot(stations, 1e3 * mean_w, "o", ms=4, label="DynaJAX, 20 x 2 x 2 hex20")
ax.set_xlabel("x (m)")
ax.set_ylabel("deflection (mm)")
ax.set_title("Deflection of the cantilever")
ax.legend()
plt.show()

# %%
# Physical interpretation
# -----------------------
# * **hex8 cells lock in bending.** A trilinear cell cannot bend without shearing: under a pure moment it stores
#   spurious shear energy, so a coarse hex8 beam is far too stiff (more than 30 % with 10 cells). The error
#   decreases with *h*, but slowly. Quadratic hex20 cells contain the quadratic displacement field of pure
#   bending and do not lock: a few cells give the deflection to a few per cent.
# * **Converged is not exact.** The hex20 sequence converges to the solution of the 3D model, which differs from
#   Timoshenko's beam by the constraint of the clamp on the Poisson contraction (the :math:`\nu = 0` test removes
#   it). Comparing a solid model with beam theory below that level only measures the hypotheses.
# * **Stresses are better away from the supports.** At mid-span the nodal :math:`\sigma_{xx}` agrees with
#   beam theory to better than 1e-6 (the assert). Near the clamp the 3D field is not that of a beam (the clamp
#   holds the section in its plane), and the nodal values there depend on the mesh: compare stresses with beam
#   theory away from the supports and the loads (Saint-Venant's principle).
# * **Reactions balance to round-off.** The sum of the reactions equals the applied load to machine precision
#   whatever the mesh: equilibrium of the discrete model is exact, its accuracy is a matter of the stresses.

# %%
# Common mistakes
# ---------------
# * **A force per node instead of a total.** Without ``total=True``, ``force(..., z=-P)`` applies :math:`-P` to
#   *each* node of the set: the balance of the reactions shows it at once.
# * **Linear cells in bending.** hex8 (and tet4) cells with one cell across a slender section give a deflection
#   several times too small, without any message. Use ``mesh.with_degree(2)`` or several cells across.
# * **Refining in one direction only.** Refining along the beam while keeping one cell across reduces the error
#   until the cross-section becomes the limit; refine in every direction.
# * **Taking a modelling error for a bug.** A converged 3D result that differs from a beam formula by a fraction of
#   a per cent is the difference of the two models, not of the solver.
# * **A stiffness value on a load path.** A path holds the values that load the model; ``"steel.E"`` on a path is
#   refused (:math:`\mathbf K` is factorized once for every increment): give it in ``values``, and use
#   ``jax.vmap`` for a sweep (chapter :doc:`/learn/plot_10_automatic_differentiation`).

# %%
# Exercises
# ---------
# 1. Repeat the convergence study with ``"steel.nu"`` set to 0 in ``values``, and plot the error against
#    Timoshenko's deflection directly: which cell type reaches 1e-3 first?
# 2. Replace the clamp by a support that holds ``x`` on the root face and ``y``, ``z`` only on its middle line.
#    How do the deflection and the stresses at the root change?
# 3. Apply the load as a pressure on the end face (``Setup.pressure`` on a facet set) and compare the
#    stresses near the tip with those of the shared nodal forces.
# 4. Build a load path where the load goes up to :math:`P` and back to zero, and check that the beam returns to
#    its initial shape.

# %%
# Related API and theory
# ----------------------
# * API: :func:`~dyna_jax.analysis.static_analysis`, :class:`~dyna_jax.analysis.StaticResult`,
#   :meth:`~dyna_jax.model.Structure.stress_state`, :func:`dyna_jax.elements.materials.von_mises`,
#   :func:`~dyna_jax.view.scene`, :func:`~dyna_jax.view.figure`.
# * User guide: :doc:`/user_guide/static`, :doc:`/user_guide/elements`, :doc:`/user_guide/postprocessing`.
# * Theory: :doc:`/theory/finite_elements`, :doc:`/theory/nonlinear_solvers`.
# * Next chapter: :doc:`/learn/plot_08_modal_analysis`, the free vibrations of the same beam.

# %%
# References
# ----------
# Convergence of finite elements and locking: :footcite:`hughes2000`, :footcite:`zienkiewicz2013`; the beam and
# the elasticity solutions of the cantilever: :footcite:`timoshenko1970`.
#
# .. footbibliography::
