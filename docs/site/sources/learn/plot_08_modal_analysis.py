"""
Modal analysis: the free vibrations of a cantilever
===================================================

.. example-meta::
   :level: beginner
   :domain: Modal analysis
   :runtime: about 20 s

The natural frequencies and mode shapes of a clamped beam with :func:`~dyna_jax.analysis.modal_analysis`: the
generalized eigenproblem, the first three bending frequencies against Euler-Bernoulli's beam, the mass
normalization of the modes checked, the shapes drawn, the repeated frequencies of a square section, the six rigid
modes of a free body, and the scale of the spectrum that tells them from zero.
"""

# %%
# Learning objectives
# -------------------
# After this chapter you can
#
# * state the generalized eigenproblem :math:`\mathbf K\boldsymbol\varphi = \omega^2\mathbf M\boldsymbol\varphi`
#   and compute its lowest pairs with :func:`~dyna_jax.analysis.modal_analysis`;
# * read a :class:`~dyna_jax.analysis.ModalResult` (eigenvalues, frequencies, modes, ``spectrum_scale``) and
#   check the orthogonality of its modes;
# * identify a mode by its shape (bending in one plane or the other, torsion, extension);
# * choose a solver and a normalization with :func:`~dyna_jax.analysis.modal_settings`;
# * recognise repeated frequencies (a symmetric section) and rigid-body modes (a free body).

# %%
# Prerequisites
# -------------
# Chapters 1 to 6 (:doc:`/learn/plot_01_fem_in_one_dimension` to :doc:`/learn/plot_06_assembly`) built the
# stiffness :math:`\mathbf K` and, in :doc:`/learn/plot_06_assembly`, the mass :math:`\mathbf M`; chapter 7
# (:doc:`/learn/plot_07_static_analysis`) solved :math:`\mathbf K\mathbf u = \mathbf f` on the same kind of
# cantilever, with the same NumPy mesh, and showed why quadratic cells are needed in bending.

# %%
# Physical problem
# ----------------
# A slender steel beam, :math:`L = 1` m long, of rectangular section :math:`B \times H = 0.05 \times 0.025` m, is
# clamped at one end and free at the other. Struck, it rings at its natural frequencies, each with its own shape.
# We want the lowest ones: below a few hundred hertz they are bending modes, about the weak axis (motion along
# :math:`z`) and about the strong one (along :math:`y`).
#
# The Euler-Bernoulli beam gives the bending frequencies of a cantilever in closed form
# :footcite:`geradin2015`:
#
# .. math::
#
#    f_n = \frac{(\beta_n L)^2}{2\pi L^2}\sqrt{\frac{E I}{\rho A}}, \qquad
#    \beta_n L = 1.8751,\ 4.6941,\ 7.8548, \qquad I = \frac{B H^3}{12},\ A = B H,
#
# with the shapes :math:`\varphi_n(x) = \cosh\beta_n x - \cos\beta_n x - s_n(\sinh\beta_n x - \sin\beta_n x)`,
# :math:`s_n = (\cosh\beta_n L + \cos\beta_n L)/(\sinh\beta_n L + \sin\beta_n L)`.

# %%
# Mathematical formulation
# ------------------------
# Without load and damping, the semi-discrete equation of motion on the free dofs is
# :math:`\mathbf M\ddot{\mathbf u} + \mathbf K\mathbf u = \mathbf 0`. A synchronous motion
# :math:`\mathbf u(t) = \boldsymbol\varphi\cos\omega t` solves it when
#
# .. math::
#
#    \mathbf K\boldsymbol\varphi_i = \lambda_i\,\mathbf M\boldsymbol\varphi_i, \qquad \lambda_i = \omega_i^2,
#    \qquad f_i = \frac{\omega_i}{2\pi},
#
# the **generalized eigenproblem**. :math:`\mathbf K` and :math:`\mathbf M` are symmetric, :math:`\mathbf M` is
# positive definite and :math:`\mathbf K` positive semi-definite, so the eigenvalues are real and non-negative and
# the modes can be chosen **mass-normalized** and orthogonal:
#
# .. math::
#
#    \boldsymbol\Phi^{\mathsf T}\mathbf M\boldsymbol\Phi = \mathbf I, \qquad
#    \boldsymbol\Phi^{\mathsf T}\mathbf K\boldsymbol\Phi = \boldsymbol\Lambda = \operatorname{diag}(\lambda_i).
#
# A held structure has :math:`\lambda_1 > 0`. A free one has six zero eigenvalues, the rigid-body motions, which
# store no strain energy. On the CPU, :func:`~dyna_jax.analysis.modal_analysis` computes the pairs closest to a
# small negative shift :math:`\sigma` by ARPACK's Lanczos iteration on :math:`(\mathbf K - \sigma\mathbf M)^{-1}`
# :footcite:`lehoucq1998` (one sparse factorization), so that it finds the lowest modes of held and free bodies
# alike.

# %%
# Model description
# -----------------
# * Geometry: :math:`L \times B \times H = 1 \times 0.05 \times 0.025` m (slender: :math:`L/H = 40`).
# * Material: steel, :math:`E = 210` GPa, :math:`\nu = 0.3`, :math:`\rho = 7850` kg/m\ :sup:`3`.
# * Supports: the face :math:`x = 0` clamped; later the same beam free (no support), and a square section.
# * Mesh: 40 x 2 x 1 hex20 cells (chapter 7: quadratic cells for bending).
# * Output: the eight lowest modes.

# %%
# Step-by-step implementation
# ---------------------------
#
# The model
# ^^^^^^^^^
# The same NumPy box as in chapter 7. A modal analysis needs a density in the material: it enters
# :math:`\mathbf M`.
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, B, H = 1.0, 0.05, 0.025                       # m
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


def beam(width, height, ny, nx=40, clamped=True):
    """A hex20 beam of nx cells along x, clamped at x = 0 or free."""
    mesh = box_mesh(nx, ny, 1, L, width, height).with_degree(2)
    root = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    mesh = mesh.with_sets(node_sets={"root": root})
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=nu, rho=rho)
    if clamped:
        setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    return mesh, setup.build()


mesh, structure = beam(B, H, ny=2)
K, M = structure.stiffness(), structure.mass()   # sparse, on the free dofs
print(mesh.n_nodes, "nodes;", K.shape[0], "free dofs")

# %%
# The modal analysis
# ^^^^^^^^^^^^^^^^^^
# The required arguments are :math:`\mathbf K`, :math:`\mathbf M` and the number of modes. The result holds the
# eigenvalues :math:`\omega^2` (rad\ :sup:`2`/s\ :sup:`2`), the frequencies (Hz), the modes [free dofs, modes] and
# the scale of the spectrum (below).
n_modes = 8
modal = dj.analysis.modal_analysis(K, M, n_modes)
print("fields:", modal._fields)
print("modes", modal.modes.shape)
print("frequencies (Hz):", np.round(np.asarray(modal.frequencies), 2))

# %%
# Which mode is which
# ^^^^^^^^^^^^^^^^^^^
# A mode is a vector on the free dofs; :meth:`~dyna_jax.assembly.DofMap.expand` of ``structure.dofmap`` puts it
# back on the nodes, [n_nodes, 3]. The mean displacement of the end face tells the kind of mode: along
# :math:`z` or :math:`y` for bending, along :math:`x` for extension, and nearly zero for torsion (the end face
# turns about the axis).
tip = np.isclose(mesh.nodes[:, 0], L)


def kind(mode):
    """'z', 'y' or 'x' (the mean motion of the end face), or 't' (torsion)."""
    shape = np.asarray(structure.dofmap.expand(mode))
    mean = shape[tip].mean(axis=0)
    if np.abs(mean).max() < 0.3 * np.abs(shape).max():
        return "t"
    return "xyz"[np.argmax(np.abs(mean))]


kinds = [kind(modal.modes[:, k]) for k in range(n_modes)]
names = {"z": "bending in z", "y": "bending in y", "x": "extension", "t": "torsion"}
for k in range(n_modes):
    print(f"mode {k + 1}: {float(modal.frequencies[k]):8.2f} Hz, {names[kinds[k]]}")

# %%
# Against Euler-Bernoulli
# ^^^^^^^^^^^^^^^^^^^^^^^
# The first three modes of bending in :math:`z` against the closed form.
beta_L = np.array([1.875104, 4.694091, 7.854757])
I, A = B * H**3 / 12, B * H
euler = beta_L**2 / (2 * np.pi * L**2) * np.sqrt(E * I / (rho * A))
bending = [k for k in range(n_modes) if kinds[k] == "z"][:3]
computed = np.asarray(modal.frequencies)[bending]
for n in range(3):
    print(f"bending mode {n + 1} (mode {bending[n] + 1}): {computed[n]:8.3f} Hz, "
          f"Euler-Bernoulli {euler[n]:8.3f} Hz ({computed[n] / euler[n] - 1:+.2%})")
assert kinds[:4] == ["z", "y", "z", "y"]            # the two planes alternate first
assert np.all(np.abs(computed / euler - 1) < 0.01)  # measured +0.4, +0.1, -0.3 %

# %%
# Mass normalization and orthogonality
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The modes come mass-normalized. :math:`\boldsymbol\Phi^{\mathsf T}\mathbf M\boldsymbol\Phi = \mathbf I` and
# :math:`\boldsymbol\Phi^{\mathsf T}\mathbf K\boldsymbol\Phi = \boldsymbol\Lambda` hold to round-off; the sparse
# matrices multiply a vector with ``@``, so each column is multiplied in turn.
Phi = np.asarray(modal.modes)
M_Phi = np.stack([np.asarray(M @ Phi[:, k]) for k in range(n_modes)], axis=1)
K_Phi = np.stack([np.asarray(K @ Phi[:, k]) for k in range(n_modes)], axis=1)
mass_error = np.abs(Phi.T @ M_Phi - np.eye(n_modes)).max()
stiffness_error = np.abs(Phi.T @ K_Phi - np.diag(modal.eigenvalues)).max()
print(f"max |Phi^T M Phi - I| = {mass_error:.1e}")
print(f"max |Phi^T K Phi - Lambda| / lambda_max = "
      f"{stiffness_error / float(modal.eigenvalues[-1]):.1e}")
assert mass_error < 1e-12                           # measured 1e-15
assert stiffness_error < 1e-9 * float(modal.eigenvalues[-1])   # measured 3e-12

# %%
# Settings: another solver, another normalization
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# :func:`~dyna_jax.analysis.modal_settings` checks the options once and passes them on. ``method="dense"`` solves
# the problem with LAPACK in JAX: exact, but its cost grows as the cube of the number of dofs, so it is a check
# on small models (here a coarse 10-cell beam), not a solver for large ones. ``normalization="max"`` scales each
# mode to a largest component of 1 instead of a unit modal mass.
coarse_mesh, coarse = beam(B, H, ny=1, nx=10)
Kc, Mc = coarse.stiffness(), coarse.mass()
lanczos = dj.analysis.modal_analysis(Kc, Mc, 4)
dense = dj.analysis.modal_analysis(Kc, Mc, 4,
                                   settings=dj.analysis.modal_settings(method="dense"))
agreement = np.abs(np.asarray(dense.frequencies / lanczos.frequencies) - 1).max()
print(f"{Kc.shape[0]} free dofs: dense against Lanczos {agreement:.1e}")
by_max = dj.analysis.modal_settings(normalization="max")
unit = dj.analysis.modal_analysis(K, M, n_modes, settings=by_max)
print("largest |component| with normalization='max':",
      np.round(np.abs(np.asarray(unit.modes)).max(axis=0), 12))
assert agreement < 1e-8
assert np.allclose(np.abs(np.asarray(unit.modes)).max(axis=0), 1.0)

# %%
# A square section: repeated frequencies
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# With :math:`B = H` the two bending planes are equivalent: each bending frequency is double, and any combination
# of the two modes of a pair is a mode too (the solver returns one basis of the plane). This matters for
# derivatives: the derivative of a mode of a pair is not defined (chapter
# :doc:`/learn/plot_11_sensitivity_analysis` therefore uses a rectangular section).
square_mesh, square = beam(H, H, ny=1)
pairs = dj.analysis.modal_analysis(square.stiffness(), square.mass(), 4)
f_square = np.asarray(pairs.frequencies)
print("square section (Hz):", np.round(f_square, 4))
print(f"relative gap within the first pair: {f_square[1] / f_square[0] - 1:.1e}")
assert abs(f_square[1] / f_square[0] - 1) < 1e-8   # equal to round-off (2e-10)
assert abs(f_square[3] / f_square[2] - 1) < 1e-8

# %%
# A free body: six rigid modes
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Without the clamp, :math:`\mathbf K` is singular: three translations and three rotations cost no energy. The
# shifted Lanczos iteration still works, and returns them first. Their computed eigenvalues are round-off, not
# exactly zero; ``spectrum_scale``, the largest :math:`K_{ii}/M_{ii}`, is the yardstick: an eigenvalue many decades
# below it is zero.
free_mesh, free = beam(B, H, ny=2, clamped=False)
free_modes = dj.analysis.modal_analysis(free.stiffness(), free.mass(), 9)
ratio = np.asarray(free_modes.eigenvalues) / float(free_modes.spectrum_scale)
print(f"spectrum_scale = {float(free_modes.spectrum_scale):.3e} rad^2/s^2")
print("eigenvalue / spectrum_scale:", np.array2string(ratio, precision=1))
rigid = int((ratio < 1e-12).sum())
free_free = 4.730041**2 / (2 * np.pi * L**2) * np.sqrt(E * I / (rho * A))
f7 = float(free_modes.frequencies[6])
print(f"{rigid} rigid modes; first elastic mode {f7:.3f} Hz, "
      f"free-free Euler-Bernoulli {free_free:.3f} Hz ({f7 / free_free - 1:+.2%})")
assert rigid == 6 and ratio[6] > 1e-8
assert abs(f7 / free_free - 1) < 0.01               # 1 %; measured -0.2 %

# %%
# Results and visualization
# -------------------------
# The shapes of the first three bending modes along the beam (the :math:`z` displacement of the nodes on the
# middle line of the bottom face, scaled to 1 at the tip) against the Euler-Bernoulli shapes.
axis = (np.isclose(mesh.nodes[:, 1], B / 2) & np.isclose(mesh.nodes[:, 2], 0.0))
order = np.argsort(mesh.nodes[axis, 0])
x_axis = np.asarray(mesh.nodes[axis, 0])[order]
xs = np.linspace(0.0, L, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
for n, k in enumerate(bending):
    w = np.asarray(structure.dofmap.expand(modal.modes[:, k]))[axis, 2][order]
    b = beta_L[n] / L
    bl = beta_L[n]
    s = (np.cosh(bl) + np.cos(bl)) / (np.sinh(bl) + np.sin(bl))
    shape = np.cosh(b * xs) - np.cos(b * xs) - s * (np.sinh(b * xs) - np.sin(b * xs))
    ax.plot(xs, shape / shape[-1], color="0.6", lw=2,
            label="Euler-Bernoulli" if n == 0 else None)
    ax.plot(x_axis, w / w[-1], "o", ms=3, label=f"mode {k + 1}, {computed[n]:.1f} Hz")
ax.set_xlabel("x (m)")
ax.set_ylabel("mode shape, z (scaled to 1 at the tip)")
ax.set_title("The first three bending modes of the cantilever")
ax.legend()
plt.show()

# %%
# A mode in 3D: :func:`~dyna_jax.view.scene` of the modal result has a step per mode, and
# :func:`~dyna_jax.view.figure` draws one (``step`` counts from 0). The torsion mode is the one that a line plot
# along the axis cannot show: the end face turns about the axis, the corners move most, the axis hardly at all.
# The shape is magnified (a mode has no amplitude of its own: its scale is that of the mass normalization).
scene = dj.view.scene(structure, modal)
torsion = kinds.index("t")
fig = dj.view.figure(scene, step=torsion, size=(6, None),
                     title=f"mode {torsion + 1}, torsion (displacement, -)")

# %%
# Physical interpretation
# -----------------------
# * **The two planes alternate.** The section is twice as wide as it is high, so :math:`I_y = 4 I_z` and each
#   bending frequency in :math:`y` is twice the one in :math:`z`: the spectrum interleaves the two families,
#   then torsion and extension appear.
# * **Why the 3D model departs from the beam.** The first mode is slightly stiffer than Euler-Bernoulli's (the
#   clamp holds the root section, as in chapter 7), the third slightly softer: shear deformation and rotary
#   inertia, which Euler-Bernoulli neglects, matter more when the wavelength shortens.
# * **Mass normalization** makes the modal mass 1 and the modal stiffness :math:`\omega_i^2`: in modal
#   coordinates each mode is an independent oscillator, the basis of chapter
#   :doc:`/learn/plot_09_structural_dynamics`.
# * **Rigid modes** are not failures of the solver: a free body has them, and their eigenvalues are round-off.
#   Compare them with ``spectrum_scale``, never with an absolute threshold (it depends on the units).

# %%
# Common mistakes
# ---------------
# * **No density.** A material without ``rho`` has no mass matrix to give.
# * **Counting on the order of the modes.** Mode 3 is not "the third bending mode": identify modes by their
#   shapes, as above, or by a modal assurance criterion against reference shapes.
# * **Testing a frequency of a free body against zero.** Rigid frequencies come out as small numbers (their
#   eigenvalues are round-off of either sign, clamped to zero for the frequencies); compare eigenvalues with
#   ``spectrum_scale``.
# * **Differentiating a mode of a pair.** On a square section the modes of a pair are any basis of their plane:
#   their derivative is not defined. The frequencies of the pair stay differentiable along changes that keep the
#   symmetry; break the symmetry (a rectangle) to differentiate the modes.
# * **Too few modes asked.** The solver returns the ``n_modes`` lowest pairs: a mode beyond them (here the third
#   bending mode in :math:`z` is mode 6) is not there.

# %%
# Exercises
# ---------
# 1. Halve the number of cells along the beam and plot the error of the three bending frequencies against the
#    number of dofs. Which mode needs the finest mesh, and why?
# 2. Find the first torsion mode in the list and compare it with the torsion of a rectangular bar,
#    :math:`f = \frac{1}{4L}\sqrt{G J / (\rho I_p)}`, with :math:`J` the torsion constant of the rectangle.
# 3. Compute the modes with ``Structure.mass(lumped=True)`` and compare the frequencies with those of the
#    consistent mass: which one is above, which below?
# 4. On the free beam, check that the first two elastic modes are the free-free bending modes in :math:`z` and
#    :math:`y`, and that their ratio is :math:`B/H`.

# %%
# Related API and theory
# ----------------------
# * API: :func:`~dyna_jax.analysis.modal_analysis`, :func:`~dyna_jax.analysis.modal_settings`,
#   :class:`~dyna_jax.analysis.ModalResult`, :meth:`~dyna_jax.model.Structure.mass`,
#   :func:`~dyna_jax.view.scene`, :func:`~dyna_jax.view.figure`.
# * User guide: :doc:`/user_guide/dynamics`. Theory: :doc:`/theory/eigenproblems`.
# * Next chapter: :doc:`/learn/plot_09_structural_dynamics`, the forced motion of the beam.

# %%
# References
# ----------
# Vibrations of beams and the modal decomposition: :footcite:`geradin2015`; the shift-invert Lanczos iteration of
# ARPACK: :footcite:`lehoucq1998`; eigenproblems in finite elements: :footcite:`bathe2014`.
#
# .. footbibliography::
