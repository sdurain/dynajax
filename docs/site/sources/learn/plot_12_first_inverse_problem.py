"""
A first inverse problem: the modulus and the density of a cantilever
====================================================================

.. example-meta::
   :level: intermediate
   :domain: Identification, Modal analysis, Linear elasticity
   :features: jax.jacfwd, scipy.optimize.least_squares
   :runtime: about 20 s

Young's modulus and the density of a steel cantilever identified from four noisy measurements, its first three
natural frequencies and its static tip deflection: a weighted least-squares misfit minimized by Gauss-Newton with
the exact Jacobian of ``jax.jacfwd``, checked against SciPy; the uncertainty of the result, what frequencies alone
cannot tell, and the bias of a model coarser than the structure it is fitted to.
"""

# %%
# Learning objectives
# -------------------
# After this chapter you can
#
# * write an identification as a least-squares problem: parameters, model predictions, measurements, weighted
#   residuals;
# * minimize it by Gauss-Newton with the exact Jacobian of ``jax.jacfwd``, and with
#   ``scipy.optimize.least_squares`` fed the same Jacobian;
# * give the result with its uncertainty, and check it against the truth of a synthetic test;
# * tell from the Jacobian which parameters a set of measurements can identify;
# * recognise the inverse crime, and the bias of the model error.

# %%
# Prerequisites
# -------------
# Chapters 1 to 6 (:doc:`/learn/plot_01_fem_in_one_dimension` to :doc:`/learn/plot_06_assembly`) for the model,
# :doc:`/learn/plot_07_static_analysis` and :doc:`/learn/plot_08_modal_analysis` for the two analyses,
# :doc:`/learn/plot_10_automatic_differentiation` for ``jax.jacfwd`` and the choice of the forward mode, and
# :doc:`/learn/plot_11_sensitivity_analysis` for derivatives with respect to the material values.

# %%
# Physical problem
# ----------------
# A steel bar of unknown grade, :math:`1 \times 0.05 \times 0.025` m, is clamped at one end. A hammer test gives
# its first three natural frequencies; a 1 kN weight hung at its free end gives its static deflection. What are its
# Young's modulus :math:`E` and its density :math:`\rho`, and how well are they known? The measurements here are
# synthetic: the model itself computes them for :math:`E = 210` GPa and :math:`\rho = 7850` kg/m\ :sup:`3`, and
# random errors of 0.5 % are added, so that the answer can be checked.

# %%
# Mathematical formulation
# ------------------------
# **Parameters.** The logarithms :math:`\boldsymbol\theta = (\ln(E/E_0), \ln(\rho/\rho_0))` around a first guess
# :math:`E_0 = 150` GPa, :math:`\rho_0 = 6000` kg/m\ :sup:`3`: they have no unit, are of order one, and keep
# :math:`E` and :math:`\rho` positive.
#
# **Measurements and residuals.** The model predicts :math:`\mathbf y(\boldsymbol\theta) = (f_1, f_2, f_3, w)`;
# the measurements are :math:`d_i = y_i(\boldsymbol\theta^\star)(1 + \sigma\varepsilon_i)`, with
# :math:`\varepsilon_i` independent standard normal draws and :math:`\sigma = 0.005`. The residuals are weighted by
# the standard deviation of each measurement, and the misfit is half the sum of their squares
# :footcite:`friswell1995`:
#
# .. math::
#
#    r_i(\boldsymbol\theta) = \frac{y_i(\boldsymbol\theta) - d_i}{\sigma\,d_i}, \qquad
#    \Phi(\boldsymbol\theta) = \tfrac12\,\mathbf r^{\mathsf T}\mathbf r .
#
# **Gauss-Newton.** With the Jacobian :math:`\mathbf J = \partial\mathbf r/\partial\boldsymbol\theta` (4 x 2), the
# step solves the linearized least-squares problem :footcite:`nocedal2006`:
#
# .. math::
#
#    \mathbf J^{\mathsf T}\mathbf J\,\Delta\boldsymbol\theta = -\mathbf J^{\mathsf T}\mathbf r, \qquad
#    \boldsymbol\theta \leftarrow \boldsymbol\theta + \Delta\boldsymbol\theta .
#
# Two parameters and four residuals: by the rule of chapter 10, the forward mode (``jax.jacfwd``, one tangent pass
# per parameter) is the cheaper one.
#
# **Uncertainty.** The residuals being divided by :math:`\sigma`, the covariance of the estimate is, to first
# order, :math:`\mathbf C = (\mathbf J^{\mathsf T}\mathbf J)^{-1}` at the solution, and :math:`2\Phi` at the
# solution follows a :math:`\chi^2` law with :math:`4 - 2 = 2` degrees of freedom.
#
# **Identifiability.** The stiffness is proportional to :math:`E` and the mass to :math:`\rho` (chapter 11), so
#
# .. math::
#
#    f_k \propto \sqrt{E/\rho}, \qquad w \propto 1/E, \qquad
#    \frac{\partial \ln f_k}{\partial\boldsymbol\theta} = \left(\tfrac12, -\tfrac12\right), \qquad
#    \frac{\partial \ln w}{\partial\boldsymbol\theta} = (-1, 0) .
#
# The three frequencies give three equal rows of :math:`\mathbf J`: they measure :math:`E/\rho` only. The
# deflection, which does not depend on :math:`\rho`, separates the two.

# %%
# Model description
# -----------------
# * Geometry and material: :math:`1 \times 0.05 \times 0.025` m (a rectangular section, so that the frequencies
#   are simple), :math:`\nu = 0.3` known, clamped at :math:`x = 0`, :math:`P = 1` kN at :math:`x = L`.
# * Mesh: 20 x 1 x 1 hex20 cells (720 free degrees of freedom), the model of chapter 9.
# * Measurements: :math:`f_1, f_2, f_3` (bending in :math:`z`, in :math:`y`, in :math:`z`) and the mean tip
#   deflection :math:`w`, with 0.5 % of noise drawn with a fixed seed.
# * Unknowns: ``"steel.E"`` and ``"steel.rho"``, named values of the setup: changing them builds nothing again.

# %%
# Step-by-step implementation
# ---------------------------
#
# The model and its predictions
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# One function returns the four predictions for given values of :math:`E` and :math:`\rho`: a modal analysis for
# the frequencies, a static analysis for the deflection.
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize
from matplotlib.patches import Ellipse

import dyna_jax as dj

L, B, H, P = 1.0, 0.05, 0.025, 1e3               # m, N
E_true, nu, rho_true = 210e9, 0.3, 7850.0        # Pa, -, kg/m^3
E0, rho0 = 150e9, 6000.0                         # the first guess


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


def cantilever(nx, ny, nz):
    """The clamped steel bar with a tip load, in hex20 cells, and its tip nodes."""
    mesh = box_mesh(nx, ny, nz, L, B, H).with_degree(2)
    x = mesh.nodes[:, 0]
    tip = np.isclose(x, L)
    mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                     "tip": np.flatnonzero(tip)})
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E_true, nu=nu, rho=rho_true)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    setup.force("end", nodes="tip", z=-P, total=True)
    return setup.build(), tip


def predict(structure, tip, E, rho, tol=1e-10):
    """The first three frequencies (Hz) and the mean tip deflection (m)."""
    values = {"steel.E": E, "steel.rho": rho}
    K, M = structure.stiffness(values), structure.mass(values)
    frequencies = dj.analysis.modal_analysis(K, M, 3).frequencies
    static = dj.analysis.static_analysis(structure, values, tol=tol)
    return jnp.concatenate([frequencies, -static.displacement[tip, 2].mean()[None]])


structure, tip = cantilever(20, 1, 1)
y_true = np.asarray(predict(structure, tip, E_true, rho_true))
print("model at the truth: f = " + ", ".join(f"{f:.3f}" for f in y_true[:3])
      + f" Hz, w = {y_true[3] * 1e3:.3f} mm")

# %%
# The measurements
# ^^^^^^^^^^^^^^^^
# Noise of 0.5 % on each, from a generator with a fixed seed: the chapter gives the same numbers at every run.
sigma = 0.005
rng = np.random.default_rng(0)
epsilon = rng.standard_normal(4)
data = y_true * (1 + sigma * epsilon)
names = ["f1 (Hz)", "f2 (Hz)", "f3 (Hz)", "w (mm)"]
units = np.array([1.0, 1.0, 1.0, 1e3])
for name, d, e in zip(names, data * units, epsilon):
    print(f"measured {name}: {d:.4f} (error {sigma * e:+.2%})")

# %%
# Residuals and their exact Jacobian
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The residuals are a JAX function of :math:`\boldsymbol\theta`; ``jax.jacfwd`` gives their Jacobian through the
# eigensolver and the static solver, two tangent passes. At the first guess it should hold the scaling laws of the
# formulation: :math:`\partial r_i/\partial\boldsymbol\theta \approx (y_i/d_i)(\tfrac12, -\tfrac12)/\sigma` for a
# frequency, :math:`(y_i/d_i)(-1, 0)/\sigma` for the deflection.


def parameters(theta):
    return E0 * jnp.exp(theta[0]), rho0 * jnp.exp(theta[1])


def residuals(theta, data):
    E, rho = parameters(theta)
    return (predict(structure, tip, E, rho) - data) / (sigma * data)


residuals_jit = jax.jit(residuals)
jacobian = jax.jit(jax.jacfwd(residuals))

theta = jnp.zeros(2)
J0 = np.asarray(jacobian(theta, data))
y0 = np.asarray(predict(structure, tip, E0, rho0))
laws = np.array([[0.5, -0.5]] * 3 + [[-1.0, 0.0]]) * (y0 / data / sigma)[:, None]
print("Jacobian at the first guess:\n", np.round(J0, 3))
law_gap = np.abs(J0 - laws).max() / np.abs(laws).max()
print(f"largest gap to the scaling laws: {law_gap:.1e}")
assert law_gap < 1e-6                             # measured 2e-9

# %%
# Gauss-Newton
# ^^^^^^^^^^^^
# Each iteration: the residuals, the Jacobian, a 2 x 2 linear system. It stops when the step falls below
# :math:`10^{-8}`: the solvers converge to their own tolerances (:math:`10^{-10}` relative for the static one), so
# the steps cannot fall much below :math:`10^{-9}`.
history = []
for iteration in range(20):
    r = np.asarray(residuals_jit(theta, data))
    J = np.asarray(jacobian(theta, data))
    history.append((0.5 * r @ r, *parameters(theta)))
    step = np.linalg.solve(J.T @ J, -J.T @ r)
    theta = theta + step
    if np.abs(step).max() < 1e-8:
        break
r = np.asarray(residuals_jit(theta, data))
J = np.asarray(jacobian(theta, data))
history.append((0.5 * r @ r, *parameters(theta)))
history = np.array(history, dtype=float)
E_hat, rho_hat = (float(p) for p in parameters(theta))
for k, (misfit, E, rho) in enumerate(history):
    print(f"iteration {k}: misfit {misfit:10.4g}, E = {E / 1e9:7.3f} GPa, "
          f"rho = {rho:7.2f} kg/m^3")
assert iteration + 1 <= 6                         # measured 5 iterations

# %%
# The same minimum with SciPy
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``scipy.optimize.least_squares`` (a trust-region method) takes the residuals and the same exact Jacobian as NumPy
# functions; from the first guess it reaches the same point. It accepts a step only if the misfit falls: the
# predictions being converged to about :math:`10^{-10}`, the misfit is known to about :math:`10^{-8}`, and a move of
# :math:`10^{-6}` in :math:`\boldsymbol\theta` no longer changes it. The gap may be that large on another processor,
# still thousands of times below the uncertainty of the result.
solution = scipy.optimize.least_squares(
    lambda t: np.asarray(residuals_jit(t, data)), np.zeros(2),
    jac=lambda t: np.asarray(jacobian(t, data)), xtol=1e-12, ftol=1e-12, gtol=1e-12)
gap = np.abs(solution.x - np.asarray(theta)).max()
print(f"SciPy: {solution.nfev} residual and {solution.njev} Jacobian evaluations, "
      f"gap to Gauss-Newton {gap:.1e}")
assert gap < 5e-6                                 # measured 4e-10 to 3e-9; bound 1.5e-6

# %%
# The result and its uncertainty
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The covariance :math:`(\mathbf J^{\mathsf T}\mathbf J)^{-1}` gives the standard deviations of
# :math:`\ln E` and :math:`\ln\rho`, relative errors; the true values must lie within a few of them. The
# :math:`\chi^2` of the fit is compared with its 99 % quantile for two degrees of freedom, 9.21.
covariance = np.linalg.inv(J.T @ J)
std = np.sqrt(np.diag(covariance))
correlation = covariance[0, 1] / (std[0] * std[1])
errors = np.log([E_hat / E_true, rho_hat / rho_true])
print(f"E   = {E_hat / 1e9:.2f} GPa  +- {std[0]:.2%}, error {E_hat / E_true - 1:+.2%} "
      f"({errors[0] / std[0]:+.2f} std)")
print(f"rho = {rho_hat:.1f} kg/m3 +- {std[1]:.2%}, error {rho_hat / rho_true - 1:+.2%} "
      f"({errors[1] / std[1]:+.2f} std)")
print(f"correlation {correlation:.2f}, chi2 = 2 Phi = {2 * history[-1, 0]:.3f}")
assert np.all(np.abs(errors) < 3 * std)           # measured 0.10 and 0.34 std
assert 2 * history[-1, 0] < 9.21                  # measured 0.31

# %%
# Without noise, the same iterations return the true values, to the tolerance of the solvers: the program, not the
# noise, is checked here.
theta_exact = jnp.zeros(2)
for _ in range(20):
    r_exact = np.asarray(residuals_jit(theta_exact, y_true))
    J_exact = np.asarray(jacobian(theta_exact, y_true))
    step = np.linalg.solve(J_exact.T @ J_exact, -J_exact.T @ r_exact)
    theta_exact = theta_exact + step
    if np.abs(step).max() < 1e-8:
        break
exact = np.array([float(p) for p in parameters(theta_exact)]) / [E_true, rho_true] - 1
print(f"noise-free data: E {exact[0]:+.1e}, rho {exact[1]:+.1e}")
assert np.abs(exact).max() < 1e-7                 # measured 2e-9

# %%
# What the frequencies alone tell
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Keep the three frequencies, drop the deflection. The Jacobian loses its rank: its second singular value is zero
# to round-off, and :math:`\mathbf J^{\mathsf T}\mathbf J` cannot be inverted. Minimum-norm steps
# (``numpy.linalg.lstsq``) still fit the data, but only :math:`E/\rho` moves to its true value; :math:`E` and
# :math:`\rho` stay wherever the first guess put them.
singular = np.linalg.svd(J[:3], compute_uv=False)
print(f"singular values, frequencies only: {singular[0]:.1f} and {singular[1]:.1e}")
assert singular[1] < 1e-6 * singular[0]           # measured 1e-9

theta_f = jnp.zeros(2)
path_f = [np.zeros(2)]
for _ in range(20):
    r_f = np.asarray(residuals_jit(theta_f, data))[:3]
    J_f = np.asarray(jacobian(theta_f, data))[:3]
    step = np.linalg.lstsq(J_f, -r_f, rcond=1e-6)[0]
    theta_f = theta_f + step
    path_f.append(np.asarray(theta_f))
    if np.abs(step).max() < 1e-8:
        break
E_f, rho_f = (float(p) for p in parameters(theta_f))
ratio_f = (E_f / rho_f) / (E_true / rho_true) - 1
print(f"frequencies only: E {E_f / E_true - 1:+.1%}, rho {rho_f / rho_true - 1:+.1%}, "
      f"E/rho {ratio_f:+.2%} (standard deviation {2 * sigma / np.sqrt(3):.2%})")
assert abs(ratio_f) < 3 * 2 * sigma / np.sqrt(3)  # measured 0.21 %
assert abs(E_f / E_true - 1) > 0.2                # measured -26 %

# %%
# The inverse crime
# ^^^^^^^^^^^^^^^^^
# The data above came from the very model that is fitted, so the model was exact: this is the *inverse crime*.
# A real bar is not 20 hex20 cells. Let the data come from a finer model of the same bar (40 x 2 x 2 cells, no
# noise) and fit the coarse model to them.
fine, fine_tip = cantilever(40, 2, 2)
y_fine = np.asarray(predict(fine, fine_tip, E_true, rho_true, tol=1e-9))
print("fine model against the coarse one: "
      + ", ".join(f"{g:+.2%}" for g in y_fine / y_true - 1))
theta_c = jnp.zeros(2)
for _ in range(20):
    r_c = np.asarray(residuals_jit(theta_c, y_fine))
    J_c = np.asarray(jacobian(theta_c, y_fine))
    step = np.linalg.solve(J_c.T @ J_c, -J_c.T @ r_c)
    theta_c = theta_c + step
    if np.abs(step).max() < 1e-8:
        break
r_c = np.asarray(residuals_jit(theta_c, y_fine))
E_c, rho_c = (float(p) for p in parameters(theta_c))
bias = np.log([E_c / E_true, rho_c / rho_true])
distance = float(np.sqrt(bias @ np.linalg.solve(covariance, bias)))
print(f"coarse model on fine data: E {E_c / E_true - 1:+.2%}, "
      f"rho {rho_c / rho_true - 1:+.2%}, chi2 {r_c @ r_c:.3f}, "
      f"{distance:.2f} standard deviations from the truth")
assert -0.01 < E_c / E_true - 1 < -0.003          # measured -0.57 %
assert r_c @ r_c < 0.2                            # measured 0.054
assert 1.0 < distance < 3.0                       # measured 1.74

# %%
# Results and visualization
# -------------------------
# The iterations: the misfit falls by four orders of magnitude in two steps, then stops at the level of the
# noise; the parameters reach their final values, to six digits, in three.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.4), layout="constrained")
steps = np.arange(len(history))
ax1.semilogy(steps, history[:, 0], "o-")
ax1.set_xlabel("Gauss-Newton iteration")
ax1.set_ylabel("misfit Phi (-)")
ax1.set_title("Misfit")
ax2.plot(steps, history[:, 1] / E_true, "o-", label="E / E_true")
ax2.plot(steps, history[:, 2] / rho_true, "s-", label="rho / rho_true")
ax2.axhline(1.0, color="0.5", lw=0.8, ls="--", label="truth")
ax2.set_xlabel("Gauss-Newton iteration")
ax2.set_ylabel("ratio to the true value (-)")
ax2.set_title("Parameters")
ax2.legend()
plt.show()

# %%
# The misfit over the plane of the parameters, with the data of the noisy test. The scaling laws give the
# predictions everywhere from those at the first guess (checked here at the solution); with the frequencies alone
# the misfit is a flat valley along :math:`E/\rho` = constant, with the deflection a closed bowl.
scaled = y0 * np.exp(np.array([[0.5, -0.5]] * 3 + [[-1.0, 0.0]]) @ np.asarray(theta))
model_at_solution = np.asarray(predict(structure, tip, E_hat, rho_hat))
scaling_gap = np.abs(scaled / model_at_solution - 1).max()
print(f"scaling laws at the solution: {scaling_gap:.1e}")
assert scaling_gap < 1e-8                         # measured 9e-10

t_E, t_rho = np.meshgrid(np.linspace(-0.15, 0.55, 141), np.linspace(-0.15, 0.55, 141))
exponents = np.array([[0.5, -0.5]] * 3 + [[-1.0, 0.0]])
grid = y0[:, None, None] * np.exp(np.tensordot(exponents, np.stack([t_E, t_rho]), 1))
r_grid = (grid - data[:, None, None]) / (sigma * data[:, None, None])
truth = np.log([E_true / E0, rho_true / rho0])
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), sharey=True, layout="constrained")
panels = ((axes[0], slice(0, 3), np.array(path_f), "frequencies only"),
          (axes[1], slice(0, 4), None, "frequencies and deflection"))
for ax, rows, path, title in panels:
    misfit = 0.5 * (r_grid[rows] ** 2).sum(axis=0)
    image = ax.contourf(E0 * np.exp(t_E) / 1e9, rho0 * np.exp(t_rho),
                        np.log10(misfit + 1e-3), levels=20, cmap="viridis")
    ax.plot(E_true / 1e9, rho_true, "w*", ms=12, label="truth")
    ax.plot(E0 / 1e9, rho0, "wo", ms=6, label="first guess")
    if path is None:
        ax.plot(history[:, 1] / 1e9, history[:, 2], "r.-", label="Gauss-Newton")
    else:
        ax.plot(E0 * np.exp(path[:, 0]) / 1e9, rho0 * np.exp(path[:, 1]), "r.-",
                label="minimum-norm steps")
    ax.set_xlabel("E (GPa)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
axes[0].set_ylabel("rho (kg/m^3)")
fig.colorbar(image, ax=axes, label="log10 of the misfit (-)")
plt.show()

# %%
# The estimate and its confidence ellipses (one, two and three standard deviations of the covariance), in
# relative errors: the truth lies inside the first one. The fit of the coarse model to the noise-free data of the
# fine one lands 1.7 standard deviations from the truth without any noise: a bias of the model, which no number of
# measurements removes.
fig, ax = plt.subplots(figsize=(5.4, 4.4), layout="constrained")
values, vectors = np.linalg.eigh(covariance)
angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
centre = 100 * np.array([E_hat / E_true - 1, rho_hat / rho_true - 1])
for n_std in (1, 2, 3):
    width, height = 2 * n_std * 100 * np.sqrt(values[::-1])
    ax.add_patch(Ellipse(centre, width, height, angle=angle, fill=False,
                         color="C0", lw=1, alpha=1.0 - 0.25 * (n_std - 1)))
ax.plot(*centre, "o", color="C0", label="estimate, with 1, 2, 3 std ellipses")
ax.plot(0.0, 0.0, "k*", ms=12, label="truth")
ax.plot(100 * (E_c / E_true - 1), 100 * (rho_c / rho_true - 1), "s", color="C3",
        label="coarse model, fine data (no noise)")
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-3.0, 3.0)
ax.set_xlabel("error on E (%)")
ax.set_ylabel("error on rho (%)")
ax.set_title("Identified parameters and their uncertainty")
ax.legend(fontsize=8, loc="lower right")
plt.show()

# %%
# Physical interpretation
# -----------------------
# * **Each measurement weighs what it can see.** A frequency is a ratio of a stiffness to a mass: it fixes
#   :math:`E/\rho`. A static deflection is a stiffness alone: it fixes :math:`E`. Together they fix both, with a
#   positive correlation (both estimates move together, because the frequencies hold their ratio).
# * **The uncertainty is that of the measurements, propagated.** Four measurements to 0.5 % give :math:`E` to
#   about 0.5 % (mostly the deflection) and :math:`\rho` to about 0.8 % (the deflection and the frequencies
#   combined). Better data, or more of the right kind, shrink the ellipses; more frequencies alone only narrow
#   them along :math:`E/\rho`.
# * **Gauss-Newton converges fast here** because the residuals, in the logarithms of the parameters, are almost
#   linear: the scaling laws are exact power laws. A nonlinear model (contact, a geometric parameter) would need
#   more iterations, a line search or a trust region (SciPy's method).
# * **A good fit does not prove the model.** The coarse model fits the data of the fine one with a :math:`\chi^2`
#   far below its expected value, yet its :math:`E` is biased by about the size of its standard deviation: a mesh
#   too stiff in bending is compensated by a softer material. The model error must be smaller than the noise, or
#   estimated and added to it.

# %%
# Common mistakes
# ---------------
# * **Unweighted residuals.** Hertz and metres in one sum: the frequencies, larger numbers, decide alone. Divide
#   each residual by the standard deviation of its measurement.
# * **Parameters of very different sizes.** :math:`E \sim 10^{11}` and :math:`\rho \sim 10^4` in one vector make
#   :math:`\mathbf J^{\mathsf T}\mathbf J` badly conditioned and steps meaningless; scale them, or take
#   logarithms, which also keep them positive.
# * **Identifying what the data cannot see.** Frequencies alone cannot give :math:`E` and :math:`\rho`; look at
#   the singular values of :math:`\mathbf J` before trusting an answer.
# * **Asking more of the solver than its tolerance.** The predictions are converged to about :math:`10^{-10}`, so
#   are their derivatives; a stopping test on the step tighter than that never stops.
# * **The inverse crime.** Synthetic data from the fitted model check the program, not the method; test with data
#   from a finer or different model, and with noise.

# %%
# Exercises
# ---------
# 1. Identify :math:`\nu` as well, from the same four measurements and then adding :math:`f_4` and :math:`f_5`.
#    Which measurement makes :math:`\nu` identifiable? Look at the singular values of :math:`\mathbf J`.
# 2. Draw 200 sets of noise with other seeds and fit each: compare the scatter of the estimates with the ellipses
#    of the covariance. (Each fit costs a few iterations of a fraction of a second, once compiled.)
# 3. Minimize :math:`\Phi` with a gradient method instead (``jax.grad`` and ``optax.adam``, or
#    ``scipy.optimize.minimize`` with ``jac=``) and count the iterations it needs against Gauss-Newton's.
# 4. Make the inverse crime milder: fit with 40 x 1 x 2 cells and compare the bias with the standard deviation.
# 5. Replace the uniform :math:`E` by two values, one per half of the bar: which measurements separate them?

# %%
# Related API and theory
# ----------------------
# * API: :func:`~dyna_jax.analysis.modal_analysis`, :func:`~dyna_jax.analysis.static_analysis`,
#   :class:`~dyna_jax.model.Setup` (named values), :doc:`/api/transformations`.
# * User guide: :doc:`/user_guide/differentiation`. Theory: :doc:`/theory/inverse_problems`,
#   :doc:`/theory/differentiation`.
# * Previous chapter: :doc:`/learn/plot_11_sensitivity_analysis`, the sensitivities used here as a Jacobian.

# %%
# References
# ----------
# Model updating from measured frequencies and responses: :footcite:`friswell1995`; Gauss-Newton and
# least-squares methods: :footcite:`nocedal2006`.
#
# .. footbibliography::
