"""
Structural dynamics: a step load, damping, time steps and a frequency response
==============================================================================

.. example-meta::
   :level: intermediate
   :domain: Transient dynamics, Harmonic response
   :runtime: about 25 s

The forced motion of the cantilever of chapter 8: a tip load applied suddenly, integrated in time by
:func:`~dyna_jax.analysis.transient_analysis` (generalized-alpha) with a Rayleigh damping declared on the model,
checked against the closed form of one damped mode; the effect of the time step and the numerical damping of the
scheme; then the steady response to a harmonic force with :func:`~dyna_jax.analysis.harmonic_analysis`, its
resonance peak and its phase against one damped mode.
"""

# %%
# Learning objectives
# -------------------
# After this chapter you can
#
# * write the semi-discrete equation of motion and its modal decomposition;
# * declare a Rayleigh damping on a model (``Setup.damping`` for the whole structure, ``Setup.material(...,
#   damping_mass=, damping_stiffness=)`` for a component) and set it from a target damping ratio;
# * run :func:`~dyna_jax.analysis.transient_analysis` along a path of instants, with
#   :func:`~dyna_jax.analysis.transient_settings`, and observe a quantity at each instant with ``observe=``;
# * choose a time step, and tell the numerical damping of generalized-alpha from the physical one;
# * compute a frequency response function with :func:`~dyna_jax.analysis.harmonic_analysis` and
#   :func:`~dyna_jax.analysis.harmonic_settings`, and read its peak, its phase and its bandwidth.

# %%
# Prerequisites
# -------------
# The finite element model of chapters 1 to 6 (:doc:`/learn/plot_01_fem_in_one_dimension` to
# :doc:`/learn/plot_06_assembly`), the static analysis of :doc:`/learn/plot_07_static_analysis` and, above all,
# the modes of :doc:`/learn/plot_08_modal_analysis`: mass-normalized modes turn the structure into independent
# oscillators, which is how the results of this chapter are checked.

# %%
# Physical problem
# ----------------
# The steel cantilever of chapter 8 (:math:`1 \times 0.05 \times 0.025` m) is at rest when a downward force
# :math:`P = 1` kN is applied suddenly at its tip, and held. The beam overshoots its static deflection, oscillates
# about it, and settles as the damping dissipates the motion. How large is the overshoot? Then the same beam is
# driven by a force of 1 N that oscillates at a frequency near its first natural frequency: how large is the
# steady response, and with what delay?

# %%
# Mathematical formulation
# ------------------------
# On the free dofs the semi-discrete equation of motion is
#
# .. math::
#
#    \mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K\mathbf u = \mathbf f(t), \qquad
#    \mathbf C = \alpha\,\mathbf M + \beta\,\mathbf K \quad\text{(Rayleigh's damping)}.
#
# With the mass-normalized modes of chapter 8, :math:`\mathbf u = \sum_i \boldsymbol\varphi_i q_i`, Rayleigh's
# damping keeps the modes uncoupled :footcite:`rayleigh1877`, and each modal coordinate is a damped oscillator:
#
# .. math::
#
#    \ddot q_i + 2\zeta_i\omega_i\,\dot q_i + \omega_i^2\,q_i = \boldsymbol\varphi_i^{\mathsf T}\mathbf f(t),
#    \qquad \zeta_i = \frac{\alpha}{2\omega_i} + \frac{\beta\,\omega_i}{2}.
#
# **Step load.** Under a constant force applied at :math:`t = 0` from rest, with
# :math:`q_s = \boldsymbol\varphi^{\mathsf T}\mathbf f/\omega^2` and :math:`\omega_d = \omega\sqrt{1-\zeta^2}`,
#
# .. math::
#
#    q(t) = q_s\left[1 - e^{-\zeta\omega t}\left(\cos\omega_d t
#    + \frac{\zeta}{\sqrt{1-\zeta^2}}\sin\omega_d t\right)\right], \qquad
#    \max_t q = q_s\left(1 + e^{-\zeta\pi/\sqrt{1-\zeta^2}}\right) \text{ at } t = \pi/\omega_d .
#
# **Time integration.** :func:`~dyna_jax.analysis.transient_analysis` integrates the equation by the
# generalized-alpha method :footcite:`chung1993`, a Newmark scheme :footcite:`newmark1959` whose balance is
# written at intermediate instants. Its four parameters follow from one number, the spectral radius at infinite
# frequency :math:`\rho_\infty \in [0, 1]` (``transient_settings(rho_inf=...)``, 0.5 by default):
#
# .. math::
#
#    \alpha_m = \frac{2\rho_\infty - 1}{\rho_\infty + 1}, \quad
#    \alpha_f = \frac{\rho_\infty}{\rho_\infty + 1}, \quad
#    \gamma = \tfrac12 - \alpha_m + \alpha_f, \quad
#    \beta_N = \tfrac14\,(1 - \alpha_m + \alpha_f)^2 .
#
# It is second-order accurate and unconditionally stable on a linear structure. :math:`\rho_\infty = 1` is the
# trapezoidal rule, which conserves the energy; :math:`\rho_\infty < 1` damps the modes that the time step does
# not resolve (the **numerical damping**) and leaves the well-resolved ones almost untouched.
#
# **Harmonic response.** A load :math:`\mathbf f\cos\omega t` gives, in complex amplitudes
# (:math:`\mathbf u(t) = \mathrm{Re}(\hat{\mathbf u}\,e^{i\omega t})`),
#
# .. math::
#
#    (\mathbf K - \omega^2\mathbf M + i\omega\mathbf C)\,\hat{\mathbf u} = \mathbf f, \qquad
#    \hat u_{\text{tip}} \approx \frac{(\mathbf a^{\mathsf T}\boldsymbol\varphi_1)\,
#    (\boldsymbol\varphi_1^{\mathsf T}\mathbf f)}{\omega_1^2 - \omega^2 + 2 i \zeta_1\omega_1\omega}
#    \quad\text{near } \omega_1,
#
# with :math:`\mathbf a` the vector that reads the tip deflection. At :math:`\omega = \omega_1` the response lags
# the force by 90 degrees, and the band where the amplitude exceeds the peak divided by :math:`\sqrt 2` (the
# half-power band) has a width :math:`\Delta f \approx 2\zeta_1 f_1` :footcite:`geradin2015`.

# %%
# Model description
# -----------------
# * Geometry and material: chapter 8's beam, :math:`L \times B \times H = 1 \times 0.05 \times 0.025` m, steel
#   (:math:`E = 210` GPa, :math:`\nu = 0.3`, :math:`\rho = 7850` kg/m\ :sup:`3`), clamped at :math:`x = 0`.
# * Mesh: 20 x 1 x 1 hex20 cells. The checks below compare the model with its own modes, so a coarse mesh is
#   enough; it keeps each time step cheap.
# * Damping: mass-proportional (:math:`\beta = 0`), :math:`\alpha` chosen so that the first mode has
#   :math:`\zeta_1 = 2` %.
# * Loads: :math:`P = 1` kN at the tip from :math:`t = 0`; then a harmonic force of 1 N from 0.9 to 1.1 times the
#   first natural frequency.

# %%
# Step-by-step implementation
# ---------------------------
#
# The model and its damping
# ^^^^^^^^^^^^^^^^^^^^^^^^^
# ``Setup.damping(mass=, stiffness=)`` declares the Rayleigh damping of the whole structure. Its coefficients
# become named values, ``"damping.mass"`` and ``"damping.stiffness"``, which the analyses take in ``values`` like
# any other: the model is built once with zero damping, and the damping is given at each analysis.
import time

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, B, H = 1.0, 0.05, 0.025                       # m
E, nu, rho = 210e9, 0.3, 7850.0                  # Pa, -, kg/m^3
P = 1e3                                          # N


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


mesh = box_mesh(20, 1, 1, L, B, H).with_degree(2)
x = mesh.nodes[:, 0]
tip = np.isclose(x, L)
mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                 "tip": np.flatnonzero(tip)})
setup = dj.model.Setup(mesh)
setup.material("steel", E=E, nu=nu, rho=rho)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("end", nodes="tip", z=-P, total=True)
setup.damping(mass=0.0, stiffness=0.0)          # C = alpha M + beta K, given later
structure = setup.build()
print(sorted(structure.values))

# %%
# The references: the first mode and the static deflection
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The first mode gives :math:`\omega_1`, hence the damping coefficient :math:`\alpha = 2\zeta_1\omega_1` and the
# period :math:`T_1`; the static analysis gives the deflection about which the beam will oscillate. The modal
# participation of the first mode, :math:`(\mathbf a^{\mathsf T}\boldsymbol\varphi_1)\,q_s / w_s`, says how much
# of the static deflection that mode carries.
K, M = structure.stiffness(), structure.mass()
modal = dj.analysis.modal_analysis(K, M, 3)
f1 = float(modal.frequencies[0])
omega1, T1 = 2 * np.pi * f1, 1.0 / f1
zeta = 0.02
alpha = 2 * zeta * omega1                        # 1/s
damped = {"damping.mass": alpha}
static = dj.analysis.static_analysis(structure)
w_static = -float(np.asarray(static.displacement)[tip, 2].mean())
phi1 = modal.modes[:, 0]
q_static = float(phi1 @ structure.load()) / omega1**2
tip_phi1 = -float(np.asarray(structure.dofmap.expand(phi1))[tip, 2].mean())
share = tip_phi1 * q_static / w_static
print(f"f1 = {f1:.3f} Hz, T1 = {T1 * 1e3:.3f} ms, alpha = {alpha:.4f} 1/s")
print(f"static tip deflection {w_static * 1e3:.4f} mm, carried by mode 1: {share:.2%}")
assert 0.95 < share < 1.0                        # measured 97.1 %

# %%
# The damping of a component gives the same matrix
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``Setup.damping`` damps every cell. A component (a region of cells) takes the damping of its material,
# ``Setup.material(name, ..., damping_mass=, damping_stiffness=)``, on the cells where it is assigned, and the two
# add up cell by cell; two components of one steel damped otherwise are two materials. Here the one component is
# the whole beam, so its damping matrix is that of the structure, entry for entry:
# :meth:`~dyna_jax.model.Structure.damping` assembles :math:`\mathbf C` for both.
by_component = dj.model.Setup(mesh)
by_component.material("steel", E=E, nu=nu, rho=rho, damping_mass=alpha)
by_component.assign("steel", cells=np.arange(mesh.n_cells))
by_component.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
by_component.force("end", nodes="tip", z=-P, total=True)
component = by_component.build()
C_structure = structure.damping(damped)
C_component = component.damping()
difference = np.abs(np.asarray(C_structure.values - C_component.values)).max()
print("named values of the component form:",
      [k for k in component.values if "damp" in k])
print(f"largest difference of the two C: {difference}")
assert difference == 0.0                         # the same sums, bit for bit

# %%
# A suddenly applied load
# ^^^^^^^^^^^^^^^^^^^^^^^
# The path of a transient analysis holds the instants under the key ``"time"`` and, with a leading axis of
# instants, the named values that change in time: here the tip load, :math:`P` from the first instant on (from
# rest, a load present at :math:`t = 0` is a step). The steps fall on the instants. ``observe=`` evaluates
# functions of each instant inside the time loop, so that the fields of every node are not stored: the mean
# tip deflection, and the first modal coordinate :math:`q_1 = \boldsymbol\varphi_1^{\mathsf T}\mathbf M\mathbf u`
# and its rate (``r.displacement`` and ``r.velocity`` are [n_nodes, 3] at one instant).
M_phi1 = structure.dofmap.expand(M @ phi1)      # [n_nodes, 3]
observe = {"tip": lambda r: -r.displacement[tip, 2].mean(),
           "q1": lambda r: jnp.sum(M_phi1 * r.displacement),
           "v1": lambda r: jnp.sum(M_phi1 * r.velocity)}
n_instants = 121


def step_response(per_period, values=damped, settings=None):
    """The observed histories of the step load, ``per_period`` steps per period T1."""
    t = jnp.arange(n_instants) * (T1 / per_period)
    path = {"time": t, "end.z": jnp.full(t.shape, -P)}
    run = dj.analysis.transient_analysis(structure, values, path, settings=settings,
                                         observe=observe)
    return np.asarray(t), {k: np.asarray(v) for k, v in run.observed.items()}


start = time.perf_counter()
t, seen = step_response(80)
print(f"{n_instants} instants at T1/80 in {time.perf_counter() - start:.1f} s "
      "(compilation included)")
peak_factor = 1 + np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
q1_peak = (seen["q1"] / q_static).max()
tip_peak = seen["tip"].max() / w_static
print(f"closed form, one mode: peak / static = {peak_factor:.5f}")
print(f"modal coordinate q1:   peak / static = {q1_peak:.5f} "
      f"({q1_peak / peak_factor - 1:+.1e})")
print(f"tip deflection:        peak / static = {tip_peak:.5f} "
      f"({tip_peak / peak_factor - 1:+.2%})")
assert abs(q1_peak / peak_factor - 1) < 1e-3     # measured 3e-5 at 80 steps per period
assert abs(tip_peak / peak_factor - 1) < 0.04    # the other modes: measured -2.4 %

# %%
# The effect of the time step
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The same analysis with 10, 20 and 40 steps per period of the first mode. The number of instants is the same,
# only their spacing changes, so nothing is compiled again (the instants are data).
for per_period in (10, 20, 40):
    start = time.perf_counter()
    _, coarse = step_response(per_period)
    peak = (coarse["q1"] / q_static).max()
    print(f"T1/{per_period:<3d}: q1 peak / static = {peak:.5f} "
          f"({peak / peak_factor - 1:+.1e}), "
          f"{time.perf_counter() - start:.2f} s")
assert abs(peak / peak_factor - 1) < 1e-3       # 40 steps per period: measured 7e-5

# %%
# The numerical damping of the scheme
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Without physical damping, the amplitude of the first mode about its static value,
# :math:`a = \sqrt{(q_1 - q_s)^2 + (\dot q_1/\omega_1)^2}`, should stay constant. Its decay over the run measures
# the damping that the scheme adds, as an equivalent ratio :math:`\zeta_{\text{num}} = \ln(a_0/a_N)/(\omega_1
# t_N)`, for three values of :math:`\rho_\infty` and three time steps.
numerical = {}
for rho_inf in (1.0, 0.5, 0.0):
    settings = dj.analysis.transient_settings(rho_inf=rho_inf)
    for per_period in (10, 20, 40):
        t_run, free = step_response(per_period, values=None, settings=settings)
        amplitude = np.hypot(free["q1"] - q_static, free["v1"] / omega1) / abs(q_static)
        numerical[rho_inf, per_period] = np.log(amplitude[0] / amplitude[-1]) / (
            omega1 * t_run[-1])
    ratios = ", ".join(f"{numerical[rho_inf, n]:.1e}" for n in (10, 20, 40))
    print(f"rho_inf = {rho_inf}: zeta_num at T1/10, /20, /40 = {ratios}")
assert abs(numerical[1.0, 10]) < 1e-7             # the trapezoidal rule: none (1e-10)
assert numerical[0.5, 10] > 10 * numerical[0.5, 40] > 0
assert numerical[0.5, 40] < 1e-3                  # resolved: below 0.1 % (7e-5)

# %%
# A frequency response function
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# :func:`~dyna_jax.analysis.harmonic_analysis` solves the complex system at each frequency of its path (the key
# ``"frequency"``, in Hz). The force ``"end.z"`` becomes the amplitude of a force :math:`A\cos(\omega t + \phi)`
# (its phase :math:`\phi` is the named value ``"end.phase"``, zero here); it is set to 1 N so that the response
# is a receptance, in m/N. ``observe=`` reads the tip deflection, a complex amplitude.
frequencies = jnp.linspace(0.9 * f1, 1.1 * f1, 401)
harmonic_values = {"damping.mass": alpha, "end.z": -1.0}
read_tip = {"tip": lambda r: -r.displacement[tip, 2].mean()}
start = time.perf_counter()
response = dj.analysis.harmonic_analysis(structure, harmonic_values,
                                         {"frequency": frequencies}, observe=read_tip)
receptance = np.asarray(response.observed["tip"])          # complex, m/N
print(f"{frequencies.size} frequencies in {time.perf_counter() - start:.1f} s")

# %%
# :func:`~dyna_jax.analysis.harmonic_settings` chooses the method: ``method="modal"`` superposes ``modes``
# modes (computed inside the analysis) plus the static correction of the others, instead of solving the full
# system at each frequency.
on_modes = dj.analysis.harmonic_settings(method="modal", modes=6)
modal_response = dj.analysis.harmonic_analysis(structure, harmonic_values,
                                               {"frequency": frequencies},
                                               settings=on_modes, observe=read_tip)
gap = np.abs(np.asarray(modal_response.observed["tip"]) - receptance).max()
print(f"modal superposition (6 modes) against the direct solves: "
      f"{gap / np.abs(receptance).max():.1e}")
assert gap < 1e-6 * np.abs(receptance).max()

# %%
# Against one damped mode: the peak, the phase at :math:`f_1`, and the damping ratio read back from the
# half-power band of the computed curve.
w = 2 * np.pi * np.asarray(frequencies)
force_phi1 = float(phi1 @ structure.load({"end.z": -1.0}))
one_mode = tip_phi1 * force_phi1 / (omega1**2 - w**2 + 2j * zeta * omega1 * w)
peak_ratio = np.abs(receptance).max() / np.abs(one_mode).max()
at_f1 = np.abs(np.asarray(frequencies) - f1).argmin()
phase = np.degrees(np.angle(receptance[at_f1]))
above = np.flatnonzero(np.abs(receptance) >= np.abs(receptance).max() / np.sqrt(2))
bandwidth = float(frequencies[above[-1]] - frequencies[above[0]])
print(f"peak {np.abs(receptance).max():.4e} m/N, "
      f"one mode {np.abs(one_mode).max():.4e} m/N "
      f"({peak_ratio - 1:+.1e})")
print(f"phase at f1: {phase:.2f} degrees")
print(f"half-power band {bandwidth:.4f} Hz: zeta = {bandwidth / (2 * f1):.4f} "
      f"(declared {zeta})")
assert abs(peak_ratio - 1) < 1e-3                # the other modes: measured 3e-5
assert abs(phase + 90.0) < 0.5                   # measured -89.93 degrees
assert abs(bandwidth / (2 * f1) / zeta - 1) < 0.03   # the grid: steps of 5e-4 f1

# %%
# Results and visualization
# -------------------------
# The step response: the tip deflection and the first modal coordinate (each divided by its static value)
# against the closed form of one damped mode. The modal coordinate follows it; the tip deflection carries the
# faster ripple of the higher modes.
t_over = t / T1
wd = omega1 * np.sqrt(1 - zeta**2)
swing = np.cos(wd * t) + zeta / np.sqrt(1 - zeta**2) * np.sin(wd * t)
closed = 1 - np.exp(-zeta * omega1 * t) * swing
fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
ax.plot(t_over, closed, color="0.6", lw=3, label="one damped mode, closed form")
ax.plot(t_over, seen["q1"] / q_static, "k--", lw=1, label="modal coordinate q1 / q_s")
ax.plot(t_over, seen["tip"] / w_static, lw=1, label="tip deflection / static")
ax.set_xlabel("t / T1 (-)")
ax.set_ylabel("response / static response (-)")
ax.set_title(f"Step load, zeta1 = {zeta}, generalized-alpha at T1/80")
ax.legend(loc="lower right")
plt.show()

# %%
# The numerical damping of generalized-alpha against the number of steps per period, for three values of
# :math:`\rho_\infty` (none at :math:`\rho_\infty = 1`, below the bottom of the plot).
fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
steps = np.array([10, 20, 40])
for rho_inf, marker in ((0.5, "o"), (0.0, "s")):
    ax.loglog(steps, [numerical[rho_inf, n] for n in steps], marker + "-",
              label=f"rho_inf = {rho_inf}")
ax.axhline(zeta, color="0.5", ls="--", label="physical zeta1 of the damped runs")
ax.set_xticks(steps, [str(n) for n in steps])
ax.set_xticks([], minor=True)
ax.set_xlabel("steps per period of mode 1 (-)")
ax.set_ylabel("numerical damping ratio (-)")
ax.set_title("Numerical damping of generalized-alpha on mode 1")
ax.legend()
plt.show()

# %%
# The frequency response function at the tip: amplitude and phase, computed and from one damped mode.
f_over = np.asarray(frequencies) / f1
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5.0),
                                 layout="constrained")
top.semilogy(f_over, np.abs(one_mode), color="0.6", lw=3, label="one damped mode")
top.semilogy(f_over, np.abs(receptance), "k--", lw=1, label="DynaJAX, direct")
top.axhline(np.abs(receptance).max() / np.sqrt(2), color="C1", lw=1, label="half power")
top.set_ylabel("|tip receptance| (m/N)")
top.set_title("Frequency response near the first resonance")
top.legend()
bottom.plot(f_over, np.degrees(np.angle(one_mode)), color="0.6", lw=3)
bottom.plot(f_over, np.degrees(np.angle(receptance)), "k--", lw=1)
bottom.set_xlabel("f / f1 (-)")
bottom.set_ylabel("phase (degrees)")
plt.show()

# %%
# Physical interpretation
# -----------------------
# * **Overshoot.** A load applied suddenly gives the beam momentum on its way to the static shape: undamped, it
#   would swing to twice the static deflection; with 2 % of damping the first peak is :math:`1 +
#   e^{-\zeta\pi/\sqrt{1-\zeta^2}}` times it. A structure designed for the static load sees almost twice that
#   load at the first swing.
# * **One mode explains most of it.** The first mode carries 97 % of the static tip deflection, so the closed form
#   of one oscillator predicts the peak of the full model within a few per cent; the modal coordinate itself obeys
#   it to the accuracy of the time integration.
# * **Numerical damping is a filter.** With 40 steps per period the first mode loses almost nothing to the
#   scheme, while the higher modes, which the time step does not resolve, are damped strongly. That is what
#   :math:`\rho_\infty < 1` is for: it removes the spurious high-frequency noise that a coarse mesh and a sudden
#   load excite. With 10 steps per period it is no longer negligible on mode 1 itself.
# * **Resonance.** At :math:`f_1` the stiffness and the inertia cancel and only the damping limits the response:
#   the peak is :math:`1/(2\zeta_1)` = 25 times the quasi-static response of the mode, the displacement lags the
#   force by a quarter of a period, and the half-power band gives the damping back.

# %%
# Common mistakes
# ---------------
# * **Too large a time step.** The scheme is stable at any step, so nothing fails: the response is simply too
#   damped and its period too long. Take at least 20 to 40 steps per period of the highest mode of interest.
# * **Mistaking numerical damping for physical damping.** At :math:`\rho_\infty < 1` part of the decay comes from
#   the scheme. Check with :math:`\rho_\infty = 1`, or with a smaller step, before identifying a damping ratio.
# * **A Rayleigh damping for every mode.** :math:`\zeta(\omega) = \alpha/(2\omega) + \beta\omega/2`: a
#   mass-proportional damping fitted on mode 1 damps the second bending mode in :math:`z`, six times higher in
#   frequency, six times less; a stiffness-proportional one damps the high modes more. Fit :math:`\alpha` and
#   :math:`\beta` on the two modes that bound the band of interest.
# * **Values of K, M or C on the path.** The path of a transient analysis holds loads and imposed displacements;
#   the damping, the moduli and the density go in ``values`` (they are the same at every instant).
# * **A harmonic analysis without damping at a resonance.** :math:`\mathbf K - \omega_1^2\mathbf M` is singular:
#   declare a damping, or keep the frequencies off the natural ones.

# %%
# Exercises
# ---------
# 1. Replace the step by a ramp over one period, ``jnp.minimum(t / T1, 1.0)`` times the load, and compare the
#    overshoot. Over how many periods must the load rise for the response to be quasi-static?
# 2. Fit :math:`\alpha` and :math:`\beta` so that the first two bending modes in :math:`z` both have 2 %, and
#    check the half-power bandwidth of each in a frequency sweep.
# 3. Run the step load with ``transient_settings(scheme="central-difference")`` on a hex8 version of the beam
#    (explicit integration needs linear cells): how many steps does it take, and why?
# 4. Use ``inputs=("end",)`` of :func:`~dyna_jax.analysis.harmonic_analysis` and read the mobility
#    (``velocity``) and the accelerance (``acceleration``) at the tip.

# %%
# Related API and theory
# ----------------------
# * API: :func:`~dyna_jax.analysis.transient_analysis`, :func:`~dyna_jax.analysis.transient_settings`,
#   :class:`~dyna_jax.analysis.TransientResult`, :func:`~dyna_jax.analysis.harmonic_analysis`,
#   :func:`~dyna_jax.analysis.harmonic_settings`, :class:`~dyna_jax.analysis.HarmonicResult`,
#   :class:`~dyna_jax.model.Setup` (``damping``, ``assign``), :meth:`~dyna_jax.model.Structure.damping`.
# * User guide: :doc:`/user_guide/dynamics`. Theory: :doc:`/theory/time_integration`,
#   :doc:`/theory/frequency_response`.
# * Next chapter: :doc:`/learn/plot_10_automatic_differentiation`, the derivatives of all these analyses.

# %%
# References
# ----------
# Generalized-alpha: :footcite:`chung1993`; Newmark's family: :footcite:`newmark1959`; damping and modal
# superposition: :footcite:`rayleigh1877`, :footcite:`geradin2015`; time integration in finite elements:
# :footcite:`hughes2000`.
#
# .. footbibliography::
