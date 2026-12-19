"""
Gradient checks: every analysis against finite differences
==========================================================

.. example-meta::
   :level: intermediate
   :domain: Verification, Sensitivity analysis
   :features: jax.grad
   :runtime: about 40 s

The derivatives that ``jax.grad`` computes through the static, modal, transient, harmonic and contact analyses,
checked against central finite differences and against the identities that a homogeneous response obeys. A study
of the finite difference step shows why a gradient check needs one: its error is the sum of a truncation error
that falls with the step and a round-off error that grows as the step falls.
"""

# %%
# The model and the check
# -----------------------
# A steel cantilever of 8 hex20 cells, its section rectangular (0.1 m by 0.15 m): with a square section its two
# first bending modes have one frequency, and the derivative of a mode of a repeated eigenvalue is undefined.
# Each quantity :math:`J(\theta)` is a JAX function of the named values; its gradient (reverse mode, one adjoint
# per output) is compared with the central difference
#
# .. math::
#
#    D_s J = \frac{J(\theta + s\,|\theta|) - J(\theta - s\,|\theta|)}{2 s |\theta|},
#
# with a relative step :math:`s` chosen per analysis, and the gap :math:`|{\rm AD} - D_s J| / |{\rm AD}|`
# asserted below a tolerance written in the table: :math:`10^{-5}`, the accuracy that a central difference
# reaches on these analyses (the contact, whose force is nearly linear in its values, at :math:`10^{-6}`). Every
# function takes the structure as an argument and is
# compiled once by ``jax.jit``: the finite differences then cost one analysis each.
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

start_time = time.perf_counter()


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


mesh = box_mesh(8, 1, 1, 1.0, 0.1, 0.15).with_degree(2)
root = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
tip = mesh.nodes_where(lambda x, y, z: np.isclose(x, 1.0))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})
setup = dj.model.Setup(mesh)
setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
setup.damping(mass=5.0)                     # Rayleigh: C = alpha M, alpha in 1/s
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
setup.force("load", nodes="tip", z=-1e3, total=True)  # 1 kN shared by the tip nodes
structure = setup.build()
theta = {"steel.E": 210e9, "steel.nu": 0.3, "steel.rho": 7850.0,
         "damping.mass": 5.0, "load.z": -1e3}
print(structure.dofmap.n_free, "free dofs; named values:", sorted(structure.values))
rows = []


def check(analysis, quantity, function, names, step, tolerance, model=structure,
          values=theta):
    """Gradient of function(model, values) against central differences."""
    value = float(function(model, values))
    gradient = jax.grad(function, argnums=1)(model, values)
    for name in names:
        h = step * abs(values[name])
        up = function(model, dict(values, **{name: values[name] + h}))
        down = function(model, dict(values, **{name: values[name] - h}))
        fd, ad = float((up - down) / (2 * h)), float(gradient[name])
        gap = abs(ad - fd) / abs(ad)
        rows.append((analysis, quantity, name, ad, fd, gap, tolerance))
        assert gap < tolerance, (analysis, name, gap)
    return value, gradient


# %%
# Statics
# -------
# The tip deflection. It is proportional to :math:`P/E`, so that :math:`E\,\partial w/\partial E = -w` and
# :math:`P\,\partial w/\partial P = w` exactly: these identities check the gradient without any step.
@jax.jit
def deflection(structure, values):
    result = dj.analysis.static_analysis(structure, values, tol=1e-12)
    return -result.displacement[tip, 2].mean()


w, dw = check("static", "tip deflection", deflection,
              ["steel.E", "steel.nu", "load.z"], 1e-4, 1e-5)
identity_E = abs(float(dw["steel.E"]) * 210e9 / -w - 1)
identity_P = abs(float(dw["load.z"]) * -1e3 / w - 1)
print(f"w = {w:.6e} m; E dw/dE = -w to {identity_E:.1e}, "
      f"P dw/dP = w to {identity_P:.1e}")
assert identity_E < 1e-9 and identity_P < 1e-9

# %%
# Modes
# -----
# The first two frequencies, and the share of a tip node in the first mode, :math:`\phi_{tip,y}^2 / \|\phi\|^2`
# (the first mode bends in y, the thin direction; the share is free of the sign and the normalization of the
# mode, which a finite difference would otherwise see). The
# frequencies scale as :math:`\sqrt{E/\rho}`: :math:`E\,\partial f/\partial E = f/2` and
# :math:`\rho\,\partial f/\partial \rho = -f/2`.
corner = int(tip[0])


def modes(structure, values):
    K, M = structure.stiffness(values), structure.mass(values)
    return dj.analysis.modal_analysis(K, M, 3)


@jax.jit
def frequency_1(structure, values):
    return modes(structure, values).frequencies[0]


@jax.jit
def frequency_2(structure, values):
    return modes(structure, values).frequencies[1]


@jax.jit
def tip_share(structure, values):
    phi = structure.dofmap.expand(modes(structure, values).modes[:, 0])
    return phi[corner, 1] ** 2 / jnp.sum(phi**2)


f1, df1 = check("modal", "f1", frequency_1, ["steel.E", "steel.rho", "steel.nu"],
                1e-4, 1e-5)
f2, _ = check("modal", "f2", frequency_2, ["steel.nu"], 1e-4, 1e-5)
check("modal", "tip share of mode 1", tip_share, ["steel.nu"], 1e-4, 1e-5)
identity_f = max(abs(float(df1["steel.E"]) * 210e9 / (f1 / 2) - 1),
                 abs(float(df1["steel.rho"]) * 7850.0 / (-f1 / 2) - 1))
print(f"f1 = {f1:.3f} Hz, f2 = {f2:.3f} Hz; E df/dE = f/2 and rho df/drho = -f/2 "
      f"to {identity_f:.1e}")
assert identity_f < 1e-9

# %%
# Transient
# ---------
# The root mean square of the tip deflection over 10 ms after the load is applied suddenly, by generalized-alpha
# (100 steps), differentiated through every step in the modulus, the density, the mass damping and the load.
# The response is linear in the load: :math:`P\,\partial J/\partial P = J`.
instants = np.linspace(0.0, 0.01, 101)
observe = {"tip": lambda r: -r.displacement[tip, 2].mean()}


@jax.jit
def rms(structure, values):
    result = dj.analysis.transient_analysis(structure, values, {"time": instants},
                                            observe=observe)
    return jnp.sqrt(jnp.mean(result.observed["tip"] ** 2))


J, dJ = check("transient", "rms of the tip", rms,
              ["steel.E", "steel.rho", "damping.mass", "load.z"], 1e-5, 1e-5)
identity_J = abs(float(dJ["load.z"]) * -1e3 / J - 1)
print(f"rms = {J:.6e} m; P dJ/dP = J to {identity_J:.1e}")
assert identity_J < 1e-9

# %%
# Harmonic response
# -----------------
# The amplitude of the tip at a frequency between the first two modes, differentiated in the modulus, the
# frequency itself (a value of the path) and the damping. Off resonance the damping changes the amplitude only at
# second order: the difference of two nearly equal amplitudes loses its digits, and its step must be larger
# (:math:`10^{-3}`, against :math:`10^{-5}` for the others).
between = 0.5 * (f1 + f2)


@jax.jit
def amplitude(structure, values):
    frequency = values["frequency"]
    others = {k: v for k, v in values.items() if k != "frequency"}
    result = dj.analysis.harmonic_analysis(structure, others,
                                           {"frequency": jnp.reshape(frequency, (1,))})
    return jnp.abs(result.displacement[0, tip, 2].mean())


check("harmonic", f"|u_tip| at {between:.0f} Hz", amplitude, ["steel.E", "frequency"],
      1e-5, 1e-5, values=dict(theta, frequency=between))
check("harmonic", f"|u_tip| at {between:.0f} Hz", amplitude, ["damping.mass"],
      1e-3, 1e-5, values=dict(theta, frequency=between))

# %%
# Contact
# -------
# A block of 2 x 2 x 2 hex8 cells pressed 1 mm onto a rigid plane through its top (penalty contact). The normal
# force is homogeneous of degree one in the modulus at a fixed imposed displacement: :math:`E\,\partial P/\partial E
# = P`. The derivative is that of the set of closed pairs of the solution: the finite difference keeps that set.
cube = box_mesh(2, 2, 2, 1.0, 1.0, 1.0)
cube = cube.with_sets(node_sets={
    "bottom": cube.nodes_where(lambda x, y, z: z == 0.0),
    "top": cube.nodes_where(lambda x, y, z: z == 1.0)})
press = dj.model.Setup(cube)
press.material("rubber", E=1e6, nu=0.3)
press.displacement("press", nodes="top", x=0.0, y=0.0, z=-1e-3)
press.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
press.contact("touch", slave="bottom", master="floor", penalty=100.0)
block = press.build()


@jax.jit
def normal_force(structure, values):
    result = dj.analysis.static_analysis(structure, values, tol=1e-12)
    return result.contact["touch"].normal.sum()


P, dP = check("contact", "normal force", normal_force,
              ["rubber.E", "rubber.nu", "press.z", "touch.penalty"], 1e-5, 1e-6,
              model=block, values={"rubber.E": 1e6, "rubber.nu": 0.3, "press.z": -1e-3,
                                   "touch.penalty": 100.0})
identity_P = abs(float(dP["rubber.E"]) * 1e6 / P - 1)
print(f"P = {P:.4f} N; E dP/dE = P to {identity_P:.1e}")
assert identity_P < 1e-9

# %%
# The table of the checks
# -----------------------
print(f"{'analysis':9s} {'quantity':22s} {'value':13s} {'AD':>12s} {'FD':>12s} "
      f"{'gap':>8s} {'tol':>6s}")
for analysis, quantity, name, ad, fd, gap, tolerance in rows:
    print(f"{analysis:9s} {quantity:22s} {name:13s} {ad:12.4e} {fd:12.4e} "
          f"{gap:8.1e} {tolerance:6.0e}")

# %%
# The step of a finite difference
# -------------------------------
# The derivative of the deflection in Poisson's ratio has no closed form: only a finite difference checks it.
# Its error against the gradient, for relative steps from :math:`10^{-1}` to :math:`10^{-11}`: it falls as
# :math:`s^2` (the truncation of the central difference) until the round-off of the two analyses, of relative
# size :math:`\epsilon`, divided by the step, takes over, :math:`\epsilon / s`. The best step is near
# :math:`\epsilon^{1/3}`; the gradient by automatic differentiation has no step at all
# :footcite:`griewank2008`.
exact = float(dw["steel.nu"])
steps = np.logspace(-1, -11, 21)
gaps = []
for s in steps:
    h = s * 0.3
    up = deflection(structure, dict(theta, **{"steel.nu": 0.3 + h}))
    down = deflection(structure, dict(theta, **{"steel.nu": 0.3 - h}))
    gaps.append(abs(float((up - down) / (2 * h)) / exact - 1))
gaps = np.array(gaps)
best = steps[np.argmin(gaps)]
print(f"smallest gap {gaps.min():.1e} at the relative step {best:.0e}; "
      f"{gaps[0]:.1e} at 1e-1, {gaps[-1]:.1e} at 1e-11")
assert gaps.min() < 1e-6 and gaps[0] > 1e-4 and gaps[-1] > 100 * gaps.min()

fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
ax.loglog(steps, gaps, "o-", color="#0d5c7a",
          label="central difference against jax.grad")
ax.loglog(steps[:8], gaps[0] * (steps[:8] / steps[0]) ** 2, ":", color="0.5",
          label="slope 2 (truncation)")
ax.loglog(steps[-8:], gaps[-1] * steps[-1] / steps[-8:], "--", color="0.5",
          label="slope -1 (round-off)")
ax.set_xlabel("relative step s (-)")
ax.set_ylabel("relative gap to the gradient (-)")
ax.set_title("d(deflection)/d(nu): finite differences against the gradient")
ax.legend(fontsize=8)
plt.show()
print(f"run time of this script: {time.perf_counter() - start_time:.0f} s")

# %%
# What this shows
# ---------------
# Every gradient agrees with its finite difference to the accuracy that the difference itself allows (the gaps
# of the table, each below its tolerance) and with the exact identities to round-off. The tests of the
# repository make the same checks on every analysis and option, each with its tolerance and its measured figure
# in its docstring; :doc:`/verification/gradients` lists them by analysis, with the limits (repeated
# eigenvalues, contact status changes, the convergence tolerance of the augmented Lagrangian).
#
# .. footbibliography::
