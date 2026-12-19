"""
Your first gradient
===================

.. example-meta::
   :level: beginner
   :domain: Linear elasticity, Sensitivity analysis
   :features: jax.grad, jax.vmap, jax.jit
   :runtime: about 35 s

The tip deflection of an aluminium plate, differentiated with ``jax.grad`` with respect to four named values
at once; each derivative read as a scaling law and checked by central finite differences, whose step is chosen
here; a sweep of a value with ``jax.vmap``; and the cost of ``jax.jit``, its first call against the next ones.
"""

# %%
# The model
# ---------
# A plate of aluminium, 1 m long, 0.1 m high and 20 mm thick, clamped at one end and loaded at the other by a
# downward force :math:`P` of 500 N: a cantilever in **plane stress**, meshed with quad8 cells. The steps of
# such a model are those of :doc:`plot_02_first_problem`. The plate thickness is a named value too,
# ``"plate.thickness"``: it can be differentiated like a modulus.
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

L, H, T = 1.0, 0.1, 0.02             # length, height, thickness (m)
E, nu, P = 70e9, 0.33, 500.0         # Pa, -, N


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


mesh = rectangle(20, 2, L, H).with_degree(2)
root = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
tip = mesh.nodes_where(lambda x, y, z: np.isclose(x, L))
mesh = mesh.with_sets(node_sets={"root": root, "tip": tip})

setup = dj.model.Setup(mesh)
setup.material("alu", E=E, nu=nu)
setup.elements("plate", formulation="plane_stress", thickness=T)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0)
setup.force("load", nodes="tip", y=-P, total=True)
structure = setup.build()
print(sorted(structure.values))

# %%
# A quantity of interest
# ----------------------
# A gradient is taken of a **function that returns a number**. Here: the mean downward displacement of the tip
# nodes, as a function of a dict of named values. The structure is an argument of the function, not a variable
# it captures: :func:`jax.jit` then compiles one program for any structure of the same shapes (a captured
# structure would be baked into the program as constants). The deflection is compared with Timoshenko's beam,
# :math:`\delta = PL^3/(3EI) + PL/(\kappa G A)`, :math:`\kappa = 5/6`.


def deflection(structure, values):
    result = dj.analysis.static_analysis(structure, values)
    return -result.displacement[tip, 1].mean()


theta = {"alu.E": E, "alu.nu": nu, "plate.thickness": T, "load.y": -P}
delta = float(deflection(structure, theta))
I, A, G = T * H**3 / 12, T * H, E / (2 * (1 + nu))
shear = P * L / (5 / 6 * G * A)                      # the shear part of the beam
timoshenko = P * L**3 / (3 * E * I) + shear
print(f"tip deflection {delta * 1e3:.4f} mm, Timoshenko {timoshenko * 1e3:.4f} mm "
      f"({delta / timoshenko - 1:+.2%})")
assert abs(delta / timoshenko - 1) < 0.01            # measured -0.40 %

# %%
# Four derivatives in one call
# ----------------------------
# ``jax.grad(f, argnums=1)`` differentiates with respect to the second argument, the dict: it returns a dict of
# the same keys, one derivative per named value. JAX computes them all in **one** extra linear solve (the
# adjoint), whatever their number; finite differences would need two analyses per value.
gradient = jax.grad(deflection, argnums=1)(structure, theta)
for key, value in gradient.items():
    print(f"d(delta)/d({key:15s}) = {float(value): .6e}")

# %%
# What each derivative says
# -------------------------
# The plate is linear and its stiffness is proportional to :math:`E` and to the thickness :math:`t` (plane
# stress), so :math:`\delta \propto P/(E\,t)`. Three derivatives follow without any computation, and they are
# exact up to round-off:
#
# .. math::
#
#    \frac{\partial\delta}{\partial E} = -\frac{\delta}{E}, \qquad
#    \frac{\partial\delta}{\partial t} = -\frac{\delta}{t}, \qquad
#    \frac{\partial\delta}{\partial F_y} = -\frac{\delta}{P}.
#
# The last one is negative because the named value ``"load.y"`` is the force along :math:`+y`: :math:`-P`.
# Making it larger (less negative) lifts the tip. A relative form reads better than a raw one:
# :math:`(\theta/\delta)\,\partial\delta/\partial\theta` is the percent change of :math:`\delta` for one percent
# change of :math:`\theta`, here -1 for :math:`E` and :math:`t`, +1 for the load.
for key, law in (("alu.E", -delta / E), ("plate.thickness", -delta / T),
                 ("load.y", -delta / P)):
    print(f"{key:15s} AD {float(gradient[key]): .10e}   scaling law {law: .10e}")
    assert abs(float(gradient[key]) / law - 1) < 1e-9      # exact up to round-off
for key, value in theta.items():
    elasticity = float(gradient[key]) * value / delta
    print(f"elasticity of delta in {key:15s}: {elasticity:+.4f}")

# %%
# The derivative in Poisson's ratio has no such law. Beam theory makes :math:`\nu` enter only the shear term,
# through :math:`G = E / (2(1+\nu))`, so it predicts :math:`\partial\delta/\partial\nu = \delta_s / (1+\nu)
# > 0`, :math:`\delta_s` the shear part. The model says the opposite sign: the clamp holds both components of
# every node of the root, so it also stops the lateral (Poisson) contraction of the root fibres, and that
# constraint stiffens the plate more as :math:`\nu` grows. A root free to contract (held along :math:`x`, and
# along :math:`y` at its middle node only) gives the sign of beam theory back: **a derivative questions the
# model**, here its boundary condition.
print(f"clamped root:      d(delta)/d(nu) = {float(gradient['alu.nu']): .4e} m")
middle = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0) & np.isclose(y, H / 2))
sliding = dj.model.Setup(mesh.with_sets(node_sets={"middle": middle}))
sliding.material("alu", E=E, nu=nu)
sliding.elements("plate", formulation="plane_stress", thickness=T)
sliding.displacement("clamp", nodes="root", x=0.0)
sliding.displacement("pin", nodes="middle", y=0.0)
sliding.force("load", nodes="tip", y=-P, total=True)
free_root = sliding.build()
d_free = float(jax.grad(deflection, argnums=1)(free_root, {"alu.nu": nu})["alu.nu"])
print(f"free root:         d(delta)/d(nu) = {d_free: .4e} m, "
      f"beam theory {shear / (1 + nu): .4e} m "
      f"({d_free / (shear / (1 + nu)):.2f} times)")
assert float(gradient["alu.nu"]) < 0 < d_free
assert 1.0 < d_free / (shear / (1 + nu)) < 1.5       # measured 1.24

# %%
# Checking a gradient by finite differences
# -----------------------------------------
# The central difference :math:`(\delta(\theta + h) - \delta(\theta - h)) / 2h` approximates a derivative with
# two errors: the **truncation** error, of order :math:`h^2`, and the **round-off** error, of order
# :math:`\epsilon/h`, :math:`\epsilon` the relative accuracy of each analysis (the solver tolerance, far above
# the machine precision). A large step is spoiled by the first, a small one by the second; between them lies the
# useful range. The script measures it for each value, with relative steps :math:`h/|\theta|` from
# :math:`10^{-1}` to :math:`10^{-8}`: sixteen analyses per value.
steps = 10.0 ** -np.arange(1, 9)
gap = {key: [] for key in theta}
for key, value in theta.items():
    for step in steps:
        h = step * abs(value)
        up = dict(theta, **{key: value + h})
        down = dict(theta, **{key: value - h})
        fd = (deflection(structure, up) - deflection(structure, down)) / (2 * h)
        gap[key].append(abs(float(fd / gradient[key]) - 1))
fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
for key, values in gap.items():
    ax.loglog(steps, np.maximum(values, 1e-16), "o-", label=key)
ax.set_xlabel("relative step $h / |\\theta|$")
ax.set_ylabel("|FD / AD - 1|")
ax.set_title("Central differences against jax.grad")
ax.invert_xaxis()
ax.legend()
plt.show()
print("relative step " + " ".join(f"{step:8.0e}" for step in steps))
for key, values in gap.items():
    print(f"{key:15s}" + " ".join(f"{value:8.1e}" for value in values))

# %%
# Three behaviours show in the table:
#
# * For :math:`E` and the thickness the error falls as :math:`h^2` from the largest steps (100 times per decade
#   of step), reaches its floor near :math:`10^{-4}`, then grows again as round-off takes over.
# * The deflection is **linear** in the load: a central difference has no truncation error there, and its error
#   is round-off alone, growing as the step shrinks.
# * :math:`\nu` has the highest floor: the deflection barely depends on it (the elasticity printed above is
#   -0.006), so the difference of two nearly equal deflections keeps fewer significant digits.
#
# A relative step of :math:`10^{-4}` agrees with the automatic derivative to better than :math:`10^{-4}` for all
# four values; that agreement is the accuracy of the finite differences, not of ``jax.grad``, which has no step
# to choose.
assert 50 < gap["alu.E"][0] / gap["alu.E"][1] < 200       # h^2: measured 100
assert gap["load.y"][0] < 1e-9                       # linear: measured 2e-11 at h = 0.1
at_1e4 = {key: values[3] for key, values in gap.items()}         # steps[3] = 1e-4
print("at a relative step of 1e-4:",
      {key: f"{value:.1e}" for key, value in at_1e4.items()})
assert max(at_1e4.values()) < 1e-4                  # measured at most 1.4e-5 (nu)

# %%
# A sweep with jax.vmap
# ---------------------
# ``jax.vmap`` turns a function of one value into a function of a batch of values, evaluated together: one
# program, no Python loop. Mapping ``jax.value_and_grad`` gives the value and the derivative at every point of
# the sweep in one call. Here Poisson's ratio goes from 0 to 0.49; the straight lines are the tangents that the
# derivatives give at three of the points.


def deflection_of_nu(value):
    return deflection(structure, {"alu.nu": value})


ratios = jnp.linspace(0.0, 0.49, 8)
sweep, slopes = jax.vmap(jax.value_and_grad(deflection_of_nu))(ratios)
fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
ax.plot(ratios, sweep * 1e3, "o-", color="#0d5c7a", label="deflection (jax.vmap)")
for k in (1, 4, 7):
    span = jnp.array([-0.06, 0.06])
    ax.plot(ratios[k] + span, (sweep[k] + slopes[k] * span) * 1e3, color="#c2410c",
            lw=2, label="tangent (jax.grad)" if k == 1 else None)
ax.set_xlabel("Poisson's ratio ν (-)")
ax.set_ylabel("tip deflection (mm)")
ax.set_title("Deflection of the clamped plate against ν")
ax.legend()
plt.show()
print(f"deflection from nu = 0 to 0.49: {float(sweep[0]) * 1e3:.5f} to "
      f"{float(sweep[-1]) * 1e3:.5f} mm")
print(f"slope at nu = 0: {float(slopes[0]):.3e} m, "
      f"at nu = 0.49: {float(slopes[-1]):.3e} m")
assert slopes[0] > 0 > slopes[-1]
one = deflection_of_nu(float(ratios[3]))                      # the same point, alone
print(f"vmap against one call: {abs(float(sweep[3]) / float(one) - 1):.1e}")
assert abs(float(sweep[3]) / float(one) - 1) < 1e-9   # measured 7e-12: tol of the solve

# %%
# The curve has a maximum: at :math:`\nu = 0` the slope is positive (the shear term of beam theory wins), at
# 0.49 negative (the clamp wins). A batch and a call of one value agree to the tolerance of the solve
# (``tol=1e-10`` of :func:`~dyna_jax.analysis.static_analysis`), not to round-off: the two programs iterate
# separately.

# %%
# The cost of jax.jit
# -------------------
# :func:`jax.jit` traces a function once per shape of its arguments and compiles it; the next calls with new
# values (same shapes) run the compiled program. The first call pays the compilation. The times below are
# measured on the machine that built this page, at each build; they say nothing of another machine.
fast_deflection = jax.jit(deflection)
fast_gradient = jax.jit(jax.grad(deflection, argnums=1))
for name, function in (("deflection", fast_deflection), ("gradient", fast_gradient)):
    times = []
    for k in range(4):
        values = dict(theta, **{"alu.E": E * (1 + 0.01 * k)})    # a new value
        start = time.perf_counter()
        jax.block_until_ready(function(structure, values))
        times.append(time.perf_counter() - start)
    print(f"{name:10s}: first call {times[0]:.3f} s, next calls "
          f"{min(times[1:]) * 1e3:.1f} ms ({times[0] / min(times[1:]):.0f} times less)")
    assert min(times[1:]) < times[0]

# %%
# ``jax.block_until_ready`` waits for the result: JAX returns before the computation ends, and a timing without
# it measures the launch only. A new **value** compiles nothing again; a new **shape** (another mesh, a field
# where a number was) compiles again.
#
# What to remember
# ----------------
# * Write the quantity of interest as a function of a dict of named values; ``jax.grad(f, argnums=1)`` gives
#   all the derivatives in one adjoint solve.
# * Read derivatives against what you know (scaling laws, signs); a surprise points at the model.
# * Check a gradient once by central differences with a relative step near :math:`10^{-4}`; expect agreement to
#   the accuracy of the finite differences, not to round-off.
# * ``jax.vmap`` sweeps values without a loop; ``jax.jit`` pays once per shape.
#
# :doc:`/getting_started/why_differentiable` says why the derivatives matter, and
# :doc:`/learn/index` builds up to them step by step.
