"""
Automatic differentiation: JAX for the mechanician
==================================================

.. example-meta::
   :level: intermediate
   :domain: Sensitivity analysis
   :features: jax.grad, jax.jvp, jax.vjp, jax.vmap, jax.jit
   :runtime: about 20 s

JAX from zero, on the objects of structural mechanics: the transformations ``jax.grad``, ``jax.jvp``,
``jax.vjp``, ``jax.vmap`` and ``jax.jit`` on small functions; the stress and the tangent of a material as
derivatives of its energy; the derivative of a displacement through the linear solve :math:`\\mathbf K(E)\\mathbf u =
\\mathbf f` with :func:`~dyna_jax.linalg.factorize`; the cost of the forward and the reverse modes; finite
differences and their step; the time of compilation.
"""

# %%
# Learning objectives
# -------------------
# After this chapter you can
#
# * differentiate a Python function written with ``jax.numpy`` with ``jax.grad``, ``jax.jvp`` and ``jax.vjp``,
#   batch it with ``jax.vmap`` and compile it with ``jax.jit``;
# * obtain a stress and a tangent stiffness as the first and second derivatives of an energy density;
# * differentiate a finite element solution through its linear solve, and explain the forward (tangent) and the
#   reverse (adjoint) formulas;
# * choose between the two modes from the number of inputs and outputs;
# * check a derivative by finite differences, and choose their step.

# %%
# Prerequisites
# -------------
# The assembly of :math:`\mathbf K` and :math:`\mathbf f` (:doc:`/learn/plot_06_assembly`), materials as energies
# (:doc:`/learn/plot_04_materials_as_energies`), the static analysis of :doc:`/learn/plot_07_static_analysis`, and
# the calculus of several variables (gradients, Jacobians, the chain rule). No previous knowledge of JAX is
# assumed. The quickstart :doc:`/getting_started/first_steps/plot_01_quickstart` showed one gradient; this chapter
# explains what happened.

# %%
# Physical problem
# ----------------
# The tip deflection :math:`J` of a cantilever depends on the Young's modulus :math:`E` of its steel, or on a
# modulus per cell when the material is not uniform. An engineer wants :math:`\mathrm dJ/\mathrm dE`: how much the
# deflection changes per pascal, which cells matter, which modulus a measured deflection implies. The derivative
# of the whole finite element computation is what this chapter obtains, exactly and cheaply.

# %%
# Mathematical formulation
# ------------------------
# A computation is a composition of elementary operations, :math:`J = g_k \circ \dots \circ g_1(\boldsymbol
# \theta)`, and its derivative is the product of their Jacobians (the chain rule). Automatic differentiation
# evaluates that product without forming it :footcite:`griewank2008`:
#
# * **forward mode** (``jax.jvp``): a tangent :math:`\dot{\boldsymbol\theta}` is pushed through the operations
#   with the values, :math:`\dot J = \mathbf J_k \cdots \mathbf J_1\,\dot{\boldsymbol\theta}`: one pass per input
#   direction;
# * **reverse mode** (``jax.vjp``, ``jax.grad``): a cotangent :math:`\bar J` is pulled back from the output,
#   :math:`\bar{\boldsymbol\theta}^{\mathsf T} = \bar J\,\mathbf J_k \cdots \mathbf J_1`: one pass per output,
#   whatever the number of inputs.
#
# For a linear solve :math:`\mathbf K(\boldsymbol\theta)\,\mathbf u = \mathbf f(\boldsymbol\theta)` and an output
# :math:`J = \mathbf a^{\mathsf T}\mathbf u`, differentiating the equation gives the two forms:
#
# .. math::
#
#    \text{forward:}\quad \mathbf K\,\frac{\partial\mathbf u}{\partial\theta_i} =
#    \frac{\partial\mathbf f}{\partial\theta_i} - \frac{\partial\mathbf K}{\partial\theta_i}\,\mathbf u,
#    \qquad
#    \text{reverse:}\quad \mathbf K^{\mathsf T}\boldsymbol\lambda = \mathbf a, \quad
#    \frac{\mathrm dJ}{\mathrm d\theta_i} = \boldsymbol\lambda^{\mathsf T}\left(\frac{\partial\mathbf f}
#    {\partial\theta_i} - \frac{\partial\mathbf K}{\partial\theta_i}\,\mathbf u\right).
#
# The forward form solves one system per parameter, the reverse (adjoint) form one system per output. Both reuse
# the factorization of :math:`\mathbf K`. :func:`~dyna_jax.linalg.factorize` factorizes the values of the matrix
# without their derivatives, and its ``solve`` declares the linear equation to JAX
# (``jax.lax.custom_linear_solve``): JAX then derives exactly these formulas, with the product
# :math:`\mathbf K\mathbf x` written in JAX for :math:`\partial\mathbf K/\partial\theta_i\,\mathbf u`, and the
# stored factors for the solves. Nothing is differentiated through the factorization itself.
#
# **Finite differences** approximate the same derivative by :math:`(J(\theta + h) - J(\theta - h))/(2h)`, with a
# truncation error in :math:`h^2` and a round-off error in :math:`\epsilon/h`, :math:`\epsilon` the noise of
# :math:`J` :footcite:`nocedal2006`.

# %%
# Model description
# -----------------
# * Sections 1 and 2: plain functions and the isotropic energy density of steel (:math:`E = 210` GPa,
#   :math:`\nu = 0.3`).
# * Sections 3 to 6: the cantilever of chapter 8, :math:`1 \times 0.05 \times 0.025` m, clamped, 1 kN at the tip,
#   20 x 2 x 1 hex20 cells (then 40 x 2 x 2 for the cost); output: the mean tip deflection.

# %%
# Step-by-step implementation
# ---------------------------
#
# 1. The transformations on a small function
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# A JAX function is a Python function of arrays written with ``jax.numpy``. ``jax.grad`` returns the function
# that computes its derivative. Importing DynaJAX switches JAX to double precision (float64), which structural
# matrices need (a stiffness near 1e11 beside a mass near 1e3).
import time
import timeit

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

print("default float type:", jnp.zeros(1).dtype)


def f(x):
    return x**2 * jnp.sin(x)


x0 = 1.3
exact = 2 * x0 * np.sin(x0) + x0**2 * np.cos(x0)
print(f"f'({x0}) = {jax.grad(f)(x0):.15f}, by hand {exact:.15f}")
assert jnp.zeros(1).dtype == jnp.float64
assert abs(jax.grad(f)(x0) - exact) < 1e-14

# %%
# ``jax.jvp`` (forward) returns the value and the derivative along a tangent; ``jax.vjp`` (reverse) returns the
# value and a function that pulls a cotangent back. On a function from :math:`\mathbb R^3` to
# :math:`\mathbb R^2`, the forward mode gives one column of the Jacobian per call and the reverse mode one row;
# ``jax.jacfwd`` and ``jax.jacrev`` assemble the whole Jacobian either way.


def g(x):
    return jnp.array([x[0] * x[1] ** 2, jnp.exp(x[2]) * x[0]])


x3 = jnp.array([1.0, 2.0, 0.5])
value, column = jax.jvp(g, (x3,), (jnp.array([1.0, 0.0, 0.0]),))   # d g / d x0
value, pullback = jax.vjp(g, x3)
(row,) = pullback(jnp.array([1.0, 0.0]))                             # d g0 / d x
jacobian = jax.jacfwd(g)(x3)
print("column 0:", column, " row 0:", row)
print("jacfwd == jacrev:", bool(jnp.allclose(jacobian, jax.jacrev(g)(x3), rtol=1e-15)))
assert jnp.allclose(column, jacobian[:, 0]) and jnp.allclose(row, jacobian[0])

# %%
# ``jax.vmap`` turns a function of one case into a function of a batch (here 5 values of :math:`x` at once,
# derivatives included), and ``jax.jit`` compiles a function for the shapes it is called with: the first call
# traces and compiles, the next ones run the compiled program.
batch = jnp.linspace(0.0, 2.0, 5)
print("f' over a batch:", jax.vmap(jax.grad(f))(batch))
fast = jax.jit(jax.grad(f))
print("jit:", fast(x0), "(the same number, compiled)")
assert abs(fast(x0) - exact) < 1e-14

# %%
# 2. The derivatives of an energy density
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# In DynaJAX a material law is an energy density :math:`\psi(\boldsymbol\varepsilon)` (chapter 4); the stress is
# its gradient and the tangent its Hessian, computed by JAX at each material point. The isotropic law
# :func:`dyna_jax.elements.materials.isotropic_elastic` is
# :math:`\psi = \tfrac{\lambda}{2}(\operatorname{tr}\boldsymbol\varepsilon)^2 + \mu\,\boldsymbol\varepsilon :
# \boldsymbol\varepsilon`, so :math:`\boldsymbol\sigma = \lambda\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I
# + 2\mu\boldsymbol\varepsilon` and :math:`C_{xxxx} = \lambda + 2\mu`.
materials = dj.elements.materials
E, nu = 210e9, 0.3
lam, mu = materials.lame(E, nu)
eps = jnp.array([[1e-3, 2e-4, 0.0], [2e-4, -3e-4, 1e-4], [0.0, 1e-4, 5e-4]])
sigma = jax.grad(materials.isotropic_elastic)(eps, E, nu)
tangent = jax.hessian(materials.isotropic_elastic)(eps, E, nu)      # [3, 3, 3, 3]
hooke = lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
print(f"max |sigma - Hooke| = {jnp.abs(sigma - hooke).max():.1e} Pa "
      f"(stresses of {jnp.abs(hooke).max():.1e} Pa)")
print(f"C_xxxx = {tangent[0, 0, 0, 0]:.6e}, lambda + 2 mu = {lam + 2 * mu:.6e}")
assert jnp.abs(sigma - hooke).max() < 1e-12 * jnp.abs(hooke).max()
assert abs(tangent[0, 0, 0, 0] / (lam + 2 * mu) - 1) < 1e-14

# %%
# The same law differentiated with respect to its parameter: the stress is linear in :math:`E`, so
# :math:`\partial\boldsymbol\sigma/\partial E = \boldsymbol\sigma/E`. ``argnums`` selects the argument.
dsigma_dE = jax.jacfwd(jax.grad(materials.isotropic_elastic), argnums=1)(eps, E, nu)
print(f"max |d sigma/dE - sigma/E| = {jnp.abs(dsigma_dE - sigma / E).max():.1e}")
assert jnp.allclose(dsigma_dE, sigma / E, rtol=1e-12, atol=0.0)

# %%
# 3. Through a linear solve
# ^^^^^^^^^^^^^^^^^^^^^^^^^
# The cantilever of chapter 8. :meth:`~dyna_jax.model.Structure.stiffness` assembles :math:`\mathbf K` at the named
# values it is given, :func:`~dyna_jax.linalg.factorize` factorizes it, and ``solve`` returns :math:`\mathbf u` on
# the free dofs; ``structure.dofmap.expand`` puts it back on the nodes. The function below is the whole
# computation, from :math:`E` to the tip deflection, and ``jax.grad`` differentiates it.
L, B, H, P = 1.0, 0.05, 0.025, 1e3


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
    """The clamped hex20 beam under 1 kN at its tip, and the mask of its tip nodes."""
    mesh = box_mesh(nx, ny, nz, L, B, H).with_degree(2)
    x = mesh.nodes[:, 0]
    tip = np.isclose(x, L)
    mesh = mesh.with_sets(node_sets={"root": np.flatnonzero(np.isclose(x, 0.0)),
                                     "tip": np.flatnonzero(tip)})
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=nu, rho=7850.0)
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    setup.force("end", nodes="tip", z=-P, total=True)
    return setup.build(), tip


structure, tip = cantilever(20, 2, 1)


def deflection(structure, young):
    """The mean tip deflection (m) for a Young's modulus ``young`` (Pa)."""
    K = structure.stiffness({"steel.E": young})
    u = dj.linalg.factorize(K).solve(structure.load())
    return -structure.dofmap.expand(u)[tip, 2].mean()


J = float(deflection(structure, E))
dJ = float(jax.grad(deflection, argnums=1)(structure, E))
print(f"J = {J * 1e3:.6f} mm, dJ/dE = {dJ:.6e} m/Pa, -J/E = {-J / E:.6e} m/Pa "
      f"({dJ / (-J / E) - 1:+.1e})")
assert abs(dJ / (-J / E) - 1) < 1e-8             # J is proportional to 1/E

# %%
# The forward mode gives the same number: one tangent solve instead of one adjoint solve.
_, tangent_dJ = jax.jvp(lambda young: deflection(structure, young), (E,), (1.0,))
print(f"jvp against grad: {float(tangent_dJ) / dJ - 1:+.1e}")
assert abs(float(tangent_dJ) / dJ - 1) < 1e-8

# %%
# 4. Forward or reverse: the cost
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Now one modulus per cell: ``"steel.E"`` takes a field of the size of the mesh. The gradient has as many entries
# as there are cells. The reverse mode (``jax.grad``) gets them all from one adjoint solve; the forward mode
# (``jax.jacfwd``) needs one tangent solve per cell. Each function is compiled once (the structure is passed as an
# argument, so that its arrays are not frozen into the program), then timed (the best of two runs).
fine, fine_tip = cantilever(40, 2, 2)


def field_deflection(structure, field):
    K = structure.stiffness({"steel.E": field})
    u = dj.linalg.factorize(K).solve(structure.load())
    return -structure.dofmap.expand(u)[fine_tip, 2].mean()


field = jnp.full(fine.n_cells, E)
programs = {"value": jax.jit(field_deflection),
            "reverse (grad)": jax.jit(jax.grad(field_deflection, argnums=1)),
            "forward (jacfwd)": jax.jit(jax.jacfwd(field_deflection, argnums=1))}
seconds, outputs, first_calls = {}, {}, {}
for name, program in programs.items():
    start = time.perf_counter()
    outputs[name] = jax.block_until_ready(program(fine, field))
    first = first_calls[name] = time.perf_counter() - start
    seconds[name] = min(timeit.repeat(
        lambda: jax.block_until_ready(program(fine, field)), number=1, repeat=2))
    print(f"{name:17s}: first call {first:5.2f} s, then {seconds[name] * 1e3:8.1f} ms")
gradient = outputs["reverse (grad)"]
agree = jnp.abs(outputs["forward (jacfwd)"] - gradient).max() / jnp.abs(gradient).max()
print(f"{fine.n_cells} cells; forward against reverse: {agree:.1e}")
reverse, forward = seconds["reverse (grad)"], seconds["forward (jacfwd)"]
print(f"reverse / value: {reverse / seconds['value']:.1f}, "
      f"forward / reverse: {forward / reverse:.0f}")
assert agree < 1e-6                               # round-off: measured 3e-8
assert forward > 3 * reverse

# %%
# 5. Finite differences and their step
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Central differences of :math:`J(E)` with relative steps from 1e-1 to 1e-12, against the exact derivative. Large
# steps suffer from truncation (:math:`J \propto 1/E` is curved); small steps from the noise of :math:`J`, which
# is not the machine precision 1e-16 but the round-off of the solve, amplified by the conditioning of
# :math:`\mathbf K`.
steps = 10.0 ** -np.arange(1, 13)
compiled = jax.jit(deflection)


def central(h):
    """Central difference of J at the relative step h."""
    up, down = compiled(structure, E * (1 + h)), compiled(structure, E * (1 - h))
    return float(up - down) / (2 * E * h)


fd_error = np.array([abs(central(h) / dJ - 1) for h in steps])
for h, err in zip(steps, fd_error):
    print(f"relative step {h:.0e}: error {err:.1e}")
best = steps[fd_error.argmin()]
print(f"best step {best:.0e}, error {fd_error.min():.1e}")
assert abs(fd_error[0] / 1e-2 - 1) < 0.05          # truncation: (h)^2 for 1/E
assert 1e-5 <= best <= 1e-2 and fd_error.min() < 1e-5
assert fd_error[-1] > 1e-1                         # a tiny step: noise only

# %%
# 6. Compilation
# ^^^^^^^^^^^^^^
# ``jax.jit`` traces a function once per shape and type of its arguments and compiles it; later calls with new
# *values* reuse the program. The first calls of section 4 include that compilation: they took far longer than
# the compiled calls. A call with another field of moduli (the same shape) compiles nothing again.
start = time.perf_counter()
jax.block_until_ready(programs["reverse (grad)"](fine, 1.1 * field))
again = time.perf_counter() - start
print(f"reverse mode, new moduli: {again * 1e3:.1f} ms "
      f"(first call {first_calls['reverse (grad)']:.2f} s)")
assert again < 0.5 * first_calls["reverse (grad)"]

# %%
# Results and visualization
# -------------------------
# The error of central differences against the exact derivative: the V of truncation (slope 2) and round-off
# (slope -1). No step reaches the accuracy of the automatic derivative, and the best step depends on the noise
# of the model, unknown in advance.
fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
ax.loglog(steps, fd_error, "o-", label="central differences")
ax.loglog(steps, steps**2, "--", color="0.5", label="truncation, h^2")
ax.axhline(abs(float(tangent_dJ) / dJ - 1) + 1e-16, color="C2", ls=":",
           label="forward against reverse mode")
ax.set_xlabel("relative step h (-)")
ax.set_ylabel("relative error of dJ/dE (-)")
ax.set_title("Finite differences against automatic differentiation")
ax.set_ylim(1e-14, 1e3)
ax.legend()
plt.show()

# %%
# The cost of a gradient of a field of moduli: the reverse mode costs of the order of one analysis, the forward
# mode one solve per cell.
fig, ax = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
names = list(seconds)
ax.barh(names, [seconds[n] * 1e3 for n in names], color=["0.6", "C0", "C1"])
ax.set_xscale("log")
ax.set_xlabel("time of a compiled call (ms)")
ax.set_title(f"Gradient of the tip deflection in {fine.n_cells} moduli")
plt.show()

# %%
# Physical interpretation
# -----------------------
# * **The derivative is the model's, exactly.** ``jax.grad`` of the deflection equals :math:`-J/E` to the
#   round-off of the solves: it is the derivative of the discrete model, not an approximation of it.
# * **The adjoint is a virtual load.** :math:`\boldsymbol\lambda` solves the structure under the "load"
#   :math:`\mathbf a` that reads the output; here, a unit force at the tip. For a deflection under a tip force it
#   is the displacement itself scaled (Maxwell-Betti), which is why the sensitivity of a compliance is an energy
#   density (chapter :doc:`/learn/plot_11_sensitivity_analysis`).
# * **Which mode?** Many inputs and few outputs (a field of moduli, a misfit): reverse. Few inputs and many
#   outputs (a whole displacement field as a function of two parameters): forward.

# %%
# Common mistakes
# ---------------
# * **NumPy inside a differentiated function.** ``np.asarray`` or ``float()`` of a traced value fails under
#   ``jax.grad`` and ``jax.jit``: write the function with ``jax.numpy``, and convert outside.
# * **Python control flow on a traced value.** ``if young > 2e11:`` cannot be traced; use ``jnp.where``.
# * **The structure in a closure of a jitted function.** Its arrays become constants of the program, one
#   compilation per structure: pass it as an argument, as above.
# * **Trusting a finite difference.** Its error depends on a step that depends on the noise of the model; it
#   checks a derivative to a few digits at best.
# * **Single precision.** float32 loses the derivative of a stiff problem entirely; DynaJAX switches JAX to
#   float64 when imported (for the whole process).
# * **The wrong mode for a transient.** ``jax.jacfwd`` of a transient analysis needs
#   ``transient_settings(derivatives="forward")``; with the default ``"reverse"`` it raises. Second derivatives:
#   ``jax.jacfwd(jax.grad(f))``.

# %%
# Exercises
# ---------
# 1. Differentiate :math:`J` with respect to ``"steel.nu"`` (no closed form) and check it by central differences
#    at the best step found above.
# 2. Compute :math:`\mathrm d^2J/\mathrm dE^2` with ``jax.jacfwd(jax.grad(deflection, argnums=1),
#    argnums=1)`` (forward over reverse) and compare with :math:`2J/E^2`.
# 3. Write the adjoint by hand: solve :math:`\mathbf K^{\mathsf T}\boldsymbol\lambda = \mathbf a` with the same
#    factorization, form :math:`-\boldsymbol\lambda^{\mathsf T}(\partial\mathbf K/\partial E)\mathbf u` with
#    :math:`\partial\mathbf K/\partial E = \mathbf K/E`, and compare with ``jax.grad``.
# 4. Use ``jax.vmap(jax.grad(deflection, argnums=1), in_axes=(None, 0))`` over 10 moduli between 180 and
#    220 GPa (the structure shared, the moduli mapped).

# %%
# Related API and theory
# ----------------------
# * API: :func:`~dyna_jax.linalg.factorize`, :class:`~dyna_jax.linalg.Factorization`,
#   :meth:`~dyna_jax.model.Structure.stiffness`, :func:`dyna_jax.elements.materials.isotropic_elastic`; which
#   public entry accepts which transformation: :doc:`/api/transformations`.
# * Guides: :doc:`/getting_started/why_differentiable`, :doc:`/user_guide/differentiation`,
#   :doc:`/developer/gradients`. Theory: :doc:`/theory/differentiation`.
# * Next chapter: :doc:`/learn/plot_11_sensitivity_analysis`, maps of sensitivities.

# %%
# References
# ----------
# Algorithmic differentiation: :footcite:`griewank2008`; JAX: :footcite:`bradbury2018`; finite differences and
# their step: :footcite:`nocedal2006`.
#
# .. footbibliography::
