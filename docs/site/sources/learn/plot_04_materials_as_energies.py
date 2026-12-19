"""
4. Materials as energies
========================

.. example-meta::
   :level: intermediate
   :domain: Finite element basics, Linear elasticity
   :features: jax.grad, jax.hessian
   :runtime: about 15 s

In DynaJAX a constitutive law is a strain energy density: its gradient is the stress and its Hessian the
tangent, both by automatic differentiation. Checked at one material point against Lamé's formulas, an orthotropic
compliance, the plane-stress modulus and the modulus of a ply pulled at an angle to its fibres.
"""

# %%
# Learning objectives
# -------------------
# * Write a law as an energy density :math:`\psi(\boldsymbol\varepsilon)` and get the stress with ``jax.grad`` and
#   the tangent with ``jax.hessian``.
# * Read a tangent as a 6 x 6 matrix, and get the elastic constants back from it.
# * Use the laws of ``dj.elements.materials``: isotropic and orthotropic elasticity, plane stress, and a law
#   evaluated in turned axes.
# * Declare a law in a model, ``Setup.material(name, law=...)``, and know the named values it creates.
#
# Prerequisites
# -------------
# :doc:`plot_03_shape_functions_and_quadrature`: the law is evaluated at each quadrature point of each cell. Stress
# and strain tensors; Hooke's law. No JAX beyond ``jax.grad`` of
# :doc:`/getting_started/first_steps/plot_03_first_gradient`.
#
# Physical problem
# ----------------
# Laboratory tests at one material point: steel pulled as a coupon free on its sides, as a thin sheet held across
# its width, and as a block held on all its sides; a carbon-epoxy ply pulled along its fibres, across them and at
# an angle. In a finite element model each quadrature point runs such a test at every step: from its strain, the
# law gives the stress (the internal forces) and the tangent (the stiffness matrix).
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

materials = dj.elements.materials

# %%
# Mathematical formulation
# ------------------------
# An elastic material stores the energy :math:`\psi(\boldsymbol\varepsilon)` per unit volume. The stress is its
# gradient and the tangent its Hessian :footcite:`timoshenko1970`:
#
# .. math::
#
#    \boldsymbol\sigma = \frac{\partial \psi}{\partial \boldsymbol\varepsilon}, \qquad
#    \mathbb{C} = \frac{\partial^2 \psi}{\partial \boldsymbol\varepsilon\, \partial \boldsymbol\varepsilon},
#    \qquad \psi_{\text{iso}} = \frac{\lambda}{2} (\operatorname{tr} \boldsymbol\varepsilon)^2
#    + \mu\, \boldsymbol\varepsilon : \boldsymbol\varepsilon,
#
# so that :math:`\boldsymbol\sigma = \lambda \operatorname{tr}(\boldsymbol\varepsilon)\,\mathbf{I} + 2\mu
# \boldsymbol\varepsilon` and :math:`C_{ijkl} = \lambda \delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl} +
# \delta_{il}\delta_{jk})`, with :math:`\lambda = E\nu/((1+\nu)(1-2\nu))` and :math:`\mu = E/(2(1+\nu))`. A law
# written as an energy has a symmetric tangent by construction, and adding a law means adding one function: its
# stress and tangent come from JAX. DynaJAX differentiates the law only at the material point; the element
# matrices are then explicit sums over the quadrature points (chapter 6).
#
# Model description
# -----------------
# No mesh until the last step: a law is a function of a 3 x 3 strain tensor and of its parameters,
# ``psi(eps, *parameters)``, evaluated here at single points.
#
# Step-by-step implementation
# ---------------------------
# **The stress is a gradient.** ``jax.grad`` of the energy with respect to its first argument, the strain.
E, nu = 210e9, 0.3                                   # steel (Pa, -)
lam, mu = materials.lame(E, nu)
eps = jnp.array([[1.0e-3, 2.0e-4, 0.0],
                 [2.0e-4, -5.0e-4, 1.0e-4],
                 [0.0, 1.0e-4, 3.0e-4]])               # a symmetric strain
sigma = jax.grad(materials.isotropic_elastic)(eps, E, nu)
hooke = lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
print("stress (MPa):\n", np.round(np.asarray(sigma) / 1e6, 3))
error = float(jnp.abs(sigma - hooke).max() / jnp.abs(hooke).max())
print(f"against Hooke's law: {error:.1e}")
assert jnp.allclose(sigma, hooke, rtol=1e-14, atol=0.0)     # exact up to round-off

# %%
# **The tangent is a Hessian, of the symmetric part.** The strain is the symmetric part of the displacement
# gradient, :math:`\boldsymbol\varepsilon = \operatorname{sym}(\nabla\mathbf{u})`. Differentiating
# :math:`\psi(\operatorname{sym} \mathbf{G})` with respect to the nine entries of :math:`\mathbf{G}` gives the
# tangent with all its symmetries; differentiating :math:`\psi(\boldsymbol\varepsilon)` with respect to the nine
# entries of :math:`\boldsymbol\varepsilon` treats :math:`\varepsilon_{xy}` and :math:`\varepsilon_{yx}` as
# independent, and gives :math:`2\mu` where :math:`\mu` is expected. This is what the element kernels of DynaJAX
# differentiate.


def energy_of_gradient(G):
    return materials.isotropic_elastic(0.5 * (G + G.T), E, nu)


C = jax.hessian(energy_of_gradient)(jnp.zeros((3, 3)))        # [3, 3, 3, 3]
delta = jnp.eye(3)
lame = (lam * jnp.einsum("ij,kl->ijkl", delta, delta)
        + mu * (jnp.einsum("ik,jl->ijkl", delta, delta)
                + jnp.einsum("il,jk->ijkl", delta, delta)))
assert jnp.allclose(C, lame, rtol=1e-14, atol=1e-3)           # Pa: exact
naive = jax.hessian(materials.isotropic_elastic)(eps, E, nu)
print(f"d2psi/deps_xy deps_xy = {float(naive[0, 1, 0, 1] / mu):.1f} mu "
      "(unsymmetrized), "
      f"C_xyxy = {float(C[0, 1, 0, 1] / mu):.1f} mu")

# %%
# The 6 x 6 matrix of the tangent (Voigt's order xx, yy, zz, yz, xz, xy, engineering shear strains): its normal block
# holds :math:`\lambda + 2\mu` and :math:`\lambda`, its shear diagonal :math:`\mu`. Its inverse normal block is
# the compliance of a tension test, :math:`1/E` on the diagonal and :math:`-\nu/E` off it: the elastic constants
# come back from the tangent.
pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def voigt(C):
    return np.array([[float(C[i, j, k, m]) for (k, m) in pairs] for (i, j) in pairs])


print("tangent (GPa):\n", np.round(voigt(C) / 1e9, 2))
compliance = np.linalg.inv(voigt(C)[:3, :3])
E_back, nu_back = 1 / compliance[0, 0], -compliance[0, 1] / compliance[0, 0]
print(f"from the tangent: E = {E_back / 1e9:.6f} GPa, nu = {nu_back:.6f}")
assert abs(E_back / E - 1) < 1e-12 and abs(nu_back - nu) < 1e-12

# %%
# **An orthotropic law.** ``orthotropic_elastic`` takes nine constants in the axes of its material: the global
# axes, or those of a frame named by its assignment (``Setup.assign(..., frame=)``). Its Poisson ratios are
# defined by the strains, :math:`\nu_{ij} = -\varepsilon_j / \varepsilon_i` under a stress along :math:`i` alone;
# the compliance read from its tangent is the engineering one. With nine equal constants it is the isotropic law.
ply = dict(Ex=140e9, Ey=10e9, Ez=10e9, nu_xy=0.3, nu_yz=0.45, nu_xz=0.3,
           G_xy=5e9, G_yz=3.5e9, G_xz=5e9)                     # a carbon-epoxy ply


def ply_energy(G):
    return materials.orthotropic_elastic(0.5 * (G + G.T), **ply)


C_ply = voigt(jax.hessian(ply_energy)(jnp.zeros((3, 3))))
S = np.linalg.inv(C_ply[:3, :3])
expected = np.array([[1 / 140e9, -0.3 / 140e9, -0.3 / 140e9],
                     [-0.3 / 140e9, 1 / 10e9, -0.45 / 10e9],
                     [-0.3 / 140e9, -0.45 / 10e9, 1 / 10e9]])
print(f"compliance against the engineering one: {np.abs(S / expected - 1).max():.1e}; "
      f"G_xy from the tangent {C_ply[5, 5] / 1e9:.3f} GPa")
assert np.allclose(S, expected, rtol=1e-12) and abs(C_ply[5, 5] / 5e9 - 1) < 1e-12
same = dict(Ex=E, Ey=E, Ez=E, nu_xy=nu, nu_yz=nu, nu_xz=nu, G_xy=mu, G_yz=mu, G_xz=mu)
ratio = (materials.orthotropic_elastic(eps, **same)
         / materials.isotropic_elastic(eps, E, nu))
assert abs(float(ratio) - 1) < 1e-12

# %%
# **Plane stress.** A thin plate has :math:`\sigma_{zz} = 0`: ``plane_stress(law)`` turns a law into one where
# :math:`\varepsilon_{zz}` is eliminated (one Newton step, exact for a quadratic energy). Its in-plane tangent is
# the plane-stress modulus :math:`E/(1-\nu^2)`.
membrane = materials.plane_stress(materials.isotropic_elastic)
C_plane = jax.hessian(lambda G: membrane(0.5 * (G + G.T), E, nu))(jnp.zeros((3, 3)))
print(f"C_xxxx = {float(C_plane[0, 0, 0, 0]) / 1e9:.4f} GPa, "
      f"E / (1 - nu^2) = {E / (1 - nu**2) / 1e9:.4f} GPa")
assert abs(float(C_plane[0, 0, 0, 0]) / (E / (1 - nu**2)) - 1) < 1e-12
assert abs(float(C_plane[0, 0, 1, 1]) / (nu * E / (1 - nu**2)) - 1) < 1e-12


# %%
# **A law in turned axes.** An orthotropic law is written in the axes of its material. When the fibres are turned
# by :math:`\theta` about :math:`z`, the energy in the global axes is that of the strain seen in the material axes,
# :math:`\psi(\mathbf{Q}\boldsymbol\varepsilon\mathbf{Q}^{\mathsf T})`, the rows of :math:`\mathbf{Q}` being the
# material axes in global components: this is what a frame of the material does (``Setup.assign(..., frame=)``).
# The Hessian of that energy is the turned tangent, and no rotation of a fourth-order tensor is written by hand.
# Pulled along :math:`x`, the ply strains by :math:`\sigma / E(\theta)`, with the closed form of the lamina
# :footcite:`jones1999`
#
# .. math::
#
#    \frac{1}{E(\theta)} = \frac{\cos^4\theta}{E_x}
#      + \left(\frac{1}{G_{xy}} - \frac{2\nu_{xy}}{E_x}\right)\sin^2\theta\cos^2\theta
#      + \frac{\sin^4\theta}{E_y}.


def turned_tangent(theta):
    """The 6 x 6 tangent of the ply whose fibres are turned by theta about z."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    Q = jnp.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])   # fibre, across, z

    def energy(G):
        return materials.orthotropic_elastic(Q @ (0.5 * (G + G.T)) @ Q.T, **ply)

    return voigt(jax.hessian(energy)(jnp.zeros((3, 3))))


def lamina(theta):
    c, s = np.cos(theta), np.sin(theta)
    shear = 1 / ply["G_xy"] - 2 * ply["nu_xy"] / ply["Ex"]
    return 1 / (c**4 / ply["Ex"] + shear * s**2 * c**2 + s**4 / ply["Ey"])


angles = np.linspace(0.0, np.pi / 2, 19)
E_theta = np.array([1 / np.linalg.inv(turned_tangent(a))[0, 0] for a in angles])
error = np.abs(E_theta / lamina(angles) - 1).max()
print(f"E(theta) from {E_theta[0] / 1e9:.1f} to {E_theta[-1] / 1e9:.1f} GPa; "
      f"against the closed form {error:.1e}")
assert error < 1e-12                                 # measured 6e-16

# %%
# **A law in a model.** ``Setup.material(name, law=..., ...)`` declares a law by its name in ``dj.elements.materials``
# and its parameters as keywords; each parameter becomes the named value ``"<name>.<parameter>"`` that the analyses
# read and differentiate. A law takes all its parameters: one missing is refused where it is declared.
square = dj.model.Mesh(np.array([[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01]]),
                       {"quad4": np.array([[0, 1, 2, 3]])})
setup = dj.model.Setup(square.with_sets(node_sets={"base": [0, 1]}))
setup.material("ply", law="orthotropic_elastic", rho=1600.0, **ply)
setup.elements("sheet", formulation="plane_stress", thickness=1e-3)
setup.displacement("held", nodes="base", x=0.0, y=0.0)
print("named values:", sorted(setup.build().values))
incomplete = {k: v for k, v in ply.items() if k != "G_xz"}
try:
    dj.model.Setup(square).material("ply", law="orthotropic_elastic", **incomplete)
except TypeError as error:
    print("without G_xz:", str(error)[:110], "...")
else:
    raise AssertionError("an orthotropic law without G_xz was accepted")

# %%
# Results and visualization
# -------------------------
# Left, the modulus of a tension test, :math:`\sigma_{xx}/\varepsilon_{xx}`, read from the tangents of one steel
# against its Poisson's ratio: the coupon free on its sides (:math:`E`, the inverse of the compliance), the thin
# sheet held across its width (the plane-stress tangent, :math:`E/(1-\nu^2)`) and the block held on all its sides
# (the 3D tangent, :math:`\lambda + 2\mu = E(1-\nu)/((1+\nu)(1-2\nu))`); the closed forms are the lines. Right, the
# modulus of the ply against the angle of its fibres.
ratios = np.linspace(0.0, 0.49, 25)
moduli = []
zero = jnp.zeros((3, 3))
for r in ratios:
    full = voigt(jax.hessian(
        lambda G: materials.isotropic_elastic(0.5 * (G + G.T), E, r))(zero))
    thin = jax.hessian(lambda G: membrane(0.5 * (G + G.T), E, r))(zero)
    moduli.append((1 / np.linalg.inv(full)[0, 0], float(thin[0, 0, 0, 0]), full[0, 0]))
moduli = np.array(moduli) / E
closed = np.stack([np.ones_like(ratios), 1 / (1 - ratios**2),
                   (1 - ratios) / ((1 + ratios) * (1 - 2 * ratios))], axis=1)
gap = np.abs(moduli / closed - 1).max()
print(f"three moduli against their closed forms, nu from 0 to 0.49: {gap:.1e}")
assert gap < 1e-12                                   # measured 7e-16

fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.8), layout="constrained")
labels = ("free sides, E", "plane stress, E / (1 - ν²)", "sides held, λ + 2μ")
for column, label, color in zip(range(3), labels, ("#0d5c7a", "#c2410c", "0.4")):
    left.plot(ratios, closed[:, column], color=color, lw=2, label=label)
    left.plot(ratios[::3], moduli[::3, column], "o", ms=4, color=color)
left.set_yscale("log")
left.set_xlabel("Poisson's ratio ν (-)")
left.set_ylabel("modulus / E (-)")
left.set_title("Steel: three tension tests, one law")
left.legend()
degrees = np.degrees(angles)
right.plot(degrees, lamina(angles) / 1e9, color="0.5", lw=3, label="closed form")
right.plot(degrees, E_theta / 1e9, "o", ms=4, color="#0d5c7a",
           label="Hessian of the turned energy")
right.set_xlabel("angle θ between the load and the fibres (degrees)")
right.set_ylabel("modulus E(θ) (GPa)")
right.set_title("Carbon-epoxy ply pulled off its fibres")
right.legend()
plt.show()

# %%
# Physical interpretation
# -----------------------
# An energy is the most compact statement of a law: one scalar function, from which the stress and the tangent
# follow, consistent with each other by construction. The tangent is the stiffness of the material point, the
# brick of the stiffness matrix. The same steel is stiffer the more its sides are held: by :math:`1/(1-\nu^2)`,
# 10 % at :math:`\nu = 0.3`, in a sheet held across its width, and by a factor that grows without bound as
# :math:`\nu` tends to 1/2 in a block held on all its sides, whose volume can no longer change: the root of the
# volumetric locking of linear cells (:doc:`/theory/finite_elements`). A ply is stiff along its fibres only: at
# 45 degrees its modulus is already close to that across them.
held = (1 - nu) / ((1 + nu) * (1 - 2 * nu))
print(f"sides held at nu = {nu}: {held:.3f} E; ply at 45 degrees "
      f"{lamina(np.pi / 4) / 1e9:.1f} GPa, across its fibres {ply['Ey'] / 1e9:.0f} GPa")
assert lamina(np.pi / 4) < 1.5 * ply["Ey"]

# %%
# Common mistakes
# ---------------
# * **Differentiating with respect to the nine entries of ε**: the shear terms of the tangent come out doubled.
#   Differentiate the energy of the symmetric part of a gradient.
# * **The Poisson ratios of an orthotropic data sheet**: some give :math:`\nu_{ij}` with the second axis loaded.
#   Convert by :math:`\nu_{ij} = p_{ij} E_i / E_j` (``Setup.material`` documents both conventions).
# * **Tensor shear strains in the 6 x 6 matrix**: it acts on the engineering ones, :math:`\gamma_{ij} =
#   2\varepsilon_{ij}`; fed with the tensor ones, its shear stresses come out halved.
# * **Turning the axes the wrong way**: the rows of :math:`\mathbf{Q}` are the material axes in global components;
#   its transpose turns the fibres by :math:`-\theta`. The modulus of a pull along :math:`x` cannot tell (it is even
#   in :math:`\theta`); the shear that comes with it changes sign.
#
# Exercises
# ---------
# 1. Write the energy of an isotropic law from the bulk and shear moduli,
#    :math:`\psi = \tfrac{K}{2}(\operatorname{tr} \boldsymbol\varepsilon)^2
#    + \mu\,\operatorname{dev}\boldsymbol\varepsilon : \operatorname{dev}\boldsymbol\varepsilon`, and check
#    that its tangent equals that of ``isotropic_elastic`` for :math:`K = \lambda + 2\mu/3`.
# 2. Turn the ply by 90 degrees with ``turned_tangent`` and check that its moduli along :math:`x` and :math:`y`
#    are now :math:`E_y` and :math:`E_x`.
# 3. Plot the shear that comes with a pull of the turned ply, :math:`\gamma_{xy}` per unit :math:`\sigma_{xx}` (the
#    entry ``[5, 0]`` of the inverse of ``turned_tangent(theta)``), against :math:`\theta`. Where is it zero?
#
# Related API and theory
# ----------------------
# * ``dj.elements.materials``: :func:`~dyna_jax.elements.materials.isotropic_elastic`,
#   :func:`~dyna_jax.elements.materials.orthotropic_elastic`, :func:`~dyna_jax.elements.materials.plane_stress`,
#   :func:`~dyna_jax.elements.materials.lame`; :meth:`~dyna_jax.model.Setup.material`,
#   :meth:`~dyna_jax.model.Setup.frame`, :meth:`~dyna_jax.model.Setup.assign`.
# * Theory: :doc:`/theory/constitutive_laws`. User guide: :doc:`/user_guide/materials`. Adding a law:
#   :doc:`/developer/adding_a_law`.
# * Next chapter: :doc:`plot_05_boundary_conditions_and_loads`.
#
# References
# ----------
# Elasticity and its strain energy: Timoshenko and Goodier :footcite:`timoshenko1970`; the lamina and its modulus
# off its axes: Jones :footcite:`jones1999`.
#
# .. footbibliography::
