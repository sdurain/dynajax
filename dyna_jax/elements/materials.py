"""Constitutive laws written as strain energy densities psi(eps, *parameters), and the invariants of a stress.

A law is a scalar function of the small-strain tensor eps [3, 3] and of its parameters, the arguments of its
signature after eps (`isotropic_elastic`: E, nu; `orthotropic_elastic`: the nine of an orthotropic material in the
global axes); the stress is its gradient and the tangent its Hessian, both obtained by automatic differentiation.
Adding a law means adding a function. `plane_stress` turns a law into its plane-stress form, for the planar cells
(`solid.HYPOTHESES`). `von_mises` and `principal` read a symmetric tensor [..., 3, 3] (a stress of
`model.Structure.stress_state`).
"""
from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np


def lame(E, nu):
    """Lame coefficients (lambda, mu) from Young's modulus and Poisson's ratio."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def isotropic_elastic(eps, E, nu):
    """Isotropic linear elasticity: ``psi = lambda / 2 tr(eps)^2 + mu eps : eps``."""
    lam, mu = lame(E, nu)
    return 0.5 * lam * jnp.trace(eps) ** 2 + mu * jnp.sum(eps * eps)


def orthotropic_elastic(eps, Ex, Ey, Ez, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz):
    """Orthotropic linear elasticity in the axes x, y, z of the material, those of ``eps``:
    ``psi = 1/2 e . S^-1 e + 2 (G_xy eps_xy^2 + G_yz eps_yz^2 + G_xz eps_xz^2)``, e = (eps_xx, eps_yy, eps_zz), with
    the compliance of the normal strains (`_normal_compliance`). The axes of the material are those of the mesh, or
    those of a frame (task T03.4): the kernels of `solid` take ``frame=`` R [3, 3], the axes of the material as its
    columns in the global axes, and evaluate the law on R^T eps R (``model.Setup.assign(..., frame=)``, decision
    ``docs/decisions/2026-12-15-material-frames.md``); its stress and tangent in the global axes are those of the
    automatic differentiation, R sigma_m R^T and the rotated C. The law is in `_ANISOTROPIC`

        S = [[ 1 / Ex,      -nu_xy / Ex, -nu_xz / Ex],
             [-nu_xy / Ex,   1 / Ey,     -nu_yz / Ey],
             [-nu_xz / Ex,  -nu_yz / Ey,  1 / Ez    ]]

    and the shear moduli of the engineering shear strains, sigma_ij = G_ij gamma_ij, gamma_ij = 2 eps_ij (i != j).
    No normal strain couples with a shear one.

    **The Poisson ratios are defined by the strains**: ``nu_ij = -eps_j / eps_i`` under a stress sigma_i alone, i the
    loaded axis, the first letter of the pair. The other ratio of a pair follows from the symmetry of S, ``nu_ji =
    nu_ij E_j / E_i``; it is the smaller one when E_j < E_i, so that these three are not all the larger of their pair.
    Some solvers and data sheets give, under the same names xy, yz, xz, the ratio with the second axis loaded, p_ij
    = -eps_i / eps_j under sigma_j: they convert by ``nu_ij = p_ij E_i / E_j``. With Ex = Ez = 2.0 GPa, Ey = 1.7 GPa
    and p = 0.15 for the three pairs: nu_xy = 0.15 x 2.0 / 1.7 = 0.176471, nu_yz = 0.15 x 1.7 / 2.0 = 0.1275, nu_xz =
    0.15 (Ex = Ez: the two readings agree on xz).

    The constants of a deck (``exchange.DeckData.materials``) keep the convention of their file. An Ansys material
    gives the ratios of this law under the labels PRXY, PRYZ, PRXZ (nu_xy = PRXY), and the ratios with the second
    axis loaded under NUXY, NUYZ, NUXZ (p_ij: nu_xy = NUXY EX / EY); an isotropic one gives its one ratio under
    either label. An Abaqus ``ELASTIC, TYPE=ENGINEERING CONSTANTS`` gives E1, E2, E3, nu_12, nu_13, nu_23, G12, G13,
    G23 in this order, its ratios in the convention of this law (the axes 1, 2, 3 being x, y, z: note nu_13 before
    nu_23). Without the conversion, the stiffness of the pad of the pin-disc deck (Ex = Ez = 2.0 GPa, Ey = 1.7 GPa,
    NUij = 0.15) misses that of Ansys by 6.3e-3 (decision ``2026-11-28-orthotropic-law.md``).

    With Ex = Ey = Ez = E, the three ratios nu and the three G = E / (2 (1 + nu)), it is `isotropic_elastic` (to the
    round-off). The stiffness is positive definite when the moduli are positive, ``1 - nu_xy nu_yx > 0`` (and the
    same for yz and xz) and ``1 - nu_xy nu_yx - nu_yz nu_zy - nu_xz nu_zx - 2 nu_yx nu_zy nu_xz > 0``:
    ``model.Setup.material`` refuses a material that breaks them (`_orthotropic_refusal`), the law itself does not
    check. In a planar model z is the normal to the plane: plane strain keeps eps_zz = 0, plane stress condenses
    eps_zz (`plane_stress`, exact here: sigma_zz couples with the normal strains alone; with a frame too, whose axes
    in plane keep z as their third one). In axisymmetry the third direction is the hoop one: its axes come from a
    frame (``Setup.assign(..., frame=)``), which says which of x, y, z is the hoop direction.
    """
    S = jnp.asarray(_normal_compliance(Ex, Ey, Ez, nu_xy, nu_yz, nu_xz))
    e = jnp.stack([eps[0, 0], eps[1, 1], eps[2, 2]])
    shear = G_xy * eps[0, 1] ** 2 + G_yz * eps[1, 2] ** 2 + G_xz * eps[0, 2] ** 2
    return 0.5 * e @ jnp.linalg.solve(S, e) + 2.0 * shear


def _normal_compliance(Ex, Ey, Ez, nu_xy, nu_yz, nu_xz):
    """The compliance of the normal strains of `orthotropic_elastic`, as nested rows (numbers, NumPy or JAX
    arrays): ``e = S sigma`` on (xx, yy, zz). The one rule of S, for the law and its check."""
    return ((1.0 / Ex, -nu_xy / Ex, -nu_xz / Ex),
            (-nu_xy / Ex, 1.0 / Ey, -nu_yz / Ey),
            (-nu_xz / Ex, -nu_yz / Ey, 1.0 / Ez))


def _orthotropic_refusal(Ex, Ey, Ez, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz):
    """Why the values of `orthotropic_elastic` (numbers or NumPy arrays of one shape, on the host) give a stiffness
    that is not positive definite, or None: a modulus that is not positive; else, the compliance S of the normal
    strains, scaled to a unit diagonal, R_ij = S_ij sqrt(E_i E_j), is positive definite if and only if (Sylvester)
    its xy minor, ``1 - nu_xy nu_yx``, and its determinant, ``1 - nu_xy nu_yx - nu_yz nu_zy - nu_xz nu_zx - 2 nu_yx
    nu_zy nu_xz``, are positive (nu_ji = nu_ij E_j / E_i). The message names the first condition broken, the pairs
    before the determinant, with its worst value."""
    for name, value in (("Ex", Ex), ("Ey", Ey), ("Ez", Ez), ("G_xy", G_xy), ("G_yz", G_yz), ("G_xz", G_xz)):
        if not (np.asarray(value) > 0.0).all():
            return f"{name} is a modulus, positive, got {np.min(value):g}"
    products = {"xy": (nu_xy * nu_xy * Ey / Ex, "nu_xy nu_yx"), "yz": (nu_yz * nu_yz * Ez / Ey, "nu_yz nu_zy"),
                "xz": (nu_xz * nu_xz * Ez / Ex, "nu_xz nu_zx")}
    why = ("its stiffness is not positive definite: {} = {:.6g} with nu_ji = nu_ij E_j / E_i (the Poisson ratios "
           "nu_ij = -eps_j / eps_i under sigma_i, i the loaded axis; another convention converts by nu_ij = p_ij E_i "
           "/ E_j)")
    for product, text in products.values():
        if not (1.0 - np.asarray(product) > 0.0).all():
            return why.format(f"1 - {text}", float(np.min(1.0 - np.asarray(product))))
    determinant = 1.0 - sum(p for p, _ in products.values()) - 2.0 * nu_xy * nu_yz * nu_xz * Ez / Ex
    if not (np.asarray(determinant) > 0.0).all():
        return why.format("1 - nu_xy nu_yx - nu_yz nu_zy - nu_xz nu_zx - 2 nu_yx nu_zy nu_xz",
                          float(np.min(determinant)))
    return None


def _parameters(density) -> tuple:
    """The names of the parameters of the law ``density``: its signature after eps (the law's for its plane-stress
    form, `plane_stress`)."""
    return tuple(inspect.signature(density).parameters)[1:]


def _plane_stress_strain(density, eps, *parameters):
    """``eps`` [3, 3] with its zz entry set so that sigma_zz = d psi / d eps_zz vanishes: one Newton step on
    ``d psi / d eps_zz = 0`` from eps_zz = 0, exact for a density quadratic in eps (a linear law). The one step
    of the condensation (`plane_stress`) and of the stresses under plane stress (`solid.strain_and_stress`);
    ``parameters`` those of the law, in the order of its signature."""
    energy = lambda ezz: density(eps.at[2, 2].set(ezz), *parameters)
    zero = jnp.zeros((), eps.dtype)
    return eps.at[2, 2].set(-jax.grad(energy)(zero) / jax.grad(jax.grad(energy))(zero))


def plane_stress(density):
    """The law ``density`` under plane stress (sigma_zz = d psi / d eps_zz = 0), as a density of eps [3, 3]
    that ignores its zz entry, with the same parameters.

    eps_zz is eliminated by one Newton step on ``d psi / d eps_zz = 0`` from eps_zz = 0 (`_plane_stress_strain`),
    which is exact for a density quadratic in eps (a linear law): its tangent is then the Schur complement of C
    on zz, ``E / (1 - nu^2)`` for the isotropic law. A nonlinear law would need the iteration. The condensation
    leaves sigma_xz and sigma_yz to the law: they vanish with eps_xz = eps_yz = 0 for a law that couples no shear
    with a normal strain (`isotropic_elastic`, `orthotropic_elastic` in the global axes).
    """

    def condensed(eps, *parameters):
        return density(_plane_stress_strain(density, eps, *parameters), *parameters)
    condensed.__signature__ = inspect.signature(density)          # its parameters, those of the law (`_parameters`)
    return condensed


# ------------------------------------------------------------------------------------------ the registries
#: The checks of the values of a law on the host, law -> the function of its parameters that says why they are refused
#: (None: accepted); a law without one is not checked (`isotropic_elastic`).
_REFUSALS = {orthotropic_elastic: _orthotropic_refusal}


#: The modulus of a law, the scale of the penalty of the contact (kappa = c E / h, `model.contact`): law -> the
#: parameters whose mean it is, E itself for `isotropic_elastic`, the mean of the three Young's moduli for
#: `orthotropic_elastic`. Every law of ``model.setup._LAWS`` has one.
_MODULI = {isotropic_elastic: ("E",), orthotropic_elastic: ("Ex", "Ey", "Ez")}
#: The linear laws: those whose energy is quadratic in eps at fixed parameters, psi = 1/2 eps : C : eps. In small
#: strain the energy of a cell of such a law is exactly 1/2 u_e^T K_e u_e, K_e its stiffness (`solid.stiffness_matrix`,
#: the Hessian at zero strain), so that its internal force is K_e u_e (`model.Structure._internal_force`: the cell
#: matrices, computed once per analysis). Their plane-stress forms are quadratic too (`plane_stress`: one exact Newton
#: step). An explicit list, never "every law that has a stiffness": the tangent at zero of a nonlinear law is not
#: its force, and a law added without being put here keeps the gradient of its energy.
_LINEAR = frozenset({isotropic_elastic, orthotropic_elastic})
#: The laws that have axes of their own (task T03.4): those to which a frame may give them (``model.Setup.assign(...,
#: frame=)``: the kernels of `solid` evaluate them on R^T eps R). An explicit list: the isotropic law is the same in
#: every axes (a frame given to it is refused by the setup, where it would say something that it does not do).
_ANISOTROPIC = frozenset({orthotropic_elastic})
#: The scale of a law: the parameter to which its energy is proportional, psi(eps; ..., E, ...) = E psi(eps; ..., 1,
#: ...) at every eps and every value of its other parameters (law -> the name of that parameter). Its stiffness is then
#: K_e(E) = E K_e(1) on every cell, under every hypothesis (`plane_stress` keeps the factor: its one Newton step on
#: eps_zz is homogeneous in psi). `model.Structure._element_stiffness(..., scaled=True)` gives the K_e of such a law at
#: the unit scale with the scale of each cell apart, so that under ``jax.vmap`` over E (and rho) the cells of a batch
#: share one K_e(1) (task P12, decision ``docs/decisions/2026-11-30-shared-cell-matrices.md``). An explicit list: the
#: orthotropic law has no such parameter (its ratios of moduli enter K_e: it is homogeneous of degree 1 in its six
#: moduli together only), and a law added without being put here keeps its K_e whole
#: (``tests/test_cell_matrices.py`` checks the homogeneity of every law here, in 3D and under `plane_stress`).
_SCALES = {isotropic_elastic: "E"}


# ------------------------------------------------------------------------------------------ invariants
def von_mises(s):
    """Von Mises equivalent of the symmetric tensors ``s`` [..., 3, 3] -> [...]: ``sqrt(3/2 dev(s) : dev(s))``,
    |sigma| in simple tension, sqrt(3) tau in pure shear.

    The square root is safe: the gradient is finite everywhere, so that a sum or a smoothed maximum of von Mises
    over a field never gives NaN. It is ``3/2 dev(s) / vm``, of norm sqrt(3/2), and zero where the computed
    deviator is exactly zero (a zero stress, a hydrostatic one whose trace / 3 rounds back to its diagonal). Von
    Mises has a kink at a hydrostatic stress, as |x| at 0: near one, the gradient keeps its norm and follows the
    direction of the deviator, round-off included.
    """
    s = jnp.asarray(s)
    dev = s - jnp.trace(s, axis1=-2, axis2=-1)[..., None, None] / 3.0 * jnp.eye(3, dtype=s.dtype)
    return _root(1.5 * jnp.sum(dev * dev, axis=(-2, -1)))


def _root(square):
    """The square root of ``square`` >= 0 with a finite gradient everywhere: zero where ``square`` is zero, the
    root and its derivatives elsewhere (the inner ``where`` keeps sqrt off zero, so that its derivative, which the
    outer ``where`` discards there, is never inf times zero). The safe norm of `von_mises`."""
    positive = square > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)


def _positive(size):
    """``size`` >= 0 where it is positive, 1 where it is zero: a divisor, finite with its gradient (the length of a
    vector that may vanish, the scale of a problem that nothing loads)."""
    return jnp.where(size > 0.0, size, 1.0)


def principal(t):
    """Principal values of the symmetric tensors ``t`` [..., 3, 3] -> [..., 3], from the largest to the smallest
    (sigma_1 >= sigma_2 >= sigma_3), by ``jnp.linalg.eigvalsh`` (which reads the lower triangle).

    Differentiable where the three values are distinct. Where two are equal (a uniaxial or a zero stress), they
    are not differentiable: JAX then returns a finite value, the derivative along one eigenvector picked in the
    double eigenspace, which is not a gradient.
    """
    return jnp.linalg.eigvalsh(jnp.asarray(t))[..., ::-1]
