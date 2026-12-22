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
    """Return the coefficients of Lame, (lambda, mu).

    Parameters
    ----------
    E : float
        Young's modulus (stress).
    nu : float
        Poisson's ratio.

    Returns
    -------
    tuple
        ``(lambda, mu)``, in the unit of E.
    """
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def isotropic_elastic(eps, E, nu):
    """Return the strain energy per volume of the isotropic elastic law.

    Parameters
    ----------
    eps : array [3, 3]
        The strain tensor.
    E : float
        Young's modulus (stress).
    nu : float
        Poisson's ratio.

    Returns
    -------
    scalar array
        psi = lambda / 2 tr(eps)^2 + mu eps : eps.
    """
    lam, mu = lame(E, nu)
    return 0.5 * lam * jnp.trace(eps) ** 2 + mu * jnp.sum(eps * eps)


def orthotropic_elastic(eps, Ex, Ey, Ez, nu_xy, nu_yz, nu_xz, G_xy, G_yz, G_xz):
    """Return the strain energy per volume of the orthotropic elastic law.

    Parameters
    ----------
    eps : array [3, 3]
        The strain tensor, in the axes of the material.
    Ex, Ey, Ez : float
        Young's moduli.
    nu_xy, nu_yz, nu_xz : float
        Poisson's ratios, the first letter the loaded axis: nu_ij = -eps_j / eps_i under sigma_i.
    G_xy, G_yz, G_xz : float
        Shear moduli.

    Returns
    -------
    scalar array
        psi, in the unit of the moduli.

    Notes
    -----
    See ``docs/guide/elements.md#materialsorthotropic_elastic``.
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
    """Return a law condensed to plane stress.

    Parameters
    ----------
    density : callable
        A law of 3D, ``density(eps, *parameters)``, quadratic in eps.

    Returns
    -------
    callable
        The law of the same parameters that ignores eps_zz and gives sigma_zz = 0.

    Notes
    -----
    See ``docs/guide/elements.md#materialsplane_stress``.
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
    """Return the von Mises stress of symmetric tensors.

    Parameters
    ----------
    s : array [..., 3, 3]
        The stress tensors.

    Returns
    -------
    array [...]
        sqrt(3/2 dev(s) : dev(s)).

    Notes
    -----
    See ``docs/guide/elements.md#materialsvon_mises``.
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
    """Return the principal values of symmetric tensors, the largest first.

    Parameters
    ----------
    t : array [..., 3, 3]
        The tensors (the lower triangle is read).

    Returns
    -------
    array [..., 3]
        sigma_1 >= sigma_2 >= sigma_3.

    Notes
    -----
    See ``docs/guide/elements.md#materialsprincipal``.
    """
    return jnp.linalg.eigvalsh(jnp.asarray(t))[..., ::-1]
