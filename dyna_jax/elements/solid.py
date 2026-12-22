"""Isoparametric solid elements, 3D and planar: geometry, stiffness and mass of a cell.

Automatic differentiation is used only at the material point. The law is a strain energy density
psi(eps); its tangent

    C_ijkl = d2 psi / d(grad u)_ij d(grad u)_kl        (psi evaluated on eps = sym(grad u))

is a 3x3x3x3 Hessian, cheap to differentiate. The element matrices are then explicit contractions
with the shape-function gradients (the structure of TensorMesh's ``Ba^T C Bb`` integrand):

    K_e[a i, b k] = sum_q dV_q  dN_a/dx_j  C_ijkl  dN_b/dx_l
    M_e[a i, b k] = sum_q dV_q  rho  N_a N_b  delta_ik

A nonlinear law will reuse the same code, with the stress (gradient of psi) and the tangent taken at
the current grad u of each point. The stresses of a displacement field are that gradient at the points
(`strain_and_stress`), with the law and the hypothesis that assemble K. Element vectors are node-major:
index ``d * node + component``, with ``d`` the dimension (3, or 2 for a planar cell).

Planar cells (quad4, quad8, tri3, tri6) carry two components (x, y) per node. Their displacement
gradient is completed to 3x3, so that the law psi(eps) of 3D serves as it is (`HYPOTHESES`):

* ``"plane_strain"``: eps_zz = 0 (the third row and column of grad u are zero);
* ``"plane_stress"``: sigma_zz = 0, eps_zz eliminated from the law (`materials.plane_stress`);
* ``"axisymmetric"``: x = r, y = z, and the hoop strain eps_tt = u_r / r is the third diagonal entry
  (``hoop``, the operator N_a / r at the points). The sums above gain its terms.

**The mean dilatation** (B-bar, solid cells): with ``mean`` [n_nodes, 3], the mean of the shape-function gradients
over the cell weighted by its integration weights (`_mean_gradients`: m_ak = sum_q dV_q dN_a/dx_k (q) / sum_q dV_q),
the dilatation tr(grad u) of each point is replaced by that of the mean, theta = sum_a m_a . u_a, and the shear and
the deviatoric strain stay those of the point (Hughes):

    grad u -> grad u + (theta - tr grad u) / 3 I,   B-bar_a[i, k] = B_a[i, k] + (m_ak - dN_a/dx_k) / 3 on the rows ii

The same kinematics serves the stiffness, the energy and the stresses (`_displacement_gradient`); the volumetric
locking of a nearly incompressible law is lifted (one pressure per cell), the patch test kept.

The integration weights dV carry the measure of the hypothesis (`measure`): 2 pi r in axisymmetry, the 360 degrees
convention of Abaqus and Ansys (stiffness, mass, forces and reactions are those of the whole revolution); in plane they
are per unit thickness, the thickness being a value of the elements that the caller applies (`model.Structure`).

The kernels take one cell, and the parameters of the law after the arrays of the cell, in the order of its
signature (``E, nu`` for `materials.isotropic_elastic`, the default ``density``; the nine of
`materials.orthotropic_elastic`), ``density``, ``hoop``, ``hypothesis``, ``mean`` and ``frame`` by keyword.

**The axes of the material** (``frame``, task T03.4, decision ``docs/decisions/2026-12-15-material-frames.md``): R
[3, 3], the axes x_m, y_m, z_m of the material as its columns, in the global axes, the same at every point of the cell
(a rectangular frame), or one per point [n_points, 3, 3] (a cylindrical frame, whose axes turn across the cell;
`_at_points`). The law is evaluated on the strain in these axes, R^T eps R (`_turned`), so that the density in the
global axes is psi(R^T eps R): its gradient is R sigma_m R^T and its Hessian the tangent turned, by the automatic
differentiation (no rotation of the Voigt matrices is written). The strain and the stress of `strain_and_stress` stay in
the global axes. A planar cell takes an R that keeps z (its third column e_z): the normal to the plane, or the hoop
direction of axisymmetry, so that the condensation of the plane stress (on eps_zz) is that of the material axes too.
None (the default): the law in the global axes, the computation of before, bit for bit.

`model.Structure` applies them to the blocks of its cells through the private `_block_geometry`,
`_stiffness_matrices` and `_mass_matrices` (one block: the cells of one elements declaration, one law and one type),
which add no formula: for a batch of independent cells, ``jax.vmap`` the kernel of one.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.elements.materials import _parameters, _plane_stress_strain, isotropic_elastic
from dyna_jax.elements.reference import ReferenceElement

#: Planar hypotheses (the planar ``formulation=`` of ``model.Setup.elements``); a 3D cell takes none (None).
HYPOTHESES = ("plane_strain", "plane_stress", "axisymmetric")


# ------------------------------------------------------------------------------------------ geometry
def geometry(ref: ReferenceElement, x_e):
    """Return the gradients of the shape functions and the integration weights of one cell.

    Parameters
    ----------
    ref : ReferenceElement
        The reference element, from `reference_element`.
    x_e : array [n_nodes, d]
        The coordinates of the nodes of the cell; (r, z) in axisymmetry.

    Returns
    -------
    tuple of array
        ``(dN_dx, dV)``: the gradients [n_points, n_nodes, d], and the weights times det(J) [n_points], a volume in 3D,
        an area for a planar cell (`measure` gives the factor of the hypothesis).
    """
    J = jnp.einsum("ai,qaj->qij", x_e, ref.dN)               # J_ij = dx_i / dxi_j
    dN_dx = jnp.einsum("qaj,qji->qai", ref.dN, jnp.linalg.inv(J))
    return dN_dx, ref.weights * jnp.linalg.det(J)


def measure(hypothesis, radius=None):
    """Return the factor of the integration weights of a planar or solid cell.

    Parameters
    ----------
    hypothesis : {"plane_strain", "plane_stress", "axisymmetric"} or None
        That of the planar model; None for a solid.
    radius : array, optional
        The radius of the points, in axisymmetry.

    Returns
    -------
    float or array
        1, or 2 pi r in axisymmetry.

    Notes
    -----
    Factor of the integration weights of a cell or a facet under ``hypothesis``: 1 in 3D (None) and in plane
    (per unit thickness: the thickness is a value of the elements, applied by the caller), ``2 pi r`` in
    axisymmetry (``radius`` of the points, 360 degrees).
    """
    if hypothesis is None:
        return 1.0
    if hypothesis not in HYPOTHESES:
        raise ValueError(f"hypothesis must be one of {HYPOTHESES} or None, got {hypothesis!r}")
    if hypothesis == "axisymmetric":
        return 2.0 * jnp.pi * radius
    return 1.0


@partial(jax.jit, static_argnums=(0, 2))
def _block_geometry(ref: ReferenceElement, coords, hypothesis=None):
    """`geometry` of every cell of a block, ``coords`` [n_cells, n_nodes, d], with the measure of the
    hypothesis: dN_dx [n_cells, n_points, n_nodes, d], dV [n_cells, n_points] (per unit thickness in plane), and the
    radius of the points [n_cells, n_points] in axisymmetry (None otherwise).

    Compiled once per reference element, hypothesis and block size (eager, every call recompiled its
    operations).
    """
    dN_dx, dV = jax.vmap(lambda x: geometry(ref, x))(coords)
    radius = jnp.einsum("qa,ca->cq", ref.N, coords[..., 0]) if hypothesis == "axisymmetric" else None
    return dN_dx, dV * measure(hypothesis, radius), radius


def jacobian_determinants(ref: ReferenceElement, coords: np.ndarray) -> np.ndarray:
    """Return det(J) at the quadrature points of cells, to check a mesh.

    Parameters
    ----------
    ref : ReferenceElement
        The reference element, from `reference_element`.
    coords : array [n_cells, n_nodes, d]
        The coordinates of the nodes of the cells (NumPy).

    Returns
    -------
    numpy.ndarray [n_cells, n_points]
        Positive for a valid cell.
    """
    return np.linalg.det(np.einsum("eai,qaj->eqij", coords, ref.dN))


# ----------------------------------------------------------------------------------- material point
def _turned(eps, frame):
    """The strains (or a stress) ``eps`` [..., 3, 3] in the axes of the material: R^T eps R, R = ``frame`` [..., 3, 3]
    (the axes of the material as its columns, in the global axes; its leading axes broadcast against those of
    ``eps``); ``eps`` itself when ``frame`` is None. With R = I, every entry is the one of ``eps`` exactly (a product
    by 1 and sums of zeros)."""
    if frame is None:
        return eps
    return jnp.einsum("...ji,...jk,...kl->...il", frame, eps, frame)


def _at_points(fn, frame, *arrays):
    """``fn(*point, R)`` mapped over the points of a cell (``jax.vmap`` over the leading axis of each of ``arrays``),
    R = ``frame``: the same at every point (None or [3, 3], closed over: the computation of before) or the axes of
    each point [n_points, 3, 3], mapped with them."""
    if frame is not None and frame.ndim == 3:
        return jax.vmap(fn)(*arrays, frame)
    return jax.vmap(lambda *point: fn(*point, frame))(*arrays)


def material_tangent(grad_u, *parameters, density=isotropic_elastic, frame=None):
    """Return the tangent of a law, the fourth-order elasticity tensor.

    Parameters
    ----------
    grad_u : array [3, 3]
        The displacement gradient where it is taken.
    *parameters : float
        The parameters of the law, in its order (``E, nu`` for the default).
    density : callable, default `materials.isotropic_elastic`
        The law: its strain energy per volume, ``density(eps, *parameters)``.
    frame : array [3, 3], optional
        The axes of the material as columns. Default None: the global axes.

    Returns
    -------
    array [3, 3, 3, 3]
        C, in the global axes.

    Notes
    -----
    See ``docs/guide/elements.md#solidmaterial_tangent``.
    """
    _check_parameters(density, parameters)
    psi = lambda G: density(_turned(0.5 * (G + G.T), frame), *parameters)
    return jax.hessian(psi)(grad_u)


def _check_parameters(density, parameters) -> None:
    """Refuse parameters that are not those of the law ``density`` (`materials._parameters`), by their number or a
    function among them: the options of the kernels (``density``, ``hoop``, ``hypothesis``, ``mean``) are keywords,
    and one given by position (``density``, then ``hoop``, after ``E, nu``) changes that number or passes a function.
    An array given by position in place of a parameter, with the right number, is not seen."""
    names = _parameters(density)
    if len(parameters) != len(names) or any(callable(p) for p in parameters):
        raise TypeError(f"the law {getattr(density, '__name__', density)!r} takes the {len(names)} parameters "
                        f"{list(names)} after the arrays of the cell, got {len(parameters)}; density=, hoop=, "
                        "hypothesis= and mean= are keywords")


def _displacement_gradient(dN_dx, u_e, hoop=None, mean=None):
    """(grad u)_ij = du_i / dx_j [n_points, 3, 3] of one cell, ``u_e`` [n_nodes, d]. A planar cell fills
    the in-plane block; its third diagonal entry is the hoop strain ``sum_a hoop_a u_a,r`` (axisymmetric)
    or 0. With ``mean`` [n_nodes, 3] (a solid cell, without ``hoop``: `_solid_only`; `_mean_gradients`), the
    dilatation of each point is that of the mean, ``sum_a mean_a . u_a`` (the mean dilatation: the module)."""
    G = jnp.einsum("ai,qaj->qij", u_e, dN_dx)
    d = dN_dx.shape[-1]
    if mean is not None:
        _solid_only(d, hoop)
        dilatation = jnp.sum(mean * u_e) - jnp.trace(G, axis1=-2, axis2=-1)          # [n_points]
        return G + dilatation[:, None, None] / 3.0 * jnp.eye(3, dtype=G.dtype)
    if d == 3:
        return G
    G = jnp.pad(G, ((0, 0), (0, 3 - d), (0, 3 - d)))
    return G if hoop is None else G.at[:, 2, 2].set(hoop @ u_e[:, 0])


def _strain(dN_dx, u_e, hoop=None, mean=None):
    """The small strain eps = sym(grad u) [n_points, 3, 3] of one cell at its points, completed to 3x3
    (`_displacement_gradient`)."""
    grad_u = _displacement_gradient(dN_dx, u_e, hoop, mean)
    return 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))


def _mean_gradients(dN_dx, dV):
    """The mean of the shape-function gradients over a cell, weighted by its integration weights: m_ak = sum_q dV_q
    dN_a/dx_k (q) / sum_q dV_q, [..., n_nodes, d] for dN_dx [..., n_points, n_nodes, d] and dV [..., n_points] (one
    cell or a block). The ``mean`` of the mean dilatation (the module): sum_a m_a . u_a is the mean of tr(grad u) over
    the cell, the integral of div u over its volume."""
    return jnp.einsum("...qaj,...q->...aj", dN_dx, dV) / jnp.sum(dV, axis=-1)[..., None, None]


def _solid_only(d: int, hoop) -> None:
    """Refuse the mean dilatation on a planar cell (dimension ``d``) and with a hoop strain: ``mean`` and ``hoop``
    exclude one another (the mean of a solid cell, the hoop strain of an axisymmetric one)."""
    if d != 3 or hoop is not None:
        raise ValueError(f"the mean dilatation (mean=) is that of a solid cell (3D), without hoop=; this cell has {d} "
                         "components" + (" and a hoop strain" if hoop is not None else ""))


# ----------------------------------------------------------------------------------- element matrices
def stiffness_matrix(dN_dx, dV, *parameters, density=isotropic_elastic, hoop=None, mean=None, frame=None):
    """Return the stiffness matrix of one cell for a linear law.

    Parameters
    ----------
    dN_dx : array [n_points, n_nodes, d]
        The gradients of the shape functions, from `geometry`.
    dV : array [n_points]
        The integration weights, from `geometry`.
    *parameters : float
        The parameters of the law, in its order (``E, nu`` for the default).
    density : callable, default `materials.isotropic_elastic`
        The law: its strain energy per volume, ``density(eps, *parameters)``.
    hoop : array [n_points, n_nodes], optional
        N_a / r, in axisymmetry only. Default None.
    mean : array [n_nodes, 3], optional
        The mean gradients of a solid cell, for the mean dilatation (B-bar). Default None: full integration.
    frame : array [3, 3] or [n_points, 3, 3], optional
        The axes of the material as columns. Default None: the global axes.

    Returns
    -------
    array [d n, d n]
        Symmetric, node by node.

    Notes
    -----
    See ``docs/guide/elements.md#solidstiffness_matrix``.
    """
    n, d = dN_dx.shape[1:]
    if frame is not None and frame.ndim == 3:
        C = jax.vmap(lambda R: material_tangent(jnp.zeros((3, 3), dN_dx.dtype), *parameters, density=density,
                                                frame=R))(frame)
        return _point_stiffness(dN_dx, dV, C, hoop, mean)
    C = material_tangent(jnp.zeros((3, 3), dN_dx.dtype), *parameters, density=density, frame=frame)
    K = jnp.einsum("qaj,ijkl,qbl,q->aibk", dN_dx, C[:d, :d, :d, :d], dN_dx, dV)
    if hoop is not None:
        cross = jnp.einsum("qaj,ij,qb,q->aib", dN_dx, C[:d, :d, 2, 2], hoop, dV)       # K[a i, b r]
        K = K.at[:, :, :, 0].add(cross).at[:, 0].add(jnp.transpose(cross, (2, 0, 1)))  # and K[a r, b k]
        K = K.at[:, 0, :, 0].add(C[2, 2, 2, 2] * jnp.einsum("qa,qb,q->ab", hoop, hoop, dV))
    if mean is not None:
        _solid_only(d, hoop)
        P = (mean[None] - dN_dx) / 3.0                                                 # [q, a, i]
        cross = jnp.einsum("qaj,ijrr,qbk,q->aibk", dN_dx, C, P, dV)                    # grad N : C : P I
        K = K + cross + jnp.transpose(cross, (2, 3, 0, 1)) + jnp.einsum("mmrr->", C) * jnp.einsum(
            "qai,qbk,q->aibk", P, P, dV)
    return K.reshape(d * n, d * n)


def _point_stiffness(dN_dx, dV, C, hoop=None, mean=None):
    """The stiffness [d n, d n] of one cell of a tangent per point, ``C`` [n_points, 3, 3, 3, 3] (the axes of a
    cylindrical frame at each point, `stiffness_matrix`): its contractions, the hoop and the mean dilatation terms
    with the tangent of each point."""
    n, d = dN_dx.shape[1:]
    K = jnp.einsum("qaj,qijkl,qbl,q->aibk", dN_dx, C[:, :d, :d, :d, :d], dN_dx, dV)
    if hoop is not None:
        cross = jnp.einsum("qaj,qij,qb,q->aib", dN_dx, C[:, :d, :d, 2, 2], hoop, dV)    # K[a i, b r]
        K = K.at[:, :, :, 0].add(cross).at[:, 0].add(jnp.transpose(cross, (2, 0, 1)))  # and K[a r, b k]
        K = K.at[:, 0, :, 0].add(jnp.einsum("q,qa,qb,q->ab", C[:, 2, 2, 2, 2], hoop, hoop, dV))
    if mean is not None:
        _solid_only(d, hoop)
        P = (mean[None] - dN_dx) / 3.0                                                 # [q, a, i]
        cross = jnp.einsum("qaj,qijrr,qbk,q->aibk", dN_dx, C, P, dV)                   # grad N : C : P I
        K = K + cross + jnp.transpose(cross, (2, 3, 0, 1)) + jnp.einsum(
            "qmmrr,qai,qbk,q->aibk", C, P, P, dV)
    return K.reshape(d * n, d * n)


def mass_matrix(N, dV, rho, dim: int):
    """Return the consistent mass matrix of one cell.

    Parameters
    ----------
    N : array [n_points, n_nodes]
        The shape functions at the points of the mass rule.
    dV : array [n_points]
        The integration weights of this rule.
    rho : float
        Density (mass per volume).
    dim : int
        The number of components, 2 or 3.

    Returns
    -------
    array [dim n, dim n]
        rho int N_a N_b dV times the identity of the components.
    """
    n = N.shape[1]
    scalar = jnp.einsum("qa,qb,q->ab", N, N, rho * dV)
    return jnp.einsum("ab,ik->aibk", scalar, jnp.eye(dim, dtype=dV.dtype)).reshape(dim * n, dim * n)


#: With the axes of the material per point (`_stiffness_matrices`), a chunk of cells is this times fewer cells per point
#: of their rule than one with a tangent per cell.
_POINT_CHUNK = 1


def _stiffness_matrices(dN_dx, dV, parameters, density=isotropic_elastic, hoop=None, mean=None, *, chunk: int = 16384,
                        frame=None):
    """Stiffness of every cell of a block, [n_cells, d n, d n] (by chunks of ``chunk`` cells); ``parameters`` the
    tuple of the parameters of the law, [n_cells] each; ``hoop`` [n_cells, n_points, n_nodes] or None; ``mean``
    [n_cells, n_nodes, 3] (the mean dilatation) or None; ``frame`` [n_cells, 3, 3] the axes of the material of each
    cell, [n_cells, n_points, 3, 3] those of each point, or None (the global axes). With axes per point, a tangent per
    point: the chunks have `_POINT_CHUNK` times fewer cells per point of the rule, so that the memory of a chunk stays
    that of the tangent once per cell."""
    if frame is not None and frame.ndim == 4:
        chunk = max(1, chunk // (_POINT_CHUNK * dV.shape[1]))
    fn = lambda args: stiffness_matrix(args[0], args[1], *args[2], density=density, hoop=args[3], mean=args[4],
                                       frame=args[5])
    return jax.lax.map(fn, (dN_dx, dV, tuple(parameters), hoop, mean, frame), batch_size=min(chunk, dV.shape[0]))


def _mass_matrices(ref: ReferenceElement, dV, rho):
    """Consistent mass of every cell of a block, [n_cells, d n, d n] (d = ``ref.dim``)."""
    return jax.vmap(lambda dv, r: mass_matrix(ref.N, dv, r, ref.dim))(dV, rho)


# ------------------------------------------------------------------------------------------ stresses
def strain_and_stress(dN_dx, u_e, *parameters, density=isotropic_elastic, hoop=None, hypothesis=None, mean=None,
                      frame=None):
    """Return the strain and the stress of one cell at its points.

    Parameters
    ----------
    dN_dx : array [n_points, n_nodes, d]
        The gradients of the shape functions, from `geometry`.
    u_e : array [n_nodes, d]
        The nodal displacements.
    *parameters : float
        The parameters of the law, in its order (``E, nu`` for the default).
    density : callable, default `materials.isotropic_elastic`
        The law: its strain energy per volume, ``density(eps, *parameters)``.
    hoop : array [n_points, n_nodes], optional
        N_a / r, in axisymmetry only. Default None.
    hypothesis : {"plane_strain", "plane_stress", "axisymmetric"}, optional
        That of the planar model. Default None: a solid.
    mean : array [n_nodes, 3], optional
        The mean gradients of a solid cell, for the mean dilatation (B-bar). Default None: full integration.
    frame : array [3, 3] or [n_points, 3, 3], optional
        The axes of the material as columns. Default None: the global axes.

    Returns
    -------
    tuple of array
        Strain and stress in the global axes, [n_points, 3, 3] each.

    Notes
    -----
    See ``docs/guide/elements.md#solidstrain_and_stress``.
    """
    _check_parameters(density, parameters)
    eps = _strain(dN_dx, u_e, hoop, mean)
    if hypothesis == "plane_stress":
        eps = _at_points(lambda e, R: _plane_stress_turned(density, e, parameters, R), frame, eps)
    return eps, _at_points(lambda e, R: jax.grad(lambda G: density(_turned(0.5 * (G + G.T), R), *parameters))(e),
                           frame, eps)


def _plane_stress_turned(density, eps, parameters, frame):
    """``eps`` [3, 3] with its zz entry that makes sigma_zz vanish (`materials._plane_stress_strain`), the law in the
    axes ``frame`` (None: the global ones): its zz entry is that of R^T eps R, R keeping z (a planar cell)."""
    if frame is None:
        return _plane_stress_strain(density, eps, *parameters)
    return eps.at[2, 2].set(_plane_stress_strain(density, _turned(eps, frame), *parameters)[2, 2])


# ------------------------------------------------------------------------------------------ energies
def strain_energy(dN_dx, dV, u_e, *parameters, density=isotropic_elastic, hoop=None, mean=None, frame=None):
    """Return the strain energy of one cell.

    Parameters
    ----------
    dN_dx : array [n_points, n_nodes, d]
        The gradients of the shape functions, from `geometry`.
    dV : array [n_points]
        The integration weights, from `geometry`.
    u_e : array [n_nodes, d]
        The nodal displacements.
    *parameters : float
        The parameters of the law, in its order (``E, nu`` for the default).
    density : callable, default `materials.isotropic_elastic`
        The law: its strain energy per volume, ``density(eps, *parameters)``.
    hoop : array [n_points, n_nodes], optional
        N_a / r, in axisymmetry only. Default None.
    mean : array [n_nodes, 3], optional
        The mean gradients of a solid cell, for the mean dilatation (B-bar). Default None: full integration.
    frame : array [3, 3] or [n_points, 3, 3], optional
        The axes of the material as columns. Default None: the global axes.

    Returns
    -------
    scalar array
        The sum over the points of psi dV.

    Notes
    -----
    See ``docs/guide/elements.md#solidstrain_energy``.
    """
    _check_parameters(density, parameters)
    eps = _turned(_strain(dN_dx, u_e, hoop, mean), frame)
    psi = jax.vmap(lambda e: density(e, *parameters))(eps)
    return jnp.sum(psi * dV)


# --------------------------------------------------------------------------------------------- loads
def nodal_volumes(ref: ReferenceElement, x_e, hypothesis=None):
    """Return the nodal volumes of one cell, int N_a dV.

    Parameters
    ----------
    ref : ReferenceElement
        The reference element, from `reference_element`.
    x_e : array [n_nodes, d]
        The coordinates of the nodes of the cell; (r, z) in axisymmetry.
    hypothesis : {"plane_strain", "plane_stress", "axisymmetric"}, optional
        That of the planar model: per unit thickness in plane, 2 pi r in axisymmetry. Default None: a solid cell.

    Returns
    -------
    array [n_nodes]
        The share of each node: a uniform force per volume ``b`` (``rho g`` for gravity) loads node ``a`` with ``b
        V_a``.

    Notes
    -----
    See ``docs/guide/elements.md#solidnodal_volumes``.
    """
    x_e = jnp.asarray(x_e)
    if x_e.shape != (ref.n_nodes, ref.dim):
        raise ValueError(f"a {ref.name} cell has [{ref.n_nodes}, {ref.dim}] node coordinates, got {x_e.shape}"
                         + (" (the nodes of a planar mesh: keep (x, y), [..., :2])" if ref.dim == 2 else ""))
    if ref.dim == 3 and hypothesis is not None:
        raise ValueError(f"hypothesis={hypothesis!r} is that of a planar cell; a solid cell takes None")
    _, dV = geometry(ref, x_e)
    radius = jnp.asarray(ref.N) @ x_e[:, 0] if hypothesis == "axisymmetric" else None
    return jnp.asarray(ref.N).T @ (dV * measure(hypothesis, radius))
