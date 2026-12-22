"""Two-node trusses and beams: the local frame, the local stiffness and mass, the passage to the global axes, the
section forces (task T04.6, decision ``docs/decisions/2026-12-11-beams-trusses.md``).

These cells have no isoparametric reference, as the discrete cells (`elements.discrete`): each function computes one
cell, in pure JAX, differentiable in the coordinates and every value; `model.Structure` maps them over a block of
cells (``jax.vmap``). Cell types (`TYPES`): ``bar2`` and ``beam2``, two nodes, which the readers give from the
truss, rod, bar and beam cards of the decks; ``Setup.elements(..., formulation="truss" | "beam")`` decides what they
compute, not their type (a ``bar2`` of a deck may carry a bending section: a beam). ``beam3`` (a quadratic beam, whose
node order is not checked) is not computed.

**The truss** (``formulation="truss"``): a bar in tension and compression along the line of its two nodes, n = (x_b -
x_a) / L, the translations of its nodes only (d per node): K = E A / L [[1, -1], [-1, 1]] (x) n n^T, the consistent
mass rho A L / 6 [[2, 1], [1, 2]] (x) I_d, the lumped one rho A L / 2 on each translation. Its section force is the
normal force N = E A / L n . (u_b - u_a), positive in tension.

**The beam** (``formulation="beam"``): the 3D Timoshenko beam of two nodes and six dofs per node (u_x, u_y, u_z, r_x,
r_y, r_z, small rotations about the global axes):

- **The local frame** (`frame`): e1 = (x_b - x_a) / L, e2 the part of the orientation vector v orthogonal to e1,
  normed, e3 = e1 x e2; R has the rows (e1, e2, e3), u_local = R u_global for the translations and the rotations of
  each node. v needs neither be unit nor orthogonal to the axis; one parallel to it (|v - (v . e1) e1| <= `PARALLEL`
  |v|) is refused by `model.Setup`.
- **The section** (principal axes, no product of inertia): ``area`` A, ``inertia_y`` I_y = int z^2 dA (the bending in
  the local plane (x, z), about y), ``inertia_z`` I_z = int y^2 dA (the plane (x, y), about z), ``torsion`` J the
  torsion constant of Saint-Venant (the stiffness G J; not the polar moment), ``shear_y``, ``shear_z`` the shear
  factors k_y, k_z (the shear areas k A; None: rigid in shear, Euler-Bernoulli). The material gives E, G = E / (2 (1 +
  nu)) and rho.
- **The local stiffness** [12, 12] (`beam_stiffness`; the 12 dofs: the 6 of the first node, then the 6 of the
  second): tension E A / L on (0, 6), torsion G J / L on (3, 9), and in each plane the bending of Timoshenko with the
  interdependent interpolation (Friedman and Kosmatka 1993), exact in statics for a constant section and loads at the
  nodes: phi = 12 E I / (k G A L^2) (0 without a shear factor), a = E I / ((1 + phi) L^3), the block
  a [[12, 6L, -12, 6L], [6L, (4 + phi) L^2, -6L, (2 - phi) L^2], [-12, -6L, 12, -6L], [6L, (2 - phi) L^2, -6L, (4 +
  phi) L^2]] on (v1, rz1, v2, rz2) = (1, 5, 7, 11) with I_z and phi_y = 12 E I_z / (k_y G A L^2), and on (w1, ry1, w2,
  ry2) = (2, 4, 8, 10) with I_y and phi_z, its terms 6L of the opposite sign: in the plane (x, z) the rotation r_y is
  -dw/dx (S = diag(1, -1, 1, -1)).
- **The consistent mass** [12, 12] (`beam_mass`): rho A L / 6 [[2, 1], [1, 2]] in tension, rho (I_y + I_z) L / 6
  [[2, 1], [1, 2]] in torsion (the polar moment of the section, J_0 = I_y + I_z), and in each plane int_0^L (rho A N^T
  N + rho I T^T T) dx with the interdependent shape functions of the deflection N and of the rotation T (Gauss-Legendre
  at 4 points, exact: N^T N is of degree 6); phi = 0 gives the matrices of Euler-Bernoulli with the rotary inertia.
- **The lumped mass** (`lumped_mass`, a choice of this library): rho A L / 2 on each translation of each node, and on
  its rotations the diagonal, in the global axes, of R^T diag(rho J_0 L / 2, rho I_y L / 2, rho I_z L / 2) R: each
  rotation receives its share of the inertia of the section, never a share of the mass of the bending (exact for a
  beam along a global axis; the trace kept for an inclined one).
- **The global axes** (`to_global`): K_g = T^T K_l T, T = blockdiag(R, R, R, R).
- **The section forces** (`section_forces`): f = K_l u_l at the two ends, exact for this beam without a distributed
  load; (N, V2, V3, T, M2, M3) at each end are the force and the moment that the part of the beam beyond a cut (towards
  the second node) exerts on the part before it, in the local axes (e1, e2, e3): -f[:6] at the first node, f[6:] at the
  second. N > 0 in tension; a cantilever from a (clamped) to b under a force P e2 at b has V2 = P and M3 = P L at a.

References: J.S. Przemieniecki, *Theory of Matrix Structural Analysis*, McGraw-Hill 1968, ch. 5 and 11 (the stiffness
and the mass of the beam with shear); Z. Friedman, J.B. Kosmatka, *An improved two-node Timoshenko beam finite
element*, Computers & Structures 47 (1993) 473-481, doi:10.1016/0045-7949(93)90243-7 (the interdependent
interpolation).
"""
# Its oracle in the tests: the beam of hytwin_solver (tests/data/hytwin_beam_reference.npz).
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from dyna_jax.elements.discrete import spring_matrix
from dyna_jax.elements.materials import _root

#: The cell types of the trusses and the beams.
TYPES = ("bar2", "beam2")
#: The cell types of each formulation of ``Setup.elements``: both take both (the formulation decides, not the type).
CELLS = {"truss": TYPES, "beam": TYPES}
#: The keywords of each formulation (the named values ``"<name>.<keyword>"``).
KEYWORDS = {"truss": ("area",),
            "beam": ("area", "inertia_y", "inertia_z", "torsion", "shear_y", "shear_z", "orientation")}
#: The keywords that each formulation needs (the shear factors are optional: without them, Euler-Bernoulli).
REQUIRED = {"truss": ("area",), "beam": ("area", "inertia_y", "inertia_z", "torsion", "orientation")}
#: An orientation is parallel to the axis of a beam when its part orthogonal to the axis is below this fraction of it.
PARALLEL = 1e-8

#: The local indices of the tension, the torsion and the bending in the planes (x, y) and (x, z) of a beam.
_AXIAL, _TORSION = np.array([0, 6]), np.array([3, 9])
_BENDING_XY, _BENDING_XZ = np.array([1, 5, 7, 11]), np.array([2, 4, 8, 10])
#: The signs of the plane (x, z), where r_y = -dw/dx.
_SIGNS_XZ = np.array([1.0, -1.0, 1.0, -1.0])
#: Gauss-Legendre at 4 points on [0, 1]: the points and the weights (the mass of the bending, exact).
_GAUSS = tuple(np.polynomial.legendre.leggauss(4) * np.array([[0.5], [0.5]]) + np.array([[0.5], [0.0]]))


def frame(x_e, orientation=None):
    """Return the local axes and the length of a truss or a beam.

    Parameters
    ----------
    x_e : array [2, d]
        The coordinates of the two nodes.
    orientation : array [3], optional
        A vector that sets the local y axis. Default None: a truss, its axis alone.

    Returns
    -------
    tuple
        ``(R, L)``: the rotation [3, 3] of rows (e1, e2, e3), or the unit vector e1 [d] of a truss, and the length.

    Notes
    -----
    See ``docs/guide/elements.md#beamframe``.
    """
    delta = x_e[1] - x_e[0]
    length = _root(jnp.sum(delta * delta, axis=-1))           # its gradient finite at zero length
    e1 = delta / jnp.where(length > 0.0, length, 1.0)
    if orientation is None:
        return e1, length
    v = jnp.asarray(orientation, dtype=e1.dtype)
    w = v - jnp.dot(v, e1) * e1
    w = w - jnp.dot(w, e1) * e1               # twice: orthogonal to the round-off also near `PARALLEL` (5.7e-9 once)
    size = _root(jnp.sum(w * w, axis=-1))
    e2 = w / jnp.where(size > 0.0, size, 1.0)
    return jnp.stack([e1, e2, jnp.cross(e1, e2)]), length


def truss_stiffness(x_e, E, area):
    """Return the stiffness matrix of a truss.

    Parameters
    ----------
    x_e : array [2, d]
        The coordinates of the two nodes.
    E : float
        Young's modulus (stress).
    area : float
        Area of the section.

    Returns
    -------
    array [2 d, 2 d]
        Node by node, in the global axes.

    Notes
    -----
    The stiffness [2 d, 2 d] of a truss of nodes ``x_e`` [2, d], node-major: E A / L [[n n^T, -n n^T], [-n n^T,
    n n^T]], n the unit vector of the first node to the second: the axial spring of stiffness E A / L
    (`elements.discrete.spring_matrix`).
    """
    return spring_matrix(x_e, E * area / frame(x_e)[1])


def truss_mass(x_e, rho, area, lumped: bool = False):
    """Return the mass matrix of a truss.

    Parameters
    ----------
    x_e : array [2, d]
        The coordinates of the two nodes.
    rho : float
        Density (mass per volume).
    area : float
        Area of the section.
    lumped : bool, default False
        A diagonal matrix, half of the mass on each node.

    Returns
    -------
    array [2 d, 2 d]
        Node by node, in the global axes.

    Notes
    -----
    The mass [2 d, 2 d] of a truss of nodes ``x_e`` [2, d], node-major: consistent rho A L / 6 [[2, 1], [1, 2]] (x)
    I_d, or with ``lumped`` diagonal, rho A L / 2 on each translation.
    """
    d = x_e.shape[-1]
    _, length = frame(x_e)
    m = rho * area * length
    shape = jnp.eye(2) / 2.0 if lumped else jnp.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
    return m * jnp.kron(shape, jnp.eye(d))


def axial_force(x_e, u_e, E, area):
    """Return the normal force of a truss.

    Parameters
    ----------
    x_e : array [2, d]
        The coordinates of the two nodes.
    u_e : array [2, d]
        The nodal displacements.
    E : float
        Young's modulus (stress).
    area : float
        Area of the section.

    Returns
    -------
    scalar array
        N, positive in tension.

    Notes
    -----
    The normal force N of a truss of nodes ``x_e`` [2, d] and displacements ``u_e`` [2, d]: E A / L n . (u_b -
    u_a), positive in tension.
    """
    n, length = frame(x_e)
    return E * area / length * jnp.dot(n, u_e[1] - u_e[0])


def _phi(length, E, G, area, inertia, shear):
    """phi = 12 E I / (k G A L^2) of the bending in one plane, 0 without a shear factor ``shear`` (None)."""
    if shear is None:
        return jnp.zeros_like(length)
    return 12.0 * E * inertia / (shear * G * area * length ** 2)


def _bending(length, EI, phi):
    """The local bending block [4, 4] of one plane, on (deflection, rotation) of the two nodes, in the plane (x, y)."""
    a = EI / ((1.0 + phi) * length ** 3)
    L, L2 = length, length ** 2
    return a * jnp.array([[12.0, 6.0 * L, -12.0, 6.0 * L],
                          [6.0 * L, (4.0 + phi) * L2, -6.0 * L, (2.0 - phi) * L2],
                          [-12.0, -6.0 * L, 12.0, -6.0 * L],
                          [6.0 * L, (2.0 - phi) * L2, -6.0 * L, (4.0 + phi) * L2]])


def _shape_functions(xi, length, phi):
    """The interdependent shape functions (N, T) [q, 4] of the deflection and of the rotation of the plane (x, y) at
    the reduced abscissas ``xi`` [q] in [0, 1] (Friedman and Kosmatka 1993): mu = 1 / (1 + phi), the shear strain
    dv/dx - theta constant over the cell; phi = 0 gives Hermite's polynomials and theta = dv/dx."""
    mu = 1.0 / (1.0 + phi)
    x, x2, x3 = xi, xi ** 2, xi ** 3
    L = length
    N = mu * jnp.stack([2.0 * x3 - 3.0 * x2 - phi * x + 1.0 + phi,
                        L * (x3 - (2.0 + phi / 2.0) * x2 + (1.0 + phi / 2.0) * x),
                        -(2.0 * x3 - 3.0 * x2 - phi * x),
                        L * (x3 - (1.0 - phi / 2.0) * x2 - (phi / 2.0) * x)], axis=-1)
    T = mu * jnp.stack([6.0 / L * (x2 - x), 3.0 * x2 - (4.0 + phi) * x + 1.0 + phi, -6.0 / L * (x2 - x),
                        3.0 * x2 - (2.0 - phi) * x], axis=-1)
    return N, T


def _bending_mass(length, rho_area, rho_inertia, phi):
    """The local bending mass [4, 4] of one plane: int_0^L (rho A N^T N + rho I T^T T) dx, Gauss-Legendre at 4 points
    (exact)."""
    points, weights = (jnp.asarray(a) for a in _GAUSS)
    N, T = _shape_functions(points, length, phi)
    return length * (rho_area * jnp.einsum("q,qa,qb->ab", weights, N, N)
                     + rho_inertia * jnp.einsum("q,qa,qb->ab", weights, T, T))


def _placed(blocks):
    """A [12, 12] matrix of the blocks ``((indices, block), ...)``, zero elsewhere."""
    out = jnp.zeros((12, 12), dtype=jnp.result_type(*(b for _, b in blocks)))
    for index, block in blocks:
        out = out.at[index[:, None], index[None, :]].set(block)
    return out


def beam_stiffness(length, E, G, area, inertia_y, inertia_z, torsion, shear_y=None, shear_z=None):
    """Return the stiffness matrix of a Timoshenko beam in its local axes.

    Parameters
    ----------
    length : float
        Length of the cell.
    E : float
        Young's modulus (stress).
    G : float
        Shear modulus (stress).
    area : float
        Area of the section.
    inertia_y, inertia_z : float
        Second moments of area about the local axes y and z (length^4).
    torsion : float
        Torsion constant of the section (length^4).
    shear_y, shear_z : float, optional
        Shear factors of the section. Default None: rigid in shear (Euler-Bernoulli).

    Returns
    -------
    array [12, 12]
        Symmetric; three translations and three rotations per node.

    Notes
    -----
    The local stiffness [12, 12] of a Timoshenko beam (see the module): tension, torsion and the bending of the two
    planes; ``shear_y``, ``shear_z`` the shear factors k (None: rigid in shear, Euler-Bernoulli). Symmetric, of rank 6
    (the rigid motions of the cell).
    """
    phi_y = _phi(length, E, G, area, inertia_z, shear_y)
    phi_z = _phi(length, E, G, area, inertia_y, shear_z)
    pair = jnp.array([[1.0, -1.0], [-1.0, 1.0]])
    signs = jnp.asarray(_SIGNS_XZ)
    return _placed(((_AXIAL, E * area / length * pair), (_TORSION, G * torsion / length * pair),
                    (_BENDING_XY, _bending(length, E * inertia_z, phi_y)),
                    (_BENDING_XZ, signs[:, None] * _bending(length, E * inertia_y, phi_z) * signs[None, :])))


def beam_mass(length, E, G, rho, area, inertia_y, inertia_z, shear_y=None, shear_z=None):
    """Return the consistent mass matrix of a Timoshenko beam in its local axes.

    Parameters
    ----------
    length : float
        Length of the cell.
    E : float
        Young's modulus (stress).
    G : float
        Shear modulus (stress).
    rho : float
        Density (mass per volume).
    area : float
        Area of the section.
    inertia_y, inertia_z : float
        Second moments of area about the local axes y and z (length^4).
    shear_y, shear_z : float, optional
        Shear factors of the section. Default None: rigid in shear (Euler-Bernoulli).

    Returns
    -------
    array [12, 12]
        Symmetric; three translations and three rotations per node.

    Notes
    -----
    The local consistent mass [12, 12] of a Timoshenko beam with its rotary inertia (see the module); phi depends on
    E, G, the section and the shear factors as in `beam_stiffness`. Symmetric, positive definite when rho > 0.
    """
    phi_y = _phi(length, E, G, area, inertia_z, shear_y)
    phi_z = _phi(length, E, G, area, inertia_y, shear_z)
    pair = jnp.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
    signs = jnp.asarray(_SIGNS_XZ)
    return _placed(((_AXIAL, rho * area * length * pair), (_TORSION, rho * (inertia_y + inertia_z) * length * pair),
                    (_BENDING_XY, _bending_mass(length, rho * area, rho * inertia_z, phi_y)),
                    (_BENDING_XZ, signs[:, None] * _bending_mass(length, rho * area, rho * inertia_y, phi_z)
                     * signs[None, :])))


def lumped_mass(rotation, length, rho, area, inertia_y, inertia_z):
    """Return the lumped mass of a beam in the global axes.

    Parameters
    ----------
    rotation : array [3, 3]
        The local axes as rows, from `frame`.
    length : float
        Length of the cell.
    rho : float
        Density (mass per volume).
    area : float
        Area of the section.
    inertia_y, inertia_z : float
        Second moments of area about the local axes y and z (length^4).

    Returns
    -------
    array [12]
        The diagonal.

    Notes
    -----
    The lumped mass of a beam [12], the diagonal of its 12 dofs in the global axes: rho A L / 2 on each translation,
    and on the rotations of each node the diagonal of R^T diag(rho J_0 L / 2, rho I_y L / 2, rho I_z L / 2) R, J_0 =
    I_y + I_z (``rotation`` R the frame of `frame`).
    """
    half = rho * length / 2.0
    local = half * jnp.stack([inertia_y + inertia_z, inertia_y, inertia_z])
    turning = jnp.einsum("ki,k->i", rotation ** 2, local)                  # diag(R^T D R)
    node = jnp.concatenate([jnp.full(3, half * area), turning])
    return jnp.concatenate([node, node])


def to_global(local, rotation):
    """Turn the matrix of a beam from its local axes to the global ones.

    Parameters
    ----------
    local : array [12, 12]
        The matrix in the local axes.
    rotation : array [3, 3]
        The local axes as rows, from `frame`.

    Returns
    -------
    array [12, 12]
        The matrix in the global axes.

    Notes
    -----
    The matrix of a beam in the global axes [12, 12]: T^T ``local`` T, T = blockdiag(R, R, R, R), R ``rotation``
    (`frame`).
    """
    T = jnp.kron(jnp.eye(4, dtype=rotation.dtype), rotation)
    return T.T @ local @ T


def section_forces(local, rotation, u_e):
    """Return the section forces of a beam at its two ends.

    Parameters
    ----------
    local : array [12, 12]
        The local stiffness, from `beam_stiffness`.
    rotation : array [3, 3]
        The local axes as rows, from `frame`.
    u_e : array [12]
        The global displacements and rotations of the two nodes.

    Returns
    -------
    array [2, 6]
        (N, V2, V3, T, M2, M3) at each end, in the local axes.

    Notes
    -----
    See ``docs/guide/elements.md#beamsection_forces``.
    """
    f = local @ (jnp.kron(jnp.eye(4, dtype=rotation.dtype), rotation) @ u_e)
    return jnp.stack([-f[:6], f[6:]])
