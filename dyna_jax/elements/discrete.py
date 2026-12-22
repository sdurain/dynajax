"""Discrete elements: the springs between two nodes (or a node and the ground) and the point masses.

These cells have no isoparametric reference: a spring is a stiffness matrix of the displacements of its nodes, a point
mass a diagonal block of the mass. The translations, and the rotations: a rotational stiffness about
the global axes between the rotations of the two nodes, an inertia about the global axes through the node. The
matrices are pure JAX functions of one cell, differentiable in the values and the coordinates;
`model.Structure` maps them over a block of cells.

Cell types (`CELLS`): ``formulation="spring"`` takes ``spring``, ``bush`` (two nodes) and ``spring1``, ``bush1`` (one
node, tied to the ground); ``formulation="point_mass"`` takes ``mass`` (one node). A spring of the axes of the model
only: the local frame of a bush of a file is not read (decision ``docs/decisions/2026-12-11-springs-masses.md``).

A spring of stiffness k along the unit vector n of its two nodes (``axial``) and k_x, k_y, k_z along the global axes
(``components``) has the stiffness K_s = k n n^T + diag(k_x, k_y, k_z) on the relative displacement u_b - u_a: the
element matrix is [[K_s, -K_s], [-K_s, K_s]] on (u_a, u_b), and K_s alone on u_a for a spring to the ground. A
point mass m adds m I to the diagonal block of its node (the same lumped and consistent). With rotations (6 dofs per
node: u_x, u_y, u_z, then the small rotations r_x, r_y, r_z about the global axes through the node) the spring adds
diag(k_rx, k_ry, k_rz) on the relative rotation r_b - r_a (the matrix [[K_s, -K_s], [-K_s, K_s]] of 6 x 6 blocks, the
translation and the rotation uncoupled: a spring of the axes; the coupling of a translation with a rotation is the
lever arm of a rigid link), the point mass diag(m, m, m, I_x, I_y, I_z), diagonal as its lumped mass. A
moment is the work conjugate of a rotation. Bathe, *Finite Element
Procedures*, Prentice Hall 1996 (the spring element, the lumped mass).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg

#: The cell types of each discrete formulation of ``Setup.elements``.
CELLS = {"spring": ("spring", "bush", "spring1", "bush1"), "point_mass": ("mass",)}
#: The keywords of each formulation (the named values ``"<name>.<keyword>"``): ``axial`` along the two nodes, the
#: stiffnesses along the axes ``x``, ``y``, ``z`` of the model; the mass of a point mass.
KEYWORDS = {"spring": ("axial", "x", "y", "z", "rx", "ry", "rz"),
            "point_mass": ("mass", "inertia_x", "inertia_y", "inertia_z")}
#: The keywords that give their nodes the rotations of the model (T04.3): the rotational stiffnesses of a spring and
#: the inertias of a point mass.
ROTATIONS = ("rx", "ry", "rz", "inertia_x", "inertia_y", "inertia_z")
#: Every discrete cell type.
TYPES = tuple(t for types in CELLS.values() for t in types)


def _stiffness(x_e, axial=None, components=None):
    """The stiffness K_s [d, d] of a spring on the relative displacement of its nodes.

    ``x_e`` the coordinates of its nodes [2, d] (the direction of ``axial`` is from the first to the second node;
    unused without ``axial``: a spring of zero length is then fine), ``axial`` the stiffness along it (a number, or
    None), ``components`` the stiffnesses along the axes [d] (or None). ``axial`` needs distinct nodes: the unit vector
    is Delta x / |Delta x|, differentiable in the coordinates away from zero length."""
    d = x_e.shape[-1]
    K = jnp.zeros((d, d), dtype=jnp.result_type(x_e, float))
    if axial is not None:
        delta = x_e[1] - x_e[0]
        n = delta / jnp.linalg.norm(delta)
        K = K + axial * jnp.outer(n, n)
    if components is not None:
        K = K + jnp.diag(components)
    return K


def spring_matrix(x_e, axial=None, components=None, rotations=None):
    """Return the stiffness matrix of a spring, between two nodes or to the ground.

    Parameters
    ----------
    x_e : array [m, d]
        The coordinates of its nodes, m = 2, or 1 to the ground.
    axial : float, optional
        The stiffness along the line of the two nodes (force per length).
    components : array [d], optional
        The stiffnesses along the global axes (force per length).
    rotations : array [3], optional
        The stiffnesses about the global axes (moment per radian), in a model with rotations.

    Returns
    -------
    array [m d, m d]
        Node by node; 6 dofs per node with ``rotations``.

    Notes
    -----
    See ``docs/guide/elements.md#discretespring_matrix``.
    """
    K = _stiffness(x_e if x_e.shape[0] == 2 else jnp.zeros((2, x_e.shape[-1]), x_e.dtype), axial, components)
    if rotations is not None:
        K = jax.scipy.linalg.block_diag(K, jnp.diag(rotations))
    if x_e.shape[0] == 1:
        return K
    return jnp.block([[K, -K], [-K, K]])


def point_mass_matrix(mass, dim: int, inertia=None):
    """Return the matrix of a point mass.

    Parameters
    ----------
    mass : float
        The mass.
    dim : int
        The number of translations, 2 or 3.
    inertia : array [3], optional
        The moments of inertia about the global axes, in a model with rotations.

    Returns
    -------
    array [d, d]
        Diagonal; [d + 3, d + 3] with ``inertia``.

    Notes
    -----
    The matrix of a point mass [d, d]: m I (the same on every translation of its node); with ``inertia`` [3] (a
    model with rotations, task T04.3) [d + 3, d + 3], diag(m I, I_x, I_y, I_z).
    """
    M = mass * jnp.eye(dim)
    if inertia is not None:
        M = jax.scipy.linalg.block_diag(M, jnp.diag(inertia))
    return M
