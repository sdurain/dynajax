"""Oracle of the hex8 stiffness: the trilinear hexahedron written by hand in NumPy, in full integration and with the
mean dilatation (B-bar), for any 6 x 6 elastic matrix D.

The independent reference of the element matrices of the library (step B of the plan ``docs/plans/2026-11-27-pin-
disc.md``, decision ``docs/decisions/2026-11-27-pin-disc.md``; the oracle of step 0, ``prototypes/pindisc_transient/
checks/bbar_disc.py``, which reproduces the stiffness exported by ANSYS on the pin-disc at the round-off): nothing of
``dyna_jax.elements``, no automatic differentiation, the strain matrix B of 6 rows written out.

* The rule: 2 x 2 x 2 Gauss points at +- 1 / sqrt(3), weights 1; the corners in the hex8 order of the library (VTK:
  the bottom face counter-clockwise seen from above, then the top face).
* B [6, 24] at each point: the strains xx, yy, zz, xy, yz, xz, the shears engineering (gamma = 2 eps); the dofs node
  by node, x, y, z.
* With ``bbar``, the mean dilatation: on the three normal rows i of node a, B-bar_a[i, k] = B_a[i, k] + (m_ak -
  dN_a/dx_k) / 3 for k = x, y, z, m_ak the mean of dN_a/dx_k over the cell weighted by det J (the sum over the points
  of det J dN_a/dx_k over that of det J); the shear rows unchanged.
* K_e = sum over the points of det J B^T D B; `assembled` sums them on the dofs 3 node + component.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

#: The parent coordinates of the 8 corners, in the node order of the library.
CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
#: The 8 Gauss points of the 2 x 2 x 2 rule (weights 1).
POINTS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float) / np.sqrt(3.0)


def isotropic(E, nu) -> np.ndarray:
    """D [6, 6] of isotropic elasticity (engineering shears), ``E`` and ``nu`` numbers or arrays [c] (then [c, 6,
    6])."""
    E, nu = np.asarray(E, dtype=float), np.asarray(nu, dtype=float)
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros(np.broadcast(E, nu).shape + (6, 6))
    D[..., :3, :3] = lam[..., None, None]
    D[..., np.arange(3), np.arange(3)] += 2 * mu[..., None]
    D[..., np.arange(3, 6), np.arange(3, 6)] = mu[..., None]
    return D


def strain_matrices(x: np.ndarray, bbar: bool) -> tuple:
    """(B [c, 8, 6, 24], det J [c, 8]) of the cells of corners ``x`` [c, 8, 3], with the mean dilatation if
    ``bbar``."""
    dN = np.empty((8, 8, 3))                                    # dN_a / dxi_k at each point [p, a, k]
    for k in range(3):
        others = [m for m in range(3) if m != k]
        dN[:, :, k] = CORNERS[None, :, k] / 8.0 * np.prod(1.0 + CORNERS[None, :, others] * POINTS[:, None, others],
                                                          axis=2)
    J = np.einsum("pak,cai->cpik", dN, x)                       # dx_i / dxi_k
    det = np.linalg.det(J)
    if (det <= 0.0).any():
        raise ValueError("a cell has a non-positive Jacobian")
    b = np.einsum("pak,cpki->cpai", dN, np.linalg.inv(J))       # dN_a / dx_i [c, p, a, i]
    B = np.zeros(b.shape[:2] + (6, 8, 3))
    for i in range(3):
        B[:, :, i, :, i] = b[..., i]
    if bbar:
        mean = np.einsum("cpai,cp->cai", b, det) / det.sum(axis=1)[:, None, None]
        for i in range(3):
            B[:, :, i] += (mean[:, None] - b) / 3.0
    B[:, :, 3, :, 0], B[:, :, 3, :, 1] = b[..., 1], b[..., 0]
    B[:, :, 4, :, 1], B[:, :, 4, :, 2] = b[..., 2], b[..., 1]
    B[:, :, 5, :, 0], B[:, :, 5, :, 2] = b[..., 2], b[..., 0]
    return B.reshape(*B.shape[:3], 24), det


def element_stiffness(x: np.ndarray, D: np.ndarray, bbar: bool = False) -> np.ndarray:
    """K_e [c, 24, 24] of the cells of corners ``x`` [c, 8, 3], ``D`` [6, 6] or one per cell [c, 6, 6]."""
    B, det = strain_matrices(x, bbar)
    D = np.broadcast_to(D, (x.shape[0], 6, 6))
    return np.einsum("cpsa,cst,cptb,cp->cab", B, D, B, det, optimize=True)


def assembled(conn: np.ndarray, K_e: np.ndarray, n_nodes: int) -> sp.csr_matrix:
    """The sum of the element matrices ``K_e`` [c, 24, 24] of the cells ``conn`` [c, 8] on the dofs 3 node +
    component, [3 n_nodes, 3 n_nodes] (SciPy CSR)."""
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(-1, 24)
    rows, cols = np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()
    return sp.csr_matrix((K_e.ravel(), (rows, cols)), shape=(3 * n_nodes, 3 * n_nodes))
