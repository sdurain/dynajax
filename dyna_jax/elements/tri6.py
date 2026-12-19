"""Quadratic 6-node triangle (planar cell).

Node order is the one of VTK_QUADRATIC_TRIANGLE and Abaqus CPE6, CPS6 and CAX6: the three corners as in
tri3 (counter-clockwise), then the mid-edge nodes of the edges (0,1), (1,2), (2,0). Shape functions:
`reference.simplex_quadratic` (corners ``lam_i (2 lam_i - 1)``, mid-edges ``4 lam_i lam_j``).

The rule is Radon's 7-point rule, exact to degree 5, all points inside and all weights positive: on a
straight-edged cell it integrates the stiffness (degree 2) and the consistent mass (degree 4) exactly,
and in axisymmetry the mass ``rho N_a N_b r`` (degree 5) too.
"""
from __future__ import annotations

import numpy as np

from dyna_jax.elements import tri3

CORNERS = tri3.NODES
EDGES = ((0, 1), (1, 2), (2, 0))
#: Corners then mid-edge nodes, parent coordinates [6, 2].
NODES = np.vstack([CORNERS, [(CORNERS[i] + CORNERS[j]) / 2 for i, j in EDGES]])


def _rule() -> tuple[np.ndarray, np.ndarray]:
    """Radon's degree-5 rule: the centroid and two orbits of 3 points (barycentric (a, a, 1 - 2a))."""
    s = np.sqrt(15.0)
    barycentric, weights = [np.full(3, 1.0 / 3.0)], [9.0 / 80.0]
    for a, w in (((6.0 - s) / 21.0, (155.0 - s) / 2400.0), ((6.0 + s) / 21.0, (155.0 + s) / 2400.0)):
        for k in range(3):
            lam = np.full(3, a)
            lam[k] = 1.0 - 2.0 * a
            barycentric.append(lam)
            weights.append(w)
    return np.array(barycentric)[:, 1:], np.array(weights)     # parent coordinates (xi, eta) = lam_1, lam_2


#: Quadrature points [7, 2] and weights [7] (sum 1/2, the area of the unit triangle).
POINTS, WEIGHTS = _rule()
