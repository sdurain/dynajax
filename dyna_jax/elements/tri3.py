"""Linear 3-node triangle (planar cell, constant strain in plane).

Node order is the one of VTK_TRIANGLE and Abaqus CPE3, CPS3 and CAX3: counter-clockwise in the (x, y)
plane, which gives a positive Jacobian. Shape functions: `reference.simplex_linear`,
``N = (1 - xi - eta, xi, eta)``.

The 3-point rule (degree 2, interior points, equal weights) integrates the consistent mass of a plane
cell exactly; the stiffness only needs one point. In axisymmetry the mass integrand ``rho N_a N_b r`` has
degree 3: the rule gives the total mass exactly (degree 1), not each entry. Like tet4, tri3 is stiff in
bending.
"""
from __future__ import annotations

import numpy as np

#: Parent coordinates of the 3 nodes.
NODES = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)

#: Degree-2 rule on the unit triangle (3 points, weights sum to its area 1/2).
POINTS = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
WEIGHTS = np.full(3, 1.0 / 6.0)
