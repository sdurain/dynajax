"""Linear 4-node tetrahedron (constant strain).

Node order is the one of Nastran CTETRA (4 nodes), gmsh (element type 4) and VTK_TETRA: the volume is
positive when (x1 - x0, x2 - x0, x3 - x0) is right-handed. Shape functions: `reference.simplex_linear`,
``N = (1 - xi - eta - zeta, xi, eta, zeta)``.

The 4-point rule integrates the consistent mass exactly (degree 2); the stiffness only needs one
point, the extra points cost little. Like every constant-strain element, tet4 is stiff in bending.
"""
from __future__ import annotations

import numpy as np

#: Parent coordinates of the 4 nodes.
NODES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)

_A, _B = 0.5854101966249685, 0.1381966011250105
#: Degree-2 rule on the unit tetrahedron (4 points, weights sum to its volume 1/6).
POINTS = np.array([[_B, _B, _B], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A]])
WEIGHTS = np.full(4, 1.0 / 24.0)
