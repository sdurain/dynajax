"""Quadratic 8-node serendipity quadrilateral (planar cell).

Node order is the one of VTK_QUADRATIC_QUAD and Abaqus CPE8, CPS8 and CAX8: the four corners as in
quad4 (counter-clockwise), then the mid-edge nodes of the edges (0,1), (1,2), (2,3), (3,0). Shape
functions: `reference.hypercube_serendipity` (corners ``(1 + xi xi_a)(1 + eta eta_a)(xi xi_a + eta eta_a - 1)
/ 4``, mid-edges ``(1 - xi_d^2)(1 + xi_e xi_a[e]) / 2``).

Like hex20, the space contains every complete quadratic polynomial: a parallelogram cell represents pure
bending exactly. Full integration is the 3x3 Gauss rule; the reduced 2x2 rule (``reference_element("quad8",
order=2)``, declared by ``model.Setup.elements(..., integration="reduced")``) gives a stiffness with a spurious
zero-energy mode for a cell alone.
"""
from __future__ import annotations

import numpy as np

from dyna_jax.elements import quad4

CORNERS = quad4.NODES
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
#: Corners then mid-edge nodes, parent coordinates [8, 2].
NODES = np.vstack([CORNERS, [(CORNERS[i] + CORNERS[j]) / 2 for i, j in EDGES]])
