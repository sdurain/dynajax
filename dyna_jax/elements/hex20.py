"""Quadratic 20-node serendipity hexahedron.

Node order is the one of VTK_QUADRATIC_HEXAHEDRON and Abaqus C3D20: the eight corners as in hex8,
then the mid-edge nodes of the bottom edges (0,1), (1,2), (2,3), (3,0), of the top edges (4,5), (5,6),
(6,7), (7,4), and of the vertical edges (0,4), (1,5), (2,6), (3,7). Nastran CHEXA (20 nodes) puts the
vertical edges before the top ones: its reader in `dyna_jax.exchange` permutes to this order.

Shape functions (`reference.hypercube_serendipity`), node ``a`` at parent coordinates ``xi_a`` in [-1, 1]^3:

* corner: ``N = (1 + xi xi_a)(1 + eta eta_a)(1 + zeta zeta_a)(xi xi_a + eta eta_a + zeta zeta_a - 2) / 8``;
* mid-edge along direction d (``xi_a[d] = 0``): ``N = (1 - xi_d^2) prod_{e != d} (1 + xi_e xi_a[e]) / 4``.

The space contains every complete quadratic polynomial: a parallelepiped cell represents pure
bending exactly. Full integration is the 3x3x3 Gauss rule; the reduced 2x2x2 rule (``reference_element("hex20",
order=2)``, declared by ``model.Setup.elements(..., integration="reduced")``) gives a stiffness with spurious
zero-energy modes for a cell alone and for a column of cells one cell across.
"""
from __future__ import annotations

import numpy as np

from dyna_jax.elements import hex8

CORNERS = hex8.NODES
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
#: Corners then mid-edge nodes, parent coordinates [20, 3].
NODES = np.vstack([CORNERS, [(CORNERS[i] + CORNERS[j]) / 2 for i, j in EDGES]])
