"""Trilinear 8-node hexahedron.

Node order is the one of Nastran CHEXA, gmsh (element type 5) and VTK_HEXAHEDRON: nodes 0-3 go
around the bottom face (zeta = -1) counter-clockwise seen from above, nodes 4-7 sit above them.
Shape functions: `reference.hypercube_linear`, ``N_a = (1 + xi_a xi) (1 + eta_a eta) (1 + zeta_a zeta) / 8``.

With full 2x2x2 integration (`reference_element("hex8")`) this element is exact for constant strain states but locks in
bending (shear locking): thin parts need several elements through the thickness.
"""
from __future__ import annotations

import numpy as np


#: Parent coordinates of the 8 nodes.
NODES = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float64)
