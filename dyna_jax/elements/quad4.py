"""Bilinear 4-node quadrilateral (planar cell).

Node order is the one of VTK_QUAD, Abaqus CPE4, CPS4 and CAX4, Nastran CQUAD4: counter-clockwise in the
(x, y) plane, which gives a positive Jacobian. Shape functions: `reference.hypercube_linear`,
``N_a = (1 + xi_a xi) (1 + eta_a eta) / 4``.

The planar hypothesis (plane strain, plane stress, axisymmetric) is not a property of the cell: it is
declared by the formulation of the cells, ``model.Setup.elements(..., formulation=...)``. Full 2x2
integration: exact for constant strain states, stiff in bending like hex8 (shear locking).
"""
from __future__ import annotations

import numpy as np


#: Parent coordinates of the 4 nodes, counter-clockwise.
NODES = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
