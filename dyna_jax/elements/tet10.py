"""Quadratic 10-node tetrahedron.

Node order is the one of VTK_QUADRATIC_TETRA, Nastran CTETRA (10 nodes) and Abaqus C3D10: the four
corners as in tet4, then the mid-edge nodes of the edges (0,1), (1,2), (2,0), (0,3), (1,3), (2,3).
gmsh numbers the last two the other way round; meshio and the readers of `dyna_jax.exchange` give the
VTK order. Shape functions: `reference.simplex_quadratic` (corners ``lam_i (2 lam_i - 1)``, mid-edges
``4 lam_i lam_j``).

The strain is linear in a straight-edged cell, so the element represents bending without the
stiffness of tet4. The rule integrates the consistent mass exactly (degree 4, in fact degree 5) on
straight-edged cells: 14 points, all weights positive (Walkington's symmetric rule; values solved
from the moment equations to machine precision, exactness checked by the tests). The 4-point rule of
tet4 (degree 2) would integrate the stiffness of a straight-edged cell exactly but not its mass.
"""
from __future__ import annotations

import itertools

import numpy as np

#: Corners (as tet4) then mid-edge nodes, parent coordinates.
CORNERS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
NODES = np.vstack([CORNERS, [(CORNERS[i] + CORNERS[j]) / 2 for i, j in EDGES]])

# Degree-5 rule with 14 points: two orbits of 4 points (barycentric (a, a, a, 1 - 3a)) and one orbit of
# 6 points (barycentric (b, b, 1/2 - b, 1/2 - b)).
_A1, _W1 = 0.09273525031089085, 0.012248840519393544
_A2, _W2 = 0.31088591926330034, 0.018781320953002337
_B, _W3 = 0.4544962958743485, 0.007091003462847189


def _rule() -> tuple[np.ndarray, np.ndarray]:
    barycentric, weights = [], []
    for a, w in ((_A1, _W1), (_A2, _W2)):
        for k in range(4):
            lam = np.full(4, a)
            lam[k] = 1.0 - 3.0 * a
            barycentric.append(lam)
            weights.append(w)
    for i, j in itertools.combinations(range(4), 2):
        lam = np.full(4, 0.5 - _B)
        lam[[i, j]] = _B
        barycentric.append(lam)
        weights.append(_W3)
    return np.array(barycentric)[:, 1:], np.array(weights)     # parent coordinates (xi, eta, zeta) = lam_1..3


#: Quadrature points [14, 3] and weights [14] (sum 1/6, the volume of the unit tetrahedron).
POINTS, WEIGHTS = _rule()
