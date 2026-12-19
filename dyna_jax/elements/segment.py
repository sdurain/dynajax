"""Segments, the facets of the planar cells: line2 and line3.

line2 has its two ends at xi = -1, 1; line3 its ends, then its middle at xi = 0 (VTK_QUADRATIC_EDGE).
Shape functions: `reference.hypercube_linear` and `reference.hypercube_serendipity` in one dimension
(the Lagrange polynomials of the nodes); Gauss rules of 2 and 3 points by default (exact to degree 3 and 5):
``reference_element("line2" | "line3", order=None)``.

The facets of a planar mesh are those of ``model.Mesh.boundary()``: each goes from its first to its second node
counter-clockwise around its cell (the edges of `quad8.EDGES` and `tri6.EDGES`, in the order of ``exchange.FACES``),
then its middle, so that the outward normal is the tangent turned clockwise (`geometry`).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from dyna_jax.elements.reference import ReferenceElement
from dyna_jax.elements.solid import measure

#: Parent coordinates of the nodes of each segment type: ends, then middle.
NODES = {"line2": np.array([[-1.0], [1.0]]), "line3": np.array([[-1.0], [1.0], [0.0]])}


def geometry(ref: ReferenceElement, x_e, hypothesis=None):
    """Measure and outward normal of one facet at its quadrature points.

    Parameters
    ----------
    ref : reference segment (``reference_element("line2" | "line3")``)
    x_e : [n_nodes, 2] node coordinates of the facet (x, y; r, z in axisymmetry), in the order of
        `model.Boundary.facets`
    hypothesis : that of the cells (`solid.measure`): per unit thickness in plane (the thickness, a value of the
        elements, is applied by the caller), 2 pi r in axisymmetry (360 degrees)

    Returns
    -------
    dS : [n_points], quadrature weight times the length element |dx / dxi| times the measure
    normal : [n_points, 2], unit normal, the tangent turned clockwise (outward for a facet of `model.Mesh.boundary`)
    """
    tangent = jnp.einsum("ai,qa->qi", x_e, ref.dN[..., 0])                  # dx / dxi
    length = jnp.linalg.norm(tangent, axis=-1)
    normal = jnp.stack([tangent[:, 1], -tangent[:, 0]], axis=-1) / length[:, None]
    radius = jnp.asarray(ref.N) @ x_e[:, 0]
    return ref.weights * length * measure(hypothesis, radius), normal
