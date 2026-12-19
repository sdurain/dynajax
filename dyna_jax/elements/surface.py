"""Facets of the solid cells (tri3, quad4, tri6, quad8 in 3D), and the integral of a pressure over a facet.

A facet of a solid cell is a surface in 3D. Its parent domain, its shape functions and its rule are those of
the planar cell of the same type (`reference_element("tri3" | "quad4" | "tri6" | "quad8")`), with three
coordinates per node instead of two. Its nodes come in the order of `model.Boundary.facets`: the corners
counter-clockwise seen from outside the cell (the right-hand rule, as ``exchange.FACES``), then the mid-side
nodes from the first corner to the second, and so on (the VTK order, that of `tri6.EDGES` and `quad8.EDGES`).
The tangents ``t_xi = dx / dxi`` and ``t_eta = dx / deta`` then give the outward normal ``t_xi x t_eta``
(`geometry`). The facets of the planar cells are the segments of `segment` (`segment.geometry`).

`area_vectors` is the integral ``A_a = int N_a n dS`` over one facet of either dimension: a uniform pressure
``p`` loads node ``a`` with ``-p A_a``. The rule of each facet type integrates it exactly on any facet of that
type, curved or warped (the integrand ``N_a t_xi x t_eta`` is a polynomial: degree 1 on a tri3, 4 on a tri6,
2 and 5 per direction on a quad4 and a quad8), and on any segment of a planar cell, in axisymmetry too. The
area itself, ``sum dS``, is exact on flat facets only (the norm of the normal is not a polynomial).
"""
from __future__ import annotations

import jax.numpy as jnp

from dyna_jax.elements import segment
from dyna_jax.elements.reference import ReferenceElement


def _normal_density(ref: ReferenceElement, x_e):
    """``t_xi x t_eta`` [n_points, 3] of one facet of a solid cell at the points of ``ref``: the outward normal
    times the area element of the parent coordinates."""
    if ref.dim != 2 or x_e.shape != (ref.n_nodes, 3):
        raise ValueError("a facet of a solid cell has a triangle or quadrilateral reference and "
                         f"[{ref.n_nodes}, 3] node coordinates, got the reference {ref.name!r} "
                         f"(dimension {ref.dim}) and {x_e.shape}")
    tangents = jnp.einsum("ai,qaj->qji", x_e, ref.dN)               # [n_points, 2, 3]: dx / dxi, dx / deta
    return jnp.cross(tangents[:, 0], tangents[:, 1])


def geometry(ref: ReferenceElement, x_e):
    """Area element and outward normal of one facet of a solid cell at its quadrature points.

    Parameters
    ----------
    ref : reference element of the facet type, `reference_element("tri3" | "quad4" | "tri6" | "quad8")`
    x_e : [n_nodes, 3] node coordinates of the facet, in the order of `model.Boundary.facets`

    Returns
    -------
    dS : [n_points], quadrature weight times the area element |t_xi x t_eta|: their sum is the area of the
        facet
    normal : [n_points, 3], unit normal t_xi x t_eta / |t_xi x t_eta|, outward of the cell that owns the facet

    The facet has a non-zero area at its points (the face of a cell of positive Jacobian): the normal divides by
    it. `area_vectors` does not, on a facet of a solid cell.
    """
    density = _normal_density(ref, jnp.asarray(x_e))
    area = jnp.linalg.norm(density, axis=-1)
    return ref.weights * area, density / area[:, None]


def area_vectors(ref: ReferenceElement, x_e, hypothesis=None):
    """The nodal area vectors ``A_a = int N_a n dS`` of one facet, [n_nodes, d]: a uniform pressure ``p`` (positive
    when it pushes on the facet) loads node ``a`` with the force ``-p A_a``; their sum is the vector area
    ``int n dS``, and ``sum_a x_a . A_a`` is ``int x . n dS``.

    Parameters
    ----------
    ref : reference element of the facet type: a segment (``"line2"``, ``"line3"``) for a planar cell, a
        triangle or a quadrilateral (``"tri3"``, ``"tri6"``, ``"quad4"``, ``"quad8"``) for a solid cell
    x_e : [n_nodes, d] node coordinates of the facet, d = ``ref.dim + 1``: (x, y), or (r, z) in axisymmetry, for a
        segment, (x, y, z) for a facet of a solid cell; in the order of `model.Boundary.facets`
    hypothesis : that of the planar cell (`solid.HYPOTHESES`): per unit thickness in plane (the thickness is
        applied by the caller), ``2 pi r`` in axisymmetry (the whole revolution, as `solid.measure`); None for a
        facet of a solid cell (and accepted for a segment: per unit thickness)

    The rule of each facet type integrates ``A_a`` exactly (see the module). Over a closed skin, to round-off:
    ``sum x_a . A_a`` is ``d`` times the volume it encloses (the area per unit thickness in plane), 3 times the
    volume of revolution in axisymmetry; the vector areas sum to zero in 3D and in plane, but not in
    axisymmetry, where the radial components sum to the integral of div e_r = 1 / r over the volume, ``2 pi``
    times the area of the section (the axial ones to zero).

    The facet has a non-zero area at its points (the face of a cell of positive Jacobian): `geometry` and
    `segment.geometry` divide by it.
    """
    x_e = jnp.asarray(x_e)
    if ref.dim == 1:
        if x_e.shape != (ref.n_nodes, 2):
            raise ValueError(f"a segment of a planar cell has [{ref.n_nodes}, 2] node coordinates, got "
                             f"{x_e.shape} (the nodes of a planar mesh: keep (x, y), [..., :2])")
        dS, normal = segment.geometry(ref, x_e, hypothesis)
        return jnp.einsum("qa,q,qi->ai", ref.N, dS, normal)
    density = _normal_density(ref, x_e)                            # checks the reference and the coordinates
    if hypothesis is not None:
        raise ValueError(f"hypothesis={hypothesis!r} is that of a planar cell; a facet of a solid cell "
                         "takes None")
    return jnp.einsum("qa,q,qi->ai", ref.N, ref.weights, density)
