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
    """Return the area elements and the outward normals of one facet of a solid cell at its points.

    Parameters
    ----------
    ref : ReferenceElement
        That of the facet, ``reference_element("tri3" | "quad4" | "tri6" | "quad8")``.
    x_e : array [n_nodes, 3]
        The coordinates of its nodes, in the order of `model.Boundary.facets`.

    Returns
    -------
    tuple of array
        ``(dS, normal)``: the weights times the area element [n_points], whose sum is the area, and the unit normals
        [n_points, 3], outward of the cell that owns the facet.

    Notes
    -----
    The facet has a non-zero area at its points (the face of a cell of positive Jacobian): the normal divides by
    it. `area_vectors` does not, on a facet of a solid cell.
    """
    density = _normal_density(ref, jnp.asarray(x_e))
    area = jnp.linalg.norm(density, axis=-1)
    return ref.weights * area, density / area[:, None]


def area_vectors(ref: ReferenceElement, x_e, hypothesis=None):
    """Return the nodal area vectors of one facet, int N_a n dS.

    Parameters
    ----------
    ref : ReferenceElement
        That of the facet: a segment (``"line2"``, ``"line3"``) for a planar cell, ``"tri3"``, ``"tri6"``, ``"quad4"``
        or ``"quad8"`` for a solid cell.
    x_e : array [n_nodes, d]
        The coordinates of its nodes, in the order of `model.Boundary.facets`; (r, z) in axisymmetry.
    hypothesis : {"plane_strain", "plane_stress", "axisymmetric"}, optional
        That of the planar cell: per unit thickness in plane, 2 pi r in axisymmetry. Default None: a solid cell.

    Returns
    -------
    array [n_nodes, d]
        A uniform pressure ``p`` (positive when it pushes on the facet) loads node ``a`` with the force ``-p A_a``.

    Notes
    -----
    See ``docs/guide/elements.md#surfacearea_vectors``.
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
