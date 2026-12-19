"""Finite elements: reference elements (shape functions, quadrature), constitutive laws and element matrices.

Solid cells: hex8, tet4 (linear), hex20, tet10 (quadratic). Planar cells: quad4, tri3 (linear), quad8,
tri6 (quadratic), under a hypothesis of `solid.HYPOTHESES` (plane strain, plane stress, axisymmetric).
Facets of the planar cells: the segments line2, line3 (`segment`); of the solid cells: tri3, quad4, tri6, quad8 in
3D (`surface`, on the references of the planar cells). Node order of VTK. The nodes of the facets of a mesh, and the
face number of each in its cell, are those of ``model.Mesh.boundary()``. The penalty law of contact, Coulomb's
friction and the one projection of a point on a facet (`contact`), with which `model.contact` finds its pairs. The shape
functions take NumPy points (host tables) or JAX arrays (differentiable: `reference`).

`reference_element(cell_type, order=None)` is the one entry to the reference element of a type (its parent nodes,
shape functions and quadrature rule): the modules of the types hold their tables (``NODES``, ``EDGES``, the rules
of the simplices).

The integrals of the distributed loads, on one facet or one cell: `surface.area_vectors`, ``int N_a n dS`` (a
pressure), and `solid.nodal_volumes`, ``int N_a dV`` (a force per unit volume, gravity).

A constitutive law is a strain energy density psi(eps) (`materials`). The element kernels (`solid`)
differentiate it only at the material point (stress and tangent), then contract with the shape
function gradients explicitly.

The two-node trusses and beams (`beam`, task T04.6): cells ``bar2`` and ``beam2`` without an isoparametric reference, a
truss in tension and compression, a 3D Timoshenko beam of six dofs per node.

The shells (`shell`): the surface cells in 3D, six dofs per node, membrane and bending of Reissner-Mindlin without
locking: flat facets on ``quad4`` and ``tri3`` (task T04.4), curved on ``quad8`` and ``tri6`` (task T04.5).
"""
from numbers import Integral as _Integral

from dyna_jax.elements import (beam, contact, discrete, hex8, hex20, materials, quad4, quad8, segment, shell, solid,
                               surface, tet4, tet10, tri3, tri6)
from dyna_jax.elements import reference as _reference
from dyna_jax.elements.reference import ReferenceElement

_linear, _serendipity = _reference.hypercube_linear, _reference.hypercube_serendipity

#: Cell type -> (parent nodes, shape functions, rule): the default number of Gauss points per direction of a
#: hypercube (its full integration), or the one rule (points, weights) of a simplex.
_ELEMENTS = {"hex8": (hex8.NODES, _linear, 2), "hex20": (hex20.NODES, _serendipity, 3),
             "quad4": (quad4.NODES, _linear, 2), "quad8": (quad8.NODES, _serendipity, 3),
             "line2": (segment.NODES["line2"], _linear, 2),
             "line3": (segment.NODES["line3"], _serendipity, 3),
             "tet4": (tet4.NODES, _reference.simplex_linear, (tet4.POINTS, tet4.WEIGHTS)),
             "tet10": (tet10.NODES, _reference.simplex_quadratic, (tet10.POINTS, tet10.WEIGHTS)),
             "tri3": (tri3.NODES, _reference.simplex_linear, (tri3.POINTS, tri3.WEIGHTS)),
             "tri6": (tri6.NODES, _reference.simplex_quadratic, (tri6.POINTS, tri6.WEIGHTS))}


def reference_element(cell_type: str, order: int | None = None) -> ReferenceElement:
    """Return the reference element of a cell type: parent nodes, shape functions and quadrature rule.

    Parameters
    ----------
    cell_type : str
        ``"hex8"``, ``"hex20"``, ``"tet4"``, ``"tet10"`` (solids), ``"quad4"``, ``"quad8"``, ``"tri3"``, ``"tri6"``
        (planar), ``"line2"``, ``"line3"`` (segments).
    order : int, optional
        Gauss-Legendre points per direction of a hexahedron, quadrilateral or segment. Default: the full rule (2 for
        hex8, quad4, line2; 3 for hex20, quad8, line3). A triangle or tetrahedron has one rule and takes none.

    Returns
    -------
    ReferenceElement
        ``.dim`` tells a solid (3) from a planar cell (2) and a segment (1). Another rule: ``dataclasses.replace(ref,
        points=..., weights=...)``.

    Notes
    -----
    See ``docs/guide/numerics.md#reference_element``.

    Examples
    --------
    >>> ref = dj.elements.reference_element("hex20", order=2)
    """
    if cell_type not in _ELEMENTS:
        raise ValueError(f"unknown cell type {cell_type!r}; available: {sorted(_ELEMENTS)}")
    nodes, family, rule = _ELEMENTS[cell_type]
    if isinstance(rule, tuple):
        if order is not None:
            raise ValueError(f"a {cell_type} has one quadrature rule ({rule[1].size} points): order= is the number of "
                             "Gauss points per direction of hex8, hex20, quad4, quad8, line2 and line3")
        return ReferenceElement(cell_type, nodes, family, *rule)
    if order is not None and (isinstance(order, bool) or not isinstance(order, _Integral) or order < 1):
        raise ValueError(f"order= is a number of Gauss points per direction, an integer >= 1, got {order!r}")
    return ReferenceElement(cell_type, nodes, family, *_reference.gauss_legendre(rule if order is None else int(order),
                                                                    nodes.shape[1]))


__all__ = ["ReferenceElement", "beam", "contact", "discrete", "hex20", "hex8", "materials", "quad4", "quad8",
           "reference_element", "segment", "shell", "solid", "surface", "tet10", "tet4", "tri3", "tri6"]
