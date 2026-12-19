"""Meshes of the geometries of the published verification benchmarks (`verification/cases_nafems.py`): the elliptic
membrane and the elliptic plate (an ellipse-bounded ring, quarter), and the tapered membrane (a trapezoid).

One technique, that of `box.tube`: mesh the square (or the cube) of the parameters with `box.rectangle` or
`box.box`, make it quadratic in the parameter space (`Mesh.with_degree`), then apply the map to the nodes (`mapped`).
The middle nodes of the curved edges then lie exactly on the curves. The geometries are ours; only the dimensions
of the published problems (their data, not their figures) are used.

Not part of the library (see `box`).
"""
from __future__ import annotations

import numpy as np

from box import box, rectangle
from dyna_jax.model import Mesh

#: the semi-axes of the inner and outer ellipses of the elliptic membrane (x then y), in m
INNER = (2.0, 1.0)
OUTER = (3.25, 2.75)
#: thickness of the elliptic plate
PLATE = 0.6
#: length of the tapered membrane, its height at the clamp and at the tip
LENGTH, CLAMP, TIP = 10.0, 5.0, 1.0


def mapped(mesh: Mesh, mapping, names: dict | None = None) -> Mesh:
    """The mesh whose nodes are ``mapping(nodes)`` (an array [n_nodes, dim] to the same shape), with the same cells
    and sets, the sets renamed by ``names`` ({old: new}; a set not named is dropped). Make the mesh quadratic
    *before* (`Mesh.with_degree`) so that the middle nodes follow the map."""
    sets = mesh.node_sets if names is None else {new: mesh.node_sets[old] for old, new in names.items()}
    return Mesh(np.asarray(mapping(mesh.nodes), dtype=float), mesh.cells, sets)


def _ellipses(s, t):
    """The point (s, t) of the ring between the ellipses: s in [0, 1] from inner to outer, t in [0, 1] the angle
    t pi / 2 (parametric)."""
    theta = 0.5 * np.pi * t
    inner = np.stack([INNER[0] * np.cos(theta), INNER[1] * np.sin(theta)], axis=-1)
    outer = np.stack([OUTER[0] * np.cos(theta), OUTER[1] * np.sin(theta)], axis=-1)
    return (1.0 - s)[..., None] * inner + s[..., None] * outer


def elliptic_membrane(n_angle: int, n_radial: int, cell_type: str = "quad8") -> Mesh:
    """The quarter of the ring between the ellipses (x/2)^2 + y^2 = 1 and (x/3.25)^2 + (y/2.75)^2 = 1 in the plane,
    ``n_radial`` cells from the inner to the outer ellipse and ``n_angle`` along them (uniform in the parametric
    angle). ``cell_type``: ``"quad4"`` or ``"quad8"`` (the middle nodes on the ellipses), ``"tri3"`` or ``"tri6"``.

    Node sets: ``"inner"``, ``"outer"``, ``"y0"`` (the edge on y = 0) and ``"x0"`` (the edge on x = 0), ``"D"`` (the
    node (2, 0))."""
    flat = {"quad4": "quad4", "quad8": "quad4", "tri3": "tri3", "tri6": "tri3"}
    if cell_type not in flat:
        raise ValueError(f"cell_type must be quad4, quad8, tri3 or tri6, got {cell_type!r}")
    mesh = rectangle(n_radial, n_angle, 1.0, 1.0, cell_type=flat[cell_type])
    if cell_type in ("quad8", "tri6"):
        mesh = mesh.with_degree(2)
    mesh = mapped(mesh, lambda p: _ellipses(p[:, 0], p[:, 1]),
                  {"x0": "inner", "x1": "outer", "y0": "y0", "y1": "x0"})
    return mesh.with_sets({"D": mesh.nodes_where(lambda x, y, z: (abs(x - INNER[0]) < 1e-9) & (abs(y) < 1e-9))})


def elliptic_plate(n_angle: int, n_radial: int, n_thick: int, cell_type: str = "hex20") -> Mesh:
    """The thick plate of `elliptic_membrane`: its quarter ring extruded over the thickness 0.6, z from -0.3 to 0.3
    (``n_thick`` cells). ``cell_type``: ``"hex8"`` or ``"hex20"``.

    Node sets: ``"inner"``, ``"outer"``, ``"y0"``, ``"x0"`` (the faces), ``"top"`` (z = 0.3), ``"bottom"``,
    ``"outer_mid"`` (the nodes of the outer face on z = 0) and ``"D"`` (the node (2, 0, 0.3))."""
    if cell_type not in ("hex8", "hex20"):
        raise ValueError(f"cell_type must be hex8 or hex20, got {cell_type!r}")
    mesh = box(n_radial, n_angle, n_thick, 1.0, 1.0, 1.0)
    if cell_type == "hex20":
        mesh = mesh.with_degree(2)

    def mapping(p):
        xy = _ellipses(p[:, 0], p[:, 1])
        return np.column_stack([xy, PLATE * p[:, 2] - 0.5 * PLATE])

    mesh = mapped(mesh, mapping, {"x0": "inner", "x1": "outer", "y0": "y0", "y1": "x0", "z0": "bottom", "z1": "top"})
    outer = mesh.node_sets["outer"]
    mid = outer[np.abs(mesh.nodes[outer, 2]) < 1e-12]
    corner = mesh.nodes_where(lambda x, y, z: (abs(x - INNER[0]) < 1e-9) & (abs(y) < 1e-9)
                              & (abs(z - 0.5 * PLATE) < 1e-9))
    return mesh.with_sets({"outer_mid": mid, "D": corner})


def tapered_membrane(nx: int, ny: int, cell_type: str = "quad8") -> Mesh:
    """The symmetric trapezoid 10 m long, 5 m high at x = 0 and 1 m at x = 10 (``nx`` x ``ny`` cells), ``cell_type``
    ``"quad4"`` or ``"quad8"``. Node sets: ``"clamp"`` (x = 0) and ``"tip"`` (x = 10)."""
    if cell_type not in ("quad4", "quad8"):
        raise ValueError(f"cell_type must be quad4 or quad8, got {cell_type!r}")
    mesh = rectangle(nx, ny, 1.0, 1.0)
    if cell_type == "quad8":
        mesh = mesh.with_degree(2)

    def mapping(p):
        s, t = p[:, 0], p[:, 1]
        half = 0.5 * (CLAMP + (TIP - CLAMP) * s)
        return np.column_stack([LENGTH * s, (2.0 * t - 1.0) * half])

    return mapped(mesh, mapping, {"x0": "clamp", "x1": "tip"})
