"""Planar meshes for contact: a quarter disc refined toward its contact point (`disc`), an elastic block
refined toward its top corner (`block`), a body and its mirror image about x = 0 (`mirrored`: a half disc, a block
both sides of the axis), and two bodies in one mesh (`combine`).

The same quarter disc is the cylinder of a plane model and the sphere of an axisymmetric one (x = r): x >= 0,
y <= 0, radius R, centre at the origin, contact point (0, -R). Both meshers join three Coons (transfinite)
patches: a square core and two ring patches that meet it on two sides and each other on a diagonal (an
O-grid for the disc, whose core is at the centre; a fan for the block, whose core is the refined corner).
The grid lines follow the edges of a patch and blend their node distributions. Cells are quad4 or tri3
(each quad cut along the diagonal whose triangles have the larger smallest angle), or quad8 or tri6 made by
`Mesh.with_degree` (2), whose middle nodes on the arc are put back on the circle.

Not part of the library, which has no mesher (no gmsh either: it is GPL). Import with ``sys.path``
pointing at this folder, as for `box`.
"""
from __future__ import annotations

import numpy as np

from dyna_jax.model import Mesh

CELL_TYPES = ("quad4", "tri3", "quad8", "tri6")
#: Side of the square core of `disc`, over the radius.
CORE = 0.4
#: Largest ratio sought between the length and the width of a cell away from the refined zone: a cell
#: grows by ``growth`` only while it stays within ASPECT times the width of the cells it borders.
ASPECT = 4.0


def disc(radius: float, size: float, *, fine: float = 0.0, growth: float = 1.2,
         cell_type: str = "quad4") -> Mesh:
    """Quarter disc x >= 0, y <= 0 of radius ``radius`` centred at the origin, refined toward its contact
    point (0, -radius).

    The cells along the arc and along the axis are ``size`` long over a length ``fine`` from the contact
    point, then each is ``growth`` (1 to 1.5) times longer than the previous one (geometric refinement toward
    the point; with a contact of half-width b, ``size`` ~ b / 10 and ``fine`` ~ 1.5 b keep the contact zone
    uniform), as long as it stays within `ASPECT` times the width of the cells it borders (then they grow
    linearly). The grid is an O-grid: a square core of side 0.4 radius at the centre (`CORE`), a ring patch
    between the core and the arc from -90 to -45 degrees, which holds the refinement, and a ring patch
    between the core and the arc from -45 to 0 degrees. The core has as many columns as the refined arc has
    cells and the rings as many layers as the axis: away from the contact point, no cell is more than about
    ASPECT times longer than wide, and the smallest angle of the quads is about 45 degrees (that of the
    triangles, cut from them, about arctan(1 / ASPECT)).

    ``cell_type``: ``"quad4"``, ``"tri3"`` (each quad cut in two), ``"quad8"`` or ``"tri6"`` (``with_degree(2)``
    of the former, the middle nodes of the arc on the circle; ``disc(...).with_degree(2)`` would leave them
    on the chords). Cells are counter-clockwise. A mesh of radius lambda R, size lambda h and fine
    lambda f is the mesh of R, h, f scaled by lambda (same cells and sets).

    Node sets: ``"ARC"`` (the nodes on the circle, (radius, 0) and (0, -radius) included), ``"AXIS"`` (x = 0)
    and ``"TOP"`` (y = 0, the flat cut where the displacement is imposed).
    """
    _check(cell_type, size, fine, growth, radius=radius)
    if size > radius / 4:
        raise ValueError(f"size must be at most radius / 4 = {radius / 4:g}, got {size:g}")
    side, quarter = CORE * radius, radius * np.pi / 4
    diagonal = radius - side * np.sqrt(2.0)                                     # length of the diagonal
    # The refined ring has n1 columns (cells of the arc) and m layers (cells of the axis). Its columns widen
    # from the arc (size) to the core (side / n1), its layers from the axis (size) to the diagonal
    # (diagonal / m, evenly spread): the cells of the axis and of the arc are capped at ASPECT times these
    # widths, a fixed point since the caps fall as n1 and m grow.
    across_axis = across_arc = None
    m = n1 = 0
    for _ in range(100):
        along_axis = _graded(radius - side, size, fine, growth, across_axis)    # from the contact point
        along_arc = _graded(quarter, size, fine, growth, across_arc)            # from the contact point
        if (along_axis.size - 1, along_arc.size - 1) == (m, n1):
            break
        m, n1 = along_axis.size - 1, along_arc.size - 1
        across_axis = _linear(size, side / n1, radius - side)
        across_arc = _linear(size, diagonal / m, quarter)
    else:
        raise RuntimeError(f"disc: the cell counts of the arc and the axis do not settle (radius={radius!r}, "
                           f"size={size!r}, fine={fine!r}, growth={growth!r})")
    n2 = int(np.ceil(max(n1, quarter * m / diagonal) / ASPECT))   # core rows, cells of the other arc
    junction = np.array([radius * np.cos(np.pi / 4), -radius * np.sin(np.pi / 4)])  # end of the diagonal
    theta = -np.pi / 2 + along_arc / radius
    arc_b = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    arc_b[0], arc_b[-1] = (0.0, -radius), junction
    theta = np.linspace(0.0, -np.pi / 4, n2 + 1)
    arc_a = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    arc_a[0], arc_a[-1] = (radius, 0.0), junction
    axis_t = 1.0 - along_axis[::-1] / (radius - side)                           # from the core
    uniform = np.linspace(0.0, 1.0, axis_t.size)
    nodes, quads, edges = _o_grid(np.linspace(0.0, side, arc_b.shape[0]), np.linspace(0.0, -side, n2 + 1),
                                  arc_a, arc_b, uniform, uniform, axis_t)
    sets = {"ARC": np.concatenate([edges["outer_a"], edges["outer_b"]]), "AXIS": edges["axis"],
            "TOP": edges["top"]}
    mesh = _cells(nodes, quads, sets, cell_type)
    if cell_type in ("quad8", "tri6"):                     # middle nodes of the arc back on the circle
        nodes = mesh.nodes.copy()
        arc = mesh.node_sets["ARC"]
        nodes[arc, :2] *= radius / np.hypot(nodes[arc, 0], nodes[arc, 1])[:, None]
        mesh = Mesh(nodes, mesh.cells, mesh.node_sets)
    return mesh


def block(width: float, depth: float, size: float, *, fine: float = 0.0, growth: float = 1.2,
          top: float = 0.0, cell_type: str = "quad4") -> Mesh:
    """Rectangle 0 <= x <= ``width``, ``top`` - ``depth`` <= y <= ``top``, refined toward its corner (0,
    ``top``): the elastic foundation on which a `disc` presses (``top=-radius``), or a block on the axis of
    an axisymmetric model.

    The core, a square of n x n cells of ``size`` at the corner (n = max(4, floor(fine / size))); around
    it two ring patches fill the square of side min(width, depth), with as many cells across as the core and
    layers each ``growth`` times thicker than the previous one, kept between 1 / ASPECT and ASPECT times the
    width of the cells across (a fan around the corner). A side longer than the square by less than the
    last layer lengthens that layer; a longer one is filled by a structured grid whose cells continue it.

    ``cell_type`` as for `disc`. Node sets: ``"TOP"`` (the contact face), ``"BOTTOM"``, ``"AXIS"`` (x = 0)
    and ``"SIDE"`` (x = width).
    """
    _check(cell_type, size, fine, growth, width=width, depth=depth)
    square = min(width, depth)
    n = max(4, int(np.floor(fine / size + 1e-9)))
    side = n * size
    if side >= square / 2:
        raise ValueError(f"the refined core ({n} cells of {size:g}) must be less than half the width and the "
                         f"depth, got {side:g} for {width:g} x {depth:g}")
    core_x, core_y = np.linspace(0.0, side, n + 1), top - np.linspace(0.0, side, n + 1)
    # the cells across a ring widen from size at the core to square / n at the far edge; the layers cross
    # the diagonal at 45 degrees, sqrt(2) times longer there
    layers = _graded(square - side, size, 0.0, growth, _linear(size, square / n, square - side), np.sqrt(2.0))
    step = layers[-1] - layers[-2]                                    # the last layer of the fan
    # the fan reaches a side less than a layer beyond the square (its layers stretched), else a grid fills it
    fan_width = width if width - square < step else square
    fan_depth = depth if depth - square < step else square

    def reach(scale, length):                                         # layers of a radial edge, from 0 to 1
        return _stretched(layers * scale, length) / length

    outer_a = np.stack([np.full(n + 1, fan_width), np.linspace(top, top - fan_depth, n + 1)], axis=1)
    outer_b = np.stack([np.linspace(0.0, fan_width, n + 1), np.full(n + 1, top - fan_depth)], axis=1)
    nodes, quads, edges = _o_grid(core_x, core_y, outer_a, outer_b, reach(1.0, fan_width - side),
                                  reach(np.sqrt(2.0), np.hypot(fan_width - side, fan_depth - side)),
                                  reach(1.0, fan_depth - side))
    sets = {"TOP": edges["top"], "BOTTOM": edges["outer_b"], "AXIS": edges["axis"], "SIDE": edges["outer_a"]}
    if fan_width < width:
        nodes, quads, far, first, last = _extrude(nodes, quads, edges["outer_a"], 0, width, step)
        sets.update(TOP=np.concatenate([sets["TOP"], first]), BOTTOM=np.concatenate([sets["BOTTOM"], last]),
                    SIDE=far)
    elif fan_depth < depth:
        nodes, quads, far, first, last = _extrude(nodes, quads, edges["outer_b"], 1, top - depth, step)
        sets.update(AXIS=np.concatenate([sets["AXIS"], first]), SIDE=np.concatenate([sets["SIDE"], last]),
                    BOTTOM=far)
    return _cells(nodes, quads, sets, cell_type)


#: The local nodes of a planar cell turned the other way (its mirror image), in the node order of VTK: the corners
#: reversed from the first, then the middles of the edges in the order of the new corners.
_MIRROR = {"quad4": [0, 3, 2, 1], "tri3": [0, 2, 1], "quad8": [0, 3, 2, 1, 7, 6, 5, 4], "tri6": [0, 2, 1, 5, 4, 3]}


def mirrored(mesh: Mesh, tolerance: float = 1e-12) -> Mesh:
    """``mesh`` (planar, x >= 0) and its mirror image about the axis x = 0, the nodes on the axis (|x| <=
    ``tolerance`` times the size of the mesh) shared: a `disc` becomes the half disc y <= 0, a `block` the block
    -width <= x <= width, so that a load along x (a tangential load on the contact) has no symmetry to keep.

    The nodes of ``mesh`` come first, then the mirror images of those off the axis; the cells of each type, then their
    images turned back counter-clockwise. A node set holds its nodes and their images (the ``"AXIS"`` of a `disc` or a
    `block`, the nodes on the axis, stays itself), an element set its cells and their images; a mesh with facet sets
    is refused (the sides of the turned cells change: give such a region as a node set)."""
    if mesh.facet_sets:
        raise ValueError(f"mirrored: the facet sets {sorted(mesh.facet_sets)} are not carried; give them as node sets")
    nodes = mesh.nodes
    size = float(np.ptp(nodes[:, :2], axis=0).max())
    on = np.abs(nodes[:, 0]) <= tolerance * size
    image = np.arange(mesh.n_nodes)
    off = np.flatnonzero(~on)
    image[off] = mesh.n_nodes + np.arange(off.size)
    reflected = nodes[off].copy()
    reflected[:, 0] *= -1.0
    cells = {t: np.concatenate([conn, image[conn][:, _MIRROR[t]]]) for t, conn in mesh.cells.items()}
    sets = {name: np.unique(np.concatenate([ids, image[ids]])) for name, ids in mesh.node_sets.items()}
    counts = np.array([conn.shape[0] for conn in mesh.cells.values()])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])              # of each type, before and after
    kind = np.repeat(np.arange(counts.size), counts)                     # the type of each cell of ``mesh``
    moved = np.arange(counts.sum()) + starts[kind]                       # its index after the images before it
    elements = {name: np.sort(np.concatenate([moved[ids], moved[ids] + counts[kind[ids]]]))
                for name, ids in mesh.element_sets.items()}
    return Mesh(np.vstack([nodes, reflected]), cells, sets, elements)


def combine(bodies: dict) -> Mesh:
    """One mesh of several bodies, ``{name: mesh}``, nodes not merged (two bodies in contact keep their own
    nodes where they touch).

    Nodes follow the bodies in their order; cells of one type are one block (bodies in their order), types
    in their order of first appearance. Sets are named as an Abaqus assembly names those of its instances:
    ``"name.SET"`` for the node and element sets of each body, and ``"name"`` for all its nodes and all its
    cells (one material per body). File ids are dropped (`Mesh.node_ids`, `cell_ids`: None).
    """
    if not bodies:
        raise ValueError("combine() needs at least one body")
    for name in bodies:
        if not isinstance(name, str) or not name or "." in name:
            raise ValueError(f"body names must be non-empty strings without '.', got {name!r}")
    types = list(dict.fromkeys(t for mesh in bodies.values() for t in mesh.cells))
    node_start = np.cumsum([0] + [mesh.n_nodes for mesh in bodies.values()])
    cells = {t: np.concatenate([mesh.cells[t] + start for mesh, start in zip(bodies.values(), node_start)
                                if t in mesh.cells]) for t in types}
    type_start = dict(zip(types, np.cumsum([0] + [cells[t].shape[0] for t in types])))
    node_sets, element_sets, seen = {}, {}, dict.fromkeys(types, 0)
    for (name, mesh), start in zip(bodies.items(), node_start):
        position = np.concatenate([type_start[t] + seen[t] + np.arange(conn.shape[0])   # global cell order
                                   for t, conn in mesh.cells.items()])
        for t, conn in mesh.cells.items():
            seen[t] += conn.shape[0]
        node_sets[name] = start + np.arange(mesh.n_nodes)
        element_sets[name] = position
        node_sets.update({f"{name}.{key}": start + ids for key, ids in mesh.node_sets.items()})
        element_sets.update({f"{name}.{key}": position[ids] for key, ids in mesh.element_sets.items()})
    return Mesh(np.vstack([mesh.nodes for mesh in bodies.values()]), cells, node_sets, element_sets)


# ------------------------------------------------------------------------------------------- helpers
def _check(cell_type, size, fine, growth, **lengths) -> None:
    if cell_type not in CELL_TYPES:
        raise ValueError(f"cell_type must be one of {CELL_TYPES}, got {cell_type!r}")
    for name, value in lengths.items():
        if not value > 0.0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    if not size > 0.0:
        raise ValueError(f"size must be positive, got {size!r}")
    if not fine >= 0.0:
        raise ValueError(f"fine must be >= 0, got {fine!r}")
    if not 1.0 <= growth <= 1.5:
        raise ValueError(f"growth must be in [1, 1.5], got {growth!r}")


def _graded(length: float, size: float, fine: float, growth: float, across=None, slant: float = 1.0) -> np.ndarray:
    """Positions 0 = t_0 < ... < t_n = ``length`` of the nodes of an edge refined toward t = 0: cells of
    ``size`` up to ``fine``, then each ``growth`` times the previous one, kept between 1 / ASPECT and
    ASPECT / ``slant`` times ``across(t)``, the width of the cells it borders where it starts (never below
    ``size``; ``slant``: how much longer the cell is elsewhere, along a diagonal). The cells
    past ``fine`` are scaled together so that the last one ends at ``length`` (by the factor closest to 1:
    the last cell is kept or dropped); an edge shorter than ``fine`` plus a growing cell is uniform."""
    if fine + size * growth / 2 >= length:
        return np.linspace(0.0, length, max(1, round(length / size)) + 1)
    n_fine = int(np.floor(fine / size + 1e-9))
    rest = length - n_fine * size
    graded, cell, total = [], size, 0.0
    while total < rest:
        cell *= growth
        if across is not None:
            width = across(n_fine * size + total)
            cell = min(max(cell, width / ASPECT), max(ASPECT * width / slant, size))
        graded.append(cell)
        total += cell
    if len(graded) > 1 and total - rest > rest - (total - graded[-1]):
        total -= graded.pop()
    widths = np.concatenate([np.full(n_fine, size), np.array(graded) * (rest / total)])
    positions = np.concatenate([[0.0], np.cumsum(widths)])
    positions[-1] = length
    return positions


def _coons(bottom: np.ndarray, top: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Nodes [n+1, m+1, 2] of the Coons (transfinite) patch of four edges given as rows of nodes: ``bottom``
    and ``top`` [n+1, 2] from left to right, ``left`` and ``right`` [m+1, 2] from bottom to top, corners
    shared. Grid line i joins node i of the bottom to node i of the top, line j node j of the left to node
    j of the right: the interior blends the node distributions of opposite edges (parameters of normalised
    chord length), and the edges are kept exactly."""
    s_bottom, s_top, t_left, t_right = (_chord_parameter(edge) for edge in (bottom, top, left, right))
    ds, dt = (s_top - s_bottom)[:, None], (t_right - t_left)[None, :]
    s = (s_bottom[:, None] + t_left[None, :] * ds) / (1.0 - ds * dt)       # s = s_b + t ds, t = t_l + s dt
    t = t_left[None, :] + s * dt
    s, t = s[..., None], t[..., None]
    nodes = ((1 - t) * bottom[:, None] + t * top[:, None] + (1 - s) * left[None] + s * right[None]
             - ((1 - s) * (1 - t) * bottom[0] + s * (1 - t) * bottom[-1] + (1 - s) * t * top[0]
                + s * t * top[-1]))
    nodes[:, 0], nodes[:, -1], nodes[0], nodes[-1] = bottom, top, left, right
    return nodes


def _stretched(positions: np.ndarray, length: float) -> np.ndarray:
    """``positions`` (from 0, ending at most at ``length``) stretched to end at ``length``: cell k is multiplied
    by lambda^k (lambda >= 1 by bisection), so the first cell stays and the outer ones grow."""
    cells = np.diff(positions)
    power = np.arange(cells.size)
    lo, hi = 1.0, 2.0
    while (cells * hi ** power).sum() < length:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (cells * mid ** power).sum() < length else (lo, mid)
    stretched = np.concatenate([[0.0], np.cumsum(cells * hi ** power)])
    stretched[-1] = length
    return stretched


def _linear(near: float, far: float, length: float):
    """The width across of `_graded`, going linearly from ``near`` at 0 to ``far`` at ``length``."""
    return lambda t: near + t / length * (far - near)


def _chord_parameter(edge: np.ndarray) -> np.ndarray:
    """Cumulated chord length along the nodes of an edge, from 0 to 1."""
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))])
    return length / length[-1]


def _o_grid(core_x, core_y, outer_a, outer_b, top_t, diagonal_t, axis_t):
    """Nodes [n, 2], counter-clockwise quads [c, 4] and boundary node indices of three Coons patches.

    The core is the grid ``core_x`` [n1+1] (from the axis) x ``core_y`` [n2+1] (from the top edge); its far
    corner J = (core_x[-1], core_y[-1]). Ring A lies between the far column of the core and ``outer_a``
    [n2+1, 2] (from the top edge to the diagonal end D), ring B between the far row and ``outer_b`` [n1+1, 2]
    (from the axis to D). Their m layers follow the normalised distributions [m+1] ``top_t`` on the top
    edge of ring A, ``diagonal_t`` on J-D, shared by A and B, and ``axis_t`` on the axis edge of ring B.
    Boundary: ``"top"`` and ``"axis"`` (core and ring), ``"outer_a"``, ``"outer_b"``.
    """
    n1, n2, m = core_x.size - 1, core_y.size - 1, axis_t.size - 1
    gx, gy = np.meshgrid(core_x, core_y, indexing="ij")
    core = np.stack([gx, gy], axis=-1)                                           # [n1+1, n2+1, 2]
    diagonal = _segment(core[n1, n2], outer_a[-1], diagonal_t)
    ring_a = _coons(core[n1, :], outer_a, _segment(core[n1, 0], outer_a[0], top_t), diagonal)   # [n2+1, m+1]
    ring_b = _coons(core[:, n2], outer_b, _segment(core[0, n2], outer_b[0], axis_t), diagonal)  # [n1+1, m+1]

    core_ids = np.arange((n1 + 1) * (n2 + 1)).reshape(n1 + 1, n2 + 1)
    a_ids = np.empty((n2 + 1, m + 1), dtype=np.int64)
    a_ids[:, 0] = core_ids[n1, :]
    a_ids[:, 1:] = core_ids.size + np.arange((n2 + 1) * m).reshape(n2 + 1, m)
    b_ids = np.empty((n1 + 1, m + 1), dtype=np.int64)
    b_ids[:, 0] = core_ids[:, n2]
    b_ids[n1, :] = a_ids[n2, :]                                                  # the diagonal
    b_ids[:n1, 1:] = core_ids.size + a_ids.size - (n2 + 1) + np.arange(n1 * m).reshape(n1, m)
    nodes = np.empty((core_ids.size + (n2 + 1) * m + n1 * m, 2))
    for ids, grid in ((core_ids, core), (a_ids, ring_a), (b_ids, ring_b)):
        nodes[ids] = grid
    quads = np.concatenate([_grid_quads(ids, nodes) for ids in (core_ids, a_ids, b_ids)])
    edges = {"top": np.concatenate([core_ids[:, 0], a_ids[0, 1:]]),
             "axis": np.concatenate([core_ids[0, :], b_ids[0, 1:]]),
             "outer_a": a_ids[:, m], "outer_b": b_ids[:, m]}
    return nodes, quads, edges


def _segment(start: np.ndarray, end: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Nodes [t.size, 2] of the straight edge from ``start`` to ``end`` at the parameters ``t`` (0 to 1), its
    ends exactly ``start`` and ``end``."""
    nodes = start + t[:, None] * (end - start)
    nodes[0], nodes[-1] = start, end
    return nodes


def _extrude(nodes, quads, edge, axis, end, step):
    """The mesh extended by a structured grid swept from the boundary nodes ``edge`` (in their order, all at
    the same coordinate ``axis``, 0 for x or 1 for y) to that coordinate ``end`` (exactly), in layers of
    about ``step``. Returns the nodes, the quads, and the node indices of its far edge, of its side through
    ``edge[0]`` and of its side through ``edge[-1]``."""
    start = nodes[edge[0], axis]
    layers = max(1, round(abs(end - start) / step))
    swept = np.repeat(nodes[edge][None], layers, axis=0)                       # [layers, edge, 2]
    swept[:, :, axis] = np.linspace(start, end, layers + 1)[1:, None]
    ids = np.empty((edge.size, layers + 1), dtype=np.int64)
    ids[:, 0] = edge
    ids[:, 1:] = nodes.shape[0] + np.arange(edge.size * layers).reshape(layers, edge.size).T
    nodes = np.vstack([nodes, swept.reshape(-1, 2)])                           # layer by layer
    return nodes, np.concatenate([quads, _grid_quads(ids, nodes)]), ids[:, -1], ids[0, 1:], ids[-1, 1:]


def _grid_quads(ids: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Quads of a grid of node indices [a, b], turned counter-clockwise; a patch whose cells do not all
    turn the same way is folded (bad parameters) and raises."""
    quads = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], axis=-1).reshape(-1, 4)
    area = _signed_area(nodes[quads])
    if (area > 0).all():
        return quads
    if (area < 0).all():
        return quads[:, ::-1]
    raise ValueError("the mesh folds over itself: refine (smaller size or growth) or change the proportions")


def _signed_area(polygons: np.ndarray) -> np.ndarray:
    """Signed area (shoelace) of polygons [c, k, 2], positive counter-clockwise."""
    x, y = polygons[..., 0], polygons[..., 1]
    return 0.5 * (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1)


def _cells(nodes: np.ndarray, quads: np.ndarray, sets: dict, cell_type: str) -> Mesh:
    """The mesh of ``cell_type`` from counter-clockwise quads: kept, cut in two triangles (along the diagonal
    whose triangles have the larger smallest angle), then made quadratic by `Mesh.with_degree` (2)."""
    if cell_type in ("quad4", "quad8"):
        mesh = Mesh(nodes, {"quad4": quads}, sets)
    else:
        cut_02 = np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=1)
        cut_13 = np.stack([quads[:, [0, 1, 3]], quads[:, [1, 2, 3]]], axis=1)
        worst = lambda tris: _angles(nodes[tris.reshape(-1, 3)]).min(axis=1).reshape(-1, 2).min(axis=1)
        tris = np.where((worst(cut_02) >= worst(cut_13))[:, None, None], cut_02, cut_13)
        mesh = Mesh(nodes, {"tri3": tris.reshape(-1, 3)}, sets)
    return mesh.with_degree(2) if cell_type in ("quad8", "tri6") else mesh


def _angles(polygons: np.ndarray) -> np.ndarray:
    """Interior angles [c, k] in degrees of convex polygons [c, k, 2] at their k corners."""
    to_next = np.roll(polygons, -1, axis=1) - polygons
    to_previous = np.roll(polygons, 1, axis=1) - polygons
    cosine = (to_next * to_previous).sum(axis=-1) / (np.linalg.norm(to_next, axis=-1)
                                                     * np.linalg.norm(to_previous, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
