"""The staging of a scene, independent of the engine that draws it: `_View`.

One staging, ported from hytwin's viewer (``hytwin/postprocess/viewer.py``), serves every output (``_pyvista.py``
draws it):

* the coloured field: a scalar, a component of a vector or of a tensor, or the norm of either; a categorical field
  (``part``, ``material``, ``cell_type``, ``contact_status``) has one colour per category and its names in the
  legend; NaN (``contact_pressure`` away from the slave nodes) is grey;
* the deformed shape: the nodes plus ``s * displacement`` (its translations: the first ``dimension`` components);
  ``warp="auto"`` gives the largest displacement
  `WARP_FRACTION` of the diagonal of the model, per step for modes (each mode its own norm), over all the steps
  otherwise (a sweep keeps its relative amplitudes); the colour scale follows the same rule;
* the phase of a mode: ``Re cos p - Im sin p`` with ``displacement_imag`` (a complex mode), ``Re cos p`` without
  (a real mode oscillates); for the displacement, every field with an ``_imag`` part and, in a real mode, the other
  vectors and tensors (not ``principal``); the scalars (von Mises) keep their values;
* the title (the scene's, the step, the amplification), the title of the colour bar, its numbers and the colours of
  the categories, and the legend: (text, colour, mark) of the sets and of the annotations of the model (the sets are
  regions of the scene, by the rule of the library: `_View.sets`);
* what goes on the mesh, as primitives that every engine draws the same way (`_Glyphs`: the cones of the supports,
  and the arrows of the vector fields of ``arrows=``, the loads and the imposed displacements among them;
  `_Points`: the node sets and the slave nodes; `_Lines`: the master facets, the rigid plane in 2D, the rigid
  sphere (an arc in 2D, parallels and meridians in 3D) and the rigid cylinder (circles and generatrices); `_Patch`:
  the rigid plane in 3D; the rigid masters where the step puts them), the edges of a 2D mesh as segments, the
  numbers of ``labels``; in 3D, the arrows carry the outward normal of the skin at their nodes (`_skin_normals`), so
  that an arrow along the surface (a tangential traction) is drawn above it;
* the masks of what is shown (`_select`, from the option ``on=``; every cell and node without it): the selected
  cells and their nodes, and the nodes selected alone (a node set: `_View.lone`), drawn as dots and the segments
  between them. The field, the edges, the sets, the annotations, the arrows and the numbers keep to them; the colour
  range, the reference length of the glyphs and the framing are those of the selection (decision
  ``docs/decisions/2026-11-21-viewer-selection-arrows.md``).

Nothing here imports a library of drawing (matplotlib reads the colours of the categories, inside the method).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from dyna_jax.exchange.scene import VTK_CELLS, Scene
from dyna_jax.view._look import LABELS_MAX, MOMENTS, TRIAD_COLORS, _Arrows, _codes, _kind, _Look, _regions

#: Part of the diagonal of the model that the largest displacement drawn takes, with ``warp="auto"``.
WARP_FRACTION = 0.10
#: The reference length of the glyphs, a part of the diagonal of what is in view: the largest arrow of a field
#: (``scale="auto"``: a load, an imposed displacement, a contact force) is drawn 2.5 times as long, a cone of a
#: support 0.6 times as high.
GLYPH_FRACTION = 0.035
#: The shape of an arrow, in parts of its length: the length and the radius of its tip, the radius of its shaft.
ARROW_SHAPE = MappingProxyType({"tip_length": 0.3, "tip_radius": 0.12, "shaft_radius": 0.04})
#: The radius of the base of a cone, in parts of its height.
CONE_RADIUS = 0.35
#: The length of the arrows of a local frame (option ``frames``), in parts of the reference length of the glyphs.
FRAME_LENGTH = 1.2
#: An axis of a frame is drawn when its part in the plane of the view (its first ``dimension`` components) is longer
#: than this: the normal of a planar frame and the hoop direction of an axisymmetric one are not.
FRAME_DRAWN = 0.5
#: The opacity of the mesh of a 3D model that draws the frames of its materials (``frames=``): their arrows start at
#: the centre of a cell, inside the solid.
FRAME_OPACITY = 0.35
#: The layers of what goes on the mesh, from the mesh (0) towards the eye: pyvista raises them towards the camera in
#: 2D, a figure orders them by zorder. The model outside of a selection (``outside="ghost"``) lies behind the mesh.
LEVELS = MappingProxyType({"outside": -0.5, "cell sets": 0.5, "edges": 1.0, "field": 2.0, "sets": 3.0,
                           "contacts": 3.0, "annotations": 4.0, "arrows": 4.0, "frames": 4.0, "labels": 5.0})
#: The beginning of the label of a set drawn, by the kind of its region: the name of its actor or primitive.
_SET_LABELS = MappingProxyType({"node": "node set ", "cell": "cell set ", "part": "part "})
#: The marks of the legend: how an entry is drawn beside its text.
MARKS = ("point", "patch", "line", "arrow", "double", "cone")
#: Vector fields of a mode that are not linear in its amplitude: the phase does not turn them.
_NOT_LINEAR = ("principal",)
#: Phases at which the camera of an oscillation frames the deformed shape (every 22.5 degrees).
_PHASES = tuple(2.0 * math.pi * k / 16 for k in range(16))
#: The outline of a cell or of a facet in a drawing, by the positions of its nodes (VTK order, mid-side nodes after
#: the corners), by VTK cell type: a polyline, closed for a face (lines, triangles and quadrilaterals, linear and
#: quadratic).
_OUTLINES = {3: (0, 1), 21: (0, 2, 1), 5: (0, 1, 2, 0), 22: (0, 3, 1, 4, 2, 5, 0), 9: (0, 1, 2, 3, 0),
             23: (0, 4, 1, 5, 2, 6, 3, 7, 0)}
#: VTK types of the 3D cells (tet4, hex8, wedge6, pyramid5, tet10, hex20, wedge15).
_VTK_SOLIDS = (10, 12, 13, 14, 24, 25, 26)


# ---------------------------------------------------------------------------------------------- the primitives
@dataclass(frozen=True, eq=False)
class _Glyphs:
    """Arrows or cones (``shape``), one per point: its ``anchor`` (``"tip"`` or ``"tail"``) on the point, along its
    direction, of its length (the shapes: `ARROW_SHAPE`, `CONE_RADIUS`)."""

    name: str
    shape: str                     # "arrow" or "cone"
    points: np.ndarray             # [n, 3]
    directions: np.ndarray         # [n, 3], not normalised
    lengths: np.ndarray            # [n]
    anchor: str                    # "tip" or "tail"
    color: str
    level: float
    normals: np.ndarray | None = None   # [n, 3] the outward unit normal of the skin of a 3D mesh at each point (zero
    #                                     off the skin), along which an engine lifts an arrow that lies along it


@dataclass(frozen=True, eq=False)
class _Points:
    """Dots, of ``size`` times the diameter of a dot (`Style.point_size`, else that of the engine)."""

    name: str
    points: np.ndarray             # [n, 3]
    color: str
    size: float
    level: float


@dataclass(frozen=True, eq=False)
class _Lines:
    """Segments between points, of ``width`` times the width of a line (`Style.line_width`, else that of the
    engine)."""

    name: str
    points: np.ndarray             # [n, 3]
    segments: np.ndarray           # [m, 2] indices into points
    color: str
    width: float
    level: float


@dataclass(frozen=True, eq=False)
class _Patch:
    """A flat polygon, its corners in order (the rigid plane of a 3D contact)."""

    name: str
    points: np.ndarray             # [k, 3]
    color: str
    opacity: float
    level: float


def _plane(point: np.ndarray, normal: np.ndarray, extent) -> np.ndarray:
    """A rigid plane across the model: the two ends of a line in 2D (a point and a normal of 2 components, in the xy
    plane), the four corners of a square in 3D."""
    low, high = extent
    corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
    if point.size == 2:
        point, normal = np.append(point, 0.0), np.append(normal, 0.0)
    normal = normal / (np.linalg.norm(normal) or 1.0)
    if abs(normal[2]) < 1e-12 and np.allclose(corners[:, 2], 0.0):
        tangent = np.array([-normal[1], normal[0], 0.0])
        along = (corners - point) @ tangent
        margin = 0.1 * (float(along.max() - along.min()) or float(np.linalg.norm(high - low)) or 1.0)
        return np.array([point + (along.min() - margin) * tangent, point + (along.max() + margin) * tangent])
    centre = (low + high) / 2
    centre = centre - ((centre - point) @ normal) * normal
    half = 0.6 * (float(np.linalg.norm(high - low)) or 1.0)
    u, v = _across(normal)
    return np.array([centre + half * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


#: The rigid sphere drawn in 3D: its parallels about the direction of the model and its meridians (from the first
#: parallel: the contact at the pole stays clear), each of so many segments, cut to the box of the model; an arc of
#: `_ARC_SEGMENTS` in 2D. The rigid cylinder: as many circles along its axis as parallels, plus one, and as many
#: generatrices as meridians.
_PARALLELS, _MERIDIANS, _CIRCLE_SEGMENTS, _ARC_SEGMENTS = 12, 16, 192, 512


def _widened(extent, size: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The box ``extent`` (low, high) of the model widened by a tenth of its diagonal on every side (of ``size`` for
    a box of no size), and that margin."""
    low, high = (np.asarray(v, dtype=np.float64) for v in extent)
    margin = 0.1 * (float(np.linalg.norm(high - low)) or size)
    return low - margin, high + margin, margin


def _chain(curve: np.ndarray, closed: bool) -> tuple:
    """The points [k, 3] of a polyline and its segments [k or k - 1, 2]."""
    k = len(curve)
    ends = np.arange(k) if closed else np.arange(k - 1)
    return curve, np.stack([ends, (ends + 1) % k], axis=1)


def _clipped(curves: list, low: np.ndarray, high: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """The polylines ``curves`` (`_chain`) as one set of segments ``(points [n, 3], segments [m, 2])``, cut to the
    box (low, high): the segments whose two ends lie in it, their points renumbered; all of them when none does (a
    rigid away from the model)."""
    starts = np.cumsum([0] + [len(c) for c, _ in curves[:-1]])
    points = np.concatenate([c for c, _ in curves])
    segments = np.concatenate([s + start for (_, s), start in zip(curves, starts)])
    inside = np.all((points >= low - 1e-12 * margin) & (points <= high + 1e-12 * margin), axis=1)
    kept = inside[segments].all(axis=1)
    if kept.any():                                                   # the part in the box, its points renumbered
        segments = segments[kept]
        used = np.unique(segments)
        renumber = np.zeros(len(points), dtype=np.int64)
        renumber[used] = np.arange(used.size)
        points, segments = points[used], renumber[segments]
    return points, segments


def _across(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors u, v that make (axis, u, v) orthonormal and direct, ``axis`` a unit vector [3]."""
    u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _sphere(centre: np.ndarray, radius: float, extent) -> tuple[np.ndarray, np.ndarray]:
    """A rigid sphere about the model as segments ``(points [n, 3], segments [m, 2])``: the part of it that faces the
    model, inside the box of the model widened by a tenth of its diagonal on every side (all of that part when none
    lies in the box: a sphere away from the model). In 2D (a centre of 2 components) an arc of its circle in the xy
    plane (a cylinder in plane strain, a sphere in axisymmetry); in 3D its parallels about the direction from the
    centre to the closest point of the box (to its middle when the centre is inside it: the point of the sphere that
    faces the model, a contact) and its meridians, a cage that the model shows through. The part that faces the model
    is as wide as the corners of the box seen from the centre (the whole sphere when the box surrounds it)."""
    planar = centre.size == 2
    if planar:
        centre = np.append(centre, 0.0)
    low, high, margin = _widened(extent, radius)
    if planar:
        low[2] = high[2] = 0.0
    corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T - centre
    closest = np.clip(centre, low, high) - centre
    if np.linalg.norm(closest) <= 1e-12 * radius:                   # the centre inside the box: towards its middle
        closest = (low + high) / 2 - centre
    reach = float(np.linalg.norm(closest))
    axis = closest / reach if reach > 1e-12 * radius else np.array([0.0, -1.0, 0.0] if planar else [0.0, 0.0, -1.0])
    lengths = np.linalg.norm(corners, axis=1)
    cosines = np.where(lengths > 0, corners @ axis / np.where(lengths > 0, lengths, 1.0), -1.0)
    wide = float(np.arccos(np.clip(cosines.min(), -1.0, 1.0)))
    if planar:
        side = np.array([-axis[1], axis[0], 0.0])
        angles = np.linspace(-wide, wide, _ARC_SEGMENTS + 1)
        curves = [_chain(centre + radius * (np.cos(angles)[:, None] * axis + np.sin(angles)[:, None] * side), False)]
    else:
        u, v = _across(axis)
        turn = np.linspace(0.0, 2.0 * np.pi, _CIRCLE_SEGMENTS, endpoint=False)
        curves = []
        for theta in wide * np.arange(1, _PARALLELS + 1) / _PARALLELS:            # the parallels
            ring = np.cos(theta) * axis + np.sin(theta) * (np.cos(turn)[:, None] * u + np.sin(turn)[:, None] * v)
            curves.append(_chain(centre + radius * ring, True))
        theta = np.linspace(wide / _PARALLELS, wide, _CIRCLE_SEGMENTS // 2 + 1)[:, None]
        for phi in 2.0 * np.pi * np.arange(_MERIDIANS) / _MERIDIANS:              # the meridians
            arc = np.cos(theta) * axis + np.sin(theta) * (np.cos(phi) * u + np.sin(phi) * v)
            curves.append(_chain(centre + radius * arc, False))
    return _clipped(curves, low, high, margin)


def _cylinder(point: np.ndarray, axis: np.ndarray, radius: float, extent) -> tuple[np.ndarray, np.ndarray]:
    """A rigid cylinder (3D: its ``point`` and ``axis`` [3], the axis normalized here) about the model as segments
    ``(points [n, 3], segments [m, 2])``: `_PARALLELS` + 1 circles along its axis and `_MERIDIANS` generatrices, over
    the span of the box of the model widened by a tenth of its diagonal (its corners projected on the axis), cut to
    that box (all of them when none lies in it: a cylinder away from the model)."""
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    low, high, margin = _widened(extent, radius)
    corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T - point
    first, last = float((corners @ axis).min()), float((corners @ axis).max())
    u, v = _across(axis)
    turn = np.linspace(0.0, 2.0 * np.pi, _CIRCLE_SEGMENTS, endpoint=False)[:, None]
    ring = radius * (np.cos(turn) * u + np.sin(turn) * v)
    curves = [_chain(point + t * axis + ring, True) for t in np.linspace(first, last, _PARALLELS + 1)]
    along = np.linspace(first, last, _CIRCLE_SEGMENTS // 2 + 1)[:, None] * axis
    curves += [_chain(point + along + ring[k], False)
               for k in range(0, _CIRCLE_SEGMENTS, _CIRCLE_SEGMENTS // _MERIDIANS)]
    return _clipped(curves, low, high, margin)


#: The middle node of each edge of the quadratic solid cells (VTK's node order), by the corners of the edge: the
#: skin of a quadratic mesh gives its middle nodes the normals of their faces.
_MIDDLES = {
    "tet10": {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9},
    "wedge15": {(0, 1): 6, (1, 2): 7, (0, 2): 8, (3, 4): 9, (4, 5): 10, (3, 5): 11, (0, 3): 12, (1, 4): 13,
                (2, 5): 14},
    "hex20": {(0, 1): 8, (1, 2): 9, (2, 3): 10, (0, 3): 11, (4, 5): 12, (5, 6): 13, (6, 7): 14, (4, 7): 15,
              (0, 4): 16, (1, 5): 17, (2, 6): 18, (3, 7): 19},
}


def _skin(scene: Scene) -> list:
    """The faces of the skin of the solid cells, ``[(corners [f, k], nodes [f, m])]`` per kind of face: the faces of
    the cells (`exchange.deck.FACES`, those of the linear parent, outward) that one cell only holds, their corners in
    order and their nodes (the corners and the middle nodes of their edges). Host work on the topology alone, once per
    staging (`_View.skin`)."""
    from dyna_jax.exchange.deck import FACES

    faces, owners = [], []                                 # per face: its corners (-1 padded to 4), and its nodes
    for cell_type, conn in scene.cells.items():
        if VTK_CELLS[cell_type][0] not in _VTK_SOLIDS or not conn.size:
            continue
        middles = _MIDDLES.get(cell_type, {})
        for face in FACES[cell_type]:
            corners = conn[:, list(face)]
            ring = list(zip(face, face[1:] + face[:1]))
            mids = [middles.get(tuple(sorted(edge))) for edge in ring]
            nodes = np.concatenate([corners] + [conn[:, [m]] for m in mids if m is not None], axis=1)
            faces.append(np.pad(corners, ((0, 0), (0, 4 - len(face))), constant_values=-1))
            owners.append((corners, nodes))
    if not faces:
        return []
    keys = np.sort(np.concatenate(faces), axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    once = counts[inverse.reshape(-1)] == 1
    out, start = [], 0
    for corners, nodes in owners:
        kept = once[start:start + len(corners)]
        start += len(corners)
        if kept.any():
            out.append((corners[kept], nodes[kept]))
    return out


def _skin_normals(scene: Scene, points: np.ndarray, skin: list | None = None) -> np.ndarray:
    """The outward unit normals [n_nodes, 3] of the skin of the solid cells at the ``points`` (a deformed shape): the
    area vectors (Newell) of the faces of the skin (`_skin`, given or found) summed at their corners and at the middle
    nodes of their edges; zero at the other nodes."""
    normals = np.zeros((scene.n_nodes, 3))
    for corners, nodes in (_skin(scene) if skin is None else skin):
        p = points[corners]                                                  # [f, k, 3], in order (outward)
        area = 0.5 * np.cross(p, np.roll(p, -1, axis=1)).sum(axis=1)         # Newell: the area vector
        np.add.at(normals, nodes, np.repeat(area[:, None], nodes.shape[1], axis=1))
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(size > 0, normals / np.where(size > 0, size, 1.0), 0.0)


def _lifted(glyphs: _Glyphs) -> np.ndarray:
    """The points [n, 3] where the glyphs are drawn: their points, and the arrows of a 3D mesh lifted along the normals
    of its skin (`_Glyphs.normals`) by the depth below the tangent plane of the base of their tips (its radius
    `ARROW_SHAPE` ``tip_radius`` times the length across the normal, less its height ``tip_length`` times the length
    along it), so that an arrow along the surface (a tangential traction) lies on it, while an arrow across it (a load
    on a face, an edge or a corner) stays on its node. Every engine draws them there, and the camera frames them
    there (`_glyph_ends`)."""
    if glyphs.normals is None or not len(glyphs.points):
        return np.asarray(glyphs.points, dtype=np.float64)
    along = glyphs.directions / np.maximum(np.linalg.norm(glyphs.directions, axis=1, keepdims=True), 1e-300)
    normal = np.abs(np.sum(along * glyphs.normals, axis=1))
    across = np.sqrt(np.clip(1.0 - normal ** 2, 0.0, 1.0))
    depth = glyphs.lengths * np.maximum(0.0, ARROW_SHAPE["tip_radius"] * across - ARROW_SHAPE["tip_length"] * normal)
    return np.asarray(glyphs.points, dtype=np.float64) + depth[:, None] * glyphs.normals


def _master_at(master: dict, step: int) -> dict:
    """A rigid master of ``meta["contacts"]`` where the step puts it (its ``steps``, when the steps move it)."""
    moves = master.get("steps")
    return {**master, **moves[step]} if moves else master


def _nodes_of(scene: Scene, cells: np.ndarray) -> np.ndarray:
    """The mask [n_nodes] of the nodes of the cells of a mask [n_cells]."""
    nodes, start = np.zeros(scene.n_nodes, bool), 0
    for conn in scene.cells.values():
        nodes[conn[cells[start:start + conn.shape[0]]].ravel()] = True
        start += conn.shape[0]
    return nodes


def _select(scene: Scene, items) -> tuple[np.ndarray, np.ndarray]:
    """The masks ``(cells [n_cells], nodes [n_nodes])`` of a selection checked by ``_look._on``, the union of its
    ``(kind, name)``: a region (``model._regions``), ``("part", path)`` the cells of the part ``path`` and of the parts
    under it (an assembly takes its parts), ``("cell", name)`` a cell set, ``("node", name)`` a node set (its nodes
    only); ``(field, category)`` the items of a category of a static categorical field (``("material", "Steel")``).
    The selected cells bring their nodes. No item: everything."""
    if not items:
        return np.ones(scene.n_cells, bool), np.ones(scene.n_nodes, bool)
    cells, nodes, regions = np.zeros(scene.n_cells, bool), np.zeros(scene.n_nodes, bool), _regions(scene)
    for kind, name in items:
        if kind in ("part", "cell"):
            cells[regions.cells((kind, name), "view: on")] = True
            continue
        if kind in ("node", "facet"):
            nodes[regions.nodes((kind, name), "view: on")] = True
            continue
        f = scene.fields[kind]
        hit = np.isin(np.asarray(f.values), _codes(scene, kind, name))
        if f.location == "cell":
            cells |= hit
        else:
            nodes |= hit
    return cells, nodes | _nodes_of(scene, cells)


def _number(value) -> str:
    return f"{value:.6g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def _step_label(scene: Scene, step: int) -> str:
    """The title of a step: ``mode 3: 1149.5 Hz``, ``t = 0.0012 s (3/50)``, ``delta = -0.05 mm (2/8)``."""
    if not scene.n_steps:
        return ""
    info = scene.meta.get("steps") or {}
    kind, label, unit = info.get("kind"), info.get("label"), info.get("unit") or ""
    data = (info.get("data") or [{}] * scene.n_steps)[step]
    value = float(scene.steps[step])
    unit = f" {unit}" if unit else ""
    count = f"({step + 1}/{scene.n_steps})"
    if kind == "mode":
        text = f"mode {value:g}"
        if "frequency" in data:
            text += f": {_number(data['frequency'])} Hz"
        if data.get("growth_rate") is not None:
            text += f", growth rate {data['growth_rate']:+.3e} 1/s"
        if data.get("damping_ratio") is not None:
            text += f", damping ratio {_number(data['damping_ratio'])}"
        if data.get("unstable"):
            text += ", UNSTABLE"
        return text
    if kind == "time":
        return f"{label or 't'} = {value:.6g}{unit} {count}"
    if kind == "increment" and label in (None, "increment") and "increment" not in data:   # numbered, not named
        return f"increment {value:g}/{scene.n_steps}"
    if label:
        return f"{label} = {_number(data.get(label, value))}{unit} {count}"
    return f"{kind or 'step'} {step + 1}/{scene.n_steps}"


def _step_value(scene: Scene, step: int) -> str:
    """The short name of a step, for the step slider: the mode number, the instant, the swept value."""
    info = scene.meta.get("steps") or {}
    data = (info.get("data") or [{}] * scene.n_steps)[step]
    label = info.get("label")
    if info.get("kind") != "mode" and label and label in data:
        return _number(data[label])
    return f"{float(scene.steps[step]):.6g}"


# --------------------------------------------------------------------------------------------- the values drawn
def _scalar(values: np.ndarray, component) -> np.ndarray:
    """Items [n, ...] brought to a scalar [n]: itself, a component, or the norm (Frobenius for a tensor)."""
    if values.ndim == 1:
        return values
    if component is None:
        return np.sqrt(np.sum(values.reshape(values.shape[0], -1) ** 2, axis=1))
    if isinstance(component, tuple):
        i, j = component
        return (values[:, i, j] + values[:, j, i]) / 2
    return values[:, component]


def _pad3(values: np.ndarray) -> np.ndarray:
    """[n, d] vectors as [n, 3] (a zero z for a planar vector)."""
    if values.shape[1] == 3:
        return values
    return np.concatenate([values, np.zeros((values.shape[0], 3 - values.shape[1]), values.dtype)], axis=1)


def _range(arrays) -> tuple[float, float]:
    low, high = math.inf, -math.inf
    for values in arrays:
        finite = values[np.isfinite(values)]
        if finite.size:
            low, high = min(low, float(finite.min())), max(high, float(finite.max()))
    if low > high:
        return 0.0, 1.0
    if high <= low:
        return (low - 1.0, low + 1.0) if low else (0.0, 1.0)
    return low, high


def _top(values: np.ndarray) -> float:
    """The largest finite value, 0 without any."""
    finite = values[np.isfinite(values)]
    return float(finite.max(initial=0.0))


def _glyph_ends(glyphs: _Glyphs) -> np.ndarray:
    """The two ends of each glyph [2 n, 3]: its anchor on the point (lifted: `_lifted`), and the other end along its
    direction (behind the point for an anchor at the tip)."""
    directions = glyphs.directions / np.linalg.norm(glyphs.directions, axis=1, keepdims=True)
    points = _lifted(glyphs)
    other = points + (-1.0 if glyphs.anchor == "tip" else 1.0) * glyphs.lengths[:, None] * directions
    return np.concatenate([points, other])


class _View:
    """A scene staged: the coloured field, the deformed shape at a step, an amplification and a phase, the title and
    the legend (the sets and the annotations drawn), the primitives on the mesh. The engines draw it
    (``_pyvista._Actors``); `Style` (``look.style``) gives its colours.

    A node field that has no value (NaN, or no category) on some nodes, ``contact_pressure`` or ``contact_status``
    away from the slave nodes, is drawn on the nodes that have one and on the edges between them, over the grey
    mesh (`sparse`): interpolated over the cells, it would be grey everywhere."""

    def __init__(self, scene: Scene, look: _Look):
        self.scene, self.look = scene, look
        self.dim = int(scene.meta["dimension"])
        self.kind = _kind(scene)
        low, high = scene.nodes.min(axis=0), scene.nodes.max(axis=0)
        self.diagonal = float(np.linalg.norm(high - low)) or 1.0
        self.extent = (low, high)
        f = scene.fields.get("displacement")
        # the deformed shape takes the translations: the first `dimension` components (not the rotations)
        self.warps = (look.warp is not None and f is not None and f.location == "node" and len(f.item_shape) == 1
                      and f.item_shape[0] >= self.dim)
        self.field = scene.fields.get(look.field) if look.field else None
        self.categories = self.field.categories if self.field is not None else None
        # what is shown (on=): the cells and their nodes, and the nodes selected alone (in no shown cell: a node set),
        # drawn as dots and the segments between them; without a selection, every cell and node
        self.cells_shown, self.nodes_shown = _select(scene, look.on)
        if look.on and not self.nodes_shown.any():
            raise ValueError(f"view: on={list(look.on)} selects nothing (empty sets)")
        # a node field drawn on its nodes: with holes among the nodes shown, or categorical (interpolated, the codes 0
        # and 2 would show the colour of 1 between them)
        self.sparse = (self.field is not None and self.field.location == "node"
                       and (self._has_holes() or self.categories is not None))
        self.style = look.style
        # the sets drawn, (location, label, items): a node set its nodes, a cell set or a part its cells; the label
        # says the kind ("node set X", "cell set X", "part X": the names of their actors and primitives, distinct
        # for a part and a set of one name)
        regions = _regions(scene) if look.sets else None
        self.sets = tuple(("node" if kind == "node" else "cell", _SET_LABELS[kind] + name,
                           regions.give((kind, name), "items")) for kind, name in look.sets)
        self.lone = self.nodes_shown & ~_nodes_of(scene, self.cells_shown) if look.on else np.zeros(scene.n_nodes, bool)
        shown = scene.nodes[self.nodes_shown]
        self.shown_extent = (shown.min(axis=0), shown.max(axis=0)) if look.on else self.extent
        # the diagonal of what is in view: the selection's (that of the model for a selection of one point)
        self.span = float(np.linalg.norm(self.shown_extent[1] - self.shown_extent[0])) or self.diagonal
        self.entries = self._legend()                     # the legend of the model: (text, colour, mark)
        # the mesh seen through: the arrows of the frames of the materials of a solid start inside its cells
        inside = any(f["kind"] == "material" and f["name"] in look.frames and self._frame_count(f)
                     for f in scene.meta.get("frames", ()))
        self.opacity = FRAME_OPACITY if inside and self.solid() else 1.0
        self._clim_cache: dict = {}
        self._scale_cache: dict = {}
        self._segments = None
        self._skin = None

    def _has_holes(self) -> bool:
        """True when the coloured node field has no value on some nodes shown (at every step) and one on others."""
        values = np.asarray(self.field.values)
        if self.categories is not None:
            held = (values >= 0) & (values < len(self.categories))
        else:
            held = np.isfinite(values.astype(np.float64))
        held = held.reshape(values.shape[:1 if self.field.static else 2] + (-1,)).all(axis=-1)
        if not self.field.static:
            held = held.any(axis=0)
        self.held = held                                   # [n_nodes]: the nodes that have a value
        held = held[self.nodes_shown]
        return bool(held.any() and not held.all())

    # -- values ---------------------------------------------------------------------------------------------
    def _phased(self, name: str) -> bool:
        """Whether the phase applies to a field: in a scene that oscillates, a field over the steps with an
        ``_imag`` part, or a vector or a tensor of floats (linear in the mode: displacement, reactions, stress,
        strain) but ``principal``, unless the mode is complex; not the scalars (von Mises)."""
        f = self.scene.fields[name]
        if not self.look.oscillates or f.static or f.categories is not None or f.values.dtype.kind != "f":
            return False
        if f"{name}_imag" in self.scene.fields:
            return True
        if "displacement_imag" in self.scene.fields:      # a complex mode: a field without its imaginary part
            return False                                   # is shown as it is (its phase 0), not as Re cos p
        return f.item_shape != () and name not in _NOT_LINEAR

    def _raw(self, name: str, step: int) -> np.ndarray:
        f = self.scene.fields[name]
        return np.asarray(f.values if f.static else f.values[step], dtype=np.float64)

    def values(self, name: str, step: int, phase: float = 0.0) -> np.ndarray:
        """The items of a field at a step and a phase: ``Re cos p - Im sin p`` for a field that oscillates."""
        values = self._raw(name, step)
        if phase and self._phased(name):
            values = values * math.cos(phase)
            if f"{name}_imag" in self.scene.fields:
                values = values - math.sin(phase) * self._raw(f"{name}_imag", step)
        return values

    def _amplitude(self, name: str, step: int, component, width: int | None = None) -> np.ndarray:
        """Per item, the largest absolute value over the phases of what is drawn (the norm or a component; the
        first ``width`` components of a vector). For a complex field, |a cos p - b sin p| is largest at
        hypot(a, b) for a scalar; for a norm, at the root of the largest eigenvalue of [[a.a, -a.b], [-a.b, b.b]]."""
        def part(key):
            values = self._raw(key, step)
            return values[:, :width] if width is not None else values

        real = part(name)
        if f"{name}_imag" not in self.scene.fields:
            return np.abs(_scalar(real, component))
        imag = part(f"{name}_imag")
        if component is not None or real.ndim == 1:
            return np.hypot(_scalar(real, component), _scalar(imag, component))
        a, b = real.reshape(real.shape[0], -1), imag.reshape(imag.shape[0], -1)
        aa, bb, ab = np.sum(a * a, axis=1), np.sum(b * b, axis=1), np.sum(a * b, axis=1)
        return np.sqrt((aa + bb) / 2 + np.sqrt(((aa - bb) / 2) ** 2 + ab ** 2))

    def _steps_of(self, name: str, step: int):
        """The steps that share a scale: one per mode, all the steps otherwise."""
        f = self.scene.fields[name]
        if f.static or self.kind == "mode":
            return [step]
        return range(self.scene.n_steps)

    def scale(self, step: int) -> float:
        """The amplification of the displacement at a step (before the slider's factor)."""
        if not self.warps:
            return 0.0
        if self.look.warp != "auto":
            return float(self.look.warp)
        key = step if self.kind == "mode" else None
        if key not in self._scale_cache:
            norm = max(_top(self._amplitude("displacement", k, None, self.dim))
                       for k in self._steps_of("displacement", step))
            self._scale_cache[key] = WARP_FRACTION * self.diagonal / norm if norm > 0 else 0.0
        return self._scale_cache[key]

    def points(self, step: int, factor: float = 1.0, phase: float = 0.0) -> np.ndarray:
        """The nodes of the deformed shape: x + s u (NaN displacements count as zero)."""
        scale = self.scale(step) * factor
        if not scale:
            return self.scene.nodes
        motion = self.values("displacement", step, phase)[:, :self.dim]
        return self.scene.nodes + scale * np.nan_to_num(_pad3(motion))

    def colors(self, step: int, phase: float = 0.0) -> np.ndarray | None:
        """The scalar coloured at each node or cell: NaN for no colour (grey)."""
        if self.field is None:
            return None
        values = _scalar(self.values(self.look.field, step, phase), self.look.component)
        if self.categories is not None:
            values = np.where((values >= 0) & (values < len(self.categories)), values, np.nan)
        return values

    def clim(self, step: int) -> tuple[float, float]:
        """The colour range: given; the categories; per mode or over all the steps, on the items shown."""
        if self.look.clim is not None:
            return self.look.clim
        if self.categories is not None:
            return -0.5, len(self.categories) - 0.5
        name, component = self.look.field, self.look.component
        key = step if (self.kind == "mode" and not self.field.static) else None
        if key not in self._clim_cache:
            steps = self._steps_of(name, step)
            norm = component is None and self.field.item_shape != ()
            shown = self.nodes_shown if self.field.location == "node" else self.cells_shown
            if self._phased(name):
                top = max(_top(self._amplitude(name, k, component)[shown]) for k in steps)
                low, high = _range([np.array([0.0 if norm else -top, top])])
            else:
                low, high = _range(_scalar(self._raw(name, k), component)[shown] for k in steps)
                if norm:
                    low = 0.0
            self._clim_cache[key] = (low, high)
        return self._clim_cache[key]

    def bar_ticks(self, step: int) -> np.ndarray:
        """The values of the numbers of the colour bar (`Style.bar_ticks`): a count spread evenly over the range, or
        the values given within it; none for a categorical field (its names)."""
        if self.categories is not None:
            return np.zeros(0)
        low, high = self.clim(step)
        ticks = self.style.bar_ticks
        if isinstance(ticks, int):
            return np.linspace(low, high, ticks)
        values = np.asarray(ticks, dtype=np.float64)
        margin = 1e-9 * (high - low)
        return values[(values >= low - margin) & (values <= high + margin)]

    def category_colors(self) -> list[str]:
        """The colour of each category of a categorical field (``#rrggbb``): ``cmap`` (default ``tab10``, ``tab20``
        beyond 10 categories, ``turbo`` beyond 20) sampled evenly from its start to its end, as pyvista samples it."""
        from matplotlib import colormaps
        from matplotlib.colors import to_hex

        count = len(self.categories)
        name = self.look.cmap or ("tab10" if count <= 10 else "tab20" if count <= 20 else "turbo")
        if name not in colormaps:
            raise ValueError(f"view: no colour map {name!r} in matplotlib")
        return [to_hex(color) for color in colormaps[name](np.linspace(0.0, 1.0, count))]

    def bar_title(self) -> str:
        """The title of the colour bar: the field (or its name in `Style.names`), the component or the norm, the
        unit."""
        f = self.field
        text = self.style.names.get(self.look.field, self.look.field)
        if self.look.component_name is not None:
            text += f" {self.look.component_name}"
        elif f.item_shape != ():
            text += " (norm)"
        return f"{text} [{f.unit}]" if f.unit else text

    def title(self, step: int, factor: float = 1.0) -> str:
        """The title: that of the scene (or the text given), the step, the amplification of the displacement."""
        if self.look.title is False:
            return ""
        lines = [self.look.title if isinstance(self.look.title, str) else self.scene.meta.get("title") or ""]
        label = _step_label(self.scene, step)
        scale = self.scale(step) * factor
        if scale and scale != 1.0:
            label += f"{'   ' if label else ''}deformed x{scale:.3g}"
        lines.append(label)
        return "\n".join(line for line in lines if line)

    def _legend(self) -> list[tuple[str, str, str]]:
        """The legend of the model, (text, colour, mark of `MARKS`): the sets drawn, then the annotations, each with
        the count of its items shown; a contact by its name (``meta["contacts"][i]["name"]``, that of its declaration),
        else by its number from 1 (a scene without names)."""
        entries, style = [], self.style
        for i, ((kind, name), (location, _, ids)) in enumerate(zip(self.look.sets, self.sets)):
            shown = self.cells_shown if location == "cell" else self.nodes_shown
            count = int(np.count_nonzero(shown[ids]))
            word = {"node": "nodes", "cell": "cells", "part": "part"}[kind]
            entries.append((f"{word} {name} ({count})", style.set_color(i, name),
                            "patch" if location == "cell" else "point"))
        scene = self.scene
        for kind in self.look.annotate:
            if kind == "contacts":
                for i, contact in enumerate(scene.meta["contacts"]):
                    master = contact.get("master") or {}
                    slave = np.asarray(contact.get("slave", []), dtype=np.int64)
                    name = contact.get("name") if isinstance(contact.get("name"), str) else f"contact {i + 1}"
                    entries.append((f"{name}: slave nodes ({np.count_nonzero(self.nodes_shown[slave])})",
                                    style.color("slave"), "point"))
                    kind_of = master.get("kind")
                    square = kind_of == "plane" and len(_plane(np.asarray(master["point"], float),
                                                               np.asarray(master["normal"], float), self.extent)) == 4
                    text = {"plane": "rigid plane", "sphere": "rigid sphere",
                            "cylinder": "rigid cylinder"}.get(kind_of, "master facets")
                    entries.append((f"{name}: {text}", style.color("master"), "patch" if square else "line"))
                continue
            f = scene.fields[kind]                                             # the supports
            used = np.any(np.asarray(f.values)[..., :self.dim] != 0, axis=-1)   # [n] or [n_steps, n], translations
            count = int(np.count_nonzero((used if f.static else used.any(axis=0)) & self.nodes_shown))
            entries.append((f"supports ({count} nodes)", style.color(kind), "cone"))
        for frame in self.look.frames:
            shown = sum(self._frame_count(item) for item in self.scene.meta["frames"] if item["name"] == frame)
            if shown:
                entries.append((f"frame {frame} ({shown})", self.style.text_color, "arrow"))
        return entries

    def legend(self, step: int) -> list[tuple[str, str, str]]:
        """The legend at a step, (text, colour, mark of `MARKS`): that of the model (`entries`), then one entry per
        field of ``arrows=``, its name (or that of `Style.names`) and the largest value it draws at the step (over the
        phases of a mode), on the nodes shown."""
        out = list(self.entries)
        for spec in self.look.arrows:
            f = self.scene.fields[spec.field]
            largest = _top(self._amplitude(spec.field, step, None, self.dim)[self.nodes_shown])
            text = self.style.names.get(spec.field, spec.field.replace("_", " "))
            mark = "double" if spec.field in MOMENTS else "arrow"
            out.append((f"{text}, largest {largest:.3g}" + (f" {f.unit}" if f.unit else ""), spec.color, mark))
        return out

    def frame_points(self, states) -> np.ndarray:
        """The points [m, 3] that the camera frames: the shown nodes of the deformed shapes in the states (step,
        factor, phase) and what goes on them (the ends of the arrows and cones, the dots, the ends of the lines, the
        corners of the rigid plane). `_layout` projects them; `bounds_of` boxes them."""
        points = []
        for step, factor, phase in states:
            points.append(self.points(step, factor, phase)[self.nodes_shown])
            for item in self.primitives(step, factor, phase):
                if isinstance(item, _Glyphs) and len(item.points):
                    points.append(_glyph_ends(item))
                elif isinstance(item, _Lines) and len(item.segments):
                    points.append(item.points[np.unique(item.segments)])
                elif isinstance(item, (_Points, _Patch)) and len(item.points):
                    points.append(np.asarray(item.points, dtype=np.float64))
        return np.concatenate(points) if points else np.zeros((0, 3))

    def bounds_of(self, states) -> tuple:
        """The bounds of the model shown and of `frame_points` in the states (step, factor, phase): the camera of a
        film and of the sliders, and that of a selection (``on``)."""
        low, high = (array.copy() for array in self.shown_extent)
        points = self.frame_points(states)
        if len(points):
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
        return tuple(float(v) for pair in zip(low, high) for v in pair)

    def length(self) -> float:
        """The reference length of the glyphs: `GLYPH_FRACTION` of the diagonal of what is in view (``bounds``, else
        the selection, else the model)."""
        if self.look.bounds is not None:
            b = np.asarray(self.look.bounds).reshape(3, 2)
            return GLYPH_FRACTION * (float(np.linalg.norm(b[:, 1] - b[:, 0])) or self.diagonal)
        return GLYPH_FRACTION * self.span

    # -- what goes on the mesh ---------------------------------------------------------------------------------
    def solid(self) -> bool:
        """Whether the scene holds 3D cells: its edges are then those of its skin, which the engine extracts."""
        types = self.scene.vtk_cells()[0]
        return bool(np.any(np.isin(types, _VTK_SOLIDS)))

    def skin(self) -> list:
        """The faces of the skin of the solid cells (`_skin`), found once."""
        if self._skin is None:
            self._skin = _skin(self.scene)
        return self._skin

    def segments(self) -> np.ndarray:
        """The edges of the shown cells as node pairs [m, 2], each once: the sides of the lines, triangles and
        quadrilaterals, two segments through the mid-side node of a quadratic side (not the diagonals of the
        triangles VTK draws a quadrilateral with); and the sides between two nodes selected alone (`lone`). For a
        scene without 3D cells (`solid`)."""
        if self._segments is None:
            pairs, start = [np.zeros((0, 2), np.int64)], 0
            for cell_type, conn in self.scene.cells.items():
                order = _OUTLINES.get(VTK_CELLS[cell_type][0])
                shown = self.cells_shown[start:start + conn.shape[0]]
                start += conn.shape[0]
                if order is None or not conn.size:
                    continue
                chain = conn[:, order]
                sides = np.stack([chain[:, :-1], chain[:, 1:]], axis=-1)              # [cells, sides, 2]
                pairs.append(sides[shown].reshape(-1, 2))
                if self.lone.any():
                    sides = sides.reshape(-1, 2)
                    pairs.append(sides[self.lone[sides].all(axis=1)])
            self._segments = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
        return self._segments

    def primitives(self, step: int, factor: float = 1.0, phase: float = 0.0) -> list:
        """What goes on the mesh at a state, on the deformed shape, for the shown nodes: the node sets drawn
        (`_Points`), the supports (`_Glyphs` of cones, one per blocked translation, its tip on the node), the contacts
        (the slave nodes, the master facets as `_Lines`, the rigid plane a `_Lines` in 2D or a `_Patch` in 3D, the
        rigid sphere and cylinder `_Lines`, where the step puts them), then
        the arrows of ``arrows=`` (named ``"arrows <field>"``, `_arrows`: the loads ending on their nodes, the imposed
        displacements starting from them). Each has a fixed name: an engine replaces the previous one of
        that name, and removes it when it is empty."""
        style, scene, dim = self.style, self.scene, self.dim
        points = self.points(step, factor, phase)
        shown = self.nodes_shown
        length = self.length()
        out = []
        for i, ((_, name), (location, label, ids)) in enumerate(zip(self.look.sets, self.sets)):
            if location == "node":
                out.append(_Points(label, points[ids[shown[ids]]], style.set_color(i, name), 1.0,
                                   LEVELS["sets"]))
        for kind in self.look.annotate:
            if kind == "fixed":
                fixed = np.asarray(scene.fields["fixed"].values)
                fixed = (fixed if scene.fields["fixed"].static else fixed[step])[:, :dim]
                nodes, axes = np.nonzero(fixed)                    # the translations (not the rotations)
                keep = shown[nodes]
                nodes, along = nodes[keep], np.eye(3)[axes[keep]]
                framed = scene.meta.get("supports")                # those held along the directions of a frame
                if framed:
                    held = np.asarray(framed["nodes"], dtype=np.int64)
                    keep = shown[held]
                    nodes = np.concatenate([nodes, held[keep]])
                    along = np.concatenate([along, _pad3(np.asarray(framed["directions"], dtype=np.float64))[keep]])
                out.append(_Glyphs("fixed", "cone", points[nodes], along, np.full(nodes.size, 0.6 * length),
                                   "tip", style.color("fixed"), LEVELS["annotations"]))
            else:
                out.extend(self._contacts(points, step))
        for spec in self.look.arrows:
            out.append(self._arrows(f"arrows {spec.field}", spec, LEVELS["arrows"], step, points, phase))
        out.extend(self._frames(points, step))
        return out

    def _frame_anchors(self, item: dict, points: np.ndarray) -> np.ndarray:
        """The positions [m, 3] of the samples of a frame of ``meta["frames"]`` on the shape ``points``: their nodes
        (``item["nodes"]``), or the centres of their cells (``item["cells"]``: the mean of the nodes of the cell)."""
        if "nodes" in item:
            return points[np.asarray(item["nodes"], dtype=np.int64)]
        cells, start = np.asarray(item["cells"], dtype=np.int64), 0
        centres = np.zeros((cells.size, 3))
        for conn in self.scene.cells.values():
            mine = (cells >= start) & (cells < start + conn.shape[0])
            centres[mine] = points[conn[cells[mine] - start]].mean(axis=1)
            start += conn.shape[0]
        return centres

    def _frame_shown(self, item: dict) -> np.ndarray:
        """The mask [m] of the samples of a frame that are shown (``on=``): their node, or their cell."""
        if "nodes" in item:
            return self.nodes_shown[np.asarray(item["nodes"], dtype=np.int64)]
        return self.cells_shown[np.asarray(item["cells"], dtype=np.int64)]

    def _frame_count(self, item: dict) -> int:
        """The number of samples of a frame that are shown."""
        return int(np.count_nonzero(self._frame_shown(item)))

    def _frames(self, points: np.ndarray, step: int) -> list:
        """The local frames drawn (``frames=``) on the shape ``points``: three `_Glyphs` of arrows per frame name, x'
        red, y' green, z' blue (`TRIAD_COLORS`), named ``"frames <name> x'"``, each from its sample, along the axis
        of the frame there at the step (``"per_step"``: when a value of the frame is swept, those of the step; kept as
        the model gives it: the arrows follow the position of their node or cell, not the rotation of the
        deformation), of the length `FRAME_LENGTH` times the reference length. The axes out of the plane
        of the view (`FRAME_DRAWN`) are left out: two arrows in 2D."""
        out, dim = [], self.dim
        length = FRAME_LENGTH * self.length()
        for name in self.look.frames:
            anchors, axes = [], []
            for item in (f for f in self.scene.meta["frames"] if f["name"] == name):
                keep = self._frame_shown(item)
                anchors.append(self._frame_anchors(item, points)[keep])
                rows = np.asarray(item["axes"], dtype=np.float64)
                rows = rows[min(step, len(rows) - 1)] if item.get("per_step") else rows   # [n_steps, m, k, d]
                axes.append(rows.reshape(keep.size, -1, dim)[keep])
            for k, letter in enumerate("xyz"):
                at, along = [], []
                for where, rows in zip(anchors, axes):
                    if k < rows.shape[1]:
                        drawn = np.linalg.norm(rows[:, k], axis=1) > FRAME_DRAWN
                        at.append(where[drawn])
                        along.append(_pad3(rows[drawn, k]))
                at = np.concatenate(at) if at else np.zeros((0, 3))
                along = np.concatenate(along) if along else np.zeros((0, 3))
                out.append(_Glyphs(f"frames {name} {letter}'", "arrow", at, along, np.full(len(at), length), "tail",
                                   TRIAD_COLORS[k], LEVELS["frames"]))
        return out

    def _arrows(self, name: str, spec: _Arrows, level: float, step: int, points: np.ndarray,
                phase: float) -> _Glyphs:
        """The arrows of a vector field on the nodes at a state (its first ``dimension`` components, turned by the
        phase of a mode), on the shown nodes where its norm passes 1e-12 of its largest (`_largest`): with the scale
        ``"auto"``, the largest arrow over the steps that share a scale and over the phases is 2.5 times `length`;
        with a number, the length per unit of the field. In 3D, the outward normals of the skin at their nodes
        (`_skin_normals`, on the deformed shape)."""
        vectors = _pad3(self.values(spec.field, step, phase).reshape(self.scene.n_nodes, -1)[:, :self.dim])
        norms = np.linalg.norm(vectors, axis=1)
        top = self._largest(spec.field, step)
        nodes = np.flatnonzero((norms > 1e-12 * top) & self.nodes_shown) if top > 0 else np.zeros(0, np.int64)
        if spec.scale == "auto":
            unit = 2.5 * self.length() / top if top > 0 else 0.0
        else:
            unit = spec.scale
        normals = _skin_normals(self.scene, points, self.skin())[nodes] if self.dim == 3 and nodes.size \
            and self.solid() else None
        if spec.field in MOMENTS:                  # a moment: two arrows end to end on its axis, the double arrow
            lengths = unit * norms[nodes]
            ahead = 0.45 * lengths[:, None] * vectors[nodes] / np.maximum(norms[nodes], 1e-300)[:, None]
            where = points[nodes] - ahead if spec.anchor == "tip" else points[nodes] + ahead
            return _Glyphs(name, "arrow", np.concatenate([points[nodes], where]), np.tile(vectors[nodes], (2, 1)),
                           np.tile(0.55 * lengths, 2), spec.anchor, spec.color, level,
                           None if normals is None else np.tile(normals, (2, 1)))
        return _Glyphs(name, "arrow", points[nodes], vectors[nodes], unit * norms[nodes], spec.anchor, spec.color,
                       level, normals)

    def _largest(self, name: str, step: int) -> float:
        """The largest norm of a vector field on the shown nodes (its first ``dimension`` components), over the
        phases and over the steps that share a scale: one per mode, all the steps otherwise (`_steps_of`)."""
        f = self.scene.fields[name]
        key = ("arrows", name, step if (self.kind == "mode" and not f.static) else None)
        if key not in self._scale_cache:
            self._scale_cache[key] = max(_top(self._amplitude(name, k, None, self.dim)[self.nodes_shown])
                                         for k in self._steps_of(name, step))
        return self._scale_cache[key]

    def _contacts(self, points: np.ndarray, step: int) -> list:
        """The contacts at a step: the slave nodes (`_Points`), the master facets (`_Lines`), a rigid plane (a `_Lines`
        in 2D, a `_Patch` in 3D), sphere (`_Lines`: an arc in 2D, parallels and meridians in 3D, `_sphere`) or
        cylinder (`_Lines`: circles and generatrices, `_cylinder`) where the step puts it."""
        style, out = self.style, []
        for i, contact in enumerate(self.scene.meta["contacts"]):
            slave = np.asarray(contact.get("slave", []), dtype=np.int64)
            out.append(_Points(f"contact {i} slave", points[slave[self.nodes_shown[slave]]], style.color("slave"), 1.0,
                               LEVELS["contacts"]))
            master = _master_at(contact.get("master") or {}, step)
            name, color = f"contact {i} master", style.color("master")
            if master.get("kind") == "sphere":
                at, segments = _sphere(np.asarray(master["point"], float), float(master["radius"]), self.extent)
                out.append(_Lines(name, at, segments, color, 1.0, LEVELS["contacts"]))
            elif master.get("kind") == "cylinder":
                at, segments = _cylinder(np.asarray(master["point"], float), np.asarray(master["axis"], float),
                                         float(master["radius"]), self.extent)
                out.append(_Lines(name, at, segments, color, 1.0, LEVELS["contacts"]))
            elif master.get("kind") == "plane":
                corners = _plane(np.asarray(master["point"], float), np.asarray(master["normal"], float), self.extent)
                if corners.shape[0] == 2:
                    out.append(_Lines(name, corners, np.array([[0, 1]]), color, 1.0, LEVELS["contacts"]))
                else:
                    out.append(_Patch(name, corners, color, 0.3, LEVELS["contacts"]))
            elif master.get("kind") == "surface":
                pairs = [np.zeros((0, 2), np.int64)]
                for facet_type, facets in (master.get("facets") or {}).items():
                    order = _OUTLINES.get(VTK_CELLS[facet_type][0]) if facet_type in VTK_CELLS else None
                    if order is None or not len(facets):
                        continue
                    facets = np.asarray(facets, dtype=np.int64).reshape(len(facets), -1)
                    facets = facets[np.all(self.nodes_shown[facets], axis=1)]
                    chain = facets[:, order]
                    pairs.append(np.stack([chain[:, :-1], chain[:, 1:]], axis=-1).reshape(-1, 2))
                out.append(_Lines(name, points, np.concatenate(pairs), color, 1.0, LEVELS["contacts"]))
        return out

    def labels(self, points: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """The numbers of ``labels`` (the nodes, or the cells at their centres) shown and within ``bounds``: their
        positions and their texts; more than `LABELS_MAX` is a ValueError that asks for ``bounds``."""
        if self.look.labels == "nodes":
            where, ids = points, np.flatnonzero(self.nodes_shown)
        else:
            where = np.concatenate([points[conn].mean(axis=1) for conn in self.scene.cells.values()])
            ids = np.flatnonzero(self.cells_shown)
        if self.look.bounds is not None:
            b = np.asarray(self.look.bounds).reshape(3, 2)[:self.dim]           # a 2D scene: x and y
            tolerance = 1e-9 * self.diagonal
            inside = np.all((where[ids, :self.dim] >= b[:, 0] - tolerance)
                            & (where[ids, :self.dim] <= b[:, 1] + tolerance), axis=1)
            ids = ids[inside]
        if ids.size > LABELS_MAX:
            raise ValueError(f"view: labels: {ids.size} {self.look.labels} in view, more than {LABELS_MAX}; give "
                             f"bounds= to zoom on fewer")
        return where[ids], [str(i) for i in ids]
