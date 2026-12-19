"""The layout of a drawing, decided in one pass before anything is drawn: the side of the colour bar, the corner of
the legend, the zoom and the centre of the view (step 2b of the plan ``docs/plans/2026-11-21-viewer-style-vector.md``,
its amendment).

No render and no loop. The engine orients its camera (a named view, turned), then projects the points drawn on the
plane of the camera, ``uv`` (model units along its right and up directions); the texts take a room estimated from the
sizes of their fonts (`_Room`, in parts of the image). Then:

* the box of ``uv``; the scale that fits it in the area the texts leave (the title at the top, the band of the colour
  bar along its side), within `MARGIN`, is a closed formula; with ``bar="auto"`` both `AUTO_SIDES` are computed and the
  one that shows the model larger is kept;
* the centre of the view puts the centre of the box at the centre of that area;
* with ``legend="auto"``, the legend goes to the corner whose box covers the fewest points (a count), the first of
  `CORNERS` on a tie; when that corner still covers points, the legend takes a band of its own on the left, on the
  right, at the top (under the title) or at the bottom, the one that shows the model larger (a corner given: one of
  its two sides), and the model is fitted beside it (`_RESERVES`: four closed formulas, no search);
* the triad (the x, y, z axes, option ``triad``) takes a square box in a lower corner of the area the bar leaves: the
  lower left, or the lower right when the legend is given in the lower left; when its box covers points, the model
  is fitted beside it (a band on its side or at the bottom, the one that shows the model larger), and the legend
  ``"auto"`` does not take its corner (task E14);
* an exact camera keeps its frame (``frame=``): only the side of the bar (the band over the fewest points), the
  corner of the legend and the box of the triad are chosen for it.

In perspective, `_distance` gives the distance of the camera whose view, at every depth of the points, is at least as
high as the height found (a bound, not a search). Every engine applies the same `_Layout`. numpy only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

#: The margin around the model in the area the texts leave, in parts of that area on each side: the model fills
#: 1 - 2 MARGIN of its width or of its height.
MARGIN = 0.05
#: The sides of the colour bar that ``bar="auto"`` chooses from (``left`` and ``top`` are explicit choices).
AUTO_SIDES = ("right", "bottom")
#: The corners of the legend, in the order that settles a tie.
CORNERS = ("upper left", "upper right", "lower left", "lower right")
#: The band the legend may take when no corner is free, and the corner it then goes to, by `"auto"` or by the corner
#: given.
_RESERVES = {"auto": {"left": "upper left", "right": "upper right", "top": "upper left", "bottom": "lower left"},
             "upper left": ("left", "top"), "upper right": ("right", "top"), "lower left": ("left", "bottom"),
             "lower right": ("right", "bottom")}
#: The smallest extent of the box of the model, in parts of its largest extent (a flat or a point model).
_THIN = 1e-9


@dataclass(frozen=True)
class _Room:
    """The room the texts take, in parts of the image: ``title`` the height of the band of the title at the top (the
    title at the upper left, ``title_width`` wide); ``bar`` the thickness of the band of the colour bar for each side
    it may take (a width for ``right`` and ``left``, a height for ``bottom`` and ``top``; its numbers, its title and
    the names of the categories included), empty without a colour bar; ``legend`` the (width, height) of the legend,
    or None; ``triad`` the (width, height) of the box of the triad, or None."""

    title: float
    bar: Mapping
    legend: tuple | None
    title_width: float = 1.0
    triad: tuple | None = None


@dataclass(frozen=True)
class _Layout:
    """What the engines apply: the side of the bar (None: no bar), the corner of the legend (None: none) and its box,
    the area left to the model, the height the image shows (model units, at the focal plane: twice the parallel scale)
    and the point of the plane of the camera at the centre of the image. Boxes are ``(x0, x1, y0, y1)`` in parts of
    the image from its lower left corner; ``triad`` the box of the triad (None: no triad)."""

    bar: str | None
    legend: str | None
    legend_box: tuple | None
    free: tuple
    height: float
    center: tuple
    triad: tuple | None = None


def _free(room: _Room, bar: str | None, reserve: str | None = None, triad: str | None = None) -> tuple:
    """The area the title, the band of the bar, on the side ``reserve`` (``"left"``, ``"right"``, ``"top"`` or
    ``"bottom"``) the band of the legend, and on the side ``triad`` (``"left"``, ``"right"`` or ``"bottom"``) that of
    the triad leave to the model."""
    x0, x1, y0, y1 = 0.0, 1.0, 0.0, 1.0 - room.title
    band = room.bar.get(bar, 0.0) if bar is not None else 0.0
    if bar == "right":
        x1 -= band
    elif bar == "left":
        x0 += band
    elif bar == "bottom":
        y0 += band
    elif bar == "top":
        y1 -= band
    if reserve == "left":
        x0 += room.legend[0]
    elif reserve == "right":
        x1 -= room.legend[0]
    elif reserve == "top":
        y1 -= room.legend[1]
    elif reserve == "bottom":
        y0 += room.legend[1]
    if triad == "left":
        x0 += room.triad[0]
    elif triad == "right":
        x1 -= room.triad[0]
    elif triad == "bottom":
        y0 += room.triad[1]
    return x0, x1, y0, y1


def _box(uv: np.ndarray, least: float = 0.0) -> tuple:
    """(umin, umax, vmin, vmax) of the points, each extent at least `_THIN` of the largest and at least ``least`` (a
    model seen end-on, a single node: all its points on one spot); 1 for a point without ``least``."""
    if not len(uv):
        half = max(least, 1.0) / 2
        return -half, half, -half, half
    low, high = uv.min(axis=0), uv.max(axis=0)
    thin = _THIN * (float(np.max(high - low)) or 1.0)
    centre, half = (low + high) / 2, np.maximum((high - low) / 2, max(thin, least / 2))
    return centre[0] - half[0], centre[0] + half[0], centre[1] - half[1], centre[1] + half[1]


def _fit(box: tuple, aspect: float, free: tuple) -> float:
    """The height the image shows (model units) for the box to fill the free area within `MARGIN`: the larger of what
    its height and its width ask; ``aspect`` is the width of the image over its height. Infinite when the free area
    is empty (a candidate set aside)."""
    width, height = box[1] - box[0], box[3] - box[2]
    room_w = (free[1] - free[0]) * (1.0 - 2.0 * MARGIN)
    room_h = (free[3] - free[2]) * (1.0 - 2.0 * MARGIN)
    if room_w <= 0 or room_h <= 0:
        return math.inf
    return max(height / room_h, width / (aspect * room_w))


def _first_best(options, cost):
    """The first option whose cost is within 1e-9 (relative) of the least: a tie is settled by the order of the options,
    not by the rounding of the sums."""
    costs = [cost(option) for option in options]
    least = min(costs)
    return next(option for option, value in zip(options, costs) if value <= least + 1e-9 * abs(least))


def _in_image(uv: np.ndarray, aspect: float, height: float, center: tuple) -> np.ndarray:
    """The points in parts of the image from its lower left corner."""
    return np.column_stack([0.5 + (uv[:, 0] - center[0]) / (height * aspect), 0.5 + (uv[:, 1] - center[1]) / height])


def _count(xy: np.ndarray, box: tuple) -> int:
    x0, x1, y0, y1 = box
    return int(np.count_nonzero((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)))


def _band(room: _Room, side: str) -> tuple:
    """The box of the band of the bar on a side, under the title for the vertical ones."""
    band, top = room.bar[side], 1.0 - room.title
    return {"right": (1.0 - band, 1.0, 0.0, top), "left": (0.0, band, 0.0, top), "bottom": (0.0, 1.0, 0.0, band),
            "top": (0.0, 1.0, top - band, top)}[side]


def _legend_box(room: _Room, corner: str, bar: str | None) -> tuple:
    """The box of the legend in a corner: under the title at the top (at the upper right, only when the title reaches
    it), beside the band of a vertical bar on its side, above (or under) the band of a horizontal bar on its edge."""
    width, height = room.legend
    x0, x1, y0, y1 = _free(room, bar)
    left, upper = corner.endswith("left"), corner.startswith("upper")
    xs = (x0, x0 + width) if left else (x1 - width, x1)
    if upper and not left and bar != "top" and xs[0] >= room.title_width:
        y1 = 1.0                                          # the upper right, clear of a short title
    ys = (y1 - height, y1) if upper else (y0, y0 + height)
    return xs + ys


def _triad_box(room: _Room, corner: str, bar: str | None) -> tuple:
    """The box of the triad in a lower corner of the area the title and the band of the bar leave."""
    width, height = room.triad
    x0, x1, y0, _ = _free(room, bar)
    return ((x0, x0 + width) if corner == "lower left" else (x1 - width, x1)) + (y0, y0 + height)


def _layout(uv, aspect: float, room: _Room, *, bar="auto", legend="auto", frame=None, marks=None,
            least: float = 0.0) -> _Layout:
    """The layout of a drawing. ``uv`` [n, 2]: the points to frame on the plane of the camera; ``aspect``: the width of
    the image over its height; ``room``: what the texts take; ``bar`` and ``legend``: ``"auto"``, a side or a corner,
    or None; ``frame``: (height, center) of an exact camera, kept, or None to fit the box; ``marks`` [m, 2]: the
    points the legend must not cover (default ``uv``: they differ when the frame is a box, the corners of ``bounds=``
    or of a film); ``least``: the smallest extent of the box framed (`_box`)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    marks = uv if marks is None else np.asarray(marks, dtype=np.float64).reshape(-1, 2)
    sides = () if not room.bar or bar is None else (AUTO_SIDES if bar == "auto" else (bar,))
    sides = tuple(side for side in sides if side in room.bar)
    box = _box(uv, least)
    centre = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)

    def frame_for(side, reserve=None, band=None):
        free = _free(room, side, reserve, band)
        height = _fit(box, aspect, free)
        fx, fy = (free[0] + free[1]) / 2, (free[2] + free[3]) / 2
        return free, height, (centre[0] - (fx - 0.5) * height * aspect, centre[1] - (fy - 0.5) * height)

    if frame is None:
        # the side that shows the model larger (the smaller height), the first of AUTO_SIDES on a tie
        side = _first_best(sides, lambda s: frame_for(s)[1]) if sides else None
        free, height, center = frame_for(side)
        if not math.isfinite(height):
            raise ValueError(f"view: the texts leave no room to the model (free area {free}); give a smaller "
                             f"font_size or a larger size")
        xy = _in_image(marks, aspect, height, center)
    else:
        height, center = float(frame[0]), (float(frame[1][0]), float(frame[1][1]))
        xy = _in_image(marks, aspect, height, center)
        side = min(sides, key=lambda s: _count(xy, _band(room, s))) if sides else None
        free = _free(room, side)

    # the triad in a lower corner; the model beside it when its box covers points (no band that fits: over them)
    triad = band = triad_corner = None

    def triad_band(reserve):
        """The band of the triad beside that of the legend (None: none), the one that shows the model larger, or None
        when no band fits."""
        bands = ("left" if triad_corner == "lower left" else "right", "bottom")
        chosen = _first_best(bands, lambda b: frame_for(side, reserve, b)[1])
        return chosen if math.isfinite(frame_for(side, reserve, chosen)[1]) else None

    if room.triad is not None:
        triad_corner = "lower right" if legend == "lower left" else "lower left"
        triad = _triad_box(room, triad_corner, side)
        if frame is None and _count(xy, triad):
            band = triad_band(None)
            if band is not None:
                free, height, center = frame_for(side, None, band)
                xy = _in_image(marks, aspect, height, center)
    corner = box_of_legend = None
    if legend is not None and room.legend is not None:
        corners = CORNERS if legend == "auto" else (legend,)
        corners = tuple(c for c in corners if c != triad_corner)       # a corner given is never the triad's
        corner = min(corners, key=lambda c: _count(xy, _legend_box(room, c, side)))
        if frame is None and _count(xy, _legend_box(room, corner, side)):
            # no corner is free: the legend takes a band of its own, the model is fitted beside it
            reserves = (tuple(r for r, c in _RESERVES["auto"].items() if c != triad_corner) if legend == "auto"
                        else _RESERVES[corner])
            reserve = _first_best(reserves, lambda r: frame_for(side, r, band)[1])
            if math.isfinite(frame_for(side, reserve, band)[1]):   # no band that fits: the legend stays over the model
                free, height, center = frame_for(side, reserve, band)
                corner = _RESERVES["auto"][reserve] if legend == "auto" else corner
                if triad is not None and band is None and \
                        _count(_in_image(marks, aspect, height, center), triad):
                    band = triad_band(reserve)             # the model moved under the triad: its band too
                    if band is not None:
                        free, height, center = frame_for(side, reserve, band)
        box_of_legend = _legend_box(room, corner, side)
    return _Layout(bar=side, legend=corner, legend_box=box_of_legend, free=free, height=height, center=center,
                   triad=triad)


def _distance(height: float, view_angle: float, depth: np.ndarray) -> float:
    """The distance from the focal point of a perspective camera of ``view_angle`` (degrees) whose view is at least
    ``height`` high at every depth of the points (``depth``: their heights over the focal plane towards the camera):
    the distance that shows ``height`` at the focal plane, moved back by the largest depth. A bound, closed form."""
    near = float(np.max(depth, initial=0.0))
    return height / (2.0 * math.tan(math.radians(view_angle) / 2.0)) + max(near, 0.0)
