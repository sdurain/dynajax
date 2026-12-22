"""The options of a drawing, checked against its scene before anything is drawn: `_Look`; and `Style`, how it is
drawn.

`show`, `shot`, `film` and `figure` (``_render.py``) take the same options (`OPTIONS`), each a keyword argument of
its signature, so that an editor shows them (task E14): they say *what* is drawn. `_options` gathers them from the
arguments of a call; `_look` checks them against the scene (an unknown option is a TypeError, an unknown field,
component, set or annotation a ValueError naming those the scene holds) and gives the `_Look` that the staging
(``_staging.py``) and the engines (``_pyvista.py``) read. `Style`, given by the option ``style``, says *how* it is
drawn (fonts, colour bar, colours, legend, LaTeX), and is reused from one drawing to the next (a whole paper); the
option ``camera`` places the view (`_camera`). Decision ``docs/decisions/2026-11-21-viewer-style-camera.md``. The
option ``on`` restricts the drawing to parts or sets (`_on`, on the regions of the library, ``model._regions``),
``outside`` says what becomes of the rest, ``arrows`` draws vector fields on the nodes as arrows (`_Arrows`):
decision ``docs/decisions/2026-11-21-viewer-selection-arrows.md``. ``sets`` draws regions by the same rule
(`_chosen_sets`); ``annotate`` draws the supports and the contacts, while the loads and the imposed displacements are
arrows (one way to draw an arrow).

matplotlib (a dependency of pyvista) is imported only to read a colour given by name or to find a font: ``import
dyna_jax`` loads no library of drawing.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field as _field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from dyna_jax.exchange.scene import TENSOR_COMPONENTS, Scene
from dyna_jax.model._regions import KINDS, Regions

#: What ``annotate`` draws: the node field ``fixed`` (the supports) and ``meta["contacts"]``. The loads and the imposed
#: displacements are arrows (``arrows="loads"``, ``arrows="imposed"``).
ANNOTATIONS = ("fixed", "contacts")
#: What ``labels`` numbers: the nodes or the cells (0-based indices of the scene, in its global cell order).
LABELS = ("nodes", "cells")
#: The most numbers ``labels`` draws: beyond, ``bounds=`` narrows the view.
LABELS_MAX = 1000
#: The options of `show`, `shot`, `film` and `figure`: keyword arguments of each, of the same defaults.
OPTIONS = ("field", "component", "warp", "cmap", "edges", "clim", "title", "bounds", "sets", "annotate", "labels",
           "style", "camera", "on", "outside", "arrows", "frames", "triad")
#: What becomes of the model outside of the selection ``on``: drawn in a pale grey (`Style.ghost_color`,
#: `Style.ghost_opacity`), or not drawn.
OUTSIDE = ("ghost", "hidden")
#: The vector fields of the scene schema that are forces: their arrows end on their node (``anchor="tip"``); the
#: arrows of the other fields start from it. ``contact_traction`` is the tangential force on the slave (per area).
FORCES = ("loads", "reactions", "contact_force", "contact_traction", "moments", "reaction_moments")
#: The vector fields that are moments (task T04.3): drawn as double arrows, along the axis of the rotation (the right
#: hand rule: the moment turns from the tail to the tip of the arrow as a right-hand screw advances).
MOMENTS = ("moments", "reaction_moments")
#: The colours of the arrows of a field without one (``arrows=``, `Style.colors`), in turn: the colours of tab10 that
#: the annotations leave.
ARROW_COLORS = ("#9467bd", "#8c564b", "#17becf", "#bcbd22")
#: Where `Style.bar` puts the colour bar.
BARS = ("right", "left", "bottom", "top")
#: The corners of `Style.legend`.
CORNERS = ("upper left", "upper right", "lower left", "lower right")
#: The named views of the option ``camera``: the plane seen (``"xz"``: from -y, z up) or the isometric view.
VIEWS = ("xy", "xz", "yz", "iso")
#: The TeX engines of `Style.texsystem` (the PGF figures and ``latex=True``).
TEXSYSTEMS = ("pdflatex", "lualatex", "xelatex")
#: The colours by default (`Style.colors`) of the annotations, violet supports (a hue that the categorical palettes
#: tab10 and tab20 of the parts and materials do not have, so that the cones stand out on any part: 72 in CIELAB from
#: the nearest of their colours, of the sets and of the other annotations; the blue of before was 20 from the blue of
#: tab10, the colour of a first part), the slave nodes of a contact pink, its master facets or rigid plane, sphere or
#: cylinder black, and of the arrows of three fields, red loads, orange imposed displacements and green tangential
#: tractions of the contacts.
ANNOTATION_COLORS = MappingProxyType({"fixed": "#8b00ff", "loads": "#d62728", "imposed": "#ff7f0e",
                                      "slave": "#e377c2", "master": "#222222", "contact_traction": "#2ca02c",
                                      "moments": "#a50f15", "reaction_moments": "#6a3d9a"})
#: The colours of the x, y and z axes of the triad (option ``triad``): those of pyvista's axes (tomato, seagreen,
#: mediumblue), in every engine.
TRIAD_COLORS = ("#ff6347", "#2e8b57", "#0000cd")
#: The colours of the sets by default, in turn (Dark2, apart from the colours of the annotations).
SET_COLORS = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666")
#: The grey of the mesh without a field, of the items without value and of what lies outside of a selection.
GREY = "#d3d3d3"
#: The categorical fields of a model, by preference, coloured when the scene has no displacement.
_MODEL_FIELDS = ("part", "material", "cell_type")
#: The (i, j) of each name of `TENSOR_COMPONENTS` (i <= j), and its name.
_TENSOR_NAME = dict(zip(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)), TENSOR_COMPONENTS))
#: Components of a [3, 3] tensor by name, both orders of the shear terms (``"xy"`` and ``"yx"``).
_TENSOR_INDEX = {name: index for index, name in _TENSOR_NAME.items()}
_TENSOR_INDEX.update({name[::-1]: (j, i) for name, (i, j) in list(_TENSOR_INDEX.items())})

_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_FONT_FILES = (".ttf", ".otf")


def _hex(value, what: str, where: str = "view.Style") -> str:
    """A colour as ``#rrggbb``: a name of matplotlib (``"red"``, ``"tab:blue"``, ``"0.5"``), ``#rrggbb`` or
    ``(r, g, b)`` in [0, 1]. matplotlib is imported only for what is not already ``#rrggbb``."""
    if isinstance(value, str) and _HEX.fullmatch(value):
        return value.lower()
    from matplotlib.colors import to_hex

    try:
        return to_hex(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where}: {what} is a colour (a name, '#rrggbb' or (r, g, b) in [0, 1]), got "
                         f"{value!r}") from error


def _font_file(font) -> str | None:
    """The file of a font: itself for a .ttf or .otf file, else the file matplotlib's font manager finds for the
    family (no fallback to another family)."""
    if font is None:
        return None
    if not isinstance(font, (str, Path)) or not str(font):
        raise TypeError(f"view.Style: font is None, a family or a .ttf/.otf file, got {font!r}")
    if str(font).lower().endswith(_FONT_FILES):
        path = Path(font).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"view.Style: no font file {font}")
        return str(path.resolve())
    from matplotlib import font_manager

    try:
        found = font_manager.findfont(font_manager.FontProperties(family=str(font)), fallback_to_default=False)
        return str(Path(found))                           # a plain path (matplotlib 3.11 gives a FontPath)
    except ValueError as error:
        raise ValueError(f"view.Style: no font {str(font)!r} found by matplotlib's font manager; give 'sans-serif', "
                         f"'serif', 'monospace', an installed family or a .ttf/.otf file") from error


def _real(value) -> float | None:
    """A finite Python, NumPy or JAX real number as a float; None for anything else (a bool, a text, an array, NaN)."""
    if (isinstance(value, (bool, np.bool_, str)) or np.ndim(value) != 0 or np.asarray(value).dtype.kind not in "iuf"
            or not math.isfinite(float(value))):
        return None
    return float(value)


def _positive(value, what: str):
    """None, or a positive number as a float."""
    if value is None:
        return None
    number = _real(value)
    if number is None or number <= 0:
        raise ValueError(f"view.Style: {what} is a positive number or None, got {value!r}")
    return number


class _Frozen(Mapping):
    """A read-only dict that hashes, pickles and copies, unlike ``MappingProxyType``: a `Style` holding it can be a
    key, go to another process or be deep-copied."""

    __slots__ = ("_items",)

    def __init__(self, items=()):
        self._items = dict(items)

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(tuple(sorted(self._items.items())))

    def __eq__(self, other) -> bool:
        return isinstance(other, Mapping) and self._items == dict(other.items())

    def __repr__(self) -> str:
        return repr(self._items)


def _texts(value, what: str) -> _Frozen:
    if not isinstance(value, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise TypeError(f"view.Style: {what} is a dict {{field name: text}}, got {value!r}")
    return _Frozen(value)


@dataclass(frozen=True)
class Style:
    r"""How a scene is drawn; the options of `show`, `shot`, `film` and `figure` say what is drawn.

    One `Style` serves a whole paper: ``paper = Style(font_size=9, bar="bottom")``, then ``shot(..., style=paper)``.
    Colours are names of matplotlib (``"red"``, ``"tab:blue"``, ``"0.5"``), ``#rrggbb`` or (r, g, b) in [0, 1]; they are
    kept as ``#rrggbb``. The dicts are kept read-only; a `Style` hashes, pickles and copies.

    Parameters
    ----------
    font : str, optional
        ``"sans-serif"``, ``"serif"``, ``"monospace"``, a family that matplotlib's font manager finds, or a .ttf or .otf
        file. Resolved once into a file (`font_file`) that every engine uses (a PGF figure takes the font of the LaTeX
        document). Default: that of each engine (VTK's Arial in pyvista).
    font_size : float, optional
        The size of every text in points (>= 1). Default: in pyvista, a size that follows the height of the image (the
        title and the legend at 1/32 of it, the colour bar at 0.8 and 0.7 of that). pyvista renders at 72 dpi: one point
        is one pixel of the image.
    text_color : colour, default black
        The title, the colour bar and the numbers.
    background : colour or None, default white
        None: transparent (a PNG with an alpha channel; refused by `film`, a GIF, and by a JPEG).
    bar : {"auto", "right", "left", "bottom", "top"} or None, default "auto"
        Where the colour bar goes. ``"auto"``: on the right or at the bottom, the side that leaves the model larger.
        None: no bar.
    bar_format : str, default "%.3g"
        The printf format of its numbers.
    bar_ticks : int or sequence of float, default 5
        How many numbers it shows, evenly spread over the range, or their values (those within the range are shown).
    legend : {"auto", "upper left", "upper right", "lower left", "lower right"} or None, default "auto"
        The corner of the legend. ``"auto"``: the corner over the fewest points of the model, the upper left on a tie;
        above the view, on the left, in the html page. None: no legend.
    colors : dict, optional
        ``{name: colour}``, over `ANNOTATION_COLORS`: the supports (``fixed``) and the contacts (``slave``, ``master``);
        a field name gives the colour of its arrows (``loads``, ``imposed`` and the others).
    set_colors : sequence of colours or dict, optional
        The colours of the sets, in turn (default `SET_COLORS`), or ``{set name: colour}``, the sets not named taking
        `SET_COLORS` in turn.
    mesh_color : colour, default `GREY`
        The mesh without a coloured field.
    nan_color : colour, default `GREY`
        The items without value of the coloured field.
    ghost_color, ghost_opacity : colour and float, default `GREY` and 0.3
        The faded mesh under the cell sets when no field is coloured, and the model outside of a selection.
    edge_color : colour, default black
        The edges of the cells.
    edge_width : float, optional
        Their width in points. Default: 1 pixel in pyvista.
    point_size : float, optional
        The diameter of the dots in points (> 0): the node sets, the slave nodes of the contacts, the nodes selected
        alone by ``on=``; 1.2 times it the nodes of a field drawn on its nodes (``contact_pressure``) and the nodes
        alone coloured by a node field. Default: 1/64 of the height of the image in pyvista (at least 8 pixels), 3
        points in a figure (2D, and the image of a 3D one).
    line_width : float, optional
        The width of the lines of the contacts (the master facets, the rigid line of a 2D scene) in points (> 0).
        Default: 3 pixels in pyvista, 1 point in a figure (2D, and the image of a 3D one).
    names : dict, optional
        ``{field name: text}`` shown in place of a field's name (the title of the colour bar), e.g. ``{"von_mises":
        r"$\sigma_\mathrm{VM}$"}``.
    latex : bool, default False
        True typesets the texts of a matplotlib figure with LaTeX (usetex, which always runs ``latex``, whatever
        ``texsystem``); False: matplotlib's mathtext, which reads ``$...$`` too.
    texsystem : {"pdflatex", "lualatex", "xelatex"}, default "pdflatex"
        The TeX engine that measures the texts of a PGF figure: that of the document which inputs it.
    preamble : str, default ""
        LaTeX lines added to the preamble of a PGF figure and of the texts of ``latex=True``
        (``r"\usepackage{siunitx}"``).
    """

    font: str | None = None
    font_size: float | None = None
    text_color: object = "#000000"
    background: object = "#ffffff"
    bar: str | None = "auto"
    bar_format: str = "%.3g"
    bar_ticks: object = 5
    legend: str | None = "auto"
    colors: Mapping = _field(default_factory=dict)
    set_colors: object = SET_COLORS
    mesh_color: object = GREY
    nan_color: object = GREY
    ghost_color: object = GREY
    ghost_opacity: float = 0.3
    edge_color: object = "#000000"
    edge_width: float | None = None
    names: Mapping = _field(default_factory=dict)
    latex: bool = False
    texsystem: str = "pdflatex"
    preamble: str = ""
    point_size: float | None = None                  # last: a Style given by position keeps its fields
    line_width: float | None = None
    #: The file of `font`, resolved once (None for the default font of each engine).
    font_file: str | None = _field(init=False, repr=False, compare=False)

    def __post_init__(self):
        def put(name, value):
            object.__setattr__(self, name, value)

        put("font_file", _font_file(self.font))
        put("font", None if self.font is None else str(self.font))
        put("font_size", _positive(self.font_size, "font_size"))
        if self.font_size is not None and self.font_size < 1:
            raise ValueError(f"view.Style: font_size is a size in points >= 1 or None, got {self.font_size!r}")
        for name in ("text_color", "mesh_color", "nan_color", "ghost_color", "edge_color"):
            put(name, _hex(getattr(self, name), name))
        put("background", None if self.background is None else _hex(self.background, "background"))
        if self.bar is not None and self.bar not in ("auto",) + BARS:
            raise ValueError(f"view.Style: bar is 'auto', one of {BARS} or None, got {self.bar!r}")
        try:
            formatted = self.bar_format % 1.5
        except (TypeError, ValueError):
            formatted = None
        if not isinstance(self.bar_format, str) or not isinstance(formatted, str):
            raise ValueError(f"view.Style: bar_format is a printf format of one number ('%.3g'), got "
                             f"{self.bar_format!r}")
        ticks = self.bar_ticks
        if isinstance(ticks, (int, np.integer)) and not isinstance(ticks, (bool, np.bool_)):
            if ticks < 0:
                raise ValueError(f"view.Style: bar_ticks is a count >= 0 or values, got {ticks!r}")
            put("bar_ticks", int(ticks))
        else:
            try:
                values = None if isinstance(ticks, (str, bool, np.bool_)) else tuple(float(t) for t in ticks)
            except (TypeError, ValueError):
                values = None
            if values is None or not all(math.isfinite(t) for t in values):
                raise ValueError(f"view.Style: bar_ticks is a count >= 0 or finite values, got {ticks!r}")
            put("bar_ticks", values)
        if self.legend is not None and self.legend not in ("auto",) + CORNERS:
            raise ValueError(f"view.Style: legend is 'auto', one of {CORNERS} or None, got {self.legend!r}")
        if not isinstance(self.colors, Mapping) or not all(isinstance(k, str) for k in self.colors):
            raise TypeError(f"view.Style: colors is a dict {{annotation or field name: colour}}, got {self.colors!r}")
        put("colors", _Frozen({name: _hex(value, f"colors[{name!r}]") for name, value in self.colors.items()}))
        if isinstance(self.set_colors, Mapping):
            if not all(isinstance(k, str) for k in self.set_colors):
                raise TypeError(f"view.Style: set_colors is colours in turn or {{set name: colour}}, got "
                                f"{self.set_colors!r}")
            put("set_colors", _Frozen({name: _hex(value, f"set_colors[{name!r}]")
                                       for name, value in self.set_colors.items()}))
        else:
            if isinstance(self.set_colors, str):
                raise TypeError(f"view.Style: set_colors is colours in turn or {{set name: colour}}, got "
                                f"{self.set_colors!r}")
            cycle = tuple(_hex(value, "set_colors") for value in self.set_colors)
            if not cycle:
                raise ValueError("view.Style: set_colors holds at least one colour")
            put("set_colors", cycle)
        opacity = _real(self.ghost_opacity)
        if opacity is None or not 0.0 <= opacity <= 1.0:
            raise ValueError(f"view.Style: ghost_opacity is in [0, 1], got {self.ghost_opacity!r}")
        put("ghost_opacity", opacity)
        put("edge_width", _positive(self.edge_width, "edge_width"))
        put("point_size", _positive(self.point_size, "point_size"))
        put("line_width", _positive(self.line_width, "line_width"))
        put("names", _texts(self.names, "names"))
        if not isinstance(self.latex, (bool, np.bool_)):
            raise TypeError(f"view.Style: latex is True or False, got {self.latex!r}")
        put("latex", bool(self.latex))
        if self.texsystem not in TEXSYSTEMS:
            raise ValueError(f"view.Style: texsystem is one of {TEXSYSTEMS}, got {self.texsystem!r}")
        if not isinstance(self.preamble, str):
            raise TypeError(f"view.Style: preamble is a text, got {self.preamble!r}")

    def color(self, name: str) -> str:
        """Return the colour of the annotation or arrow field ``name``, None for a field without a colour given.

        Parameters
        ----------
        name : str
            An annotation (``"fixed"``, ``"slave"``, ``"master"``) or an arrow field (``"loads"``, ``"imposed"``, ...).

        Returns
        -------
        str or None
            ``#rrggbb``.
        """
        return self.colors.get(name, ANNOTATION_COLORS.get(name))

    def set_color(self, index: int, name: str) -> str:
        """Return the colour of the set ``name``, the ``index``-th set drawn.

        Parameters
        ----------
        index : int
            Position of the set among those drawn.
        name : str
            Name of the set.

        Returns
        -------
        str
            ``#rrggbb``: the colour given to ``name``, else the ``index``-th of the palette, in turn.
        """
        if isinstance(self.set_colors, Mapping):
            return self.set_colors.get(name) or SET_COLORS[index % len(SET_COLORS)]
        return self.set_colors[index % len(self.set_colors)]


@dataclass(frozen=True)
class _Camera:
    """The option ``camera``, checked: a named view turned and zoomed after the framing, or an exact camera."""

    view: str                          # one of VIEWS ("iso" under an exact camera)
    azimuth: float = 0.0               # degrees, about the view-up direction, then
    elevation: float = 0.0             # degrees, about the cross product of the view plane normal and the view-up
    roll: float = 0.0                  # degrees, about the direction of projection
    zoom: float = 1.0                  # > 1 comes closer (the parallel scale or the view angle divided by it)
    position: tuple | None = None      # an exact camera: its position, focal point, view-up, projection
    focal_point: tuple | None = None
    up: tuple | None = None
    parallel: bool = False


_TURNED = ("view", "azimuth", "elevation", "roll", "zoom")
_EXACT = ("position", "focal_point", "up", "parallel", "zoom")


def _camera(scene: Scene, camera) -> _Camera:
    """The option ``camera``: None (``"iso"``; ``"xy"`` for a 2D scene), a name of `VIEWS`, ``{view, azimuth,
    elevation, roll, zoom}`` (each key optional) or ``{position, focal_point, up, parallel, zoom}`` (an exact camera;
    position and focal_point required, up (0, 0, 1) by default). A 2D scene takes ``"xy"`` and ``zoom`` only."""
    planar = scene.meta["dimension"] == 2
    default = "xy" if planar else "iso"
    if camera is None:
        return _Camera(view=default)
    if isinstance(camera, str):
        camera = {"view": camera}
    if not isinstance(camera, Mapping):
        raise TypeError(f"view: camera is a view {VIEWS}, {{view, azimuth, elevation, roll, zoom}} or {{position, "
                        f"focal_point, up, parallel}}, got {camera!r}")
    keys = set(camera)
    exact = "position" in keys or "focal_point" in keys
    allowed = _EXACT if exact else _TURNED
    if not keys <= set(allowed) or (exact and not {"position", "focal_point"} <= keys):
        raise ValueError(f"view: camera is {{view, azimuth, elevation, roll, zoom}} or {{position, focal_point, up, "
                         f"parallel, zoom}} (position and focal_point required), got the keys {sorted(keys)}")
    if planar and (exact or not keys <= {"view", "zoom"} or camera.get("view", "xy") != "xy"):
        raise ValueError(f"view: a 2D scene is seen in the xy plane: camera is 'xy' or {{'zoom': z}}, got {camera!r}")

    def angle(key):
        value = _real(camera.get(key, 0.0))
        if value is None:
            raise ValueError(f"view: camera[{key!r}] is a finite number of degrees, got {camera[key]!r}")
        return value

    zoom = _real(camera.get("zoom", 1.0))
    if zoom is None or zoom <= 0:
        raise ValueError(f"view: camera['zoom'] is a positive number, got {camera['zoom']!r}")
    if not exact:
        view = camera.get("view", default)
        if view not in VIEWS:
            raise ValueError(f"view: camera['view'] is one of {VIEWS}, got {view!r}")
        return _Camera(view=view, azimuth=angle("azimuth"), elevation=angle("elevation"), roll=angle("roll"),
                       zoom=zoom)

    def point(key, value):
        array = np.asarray(value, dtype=np.float64) if not isinstance(value, str) else np.array([np.nan])
        if array.shape != (3,) or not np.all(np.isfinite(array)):
            raise ValueError(f"view: camera[{key!r}] is 3 finite numbers, got {value!r}")
        return tuple(float(v) for v in array)

    position, focal = point("position", camera["position"]), point("focal_point", camera["focal_point"])
    up = point("up", camera.get("up", (0.0, 0.0, 1.0)))
    direction = np.subtract(focal, position)
    if not np.linalg.norm(direction) > 0:
        raise ValueError("view: camera: position and focal_point are the same point")
    if np.linalg.norm(np.cross(direction / np.linalg.norm(direction), up)) < 1e-9 * (np.linalg.norm(up) or 1.0):
        raise ValueError(f"view: camera: up {up} is along the direction of view; give another up")
    parallel = camera.get("parallel", False)
    if not isinstance(parallel, (bool, np.bool_)):
        raise TypeError(f"view: camera['parallel'] is True or False, got {parallel!r}")
    return _Camera(view="iso", zoom=zoom, position=position, focal_point=focal, up=up,
                   parallel=bool(parallel))


@dataclass(frozen=True)
class _Arrows:
    """The arrows of a vector field on the nodes (the option ``arrows``: ``loads``, ``imposed``, ``contact_force``,
    ...): its first ``dimension`` components (the translations or the forces, not the rotations or the moments)."""

    field: str
    scale: object                  # "auto": the largest arrow 2.5 reference lengths; a number: a length per unit
    color: str                     # #rrggbb
    anchor: str                    # "tip" (on the node: the forces) or "tail" (from the node)


_ARROW_KEYS = ("field", "scale", "color", "anchor")


@dataclass(frozen=True)
class _Look:
    """The options of a drawing, checked against its scene."""

    field: str | None              # the coloured field; None: the mesh in grey
    component: object              # None (a scalar, or the norm), an index of a vector, (i, j) of a tensor
    component_name: str | None
    warp: object                   # "auto", a factor, or None
    cmap: str | None
    edges: bool
    clim: tuple | None
    title: object                  # True, False or a text
    bounds: tuple | None           # 6 floats
    sets: tuple                    # ((kind, name), ...), a kind of the regions (model._regions.KINDS)
    annotate: tuple                # kinds of ANNOTATIONS
    labels: str | None
    oscillates: bool               # phase applies (modes, complex fields, film(mode=))
    style: Style = Style()
    camera: _Camera = _Camera(view="iso")
    # what is shown: the (kind, name) of the selection (() for everything; a kind of the regions, model._regions.KINDS,
    # or a categorical field), checked by `_on`, and what becomes of the rest (one of OUTSIDE); `_staging._select`
    # turns them into masks
    on: tuple = ()
    outside: str = "ghost"
    arrows: tuple = ()             # _Arrows, one per field
    frames: tuple = ()             # the names of the local frames drawn (meta["frames"] of the scene), () for none
    triad: bool = True             # the x, y, z axes in a corner


def _options(arguments: Mapping) -> dict:
    """The options (`OPTIONS`) among the arguments of a call of a public function (its ``locals()``)."""
    return {name: arguments[name] for name in OPTIONS}


def _look(scene: Scene, options: dict, *, oscillates: bool = False) -> _Look:
    """Check the options of `show`, `shot`, `film` and `figure` against the scene; an option left out takes its
    default."""
    if not isinstance(scene, Scene):
        raise TypeError(f"view: draws an exchange.Scene (view.scene builds one, exchange.read_scene reads one), got "
                        f"{type(scene).__name__}")
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise TypeError(f"view: unknown options {unknown}; the options are {list(OPTIONS)}")
    fields = scene.fields
    displaced = "displacement" in fields and fields["displacement"].location == "node"

    regions = _regions(scene)
    sets = _chosen_sets(scene, options.get("sets"), regions)
    on = _on(scene, options.get("on"), regions)
    # a selection of nodes alone (node sets, categories of a node field, empty cell sets) has no cell to colour
    nodes_only = bool(on) and not any(_selects_cells(scene, kind, name, regions) for kind, name in on)
    field = options.get("field", "auto")
    if isinstance(field, str) and field == "auto":
        if any(kind != "node" for kind, _ in sets):
            field = None                                  # the cell sets stand out on a grey mesh
        elif displaced:
            field = "displacement"
        else:
            field = next((name for name in _MODEL_FIELDS if name in fields and not nodes_only), None)
    if field is not None and field not in fields:
        raise ValueError(f"view: no field {field!r} in the scene; its fields are {sorted(fields)}")
    if field is not None and nodes_only and fields[field].location == "cell":
        raise ValueError(f"view: on={options.get('on')!r} selects nodes only: the cell field {field!r} has nothing to "
                         f"colour there; give a node field, field=None, or select cells")
    outside = options.get("outside", "ghost")
    if outside not in OUTSIDE:
        raise ValueError(f"view: outside is one of {OUTSIDE}, got {outside!r}")
    component, component_name = _component(scene, field, options.get("component"))

    warp = options.get("warp", "auto")
    if warp is not None and not (isinstance(warp, str) and warp == "auto"):
        if _real(warp) is None:
            raise ValueError(f"view: warp is 'auto', a finite factor or None, got {warp!r}")
        warp = _real(warp)                                # a Python, NumPy or JAX number

    clim = options.get("clim")
    if clim is not None and field is not None and fields[field].categories is not None:
        raise ValueError(f"view: {field!r} is categorical: one colour per category, no clim")
    if clim is not None:
        clim = tuple(float(c) for c in clim)
        if len(clim) != 2 or not all(math.isfinite(c) for c in clim) or clim[1] <= clim[0]:
            raise ValueError(f"view: clim is (low, high) with low < high, got {options.get('clim')!r}")

    title = options.get("title", True)
    if not isinstance(title, (bool, str)):
        raise TypeError(f"view: title is True, False or a text, got {title!r}")

    edges = options.get("edges", "auto")
    if edges == "auto":
        edges = not displaced                             # the mesh of a model, not under the colours of a result
    if not isinstance(edges, (bool, np.bool_)):
        raise TypeError(f"view: edges is True, False or 'auto', got {edges!r}")

    cmap = options.get("cmap")
    if cmap is not None and not isinstance(cmap, str):
        raise TypeError(f"view: cmap is the name of a colour map, got {cmap!r}")

    labels = options.get("labels")
    if labels not in (None,) + LABELS:
        raise ValueError(f"view: labels is None or one of {LABELS}, got {labels!r}")

    style = options.get("style")
    if style is None:
        style = Style()
    if not isinstance(style, Style):
        raise TypeError(f"view: style is a view.Style, got {type(style).__name__}")
    arrows = _arrows(scene, options.get("arrows"), style)
    frames = _frames(scene, options.get("frames"))
    triad = options.get("triad", True)
    if not isinstance(triad, (bool, np.bool_)):
        raise TypeError(f"view: triad is True (the x, y, z axes in a corner) or False, got {triad!r}")

    return _Look(field=field, component=component, component_name=component_name, warp=warp, cmap=cmap,
                 edges=bool(edges), clim=clim, title=title, bounds=_bounds(scene, options.get("bounds")), sets=sets,
                 annotate=_annotations(scene, options.get("annotate", "auto"), displaced), labels=labels,
                 oscillates=oscillates or _kind(scene) == "mode" or "displacement_imag" in fields,
                 style=style, camera=_camera(scene, options.get("camera")), on=on, outside=outside, arrows=arrows,
                 frames=frames, triad=bool(triad))


def _component(scene: Scene, field: str | None, component):
    """``(index, name)`` of the component drawn: None for a scalar or the norm, an index of a vector, (i, j) of a
    tensor; given by name (``"y"``, ``"yy"``, ``"xy"`` or ``"yx"``, ``"1"``) or by position in the components."""
    if component is None or field is None:
        return None, None
    f = scene.fields[field]
    names = list(f.components)
    if f.item_shape == ():
        raise ValueError(f"view: {field!r} is a scalar field, it has no component (got {component!r})")
    if isinstance(component, (bool, np.bool_)) or not isinstance(component, (str, int, np.integer)):
        raise TypeError(f"view: component is a name {names} or a position, got {component!r}")
    if isinstance(component, str):
        if f.item_shape == (3, 3) and component in _TENSOR_INDEX:
            index = _TENSOR_INDEX[component]
            return index, _TENSOR_NAME[tuple(sorted(index))]
        if component not in names:
            raise ValueError(f"view: {field!r} has the components {names}, not {component!r}")
        position = names.index(component)
    else:
        position = int(component)
        if not 0 <= position < len(names):
            raise ValueError(f"view: {field!r} has {len(names)} components {names}, no position {position}")
    if f.item_shape == (3, 3):
        return _TENSOR_INDEX[TENSOR_COMPONENTS[position]], TENSOR_COMPONENTS[position]
    return position, names[position]


def _chosen_sets(scene: Scene, sets, regions: Regions) -> tuple:
    """``((kind, name), ...)`` of the sets drawn: None or False (none), True (every node set and cell set of the
    scene), or regions by the rule of the regions of the library (``model._regions``): a name among the part paths
    (an assembly takes its parts), the cell sets and the node sets, ``(kind, name)``, or a list of them. ``regions``:
    `_regions` of the scene."""
    if sets is None or sets is False:
        return ()
    if sets is True:
        return tuple((kind, name) for kind in ("node", "cell") for name in scene.sets[kind])
    return regions.items(sets, "items", "view: sets")


def _codes(scene: Scene, kind: str, name: str) -> list[int]:
    """The codes of the category ``name`` of the static categorical field ``kind`` (``("material", "Steel")``)."""
    return [i for i, c in enumerate(scene.fields[kind].categories) if c == name]


def _regions(scene: Scene) -> Regions:
    """The regions of a scene (``model._regions``): its node and cell sets, and its parts, the categories of the static
    categorical cell field ``part`` (``ProductTree.part_index``)."""
    parts = scene.fields.get("part")
    has_parts = parts is not None and parts.categories is not None and parts.static and parts.location == "cell"
    return Regions(scene.cells, n_nodes=scene.n_nodes, node_sets=scene.sets["node"], cell_sets=scene.sets["cell"],
                   parts=parts.categories if has_parts else (), part=np.asarray(parts.values) if has_parts else None)


def _selects_cells(scene: Scene, kind: str, name: str, regions: Regions) -> bool:
    """Whether an item ``(kind, name)`` checked by `_on` selects at least one cell (``regions``: `_regions` of the
    scene)."""
    if kind in ("node", "facet"):
        return False
    if kind in KINDS:
        return bool(regions.cells((kind, name), "view: on").size)
    f = scene.fields[kind]
    return f.location == "cell" and bool(np.isin(np.asarray(f.values), _codes(scene, kind, name)).any())


def _on(scene: Scene, on, regions: Regions) -> tuple:
    """The option ``on``, the ``((kind, name), ...)`` of what is shown (() for everything): a region of the scene, by
    the rule of the regions of the library (``model._regions``: a name among the part paths, exact or a prefix up to a
    ``/``, the cell sets and the node sets, refused when found in several that do not give the same items, with the
    explicit forms to give; ``(kind, name)`` with the kind among `KINDS`); a static categorical field and one of its
    categories (``("material", "Steel")``); or a list of these, their union. ``regions``: `_regions` of the scene."""
    if on is None:
        return ()
    items = list(on) if isinstance(on, list) else [on]
    if not items:
        raise ValueError("view: on=[] selects nothing; on=None shows the whole model")
    chosen = []
    for item in items:
        named = isinstance(item, tuple) and len(item) == 2 and all(isinstance(text, str) for text in item)
        if not (isinstance(item, str) or named):
            raise TypeError(f"view: on is a name, (kind, name) with kind among {KINDS} or a categorical field, "
                            f"or a list of them (their union), got {item!r}")
        if named and item[0] not in KINDS:
            kind, name = item
            f = scene.fields.get(kind)
            if f is None or f.categories is None or not f.static:
                raise ValueError(f"view: {kind!r} is not a static categorical field of the scene; it cannot select "
                                 f"(on=(kind, name) takes a kind among {KINDS} or such a field; a list of names "
                                 f"gives their union)")
            if not _codes(scene, kind, name):
                raise ValueError(f"view: no category {name!r} in {kind!r}; its categories are {list(f.categories)}")
        else:
            item, = regions.items(item, "items", "view: on")
        if item not in chosen:
            chosen.append(item)
    return tuple(chosen)


def _arrows(scene: Scene, arrows, style: Style) -> tuple:
    """The option ``arrows``: None, a field name, ``{field, scale, color, anchor}``, or a list of these; each field a
    vector field of floats on the nodes, once. ``scale`` is ``"auto"`` (default) or a positive length per unit of the
    field; ``color`` defaults to `Style.color` of the field, else `ARROW_COLORS` in turn; ``anchor`` to ``"tip"`` for
    the `FORCES`, ``"tail"`` otherwise."""
    if arrows is None:
        return ()
    items = list(arrows) if isinstance(arrows, (list, tuple)) else [arrows]
    dim = int(scene.meta["dimension"])
    vectors = sorted(name for name, f in scene.fields.items()
                     if f.location == "node" and f.categories is None and f.values.dtype.kind == "f"
                     and len(f.item_shape) == 1 and f.item_shape[0] >= dim)
    out, turn = [], 0
    for item in items:
        if isinstance(item, str):
            item = {"field": item}
        if not isinstance(item, Mapping) or "field" not in item or not set(item) <= set(_ARROW_KEYS):
            raise TypeError(f"view: arrows is a field name, {{field, scale, color, anchor}} (field required) or a "
                            f"list of them, got {item!r}")
        name = item["field"]
        if name not in vectors:
            raise ValueError(f"view: arrows: {name!r} is not a vector field of floats on the nodes of the scene; those "
                             f"are {vectors}")
        if any(spec.field == name for spec in out):
            raise ValueError(f"view: arrows: the field {name!r} is given twice")
        scale = item.get("scale", "auto")
        if not (isinstance(scale, str) and scale == "auto"):
            if _real(scale) is None or _real(scale) <= 0:
                raise ValueError(f"view: arrows: the scale of {name!r} is 'auto' or a positive length per unit of the "
                                 f"field, got {scale!r}")
            scale = _real(scale)
        color = item.get("color")
        if color is not None:
            color = _hex(color, f"the colour of the arrows of {name!r}", "view: arrows")
        elif style.color(name) is not None:
            color = style.color(name)
        else:
            color, turn = ARROW_COLORS[turn % len(ARROW_COLORS)], turn + 1
        anchor = item.get("anchor", "tip" if name in FORCES else "tail")
        if anchor not in ("tip", "tail"):
            raise ValueError(f"view: arrows: the anchor of {name!r} is 'tip' (on the node) or 'tail' (from it), got "
                             f"{anchor!r}")
        out.append(_Arrows(field=name, scale=scale, color=color, anchor=anchor))
    return tuple(out)


def _frame_names(scene: Scene) -> tuple:
    """The names of the local frames that the scene holds (``meta["frames"]``, `view.scene`), in their order, each once
    (a frame of the materials and of the supports at once has one name)."""
    return tuple(dict.fromkeys(f["name"] for f in scene.meta.get("frames", ())))


def _frames(scene: Scene, frames) -> tuple:
    """The option ``frames``: None or False (none), True (every frame of the scene), a name or a list of names, each
    among those of `_frame_names`; the names drawn, in the order of the scene."""
    if frames is None or frames is False or frames is np.False_:
        return ()
    held = _frame_names(scene)
    if frames is True or frames is np.True_:
        if not held:
            raise ValueError("view: frames=True, and the scene holds no local frame: declare one with Setup.frame and "
                             "use it (a material: assign(..., frame=), a support: displacement(..., frame=)), and "
                             "build the scene from the structure with view.scene(structure) (frames= None leaves "
                             "them out; a cylindrical frame whose samples all lie on its axis has none)")
        return held
    names = [frames] if isinstance(frames, str) else list(frames) if isinstance(frames, (list, tuple)) \
        or isinstance(frames, np.ndarray) and frames.ndim == 1 else None
    if names is None or not all(isinstance(n, str) for n in names):
        raise TypeError(f"view: frames is True, False, None, the name of a frame or a list of names, got {frames!r}")
    for name in names:
        if name not in held:
            raise ValueError(f"view: frames: no frame {name!r} in the scene; it holds {list(held)}"
                             + ("" if held else " (none: a frame is drawn when a material or a support uses it, and "
                                "view.scene(structure, frames=200) stores it)"))
    return tuple(n for n in held if n in names)


def _annotations(scene: Scene, annotate, displaced: bool) -> tuple:
    """The kinds of `ANNOTATIONS` drawn: "auto" (all those the scene holds, for a scene without displacement; none
    for a result), True (all those it holds), False or None, or kinds (each must be in the scene)."""
    held = tuple(kind for kind in ANNOTATIONS
                 if (scene.meta.get("contacts") if kind == "contacts" else kind in scene.fields))
    if annotate == "auto":
        return () if displaced else held
    if annotate is True:
        return held
    if annotate is None or annotate is False:
        return ()
    kinds = [annotate] if isinstance(annotate, str) else list(annotate)
    for kind in kinds:
        if kind not in ANNOTATIONS:
            arrows = f" (the {kind} are arrows: arrows={kind!r})" if kind in ("loads", "imposed") else ""
            raise ValueError(f"view: annotate is 'auto', True, False or kinds among {ANNOTATIONS}, got {kind!r}"
                             + arrows)
        if kind not in held:
            raise ValueError(f"view: the scene has no {kind!r} to annotate"
                             + (" (meta['contacts'])" if kind == "contacts" else " (a node field)"))
    return tuple(kind for kind in ANNOTATIONS if kind in kinds)


def _bounds(scene: Scene, bounds):
    """(xmin, xmax, ymin, ymax, zmin, zmax) from 4 numbers (a 2D scene) or 6."""
    if bounds is None:
        return None
    values = [float(b) for b in bounds]
    if len(values) == 4 and scene.meta["dimension"] == 2:
        values += [0.0, 0.0]
    if len(values) != 6 or not all(math.isfinite(v) for v in values) or any(
            values[2 * i] > values[2 * i + 1] for i in range(3)):
        raise ValueError(f"view: bounds is (xmin, xmax, ymin, ymax) in 2D or (xmin, xmax, ymin, ymax, zmin, zmax), "
                         f"each min <= max, got {bounds!r}")
    return tuple(values)


def _kind(scene: Scene) -> str | None:
    return (scene.meta.get("steps") or {}).get("kind")


def _size(size) -> tuple[int, int]:
    width, height = (int(s) for s in size)
    if width < 16 or height < 16:
        raise ValueError(f"view: size is (width, height) in pixels, each >= 16, got {size!r}")
    return width, height


def _step(scene: Scene, step) -> int:
    count = max(scene.n_steps, 1)
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) or not 0 <= step < count:
        raise ValueError(f"view: step is an index in [0, {count}) (the scene has {scene.n_steps} steps), got {step!r}")
    return int(step)
