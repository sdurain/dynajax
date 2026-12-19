"""The figure of matplotlib: a scene drawn as a vector figure (PDF, SVG, EPS, PGF), for a paper and for LaTeX.

`view.figure` and the vector suffixes of `view.shot` (``_render.py``) draw here, with matplotlib objects (no pyplot,
so no global state), what the staging gives (``_staging._View``):

* **a 2D scene is vector.** A node field is shaded (Gouraud) over sub-triangles through the mid-side nodes
  (`_subtriangles`: 1 per tri3, 2 per quad4, 4 per tri6, 8 per quad8 around its centre, whose value is exact for a
  quadratic field); a cell field and a categorical field are polygons; a node field with holes (``contact_pressure``)
  is dots and segments over the grey mesh; then the edges (two segments per quadratic side), the cell sets, the
  primitives of the staging (`_Glyphs`: arrows, and supports as triangles; `_Points`; `_Lines`) and the numbers, in
  the order of `LEVELS`. ``bounds`` gives the limits and leaves out the cells that lie outside. A selection (``on=``)
  draws its cells and its nodes alone (dots, and the sides between them), the rest of the model in pale grey behind
  it (``outside="ghost"``, `_Panel._rest`) or not at all, as pyvista does; the dots and the lines of the contacts
  take `Style.point_size` and `Style.line_width` (`DOT`, `LINE_WIDTH` without them);
* **a 3D scene is an image** rendered off screen by pyvista on a transparent background (``_pyvista._image``), its
  empty margins cropped, placed in the figure; ``raster=False`` is refused there;
* in both, the title, the colour bar and the legend are matplotlib's, vector, in the font, sizes, colours and places
  of `Style`; so is the triad (option ``triad``, task E14): vector arrows, x and y in 2D, x, y and z in 3D as the
  camera of the image sees them (the image is drawn without VTK's), in a lower corner (the one the legend does not
  take; the limits grow at the bottom when it would cover the model). A figure of its own (no ``ax=``) is laid out
  by matplotlib's constrained layout, its height following the proportions of the view.

**What becomes an image (``raster=``)** is decided when the figure is written, by the renderer (`_Field`): with
``"auto"``, the field stays shaded vector in PDF and EPS, and becomes an image at ``dpi`` in SVG (its shading is heavy
and its filter ignored by the browsers) and in PGF (matplotlib cannot write it); ``True`` makes it an image in every
format; ``False`` keeps everything vector, the SVG and the PGF receiving flat sub-triangles. The rest (edges, arrows,
texts, the colour bar) is always vector.

**LaTeX** (`_Saving`): the canvas of the figure writes it (``savefig``, the display of the notebook) under the
settings of its style: ``pgf.texsystem`` and ``pgf.preamble`` from `Style.texsystem` and `Style.preamble`,
``pgf.rcfonts`` off (the texts of a PGF file take the font of the document), TrueType fonts in PDF and EPS,
``text.usetex`` and ``text.latex.preamble`` for ``Style(latex=True)``. Every text the viewer writes (names of fields,
sets and categories, units, the legend, the title of the scene) is escaped for LaTeX (`_tex`) when LaTeX reads it,
in a PGF file or with ``latex=True``, and its numbers go in ``$...$``; the texts given by the user (``title``,
`Style.names`) pass as they are, so that their formulas work. A PGF file is measured by its TeX engine: without it,
a clear RuntimeError; once written, its TeX process is ended.

matplotlib is imported with this module, which ``_render.py`` imports inside `figure` and `shot`: ``import dyna_jax``
loads no matplotlib. A 3D figure renders with VTK off screen: a failed render aborts the process (the tests that
render run under the probe of ``tests/conftest.py``).
"""
from __future__ import annotations

import gc
import io
import logging
import math
import os
import re
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import colormaps, font_manager
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection, TriMesh
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Polygon
from matplotlib.path import Path as Curve
from matplotlib.ticker import Formatter
from matplotlib.tri import Triangulation

from dyna_jax.exchange.scene import VTK_CELLS
from dyna_jax.view._layout import _count, _in_image, _layout, _Room
from dyna_jax.view._look import TRIAD_COLORS, _real
from dyna_jax.view._pyvista import _image
from dyna_jax.view._staging import _OUTLINES, ARROW_SHAPE, CONE_RADIUS, LEVELS, _Glyphs, _Lines, _Patch, _Points, _View

#: What ``raster=`` takes: decided by the format (``"auto"``), the field as an image (True), everything vector (False).
RASTERS = ("auto", True, False)
#: The width of a figure by default, in inches: a column of a paper.
COLUMN = 3.5
#: The largest side of a figure, in inches.
MAX_INCHES = 50.0
#: The diameter of a dot (a `_Points` of size 1) when `Style.point_size` is None, in points.
DOT = 3.0
#: The width of the lines of the contacts (a `_Lines` of width 1) when `Style.line_width` is None, in points (3, as
#: pyvista's pixels, was heavy on a column of 3.5 inches).
LINE_WIDTH = 1.0
#: The thickness of the colour bar, in inches; it is as long as the drawing.
BAR_THICKNESS = 0.1
#: One pixel in ``_EVERY`` each way of the image of a 3D panel stands for what it shows (the corner of the legend).
_EVERY = 8
#: The width of the edges when `Style.edge_width` is None, in points.
EDGE_WIDTH = 0.3
#: The side of the square box of the triad of a figure, in sizes of its font: its arrows and letters within it.
TRIAD_SIDE = 3.5
#: The longest arrow of the triad, in parts of the side of its box (shorter when the letters need the room).
TRIAD_ARROW = 0.45
#: How much larger than the figure the image of a 3D scene is rendered, its empty margins then cropped.
OVERSAMPLE = 1.25
#: The largest side of the image of a 3D scene, in pixels.
MAX_PIXELS = 8192
#: The generic families of `Style.font`; with ``latex=True``, LaTeX's own (``\rmfamily``, ``\sffamily``,
#: ``\ttfamily``).
GENERIC = ("serif", "sans-serif", "monospace")
#: The sub-triangles of a face of each VTK type, by the positions of its nodes; -1 is its centre (quad8: 8 triangles
#: around it, through the mid-side nodes).
_TRIANGLES = {5: ((0, 1, 2),), 9: ((0, 1, 2), (0, 2, 3)), 22: ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)),
              23: tuple((-1, a, b) for a, b in zip((0, 4, 1, 5, 2, 6, 3, 7), (4, 1, 5, 2, 6, 3, 7, 0)))}
#: The width of the strokes in the colour of a face that hide the seams between faces in a viewer, in points.
_SEAM = 0.2
#: The renderers that draw a shaded field as vector: PDF and PostScript (EPS); Agg draws a raster anyway.
_SHADED = ("RendererPdf", "RendererPS", "RendererAgg")
#: TeX's special characters and how a text of the viewer writes them.
_TEX = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
        "_": r"\_", "%": r"\%", "~": r"\~{}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}
#: The formats that matplotlib writes as vector (the others are images, drawn by Agg).
_VECTOR_FORMATS = ("pdf", "eps", "ps", "svg", "svgz", "pgf")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ the texts
def _tex(text: str) -> str:
    """A text of the viewer for LaTeX: its special characters escaped (``von_mises`` -> ``von\\_mises``)."""
    return "".join(_TEX.get(c, c) for c in text)


def _plain(text: str) -> str:
    """A text of the viewer for matplotlib's own typesetting: a ``$`` written as itself, not as the start of math."""
    return text.replace("$", r"\$")


def _tex_numbers(text: str) -> str:
    """A number of the colour bar for LaTeX: its numbers in ``$...$`` (an exponent as a power of ten), the rest
    escaped (``-1.5e+03 MPa`` -> ``$-1.5\\times10^{3}$ MPa``)."""
    out, last = [], 0
    for match in _NUMBER.finditer(text):
        mantissa, _, exponent = match.group().lower().partition("e")
        out += [_tex(text[last:match.start()]), f"${mantissa}" + (rf"\times10^{{{int(exponent)}}}$" if exponent
                                                                   else "$")]
        last = match.end()
    return "".join(out) + _tex(text[last:])


def _composed(full: str, user: str | None) -> tuple[str, str]:
    """``(plain, tex)`` of a text whose start the user gave (``title=``, `Style.names`), left as it is, and whose rest
    the viewer made, escaped."""
    if user and full.startswith(user):
        rest = full[len(user):]
        return user + _plain(rest), user + _tex(rest)
    return _plain(full), _tex(full)


class _Ticks(Formatter):
    """The numbers of a colour bar in `Style.bar_format`, or the names of its categories: as text, or for LaTeX
    (``tex``: the numbers in ``$...$``, the names escaped)."""

    def __init__(self, number_format: str, names=None):
        self.number_format, self.names, self.tex = number_format, names, False

    def __call__(self, x, pos=None):
        if self.names is not None:
            i = int(round(x))
            name = self.names[i] if 0 <= i < len(self.names) else ""
            return _tex(name) if self.tex else _plain(name)
        text = self.number_format % (float(x) + 0.0)       # + 0.0: no "-0"
        return _tex_numbers(text) if self.tex else text


class _Saving:
    """What the canvas of a figure applies when it writes it (``savefig``, the display of the notebook): the rcParams
    of the style of its panels (`_rc`; ``key``, the LaTeX settings that they share), all of them for a figure of the
    viewer (``own``), and for the caller's (``ax=``) only those that the caller left at matplotlib's defaults (its own
    settings win; ``text.usetex`` is set text by text). Then the texts of the viewer for LaTeX while a PGF is written,
    and the programs that the format needs. One per figure, attached to its canvas by its first panel."""

    def __init__(self, rc: dict, key: tuple, own: bool):
        self.rc, self.key, self.own = rc, key, own
        self.latex = False                                 # a panel typeset by LaTeX (usetex)
        self.texts: list = []                              # (matplotlib Text, plain, tex) of the other panels
        self.formatters: list = []                         # their _Ticks

    def text(self, artist, plain: str, tex: str, latex: bool):
        """A text of the viewer: for LaTeX already (``latex``: the style's usetex), else plain, for LaTeX in a PGF."""
        artist.set_text(tex if latex else plain)
        if not latex:
            self.texts.append((artist, plain, tex))
        return artist

    def ticks(self, formatter: _Ticks, latex: bool) -> _Ticks:
        formatter.tex = latex
        if not latex:
            self.formatters.append(formatter)
        return formatter

    @contextmanager
    def _for_tex(self):
        """The texts of the viewer for LaTeX while a PGF is written, then as they were: a text that the user changed
        after the figure was made (``ax.set_title``) is left as it is."""
        switched = [(artist, plain, tex) for artist, plain, tex in self.texts if artist.get_text() == plain]
        for artist, _, tex in switched:
            artist.set_text(tex)
        for formatter in self.formatters:
            formatter.tex = True
        try:
            yield
        finally:
            for artist, plain, _ in switched:
                artist.set_text(plain)
            for formatter in self.formatters:
                formatter.tex = False

    @contextmanager
    def applied(self, kind: str):
        """The settings of the style while the figure is written as ``kind`` (a format, ``"pgf"`` for anything that
        the backend pgf writes)."""
        rc = self.rc if self.own else {key: value for key, value in self.rc.items() if key != "text.usetex"
                                        and mpl.rcParams[key] == mpl.rcParamsDefault[key]}
        with mpl.rc_context(rc), ExitStack() as stack:
            if kind == "pgf":                              # its texts measured by TeX, the viewer's escaped
                _need(mpl.rcParams["pgf.texsystem"], "a PGF figure")
                stack.callback(_end_latex)
                stack.enter_context(self._for_tex())
            elif self.latex and kind in ("eps", "ps"):     # usetex in PostScript: psfrag, dvips and Ghostscript
                _need("dvips", f"an {kind.upper()} with Style(latex=True)")
                _need("gs", f"an {kind.upper()} with Style(latex=True)", "Ghostscript")
            elif self.latex and kind not in _VECTOR_FORMATS:     # Agg draws the texts of LaTeX by dvipng
                _need("dvipng", f"a {kind.upper()} image with Style(latex=True)")
            yield

    def attach(self, canvas) -> None:
        """Write the figure of ``canvas`` under these settings: its ``print_figure`` (through which ``savefig`` and
        the notebook's display go) applies them."""
        original = canvas.print_figure

        def print_figure(filename, *args, **kwargs):
            kind = kwargs.get("format") or (args[4] if len(args) > 4 else None)
            if kind is None and isinstance(filename, (str, os.PathLike)):
                kind = Path(filename).suffix[1:] or None
            if kwargs.get("backend") in ("pgf", "module://matplotlib.backends.backend_pgf"):
                kind = "pgf"
            with self.applied(str(kind or mpl.rcParams["savefig.format"]).lower()):
                return original(filename, *args, **kwargs)

        print_figure.saving = self
        canvas.print_figure = print_figure


def _rc(style, own: bool) -> dict:
    """The rcParams under which a figure of this style is built and written (`_Saving`)."""
    rc = {"pgf.rcfonts": False, "pgf.texsystem": style.texsystem, "pgf.preamble": style.preamble,
          "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": style.latex}
    if style.latex:                                       # LaTeX's own fonts: Computer Modern, Courier for \ttfamily
        rc.update({"text.latex.preamble": style.preamble, "font.family": style.font or "serif",
                   "font.serif": ["serif"], "font.sans-serif": ["sans-serif"], "font.monospace": ["courier"]})
    if own:                                               # the figure's own dpi and size, whatever the user's rcParams
        rc.update({"savefig.dpi": "figure", "savefig.bbox": "standard", "savefig.transparent": False})
    return rc


def _saving(fig, style, own: bool) -> _Saving:
    """The `_Saving` of a figure, attached to its canvas at its first panel (``own``: a figure of the viewer); its
    next panels must share the LaTeX settings of its style."""
    key = (style.latex, style.texsystem, style.preamble, style.font if style.latex else None)
    saving = getattr(fig.canvas.print_figure, "saving", None)
    if saving is None:
        saving = _Saving(_rc(style, own), key, own)
        saving.attach(fig.canvas)
    elif saving.key != key:
        raise ValueError("view.figure: the panels of one figure share the LaTeX settings of their style "
                         "(Style.latex, texsystem, preamble, and font with latex=True); this style differs from that "
                         "of its first panel")
    saving.latex |= style.latex
    return saving


def _need(program: str, what: str, hint: str = "a TeX distribution: TeX Live, MiKTeX") -> None:
    """A RuntimeError naming the program that a format needs, when it is not installed."""
    if shutil.which(program) is None:
        raise RuntimeError(f"view: {what} needs {program}, which is not installed ({hint}); write a PDF, an SVG or an "
                           f"EPS without Style(latex=True) instead")


def _end_latex() -> None:
    """End the TeX process that matplotlib keeps to measure the texts of a PGF figure (it would live as long as
    Python)."""
    pgf = sys.modules.get("matplotlib.backends.backend_pgf")
    clear = getattr(getattr(getattr(pgf, "LatexManager", None), "_get_cached_or_new_impl", None), "cache_clear", None)
    if clear is not None:
        clear()
        gc.collect()                                       # the manager holds a cycle; its finalizer kills TeX


def _family(style) -> str:
    """The family of every text of a figure: that of the font file of the style (added to matplotlib's font manager),
    or of matplotlib's default font. A family by name, never a generic one: a PGF figure then takes the font of the
    document (``\\fontfamily{\\familydefault}``)."""
    path = style.font_file or font_manager.findfont(FontProperties())
    path = str(path)
    if not any(entry.fname == path for entry in font_manager.fontManager.ttflist):
        font_manager.fontManager.addfont(path)
    return FontProperties(fname=path).get_name()


# --------------------------------------------------------------------------------------------- the arguments
def _inches(size, what: str) -> tuple[float, float | None]:
    """(width, height or None) in inches, the width at least 0.5 and each at most `MAX_INCHES`."""
    try:
        width, height = size
    except (TypeError, ValueError):
        width = height = math.nan
    w, h = _real(width), (None if height is None else _real(height))
    if w is None or not 0.5 <= w <= MAX_INCHES or (height is not None and (h is None or not 0.5 <= h <= MAX_INCHES)):
        raise ValueError(f"view.{what}: size is (width, height) in inches, width in [0.5, {MAX_INCHES:g}] and height "
                         f"None (the proportions of the view) or in [0.5, {MAX_INCHES:g}], got {size!r}")
    return w, h


def _dpi(dpi, what: str) -> float:
    value = _real(dpi)
    if value is None or not 10 <= value <= 2400:
        raise ValueError(f"view.{what}: dpi is the resolution of the images in the figure, in [10, 2400], got {dpi!r}")
    return value


def _raster(raster, dimension: int, what: str):
    if isinstance(raster, (bool, np.bool_)):
        raster = bool(raster)
    elif not (isinstance(raster, str) and raster == "auto"):
        raise ValueError(f"view.{what}: raster is 'auto', True or False, got {raster!r}")
    if raster is False and dimension == 3:
        raise ValueError(f"view.{what}: a 3D scene is an image rendered by pyvista in the figure; raster=False is for "
                         f"2D scenes")
    return raster


# ------------------------------------------------------------------------------------------ the 2D geometry
def _cell_blocks(scene, kept: np.ndarray):
    """(VTK type, connectivity, global ids) of the kept cells, block by block."""
    start = 0
    for cell_type, conn in scene.cells.items():
        ids = np.arange(start, start + conn.shape[0])
        mask = kept[start:start + conn.shape[0]]
        start += conn.shape[0]
        if mask.any():
            yield VTK_CELLS[cell_type][0], conn[mask], ids[mask]


#: An axis whose arrow on the drawing is shorter than this (of its length) is seen end on: its letter only.
_END_ON = 0.05
#: The half width and half height of a letter of the triad, in sizes of its font, and its distance beyond the tip.
_LETTER = (0.3, 0.45, 0.5)


def _letter_offset(direction: np.ndarray, size: float) -> np.ndarray:
    """Where the centre of the letter of an axis goes from the tip of its arrow, in points: beyond the tip along the
    arrow; down and to the left for an axis seen end on."""
    norm = float(np.linalg.norm(direction))
    unit = direction / norm if norm > _END_ON else np.array([-0.6, -0.8])
    return _LETTER[2] * size * unit


def _triad_length(directions: np.ndarray, size: float, side: float) -> tuple:
    """The length of the arrows of the triad (`TRIAD_ARROW` of ``side`` at most) and their origin, in points: the
    longest that keeps the arrows and the boxes of their letters in the square of ``side``, centred in it. Every point
    drawn is ``length * a + c``; the width (and the height) of their set is at most ``side`` when, for every two
    points, ``length * (a_i - a_k) + c_i - c_k <= side``: a closed form over the pairs (no search)."""
    half = np.array(_LETTER[:2]) * size
    slopes, offsets = [np.zeros(2)], [np.zeros(2)]                  # the origin
    for direction in directions:
        centre = _letter_offset(direction, size)
        slopes += [direction] * 5
        offsets += [np.zeros(2)] + [centre + np.array(corner) * half for corner in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
    a, c = np.array(slopes), np.array(offsets)
    da, dc = a[:, None, :] - a[None, :, :], c[:, None, :] - c[None, :, :]
    bounds = np.where(da > 1e-12, (side - dc) / np.where(da > 1e-12, da, 1.0), np.inf)
    length = max(min(TRIAD_ARROW * side, float(bounds.min())), 0.0)
    points = length * a + c
    return length, side / 2.0 - (points.max(axis=0) + points.min(axis=0)) / 2.0


def _scale(low: np.ndarray, high: np.ndarray, width: float, height: float) -> float:
    """The points a unit of the model in an Axes of equal axes ``width`` x ``height`` points (``height`` may be
    infinite: the figure follows the view) showing the limits ``low`` to ``high``."""
    return min(width / (high[0] - low[0]), height / (high[1] - low[1]))


def _under_triad(points: np.ndarray, low: np.ndarray, high: np.ndarray, side: float, corner: str, width: float,
                 height: float) -> np.ndarray:
    """The lower limits grown so that the points within the limits under the box of the triad (``side`` points, in the
    lower ``corner`` of an Axes of `_scale`) are above it: the box is ``side / scale`` high in units of the model, and
    a bound for each term of the scale gives the new limit (closed form). A box as high as the Axes changes nothing."""
    if side >= height:
        return low
    x = (points[:, 0] - low[0]) / (high[0] - low[0])
    wide = side / (_scale(low, high, width, height) * (high[0] - low[0]))
    column = (x <= wide) if corner == "lower left" else (x >= 1.0 - wide)
    under = points[column & (x >= 0.0) & (x <= 1.0) & (points[:, 1] >= low[1]) & (points[:, 1] <= high[1]), 1]
    if not under.size:
        return low
    lowest, part = float(under.min()), side / height
    bottom = min(low[1], lowest - side * (high[0] - low[0]) / width, (lowest - part * high[1]) / (1.0 - part))
    return np.array([low[0], bottom])


def _window(view: _View) -> np.ndarray | None:
    """What a 2D figure shows of ``bounds``, ``[[xmin, xmax], [ymin, ymax]]``: the box, narrowed (or widened) about its
    centre by the ``zoom`` of the option ``camera``, as pyvista zooms its camera; None without bounds."""
    if view.look.bounds is None:
        return None
    box = np.asarray(view.look.bounds, dtype=np.float64).reshape(3, 2)[:2]
    centre, half = box.mean(axis=1), (box[:, 1] - box[:, 0]) / (2.0 * view.look.camera.zoom)
    return np.column_stack([centre - half, centre + half])


def _meets(low: np.ndarray, high: np.ndarray, window: np.ndarray, tolerance: float) -> np.ndarray:
    """Which boxes [k, 2] (their low and high corners) meet the window, to the tolerance."""
    return np.all((high >= window[:, 0] - tolerance) & (low <= window[:, 1] + tolerance), axis=1)


def _kept(view: _View, points: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
    """The cells drawn: those of the mask ``cells`` [n_cells] (default: those shown, `_View.cells_shown`) whose box
    meets the window of ``bounds`` (`_window`)."""
    kept, window = (view.cells_shown if cells is None else cells).copy(), _window(view)
    if window is None:
        return kept
    start = 0
    for conn in view.scene.cells.values():
        xy = points[conn][:, :, :2]
        kept[start:start + conn.shape[0]] &= _meets(xy.min(axis=1), xy.max(axis=1), window, 1e-9 * view.diagonal)
        start += conn.shape[0]
    return kept


def _faces(scene, kept, points):
    """The faces of the kept cells as polygons through their mid-side nodes, and their global ids."""
    polygons, ids = [], []
    for vtk, conn, cell_ids in _cell_blocks(scene, kept):
        if vtk in _TRIANGLES:
            order = list(_OUTLINES[vtk][:-1])
            polygons.extend(points[conn[:, order]][:, :, :2])
            ids.append(cell_ids)
    return polygons, (np.concatenate(ids) if ids else np.zeros(0, np.int64))


def _segments(scene, kept):
    """The line cells kept as node pairs (two per line3, through its middle node), and their global ids."""
    pairs, ids = [np.zeros((0, 2), np.int64)], [np.zeros(0, np.int64)]
    for vtk, conn, cell_ids in _cell_blocks(scene, kept):
        if vtk in (3, 21):
            chain = conn[:, list(_OUTLINES[vtk])]
            pairs.append(np.stack([chain[:, :-1], chain[:, 1:]], axis=-1).reshape(-1, 2))
            ids.append(np.repeat(cell_ids, chain.shape[1] - 1))
    return np.concatenate(pairs), np.concatenate(ids)


def _vertices(scene, kept):
    """The point cells kept (masses, springs to the ground): their node and global id."""
    nodes, ids = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for vtk, conn, cell_ids in _cell_blocks(scene, kept):
        if vtk == 1:
            nodes.append(conn[:, 0])
            ids.append(cell_ids)
    return np.concatenate(nodes), np.concatenate(ids)


def _subtriangles(scene, kept, points: np.ndarray, values: np.ndarray):
    """The faces of the kept cells cut into sub-triangles through their mid-side nodes: ``(xy [p, 2], triangles
    [t, 3], values [p])``, the nodes then the centres of the quad8 (their position and value those of the serendipity
    shape functions at the centre, -1/4 of the corners plus 1/2 of the mid-side nodes: exact for a quadratic field)."""
    xy, field = [points[:, :2]], [values]
    triangles, count = [np.zeros((0, 3), np.int64)], points.shape[0]
    for vtk, conn, _ in _cell_blocks(scene, kept):
        if vtk not in _TRIANGLES:
            continue
        if vtk == 23:
            centre = np.arange(count, count + conn.shape[0])
            xy.append(-0.25 * points[conn[:, :4], :2].sum(axis=1) + 0.5 * points[conn[:, 4:], :2].sum(axis=1))
            field.append(-0.25 * values[conn[:, :4]].sum(axis=1) + 0.5 * values[conn[:, 4:]].sum(axis=1))
            count += conn.shape[0]
            nodes = np.column_stack([conn, centre])        # position -1: the centre
        else:
            nodes = conn
        triangles.append(nodes[:, np.array(_TRIANGLES[vtk])].reshape(-1, 3))
    return np.concatenate(xy), np.concatenate(triangles), np.concatenate(field)


def _glyph_polygons(item: _Glyphs) -> list:
    """The arrows of a `_Glyphs` as 7-sided polygons (`ARROW_SHAPE`), its cones as triangles (`CONE_RADIUS`), in the
    plane: the anchor on the point, along the direction, of the length of each."""
    out = []
    for point, direction, length in zip(item.points[:, :2], item.directions[:, :2], item.lengths):
        norm = float(np.hypot(*direction))
        if not norm > 0 or not length > 0:
            continue
        u = direction / norm
        v = np.array([-u[1], u[0]])
        tail = point - length * u if item.anchor == "tip" else point
        if item.shape == "cone":
            r = CONE_RADIUS * length
            local = [(0.0, -r), (length, 0.0), (0.0, r)]
        else:
            head, r, a = ARROW_SHAPE["tip_length"] * length, ARROW_SHAPE["tip_radius"] * length, \
                ARROW_SHAPE["shaft_radius"] * length
            local = [(0.0, -a), (length - head, -a), (length - head, -r), (length, 0.0), (length - head, r),
                     (length - head, a), (0.0, a)]
        out.append(np.array([tail + s * u + t * v for s, t in local]))
    return out


def _compound(chains, closed: bool) -> Curve:
    """One path of many polylines [k_i, 2] (closed: polygons): a single object in the file (the edges, a mesh in one
    colour), far lighter in PGF and PDF than one per segment, and without seams between neighbouring faces."""
    chains = [np.asarray(chain, dtype=np.float64) for chain in chains]
    if closed:
        chains = [np.concatenate([chain, chain[:1]]) for chain in chains]
    lengths = np.array([len(chain) for chain in chains])
    codes = np.full(lengths.sum(), Curve.LINETO, dtype=Curve.code_type)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    codes[starts] = Curve.MOVETO
    if closed:
        codes[starts + lengths - 1] = Curve.CLOSEPOLY
    return Curve(np.concatenate(chains), codes)


def _blend(color: str, opacity: float, background: str | None) -> str:
    """A translucent colour made opaque over the background (white without one): the faded mesh, which the EPS
    could not draw translucent."""
    base, over = np.array(to_rgba(background or "#ffffff")[:3]), np.array(to_rgba(color)[:3])
    return to_hex(opacity * over + (1.0 - opacity) * base)


class _Field(Artist):
    """The coloured field of a 2D figure, drawn as the renderer of the format asks (``raster``): shaded vector (PDF,
    EPS, and Agg), an image at the dpi of the figure (SVG and PGF with ``"auto"``; every format with True), flat
    sub-triangles (SVG and PGF with False). ``shaded``: the Gouraud `TriMesh` of a node field, or None for polygons
    (a cell field); ``flat``: the polygons, or the flat sub-triangles."""

    def __init__(self, shaded, flat, raster):
        super().__init__()
        self.shaded, self.flat, self.raster = shaded, flat, raster

    def chosen(self, renderer):
        """(artist, as an image) for this renderer."""
        name = type(getattr(renderer, "_vector_renderer", renderer)).__name__
        vector = name in _SHADED
        best = self.shaded if self.shaded is not None else self.flat
        if self.raster is True:
            return best, name != "RendererAgg"
        if vector:
            return best, False
        if self.raster is False:
            return self.flat, False
        return best, True

    def draw(self, renderer):
        if not self.get_visible():
            return
        artist, rasterized = self.chosen(renderer)
        artist.set_rasterized(rasterized)
        artist.draw(renderer)

    def get_children(self):
        return [a for a in (self.shaded, self.flat) if a is not None]


def _adopt(ax, artist, zorder: float):
    """An artist drawn by its parent (`_Field`), placed in the axes as if the axes held it."""
    artist.set_figure(ax.get_figure(root=False))
    artist.axes = ax
    artist.set_transform(ax.transData)
    artist.set_clip_path(ax.patch)
    artist.set_zorder(zorder)
    return artist


# ------------------------------------------------------------------------------------------------ the panel
class _Panel:
    """One scene drawn in one Axes: the 2D drawing or the 3D image, then the title, the colour bar and the legend."""

    def __init__(self, view: _View, ax, saving: _Saving, step: int, raster, dpi: float, width: float, family: str,
                 own: bool = True, height: float | None = None):
        self.view, self.ax, self.saving, self.step, self.own = view, ax, saving, step, own
        self.height = height                               # inches: of a figure or an Axes given; None: it follows
        self.raster, self.dpi, self.width, self.family = raster, dpi, width, family
        self.style = view.style
        self.counts: dict = {}                             # what was drawn (the log and the tests)
        self.field_layer = self.bar = self.legend = self.edges = None
        self.places: dict = {}                             # `layout`
        self.under = 0.0                                   # the height of a legend under the figure (inches)
        self.axes = ((1.0, 0.0), (0.0, 1.0))               # x, y (and z) on the drawing: `draw_3d` sets them
        self.ratio = 1.0                                   # the height over the width of the limits

    def font(self, role: str = "") -> FontProperties:
        """The font of a text: `Style.font_size`, or matplotlib's ``font.size``; the numbers of ``labels`` at 0.7 of
        it."""
        size = self.style.font_size or FontProperties(size=mpl.rcParams["font.size"]).get_size_in_points()
        return FontProperties(family=self.family, size=0.7 * size if role == "labels" else size)

    def dot(self) -> float:
        """The diameter of a dot in points: `Style.point_size`, else `DOT`."""
        return self.style.point_size or DOT

    def colors(self):
        """(colour map, norm) of the coloured field: the categories, or the colour map over its range."""
        view, style = self.view, self.style
        if view.categories is not None:
            count = len(view.categories)
            return (ListedColormap(view.category_colors()).with_extremes(bad=style.nan_color),
                    BoundaryNorm(np.arange(count + 1) - 0.5, count))
        name = view.look.cmap or "viridis"
        if name not in colormaps:
            raise ValueError(f"view.figure: no colour map {name!r} in matplotlib")
        return colormaps[name].with_extremes(bad=style.nan_color), Normalize(*view.clim(self.step))

    def rgba(self, values: np.ndarray) -> np.ndarray:
        """The colours of values, `Style.nan_color` where there is none."""
        cmap, norm = self.colors()
        colors = cmap(norm(np.where(np.isfinite(values), values, 0.0)))
        colors[~np.isfinite(values)] = to_rgba(self.style.nan_color)
        return colors

    # -- 2D -----------------------------------------------------------------------------------------------------
    def draw_2d(self) -> float:
        """The 2D drawing; returns the height over the width of the limits."""
        view, ax, style, scene = self.view, self.ax, self.style, self.view.scene
        points = view.points(self.step)
        xy = points[:, :2]
        kept = _kept(view, points)
        faces, face_ids = _faces(scene, kept, points)
        pairs, pair_ids = _segments(scene, kept)
        dots, dot_ids = _vertices(scene, kept)
        used = np.zeros(scene.n_nodes, bool)                # the nodes of the kept cells
        for _, conn, _ in _cell_blocks(scene, kept):
            used[conn.ravel()] = True
        # the nodes selected alone (on= a node set): dots, and the sides between two of them, as pyvista draws them
        lone, window = view.lone.copy(), _window(view)
        if window is not None:
            lone &= _meets(xy, xy, window, 1e-9 * view.diagonal)
        lone_pairs = view.segments()
        lone_pairs, lone_nodes = lone_pairs[lone[lone_pairs].all(axis=1)], np.flatnonzero(lone)
        used |= lone
        self.counts.update(cells=int(kept.sum()), faces=len(faces), lone=int(lone_nodes.size))
        if len(lone_pairs):
            self.counts["lone segments"] = len(lone_pairs)
        extent = [xy[used]]
        base = 1.0
        if view.look.on and view.look.outside == "ghost":
            self._rest(points, base + LEVELS["outside"])
        if view.field is None or view.sparse or view.field.location == "cell":
            ghost = view.field is None and any(location == "cell" for location, _, _ in view.sets)
            color = _blend(style.ghost_color, style.ghost_opacity, style.background) if ghost else style.mesh_color
            if view.field is None or view.sparse:
                self._uniform(faces, xy[pairs], xy[dots], color, base)
            self._uniform([], xy[lone_pairs], xy[lone_nodes], color, base)   # a cell field has no value on them
        if view.field is not None:
            values = view.colors(self.step)
            if view.sparse:
                self._sparse(xy, used)
            elif view.field.location == "cell":
                self._cell_field(faces, values[face_ids], xy[pairs], values[pair_ids], xy[dots], values[dot_ids],
                                 base)
            else:
                lines = np.concatenate([pairs, lone_pairs])
                points_alone = np.concatenate([dots, lone_nodes])
                # 1.2 times a dot for the nodes alone, and for the point cells beside them, as pyvista draws them
                cells_dot = 1.2 * self.dot() if view.lone.any() else self.dot()
                sizes = np.concatenate([np.full(len(dots), cells_dot), np.full(len(lone_nodes), 1.2 * self.dot())])
                self._node_field(points, kept, values, xy[lines], values[lines].mean(axis=1) if len(lines) else
                                 np.zeros(0), xy[points_alone], values[points_alone], sizes, base)
        for i, ((_, name), (location, _, ids)) in enumerate(zip(view.look.sets, view.sets)):
            if location == "cell":
                chosen = np.zeros(scene.n_cells, bool)
                chosen[ids] = True
                polygons, _ = _faces(scene, kept & chosen, points)
                self._polygons(polygons, style.set_color(i, name), base + LEVELS["cell sets"])
        if view.look.edges:
            segments, window = xy[view.segments()], _window(view)
            if window is not None and len(segments):
                segments = segments[_meets(segments.min(axis=1), segments.max(axis=1), window, 1e-9 * view.diagonal)]
            self.counts["edges"] = len(segments)
            if len(segments):
                self.edges = ax.add_patch(PathPatch(
                    _compound(segments, closed=False), fill=False, edgecolor=style.edge_color,
                    linewidth=style.edge_width or EDGE_WIDTH, capstyle="round", joinstyle="round",
                    zorder=base + LEVELS["edges"]))
        for item in view.primitives(self.step):
            extent.append(self._primitive(item, base))
        if view.look.labels is not None:
            where, texts = view.labels(points)
            font = self.font("labels")
            for (x, y, _), text in zip(where, texts):
                label = ax.text(x, y, text, fontproperties=font, color=style.text_color, ha="center", va="center",
                                zorder=base + LEVELS["labels"], clip_on=True)
                label.set_in_layout(False)
            self.counts["labels"] = len(texts)
        return self._frame(np.concatenate([e.reshape(-1, 2) for e in extent if e.size] or [np.zeros((1, 2))]))

    def layout(self, extent: np.ndarray, marks: np.ndarray | None = None) -> dict:
        """The layout of the panel, decided here only, in one pass (`_layout`, step 2b): the limits of the Axes
        (``bounds`` in 2D, else what is drawn, ``extent`` [k, 2], with 2 % of margin in 2D; then, in 2D, the ``zoom``
        of the option ``camera`` about their centre, as pyvista zooms its camera; a 3D image has its camera already);
        the side of the colour bar (``"auto"``: the side that leaves the model larger on a panel of the width of the
        figure and 3/4 of it, with the room of its texts, as pyvista decides it); the corner of the legend
        (``"auto"``: the corner of the Axes over the fewest points drawn; when no corner is free, ``"outside"``: the
        legend under the figure, the constrained layout giving it room and the figure growing in height; in an Axes
        given by ``ax=``, the corner over the fewest points). A corner given is kept. ``marks``: the points the
        legend must not cover, when they are not ``extent`` (the opaque pixels of a 3D image, without its corners)."""
        window = _window(self.view) if self.view.dim == 2 else None
        if window is not None:                             # bounds, zoomed
            low, high = window[:, 0], window[:, 1]
        else:
            low, high = extent.min(axis=0), extent.max(axis=0)
            if self.view.dim == 2:
                margin = 0.02 * (float(max(high - low)) or 1.0)
                centre, half = (low + high) / 2, ((high - low) / 2 + margin) / self.view.look.camera.zoom
                low, high = centre - half, centre + half
        high = low + np.where(high - low > 0, high - low, 1.0)
        view, style = self.view, self.style
        bar = style.bar if view.field is not None else None
        if bar == "auto":                                  # on the shape shown: the limits (bounds=, zoom)
            shown = np.array([[low[0], low[1]], [high[0], high[1]]])
            bar = _layout(shown, 4.0 / 3.0, self._room(), bar="auto", legend=None).bar
        # the room of the Axes, in points (`_axes_room`); equal axes, so a unit of the model is `_scale` points
        axes_w, axes_h = self._axes_room(bar)
        points = extent if marks is None else marks
        triad = triad_corner = None
        if view.look.triad:
            side = TRIAD_SIDE * self.font().get_size_in_points()
            triad_corner = "lower right" if style.legend == "lower left" else "lower left"
            below = low[1]                                 # the limits before the triad
            if window is None:
                low = _under_triad(points, low, high, side, triad_corner, axes_w, axes_h)
            unit = _scale(low, high, axes_w, axes_h)
            triad = (side / (unit * (high[0] - low[0])), side / (unit * (high[1] - low[1])))
        corner = None
        entries = view.legend(self.step)
        if entries and style.legend is not None:
            # the legend over the Axes, in parts of them
            size = self.font("legend").get_size_in_points()
            text_w = max(_text_size(text, self.font("legend"))[0] for text, _, _ in entries)
            unit = _scale(low, high, axes_w, axes_h)
            room = _Room(title=0.0, bar={}, legend=((text_w + 2.9 * size) / (unit * (high[0] - low[0])),
                                                    (1.3 * len(entries) + 1.2) * size / (unit * (high[1] - low[1]))),
                         triad=triad)
            centre, span = (low + high) / 2, high - low
            aspect = float(span[0] / span[1])
            placed = _layout(extent, aspect, room, legend=style.legend, frame=(float(span[1]), centre), marks=points)
            corner = placed.legend
            covered = _count(_in_image(points, aspect, float(span[1]), centre), placed.legend_box)
            if style.legend == "auto" and covered and self.own:
                corner = "outside"                         # no corner free: under the figure
                if triad is not None and window is None and math.isfinite(axes_h):
                    # a figure of a height given: the legend under it takes from the Axes; the triad again (once)
                    axes_h = max(axes_h - 72.0 * self._columns(entries)[1], 1.0)
                    low = _under_triad(points, np.array([low[0], below]), high, side, triad_corner, axes_w, axes_h)
        return {"limits": (float(low[0]), float(high[0]), float(low[1]), float(high[1])), "bar": bar,
                "legend": corner, "triad": triad_corner}

    def _axes_room(self, bar) -> tuple:
        """The width and the height the Axes may take, in points, estimated without a layout (`_room`). The width:
        about 85 % of the figure (as `_bar` takes it), less when a colour bar on a side and its texts take more. The
        height: unbounded when the height of the figure follows the view (the default); else that of the figure
        given, less its title and the pads of the constrained layout, or that of the Axes given by ``ax=``; less a
        colour bar at the bottom or at the top."""
        room, width = self._room(), self.width * 72.0
        panel = 0.75 * width                               # `_room` is in parts of a panel 3/4 of the width high
        band = room.bar.get(bar, 0.0) if bar is not None else 0.0
        axes_w = 0.85 * width
        if bar in ("left", "right"):
            axes_w = max(min(axes_w, width * (1.0 - band) - 8.0), 1.0)
        if self.height is None:
            return axes_w, math.inf
        texts = (room.title * panel + 8.0 if self.own else 0.0) + (band * panel if bar in ("bottom", "top") else 0.0)
        return axes_w, max(72.0 * self.height - texts, 1.0)

    def _room(self) -> _Room:
        """The room of the texts on a panel of the width of the figure and 3/4 of it, in parts of it: the title, and
        the band of the colour bar on the right or at the bottom (its thickness `BAR_THICKNESS`, its pad, its numbers
        or the names of its categories, its title), measured without a drawing (`_text_size`)."""
        view, style = self.view, self.style
        width = self.width * 72.0
        height = 0.75 * width
        title = view.title(self.step).splitlines()
        title_h = 1.2 * len(title) * self.font("title").get_size_in_points() / height
        bands = {}
        if view.field is not None and style.bar is not None:
            labels = (list(view.categories) if view.categories is not None
                      else [style.bar_format % value for value in view.bar_ticks(self.step)])
            tick_w = max((_text_size(text, self.font("ticks"))[0] for text in labels), default=0.0)
            tick_h = self.font("ticks").get_size_in_points()
            label_h = 1.2 * self.font("bar").get_size_in_points()
            thick = 72.0 * BAR_THICKNESS
            bands["right"] = (thick + 0.03 * 0.85 * width + 2.5 + tick_w + 4.0 + label_h) / width
            bands["bottom"] = (thick + 0.03 * 0.85 * height + 2.5 + tick_h + 4.0 + label_h) / height
        return _Room(title=title_h, bar=bands, legend=None)

    def around(self) -> float:
        """What lies above and below the Axes, in inches, estimated without a layout (`_room`): the title, a horizontal
        colour bar with its numbers and its title, a legend under the figure (`under`). The first height of `_fit`."""
        room, height = self._room(), 0.75 * self.width
        band = room.bar.get("bottom", 0.0) if self.places.get("bar") in ("bottom", "top") else 0.0
        return (room.title + band) * height + self.under

    def _frame(self, extent: np.ndarray, marks: np.ndarray | None = None) -> float:
        """The Axes set by `layout`: its limits, equal axes, no frame; returns the height over the width shown."""
        ax = self.ax
        self.places = self.layout(extent, marks)
        xmin, xmax, ymin, ymax = self.places["limits"]
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        return (ymax - ymin) / (xmax - xmin)

    def _polygons(self, polygons, color, zorder):
        """Faces in one colour, as one path."""
        if polygons:
            self.ax.add_patch(PathPatch(_compound(polygons, closed=True), facecolor=color, edgecolor="none",
                                        linewidth=0.0, zorder=zorder))

    def _uniform(self, faces, lines, dots, color, zorder):
        """The mesh in one colour: faces, line cells, point cells."""
        self._polygons(faces, color, zorder)
        if len(lines):
            self.ax.add_collection(LineCollection(lines, colors=color, linewidths=1.0, zorder=zorder), autolim=False)
        if len(dots):
            self.ax.scatter(dots[:, 0], dots[:, 1], s=self.dot() ** 2, c=color, linewidths=0, zorder=zorder)

    def _rest(self, points: np.ndarray, zorder: float) -> None:
        """The rest of the model under ``on=`` (``outside="ghost"``), as pyvista's actor ``"outside"``: the cells not
        shown, within the window of ``bounds``, faces, line cells and point cells, in `Style.ghost_color` blended over
        the background at `Style.ghost_opacity` (opaque: the EPS has no transparency), behind the selection."""
        view, style = self.view, self.style
        rest = _kept(view, points, ~view.cells_shown)
        if not rest.any():
            return
        faces, _ = _faces(view.scene, rest, points)
        pairs, _ = _segments(view.scene, rest)
        dots, _ = _vertices(view.scene, rest)
        xy = points[:, :2]
        self._uniform(faces, xy[pairs], xy[dots], _blend(style.ghost_color, style.ghost_opacity, style.background),
                      zorder)
        self.counts["outside"] = int(rest.sum())

    def _node_field(self, points, kept, values, lines, line_values, dots, dot_values, dot_sizes, zorder):
        """A node field over the faces, shaded on the sub-triangles; the triangles with a node without value in
        `Style.nan_color`; line cells and point cells in the colour of their mean (``dot_sizes``: the diameter of
        each dot, in points)."""
        ax, style = self.ax, self.style
        cmap, norm = self.colors()
        xy, triangles, field = _subtriangles(self.view.scene, kept, points, values)
        missing = ~np.all(np.isfinite(field[triangles]), axis=1)
        if missing.any():
            self._polygons(list(xy[triangles[missing]]), style.nan_color, zorder)
        good = triangles[~missing]
        self.counts["triangles"] = len(good)
        if len(good):
            mesh = Triangulation(xy[:, 0], xy[:, 1], good)
            shaded = TriMesh(mesh, cmap=cmap, norm=norm)
            shaded.set_array(np.where(np.isfinite(field), field, 0.0))
            flat = PolyCollection(list(xy[good]), facecolors=self.rgba(field[good].mean(axis=1)), edgecolors="face",
                                  linewidths=_SEAM)
            layer = _Field(_adopt(ax, shaded, zorder), _adopt(ax, flat, zorder), self.raster)
            layer.set_zorder(zorder)
            ax.add_artist(layer)
            self.field_layer = layer
        if len(lines):
            ax.add_collection(LineCollection(lines, colors=self.rgba(line_values), linewidths=1.5, zorder=zorder),
                              autolim=False)
        if len(dots):
            ax.scatter(dots[:, 0], dots[:, 1], s=dot_sizes ** 2, c=self.rgba(dot_values), linewidths=0, zorder=zorder)

    def _cell_field(self, faces, face_values, lines, line_values, dots, dot_values, zorder):
        """A cell field (or a categorical one) as polygons, line cells and point cells in their colour."""
        ax = self.ax
        if faces:
            flat = PolyCollection(faces, facecolors=self.rgba(face_values), edgecolors="face", linewidths=_SEAM)
            layer = _Field(None, _adopt(ax, flat, zorder), self.raster)
            layer.set_zorder(zorder)
            ax.add_artist(layer)
            self.field_layer = layer
        if len(lines):
            ax.add_collection(LineCollection(lines, colors=self.rgba(line_values), linewidths=1.5, zorder=zorder),
                              autolim=False)
        if len(dots):
            ax.scatter(dots[:, 0], dots[:, 1], s=self.dot() ** 2, c=self.rgba(dot_values), linewidths=0,
                       zorder=zorder)

    def _sparse(self, xy, inside):
        """A node field with holes, or categorical, on its nodes (``inside``: those of the kept cells): dots, and
        (not for categories) segments between two nodes that have a value, in the colour of their mean."""
        view, ax = self.view, self.ax
        values = view.colors(self.step)
        zorder = 1.0 + LEVELS["field"]
        if view.categories is None:
            pairs = view.segments()
            pairs = pairs[np.all(view.held[pairs] & inside[pairs], axis=1)]
            if len(pairs):
                ax.add_collection(LineCollection(xy[pairs], colors=self.rgba(values[pairs].mean(axis=1)),
                                                 linewidths=1.5, capstyle="round", zorder=zorder), autolim=False)
            self.counts["field segments"] = len(pairs)
        nodes = np.flatnonzero(view.held & inside)
        if nodes.size:
            ax.scatter(xy[nodes, 0], xy[nodes, 1], s=(1.2 * self.dot()) ** 2, c=self.rgba(values[nodes]), linewidths=0,
                       zorder=zorder)
        self.counts["field dots"] = int(nodes.size)

    def _primitive(self, item, base: float) -> np.ndarray:
        """One primitive of the staging; returns its points (the limits without bounds)."""
        ax, zorder = self.ax, base + item.level
        if isinstance(item, _Glyphs):
            polygons = _glyph_polygons(item)
            if polygons:
                ax.add_collection(PolyCollection(polygons, facecolors=item.color, edgecolors="none", zorder=zorder),
                                  autolim=False)
            self.counts[item.name] = len(polygons)
            return np.concatenate(polygons) if polygons else np.zeros((0, 2))
        if isinstance(item, _Points):
            if len(item.points):
                ax.scatter(item.points[:, 0], item.points[:, 1], s=(self.dot() * item.size) ** 2, c=item.color,
                           linewidths=0, zorder=zorder)
            self.counts[item.name] = len(item.points)
            return np.asarray(item.points)[:, :2]
        if isinstance(item, _Lines):
            segments = np.asarray(item.points)[:, :2][item.segments]
            if len(segments):
                width = item.width * (self.style.line_width or LINE_WIDTH)
                ax.add_collection(LineCollection(segments, colors=item.color, linewidths=width, capstyle="round",
                                                 zorder=zorder), autolim=False)
            self.counts[item.name] = len(segments)
            return segments.reshape(-1, 2)
        if isinstance(item, _Patch) and len(item.points):
            ax.add_patch(Polygon(np.asarray(item.points)[:, :2], closed=True, facecolor=item.color, alpha=item.opacity,
                                 edgecolor="none", zorder=zorder))
        return np.asarray(item.points)[:, :2]

    # -- 3D -----------------------------------------------------------------------------------------------------
    def draw_3d(self) -> float:
        """The surfaces as an image of pyvista, cropped to what it shows; returns its height over its width."""
        view, style = self.view, self.style
        pixels = min(MAX_PIXELS, max(64, round(self.width * self.dpi * OVERSAMPLE)))
        size = (pixels, max(48, min(MAX_PIXELS, round(0.75 * pixels))))
        scale = pixels / (self.width * 72.0)              # pixels per point of the figure, for pyvista's sizes
        # the sizes of the style in pixels of the image; the dots and the lines of the contacts those of a figure
        drawn = replace(style, bar=None, legend=None, background=None, font_size=(style.font_size or 7.0) * scale,
                        edge_width=None if style.edge_width is None else style.edge_width * scale,
                        point_size=self.dot() * scale, line_width=(style.line_width or LINE_WIDTH) * scale)
        axes = []                                          # the triad: matplotlib's arrows (`_triad`), not VTK's
        image = _image(_View(view.scene, replace(view.look, title=False, triad=False, style=drawn)), size, self.step,
                       axes=axes)
        self.axes = axes[0]
        image = np.asarray(image)
        alpha = image[..., 3] > 0
        if alpha.any():
            rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
            pad = max(2, round(0.02 * max(image.shape[:2])))
            image = image[max(rows[0] - pad, 0):rows[-1] + pad + 1, max(cols[0] - pad, 0):cols[-1] + pad + 1]
        # what the image shows, for the corner of the legend: its opaque pixels, one in `_EVERY` each way
        rows, cols = np.nonzero(image[::_EVERY, ::_EVERY, 3] > 0)
        shown = np.column_stack([cols * _EVERY, image.shape[0] - rows * _EVERY]).astype(np.float64)
        if style.background is not None:                   # over the background: an opaque image (the EPS has no alpha)
            weight = image[..., 3:4] / 255.0
            back = np.array(to_rgba(style.background)[:3]) * 255.0
            image = np.round(weight * image[..., :3] + (1.0 - weight) * back).astype(np.uint8)
        height, width = image.shape[:2]
        self.counts.update(image=(width, height))
        self.ax.imshow(image, extent=(0, width, 0, height), interpolation="antialiased", zorder=1.0)
        return self._frame(np.array([[0.0, 0.0], [width, height]]), shown if len(shown) else None)

    # -- the texts ------------------------------------------------------------------------------------------------
    def texts(self) -> None:
        """The title, the colour bar and the legend."""
        view, style, ax, saving = self.view, self.style, self.ax, self.saving
        title = view.title(self.step)
        if title:
            user = view.look.title if isinstance(view.look.title, str) else None
            text = ax.set_title("", loc="left", fontproperties=self.font("title"), color=style.text_color)
            saving.text(text, *_composed(title, user), style.latex)
        if view.field is not None and self.places["bar"] is not None:
            self._bar()
        entries = view.legend(self.step)                   # the model's, then the arrows of arrows= at this step
        if entries and self.places["legend"] is not None:
            self._legend(entries)
        if self.places.get("triad") is not None:
            self._triad()

    def _triad(self) -> None:
        """The axes on the drawing (``self.axes``: x and y in 2D, x, y and z in 3D as the camera of the image sees
        them): vector arrows in the colours of `TRIAD_COLORS`, their letters in the colour of the texts beyond their
        tips, in a box `TRIAD_SIDE` font sizes wide at the corner `layout` gives, over the drawing. The arrows are
        `TRIAD_ARROW` of the box long, shorter when the letters need the room (`_triad_length`); an axis seen end on
        has its letter only."""
        from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea
        from matplotlib.patches import FancyArrowPatch
        from matplotlib.text import Text

        font = self.font()
        size = font.get_size_in_points()
        side = TRIAD_SIDE * size
        directions = np.asarray(self.axes, dtype=np.float64)
        length, origin = _triad_length(directions, size, side)
        area = DrawingArea(side, side, 0.0, 0.0, clip=False)
        for direction, color, letter in zip(directions, TRIAD_COLORS, "xyz"):
            tip = origin + length * direction
            if np.linalg.norm(direction) > _END_ON:
                area.add_artist(FancyArrowPatch(tuple(origin), tuple(tip), arrowstyle="-|>", color=color,
                                                mutation_scale=0.7 * size, linewidth=0.8, shrinkA=0.0, shrinkB=0.0))
            x, y = tip + _letter_offset(direction, size)
            area.add_artist(Text(x, y, letter, fontproperties=font, color=self.style.text_color, ha="center",
                                 va="center"))
        box = AnchoredOffsetbox(loc=self.places["triad"], child=area, pad=0.0, borderpad=0.0, frameon=False)
        box.set_zorder(2.0 + LEVELS["labels"])
        box.set_in_layout(False)
        self.ax.add_artist(box)
        self.counts["triad"] = len(directions)

    def _bar(self) -> None:
        view, style, ax, saving = self.view, self.style, self.ax, self.saving
        cmap, norm = self.colors()
        fig = ax.get_figure(root=False)
        # its thickness `BAR_THICKNESS` and its length that of the drawing, from the proportions of the view (the
        # constrained layout takes the thickness as a fraction of the Axes, the length from their ratio, ``aspect``)
        vertical = self.places["bar"] in ("left", "right")
        width = 0.85 * self.width                          # the Axes, the bar and its texts aside
        across, along = (width, width * self.ratio) if vertical else (width * self.ratio, width)
        fraction = min(max(BAR_THICKNESS / across, 0.02), 0.5)
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, location=self.places["bar"], fraction=fraction,
                           pad=0.03, aspect=along / (fraction * across))
        bar.n_rasterize = math.inf                         # its colours vector, in every format
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
        bar.outline.set_edgecolor(style.text_color)
        bar.outline.set_linewidth(0.5)
        if view.categories is not None:
            bar.set_ticks(np.arange(len(view.categories)))
            formatter = _Ticks(style.bar_format, tuple(view.categories))
        else:
            bar.set_ticks(view.bar_ticks(self.step))
            formatter = _Ticks(style.bar_format)
        bar.formatter = saving.ticks(formatter, style.latex)
        bar.minorticks_off()
        long_axis = bar.ax.yaxis if bar.orientation == "vertical" else bar.ax.xaxis
        long_axis.get_major_ticks(len(long_axis.get_majorticklocs()))   # made now: usetex as the style says
        bar.ax.tick_params(labelsize=self.font("ticks").get_size_in_points(), labelcolor=style.text_color,
                           labelfontfamily=self.family, color=style.text_color, width=0.5, length=2.5)
        bar.set_label("", fontproperties=self.font("bar"), color=style.text_color)
        axis = bar.ax.yaxis if bar.orientation == "vertical" else bar.ax.xaxis
        user = style.names.get(view.look.field)
        saving.text(axis.label, *_composed(view.bar_title(), user), style.latex)
        self.bar = bar

    def _columns(self, entries) -> tuple:
        """A legend under the figure: its columns, as many as the width holds (the widest entry, its swatch and its
        gaps), and its height in inches."""
        size = self.font("legend").get_size_in_points()
        entry = max(_text_size(text, self.font("legend"))[0] for text, _, _ in entries) + 3.5 * size
        columns = int(max(1, min(len(entries), (0.95 * self.width * 72.0) // entry)))
        return columns, (1.3 * math.ceil(len(entries) / columns) + 1.2) * size / 72.0

    def _legend(self, entries) -> None:
        style, ax, saving = self.style, self.ax, self.saving
        handles, handler_map = [], {}
        for text, color, mark in entries:
            if mark == "point":
                handle = Line2D([], [], linestyle="none", marker="o", markersize=1.2 * self.dot(), markeredgewidth=0,
                                color=color)
            elif mark == "line":
                handle = Line2D([], [], color=color, linewidth=self.style.line_width or LINE_WIDTH)
            elif mark in ("arrow", "double", "cone"):
                handle = Patch(facecolor=color, edgecolor="none")
                handler_map[handle] = HandlerPatch(patch_func={"arrow": _arrow_swatch, "double": _double_swatch,
                                                               "cone": _cone_swatch}[mark])
            else:
                handle = Patch(facecolor=color, edgecolor="none")
            handles.append(handle)
        options = dict(prop=self.font("legend"), labelcolor=style.text_color, frameon=True, framealpha=1.0,
                       facecolor=style.background or "#ffffff", edgecolor="none", handler_map=handler_map,
                       borderpad=0.3, handlelength=1.5, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.3)
        if self.places["legend"] == "outside":
            columns, self.under = self._columns(entries)
            legend = ax.get_figure(root=False).legend(handles, [""] * len(handles), loc="outside lower center",
                                                      ncols=columns, **options)
        else:
            legend = ax.legend(handles, [""] * len(handles), loc=self.places["legend"], **options)
            legend.set_zorder(1.0 + LEVELS["labels"] + 1.0)
            legend.set_in_layout(False)                    # over the view, in its corner (as in pyvista)
        names = [style.names[spec.field] for spec in getattr(self.view.look, "arrows", ()) if spec.field in style.names]
        for artist, (text, _, _) in zip(legend.get_texts(), entries):
            user = next((name for name in names if text.startswith(name)), None)      # Style.names of an arrow
            saving.text(artist, *_composed(text, user), style.latex)
        self.legend = legend


def _arrow_swatch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """An arrow along the swatch of the legend."""
    y, half, shaft, head = height / 2 - ydescent, 0.4 * height, 0.12 * height, 0.35 * width
    x0, x1 = -xdescent, width - xdescent
    return Polygon([(x0, y - shaft), (x1 - head, y - shaft), (x1 - head, y - half), (x1, y), (x1 - head, y + half),
                    (x1 - head, y + shaft), (x0, y + shaft)], closed=True)


def _double_swatch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """Two arrows end to end along the swatch of the legend (the mark of a moment)."""
    y, half, s, h = height / 2 - ydescent, 0.4 * height, 0.12 * height, 0.22 * width
    x0, x1 = -xdescent, width - xdescent
    xm = 0.5 * (x0 + x1)
    return Polygon([(x0, y - s), (xm - h, y - s), (xm - h, y - half), (xm, y - s), (x1 - h, y - s),
                    (x1 - h, y - half), (x1, y), (x1 - h, y + half), (x1 - h, y + s), (xm, y + s),
                    (xm - h, y + half), (xm - h, y + s), (x0, y + s)], closed=True)


def _cone_swatch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """A triangle, its tip at the right of the swatch of the legend."""
    y, half, x1 = height / 2 - ydescent, 0.45 * height, width - xdescent
    return Polygon([(x1 - 2.2 * half, y - half), (x1, y), (x1 - 2.2 * half, y + half)], closed=True)


# ------------------------------------------------------------------------------------------------ the figure
def _along(fig, ax, bar) -> None:
    """The colour bar as long as the Axes laid out, of the thickness its fraction gives: the ratio (long over short
    side) that the constrained layout gives it at each layout (``_colorbar_info``, matplotlib 3.11's, pinned)."""
    box = ax.get_position(original=True)
    width, height = box.width * fig.get_figwidth(), box.height * fig.get_figheight()
    info = bar.ax._colorbar_info
    along, across = (height, width) if bar.orientation == "vertical" else (width, height)
    info["aspect"] = along / max(info["fraction"] * across, 1e-6)


def _fit(fig, ax, width: float, ratio: float, bar=None, around: float = 0.0) -> None:
    """The height of a figure whose Axes, laid out by the constrained layout, has the proportions ``ratio`` (height
    over width) of what it shows: a few layouts, each correcting the height by what the Axes misses. A vertical colour
    bar is as long as the Axes is high: the Axes is then at least as high as the title of the bar is long (a wide view
    leaves room above and below it); the bar follows the Axes at each layout (`_along`). ``around``: what lies above
    and below the Axes (inches, `_Panel.around`), in the first height, so that the first layout leaves the Axes room
    (without it, the title and a colour bar at the bottom of a flat view, a node set, collapsed the layout)."""
    height = min(max(width * ratio + around, 0.5), MAX_INCHES)
    for _ in range(5):
        fig.set_size_inches(width, height)
        fig.draw_without_rendering()
        if bar is not None:
            _along(fig, ax, bar)
        box = ax.get_position(original=True)
        wanted = box.width * width * ratio
        if bar is not None and bar.orientation == "vertical" and bar.ax.yaxis.label.get_text():
            label = bar.ax.yaxis.label.get_window_extent()
            wanted = max(wanted, 1.1 * label.height / fig.dpi)
        new = min(max(height + wanted - box.height * height, 0.5), MAX_INCHES)
        if abs(new - height) < 1e-3:
            break
        height = new
    fig.set_size_inches(width, height)
    if bar is not None:
        fig.draw_without_rendering()
        _along(fig, ax, bar)


def _text_size(text: str, font: FontProperties) -> tuple[float, float]:
    """The width and the height in points of a text in a font, measured without a drawing (mathtext for ``$...$``;
    an estimate for a text that LaTeX will typeset)."""
    from matplotlib.textpath import TextToPath

    try:
        width, height, _ = TextToPath().get_text_width_height_descent(str(text), font, ismath=str(text).count("$") >= 2)
    except (ValueError, RuntimeError):                      # a formula mathtext cannot read
        size = font.get_size_in_points()
        return 0.6 * size * len(str(text)), size
    return float(width), float(height)


class _Figure(Figure):
    """A figure of the viewer: a matplotlib `Figure` that a notebook displays without pyplot (IPython's PNG of
    `_repr_png_`, 120 pixels per inch on the screen; with ``%matplotlib inline``, the inline backend displays it)."""

    def _repr_png_(self):
        buffer = io.BytesIO()
        self.savefig(buffer, format="png")                 # through the canvas: the settings of its style
        width, height = self.get_size_inches()
        return buffer.getvalue(), {"width": round(120 * width), "height": round(120 * height)}


def _figure(view: _View, step: int, size, dpi, raster, ax=None, *, what: str = "figure") -> Figure:
    """The figure of a staged scene at a step (`view.figure`; `view.shot` for the vector suffixes)."""
    return _drawn_figure(view, step, size, dpi, raster, ax, what=what)[0]


def _drawn_figure(view: _View, step: int, size, dpi, raster, ax=None, *, what: str = "figure"):
    """``(figure, panel)``: the figure and what its panel drew (`_Panel.counts`, its artists)."""
    started = time.perf_counter()
    style = view.style
    width, height = _inches(size, what)
    dpi = _dpi(dpi, what)
    raster = _raster(raster, view.dim, what)
    if style.latex:
        _need("latex", "Style(latex=True)")
        if style.font is not None and style.font not in GENERIC:
            raise ValueError(f"view.{what}: with Style(latex=True) LaTeX chooses the font: font is None, 'serif', "
                             f"'sans-serif' or 'monospace' (a package of the preamble sets another), got "
                             f"{style.font!r}")
    own = ax is None
    if not own:
        if not isinstance(ax, Axes) or ax.name != "rectilinear":
            raise TypeError(f"view.{what}: ax is a matplotlib Axes (2D), got {type(ax).__name__}")
        if (width, height) != (COLUMN, None) or dpi != 300:
            raise ValueError(f"view.{what}: with ax=, the size and the dpi are those of the figure of the Axes; leave "
                             f"size and dpi out")
    family = _family(style)                                # before the rcParams of LaTeX
    with mpl.rc_context(_rc(style, own)):
        if own:
            fig = _Figure(figsize=(width, height or width), dpi=dpi, layout="constrained")
            fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.0, hspace=0.0)
            fig.set_facecolor(style.background or "none")
            ax = fig.add_subplot()
        else:
            fig = ax.get_figure(root=True)
            width = ax.get_position().width * fig.get_figwidth()
        ax.set_facecolor("none")
        room = height if own else ax.get_position().height * fig.get_figheight()
        panel = _Panel(view, ax, _saving(fig, style, own), step, raster, fig.dpi if not own else dpi, width, family,
                       own, room)
        ratio = panel.ratio = panel.draw_2d() if view.dim == 2 else panel.draw_3d()
        panel.texts()
        if own and height is None:
            _fit(fig, ax, width, ratio, panel.bar, panel.around())
    _log.info("view.%s: %dD, %s, %.2f x %.2f in, %.1f s", what, view.dim,
              ", ".join(f"{k} {v}" for k, v in panel.counts.items()), fig.get_figwidth(), fig.get_figheight(),
              time.perf_counter() - started)
    return fig, panel
