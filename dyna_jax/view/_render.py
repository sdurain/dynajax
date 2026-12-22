"""The public functions of the viewer: ``show`` in the notebook, ``shot`` as an image or a vector figure, ``film`` as a
GIF, ``figure`` the way out to matplotlib.

The scene is an ``exchange.Scene`` (``view.scene`` builds it from a model and its results, ``exchange.read_scene``
reads it back from its file): plain arrays and the field names of the schema ``dyna_jax-scene/2``. The work is split
by role:

* ``_look.py``: the options (`OPTIONS`), checked against the scene before anything is drawn (`_Look`), `Style` (how
  a scene is drawn: fonts, colour bar, colours, legend) and the option ``camera``;
* ``_staging.py``: the staging, independent of the engine (`_View`): the values of a step at a phase, the
  amplification, the points drawn, the colours and their range, the titles, the legend, the primitives on the mesh
  (arrows, cones, points, lines, plane), the masks of what is shown;
* ``_pyvista.py``: the actors of pyvista, the camera, the image rendered off screen, the vtk.js page, the sliders;
* ``_matplotlib.py``: the figure of matplotlib (vector in 2D, the image of pyvista in 3D; PDF, SVG, EPS, PGF);
* here: the public functions, which check their own arguments and call the engine.

``show`` displays a PNG image rendered off screen (``backend="static"``, the default), or an interactive vtk.js page
(``backend="html"``, trame-pyvista: it keeps the colour bar, while its title and legends are written in HTML above
the view, and the numbers of ``labels`` are not available); ``sliders=True`` adds ipywidgets sliders (step or mode,
amplification, phase) that render a new image at each move. ``shot`` writes one image (PNG by pyvista) or, by its
suffix, a vector figure (PDF, SVG, EPS, PGF by matplotlib: `figure`, decision ``2026-11-21-viewer-vector-figures.md``);
``film`` a GIF by Pillow (the steps one after the other, or ``mode=k``, the oscillation of a step): no MP4 (the ffmpeg
of imageio-ffmpeg is under the GPL, decision ``2026-11-20-viewer-pyvista.md``).

pyvista, vtk, Pillow, IPython, ipywidgets, trame-pyvista and matplotlib (``_matplotlib.py``) are imported inside the
functions: ``import dyna_jax`` loads none of them. A failed off-screen render is not an exception: VTK aborts the
process (the tests that render run under the probe of ``tests/conftest.py``). Every plotter is closed before the
function returns. ``view.plotter``, the plotter of a step left open, was removed by task E14: ``show`` does what it
did in a notebook (decision ``2026-12-08-viewer-polish.md``).
"""
from __future__ import annotations

import dataclasses
import io
import logging
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from dyna_jax.exchange.scene import Scene
from dyna_jax.view._look import Style, _look, _options, _real, _size, _step
from dyna_jax.view._pyvista import _drawn, _html, _image, _png, _sliders
from dyna_jax.view._staging import _PHASES, _View

if TYPE_CHECKING:
    import IPython.display
    import matplotlib.axes
    import matplotlib.figure


#: The display backends of `show`: a PNG image rendered off screen (default), or a vtk.js page in the cell.
BACKENDS = ("static", "html")
#: The suffixes that `shot` writes as a figure of matplotlib (`figure`): vector formats, ``size`` in inches.
FIGURES = (".pdf", ".svg", ".eps", ".pgf")

_log = logging.getLogger(__name__)


def _output(scene: Scene, step: int = 0, backend: str = "static", sliders: bool = False, size=(1024, 768),
            **options):
    """What `show` displays: an ``IPython.display.Image``, an ``IPython.display.HTML`` or an ipywidgets box."""
    look = _look(scene, options)
    step, size = _step(scene, step), _size(size)
    if backend not in BACKENDS:
        raise ValueError(f"view.show: backend is one of {BACKENDS}, got {backend!r}")
    if backend == "html" and sliders:
        raise ValueError("view.show: the sliders re-render static images; use backend='static' with sliders=True")
    if backend == "html" and look.labels is not None:
        raise ValueError("view.show: the backend html cannot draw the numbers of labels=; use backend='static'")
    view = _View(scene, look)
    if sliders:
        return _sliders(scene, look, view, size, step)
    from IPython.display import HTML, Image

    if backend == "html":
        page = _html(view, size, step)
        _log.info("view.show: an html page of %.2f MB", len(page.encode()) / 1e6)
        return HTML(page)
    return Image(data=_png(_image(view, size, step)), format="png")


def _aligned(scene: Scene, reference: int, step: int) -> float:
    """The phase added to the oscillation of the mode ``step`` that brings it nearest to the mode ``reference``:
    -arg(<z_ref, z>), z = Re + i Im of their displacements (each mode is turned by its own phase in the scene,
    defined up to pi: two near shapes may be drawn in opposition without it). 0 for the reference itself, or
    without displacement."""
    fields = scene.fields
    if step == reference or "displacement" not in fields or fields["displacement"].static:
        return 0.0

    def z(k):
        real = np.asarray(fields["displacement"].values[k], dtype=float)
        imag = fields.get("displacement_imag")
        return real + 1j * (np.asarray(imag.values[k], dtype=float) if imag is not None else 0.0)

    product = np.vdot(np.nan_to_num(z(reference)), np.nan_to_num(z(step)))
    return float(-np.angle(product)) if abs(product) > 0 else 0.0


# --------------------------------------------------------------------------------------------- the public names
# Each option is a keyword argument of each public function, described in its own docstring: an editor shows the
# signature and the docstring of the function under the cursor, not those of another (task E14). The same text in
# the four, which tests/test_view_options.py checks against `OPTIONS`.
def show(
        scene: Scene, *, step: int = 0, backend: Literal["static", "html"] = "static", sliders: bool = False,
        size: tuple[int, int] = (1024, 768),
        field: str | None = "auto", component: str | int | None = None,
        warp: float | Literal["auto"] | None = "auto", cmap: str | None = None,
        edges: bool | Literal["auto"] = "auto", clim: tuple[float, float] | None = None, title: bool | str = True,
        bounds: Sequence[float] | None = None, sets: bool | str | tuple | list | None = None,
        annotate: bool | str | list | Literal["auto"] = "auto", labels: Literal["nodes", "cells"] | None = None,
        style: Style | None = None, camera: str | dict | None = None, on: str | tuple | list | None = None,
        outside: Literal["ghost", "hidden"] = "ghost", arrows: str | dict | list | None = None,
        frames: bool | str | list | None = None, triad: bool = True) -> None:
    """Display a scene in the notebook: an image, or an interactive view that turns and zooms.

    The options in detail: ``docs/guide/viewer.md#show``.

    Parameters
    ----------
    scene : Scene
        What to draw: ``dj.view.scene(model)``, or ``dj.view.scene(model, result)`` for the results.
    step : int, default 0
        The step drawn first: a load case, a mode or an instant, counted from 0.
    backend : "static" or "html", default "static"
        "static": a PNG image. "html": an interactive view in the cell (turn, zoom, pan; about 1 MB; no ``labels``).
    sliders : bool, default False
        Add sliders for the step, the amplification and the phase of a mode (with "static").
    size : (width, height), default (1024, 768)
        The size of the image in pixels.
    field : str or None, default "auto"
        The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"... "auto": the
        displacement of a result, else the parts or the materials. None: a grey mesh.
    component : str, int or None, default None
        A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index. None: the magnitude.
    warp : float, "auto" or None, default "auto"
        The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of the model. 1.0:
        true scale. None: undeformed.
    cmap : str or None, default None
        A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
    edges : bool or "auto", default "auto"
        Draw the edges of the cells. "auto": on a model, not on a result.
    clim : (low, high) or None, default None
        The colour range. None: the range over all the steps (per mode for modes).
    title : bool or str, default True
        True: the title of the scene, the step and the amplification. False: no title. A text: that title.
    bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
        Zoom on this box.
    sets : bool, str, tuple, list or None, default None
        Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name), ("cell", name),
        ("part", path), a list of them, or True for all of them.
    annotate : "auto", bool, str or list, default "auto"
        Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts"). "auto": on a model, not
        on a result.
    labels : "nodes", "cells" or None, default None
        Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
    style : Style or None, default None
        How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
    camera : str, dict or None, default None
        Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth", "elevation", "roll",
        "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
    on : str, tuple, list or None, default None
        Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"), or a list of
        them.
    outside : "ghost" or "hidden", default "ghost"
        With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
    arrows : str, dict, list or None, default None
        Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...; or {"field":
        name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"}; or a list of them.
    frames : bool, str, list or None, default None
        Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True for all of
        them, a name, or a list of names. A frame of a material: at the centre of a sample of its cells; of a support:
        at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
    triad : bool, default True
        Show the x, y, z axes in a corner.

    Examples
    --------
    >>> dj.view.show(scene, field="displacement", warp="auto")
    """
    from IPython.display import display

    display(_output(scene, step, backend, sliders, size, **_options(locals())))


def shot(
        scene: Scene, path: str | Path, *, step: int = 0, size: tuple | None = None, dpi: float | None = None,
        raster: bool | Literal["auto"] | None = None,
        field: str | None = "auto", component: str | int | None = None,
        warp: float | Literal["auto"] | None = "auto", cmap: str | None = None,
        edges: bool | Literal["auto"] = "auto", clim: tuple[float, float] | None = None, title: bool | str = True,
        bounds: Sequence[float] | None = None, sets: bool | str | tuple | list | None = None,
        annotate: bool | str | list | Literal["auto"] = "auto", labels: Literal["nodes", "cells"] | None = None,
        style: Style | None = None, camera: str | dict | None = None, on: str | tuple | list | None = None,
        outside: Literal["ghost", "hidden"] = "ghost", arrows: str | dict | list | None = None,
        frames: bool | str | list | None = None, triad: bool = True) -> Path:
    """Write a step to a file and return its path: an image (PNG, JPEG) or, by the suffix, a vector figure.

    PDF, SVG, EPS and PGF are drawn by matplotlib as `figure`. The options: ``docs/guide/viewer.md#shot``.

    Parameters
    ----------
    scene : Scene
        What to draw: ``dj.view.scene(model)``, or ``dj.view.scene(model, result)`` for the results.
    path : str or Path
        The file to write; its suffix says its format.
    step : int, default 0
        The step drawn: a load case, a mode or an instant, counted from 0.
    size : (width, height) or None, default None
        In pixels for an image (default (1600, 1200)); in inches for a vector figure (default (3.5, None): a column of a
        paper, the height following the view).
    dpi : float or None, default None
        Vector figures only: the resolution of what becomes an image in them (default 300).
    raster : "auto", bool or None, default None
        Vector figures only: what becomes an image in them, as in `figure` (default "auto").
    field : str or None, default "auto"
        The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"... "auto": the
        displacement of a result, else the parts or the materials. None: a grey mesh.
    component : str, int or None, default None
        A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index. None: the magnitude.
    warp : float, "auto" or None, default "auto"
        The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of the model. 1.0:
        true scale. None: undeformed.
    cmap : str or None, default None
        A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
    edges : bool or "auto", default "auto"
        Draw the edges of the cells. "auto": on a model, not on a result.
    clim : (low, high) or None, default None
        The colour range. None: the range over all the steps (per mode for modes).
    title : bool or str, default True
        True: the title of the scene, the step and the amplification. False: no title. A text: that title.
    bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
        Zoom on this box.
    sets : bool, str, tuple, list or None, default None
        Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name), ("cell", name),
        ("part", path), a list of them, or True for all of them.
    annotate : "auto", bool, str or list, default "auto"
        Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts"). "auto": on a model, not
        on a result.
    labels : "nodes", "cells" or None, default None
        Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
    style : Style or None, default None
        How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
    camera : str, dict or None, default None
        Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth", "elevation", "roll",
        "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
    on : str, tuple, list or None, default None
        Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"), or a list of
        them.
    outside : "ghost" or "hidden", default "ghost"
        With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
    arrows : str, dict, list or None, default None
        Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...; or {"field":
        name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"}; or a list of them.
    frames : bool, str, list or None, default None
        Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True for all of
        them, a name, or a list of names. A frame of a material: at the centre of a sample of its cells; of a support:
        at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
    triad : bool, default True
        Show the x, y, z axes in a corner.

    Returns
    -------
    Path
        The file written.

    Examples
    --------
    >>> dj.view.shot(scene, "result.png", step=0, field="von_mises")
    """
    started = time.perf_counter()
    look = _look(scene, _options(locals()))
    step, path = _step(scene, step), Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(f"view.shot: no folder {path.parent}")
    if path.suffix.lower() in FIGURES:
        from dyna_jax.view._matplotlib import COLUMN, _figure

        figure_ = _figure(_View(scene, look), step, (COLUMN, None) if size is None else size,
                          300 if dpi is None else dpi, "auto" if raster is None else raster, what="shot")
        figure_.savefig(path)
        _log.info("view.shot: %s, step %d, %.2f x %.2f in, %.1f s", path, step, figure_.get_figwidth(),
                  figure_.get_figheight(), time.perf_counter() - started)
        return path
    if dpi is not None or raster is not None:
        raise ValueError(f"view.shot: dpi and raster are those of a vector figure {FIGURES}; a "
                         f"{path.suffix or path.name!r} is an image of size= pixels")
    size = _size((1600, 1200) if size is None else size)
    if look.style.background is None and path.suffix.lower() in (".jpg", ".jpeg"):
        raise ValueError(f"view.shot: a JPEG has no transparency; write a PNG or give Style(background=...), got "
                         f"{path.name!r}")
    image = _image(_View(scene, look), size, step)
    from PIL import Image

    Image.fromarray(image).save(path)
    _log.info("view.shot: %s, step %d, %dx%d, %.1f s", path, step, size[0], size[1], time.perf_counter() - started)
    return path


def film(
        scene: Scene, path: str | Path | None, *, steps: Sequence[int] | None = None,
        mode: int | Sequence[int] | None = None, images: int = 36, cycles: int = 1, fps: float = 12,
        size: tuple[int, int] = (960, 720), panels: Sequence[str] | None = None,
        field: str | None = "auto", component: str | int | None = None,
        warp: float | Literal["auto"] | None = "auto", cmap: str | None = None,
        edges: bool | Literal["auto"] = "auto", clim: tuple[float, float] | None = None, title: bool | str = True,
        bounds: Sequence[float] | None = None, sets: bool | str | tuple | list | None = None,
        annotate: bool | str | list | Literal["auto"] = "auto", labels: Literal["nodes", "cells"] | None = None,
        style: Style | None = None, camera: str | dict | None = None, on: str | tuple | list | None = None,
        outside: Literal["ghost", "hidden"] = "ghost", arrows: str | dict | list | None = None,
        frames: bool | str | list | None = None, triad: bool = True) -> Path | IPython.display.Image:
    """Write a GIF of the steps one after the other, or of the oscillation of modes, and return its path.

    The camera frames every image and the colour range is fixed. The options: ``docs/guide/viewer.md#film``.

    Parameters
    ----------
    scene : Scene
        What to draw: ``dj.view.scene(model, result)``.
    path : str, Path or None
        The .gif file to write. None: no file, an ``IPython.display.Image`` of the GIF that a notebook plays.
    steps : list of int or None, default None
        The steps filmed, in this order. None: all of them.
    mode : int, list of int or None, default None
        Film the oscillation of this step (a mode), ``Re cos p - Im sin p``, in place of a sweep of the steps. A list:
        these modes side by side, in one colour range and one frame, in phase with the first.
    images : int, default 36
        With ``mode``: the images of one period.
    cycles : int, default 1
        With ``mode``: the periods filmed.
    fps : float, default 12
        Images per second.
    size : (width, height), default (960, 720)
        The size of the images in pixels (of each panel).
    panels : list of str or None, default None
        With a list of modes: the title of each panel (``"FOM"``, ``"ROM"``), in place of that of the scene.
    field : str or None, default "auto"
        The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"... "auto": the
        displacement of a result, else the parts or the materials. None: a grey mesh.
    component : str, int or None, default None
        A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index. None: the magnitude.
    warp : float, "auto" or None, default "auto"
        The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of the model. 1.0:
        true scale. None: undeformed.
    cmap : str or None, default None
        A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
    edges : bool or "auto", default "auto"
        Draw the edges of the cells. "auto": on a model, not on a result.
    clim : (low, high) or None, default None
        The colour range. None: the range over all the steps (per mode for modes).
    title : bool or str, default True
        True: the title of the scene, the step and the amplification. False: no title. A text: that title.
    bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
        Zoom on this box.
    sets : bool, str, tuple, list or None, default None
        Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name), ("cell", name),
        ("part", path), a list of them, or True for all of them.
    annotate : "auto", bool, str or list, default "auto"
        Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts"). "auto": on a model, not
        on a result.
    labels : "nodes", "cells" or None, default None
        Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
    style : Style or None, default None
        How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
    camera : str, dict or None, default None
        Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth", "elevation", "roll",
        "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
    on : str, tuple, list or None, default None
        Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"), or a list of
        them.
    outside : "ghost" or "hidden", default "ghost"
        With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
    arrows : str, dict, list or None, default None
        Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...; or {"field":
        name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"}; or a list of them.
    frames : bool, str, list or None, default None
        Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True for all of
        them, a name, or a list of names. A frame of a material: at the centre of a sample of its cells; of a support:
        at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
    triad : bool, default True
        Show the x, y, z axes in a corner.

    Returns
    -------
    Path or IPython.display.Image
        The file written, or the image when ``path`` is None.

    Examples
    --------
    >>> dj.view.film(scene, "modes.gif", mode=0, images=24)
    >>> dj.view.film(dj.view.scene(structure, ods), None, mode=[0, 1], panels=["FOM", "ROM"])     # in the notebook
    """
    options = _options(locals())
    started = time.perf_counter()
    if path is not None:
        path = Path(path)
        if path.suffix.lower() != ".gif":
            raise ValueError(f"view.film writes a GIF (.gif), got {path.name!r}; no MP4: the ffmpeg of "
                             f"imageio-ffmpeg is under the GPL")
        if not path.parent.is_dir():
            raise FileNotFoundError(f"view.film: no folder {path.parent}")
    if steps is not None and mode is not None:
        raise ValueError("view.film: give steps (a sweep) or mode (an oscillation), not both")
    if _real(fps) is None or _real(fps) <= 0:
        raise ValueError(f"view.film: fps must be positive, got {fps!r}")
    modes = None if mode is None else ([mode] if np.ndim(mode) == 0 else list(mode))
    if modes is not None and not modes:
        raise ValueError("view.film: mode is a step or a non-empty list of steps, got []")
    if panels is not None and (modes is None or isinstance(panels, str) or len(panels) != len(modes)):
        raise ValueError(f"view.film: panels is a list of one title per mode of mode=, got {panels!r} for mode="
                         f"{mode!r}")
    look = _look(scene, options, oscillates=modes is not None)
    if look.style.background is None:
        raise ValueError("view.film: a GIF has no transparency; give Style(background=...)")
    size = _size(size)
    if modes is not None:
        modes = [_step(scene, k) for k in modes]
        if int(images) < 2 or int(cycles) < 1:
            raise ValueError(f"view.film: images >= 2 and cycles >= 1, got {images} and {cycles}")
        phases = [2.0 * math.pi * i / int(images) for i in range(int(images) * int(cycles))]
        looks = [look if panels is None else dataclasses.replace(look, title=str(text)) for text in panels or [None]]
        views = [_View(scene, looks[i if panels else 0]) for i in range(len(modes))]
        if look.clim is None and len(modes) > 1 and views[0].field is not None and views[0].categories is None:
            ranges = [view.clim(k) for view, k in zip(views, modes)]        # one colour range for the panels
            common = (min(r[0] for r in ranges), max(r[1] for r in ranges))
            views = [_View(scene, dataclasses.replace(view.look, clim=common)) for view in views]
        offsets = [_aligned(scene, modes[0], k) for k in modes]       # each panel in phase with the first
        sequences = [[(k, 1.0, p + offset) for p in phases] for k, offset in zip(modes, offsets)]
        framed = [view.bounds_of([(k, 1.0, p) for p in _PHASES]) for view, k in zip(views, modes)]
        camera = look.bounds or tuple(min(b[i] for b in framed) if i % 2 == 0 else max(b[i] for b in framed)
                                      for i in range(len(framed[0])))
    else:
        sequence = range(max(scene.n_steps, 1)) if steps is None else [_step(scene, k) for k in steps]
        sequences = [[(k, 1.0, 0.0) for k in sequence]]
        if not sequences[0]:
            raise ValueError("view.film: no step to film")
        views = [_View(scene, look)]
        camera = look.bounds or views[0].bounds_of(sequences[0])
    from PIL import Image

    plotters = []
    try:
        for view, states in zip(views, sequences):
            plotters.append(_drawn(view, size, *states[0], camera=camera))

        def quantized():
            palette = None                                # that of the first image (its colour bar holds the map)
            for i in range(len(sequences[0])):
                shots = []
                for (plotter, drawn), states in zip(plotters, sequences):
                    drawn.place(*states[i])
                    shots.append(np.asarray(plotter.screenshot(return_img=True))[..., :3])
                image = Image.fromarray(np.concatenate(shots, axis=1))      # the panels side by side
                if palette is None:
                    palette = image.quantize(256, dither=Image.Dither.NONE)
                yield image.quantize(palette=palette, dither=Image.Dither.NONE)

        sequence = quantized()
        first = next(sequence)
        settings = dict(format="GIF", save_all=True, append_images=sequence, optimize=False,
                        duration=max(round(1000 / float(fps)), 20), loop=0)
        if path is None:
            buffer = io.BytesIO()
            first.save(buffer, **settings)
        else:
            # written beside, then renamed: a film that fails half-way leaves no file
            partial = path.with_name(f".{path.name}.{os.getpid()}.part")
            try:
                first.save(partial, **settings)
                os.replace(partial, path)
            finally:
                partial.unlink(missing_ok=True)
    finally:
        for plotter, _ in plotters:
            plotter.close()
    _log.info("view.film: %s, %d images of %d panel(s), %dx%d, %.1f s", path or "in memory", len(sequences[0]),
              len(sequences), size[0], size[1], time.perf_counter() - started)
    if path is None:
        from IPython.display import Image as _Played

        return _Played(data=buffer.getvalue(), format="gif")
    return path


def figure(
        scene: Scene, *, step: int = 0, size: tuple = (3.5, None), dpi: float = 300,
        raster: bool | Literal["auto"] = "auto", ax: matplotlib.axes.Axes | None = None,
        field: str | None = "auto", component: str | int | None = None,
        warp: float | Literal["auto"] | None = "auto", cmap: str | None = None,
        edges: bool | Literal["auto"] = "auto", clim: tuple[float, float] | None = None, title: bool | str = True,
        bounds: Sequence[float] | None = None, sets: bool | str | tuple | list | None = None,
        annotate: bool | str | list | Literal["auto"] = "auto", labels: Literal["nodes", "cells"] | None = None,
        style: Style | None = None, camera: str | dict | None = None, on: str | tuple | list | None = None,
        outside: Literal["ghost", "hidden"] = "ghost", arrows: str | dict | list | None = None,
        frames: bool | str | list | None = None, triad: bool = True) -> matplotlib.figure.Figure:
    """Return the ``matplotlib`` Figure of a step, for a paper: vector in 2D, a pyvista image in 3D.

    ``fig.savefig`` writes PDF, SVG, EPS or PGF (LaTeX). The options in detail: ``docs/guide/viewer.md#figure``.

    Parameters
    ----------
    scene : Scene
        What to draw: ``dj.view.scene(model)``, or ``dj.view.scene(model, result)`` for the results.
    step : int, default 0
        The step drawn: a load case, a mode or an instant, counted from 0.
    size : (width, height), default (3.5, None)
        In inches (at most 50); a height None follows the proportions of the view. 3.5: a column of a paper.
    dpi : float, default 300
        The resolution of what becomes an image: the shaded field, or the 3D view.
    raster : "auto" or bool, default "auto"
        What becomes an image in the file: "auto", the shaded field in SVG and PGF only; True, the field in every
        format; False, nothing (2D only). Edges, arrows, texts and the colour bar stay vector.
    ax : matplotlib Axes or None, default None
        Draw in this Axes (a panel of a figure of yours), whose figure is returned; ``size`` and ``dpi`` are then left
        out.
    field : str or None, default "auto"
        The field coloured on the mesh: "displacement", "von_mises", "stress", "material", "part"... "auto": the
        displacement of a result, else the parts or the materials. None: a grey mesh.
    component : str, int or None, default None
        A component of a vector or tensor field: "x", "y", "z", "yy", "xy"..., or its index. None: the magnitude.
    warp : float, "auto" or None, default "auto"
        The scale of the deformed shape. "auto": the largest displacement drawn at 10 % of the size of the model. 1.0:
        true scale. None: undeformed.
    cmap : str or None, default None
        A colour map of matplotlib ("viridis", "coolwarm", "Reds"...). None: viridis, tab10 for categories.
    edges : bool or "auto", default "auto"
        Draw the edges of the cells. "auto": on a model, not on a result.
    clim : (low, high) or None, default None
        The colour range. None: the range over all the steps (per mode for modes).
    title : bool or str, default True
        True: the title of the scene, the step and the amplification. False: no title. A text: that title.
    bounds : (xmin, xmax, ymin, ymax[, zmin, zmax]) or None, default None
        Zoom on this box.
    sets : bool, str, tuple, list or None, default None
        Highlight sets: node sets as dots, cell sets and parts in colour. A name, ("node", name), ("cell", name),
        ("part", path), a list of them, or True for all of them.
    annotate : "auto", bool, str or list, default "auto"
        Draw the supports ("fixed": a cone per blocked direction) and the contacts ("contacts"). "auto": on a model, not
        on a result.
    labels : "nodes", "cells" or None, default None
        Write the numbers of the nodes or of the cells (at most 1000 in view: zoom in with ``bounds``).
    style : Style or None, default None
        How it looks: fonts, colours, colour bar, legend, background: ``dj.view.Style(...)``.
    camera : str, dict or None, default None
        Where it is seen from: "iso" (3D default), "xy" (2D), "xz", "yz"; or {"view", "azimuth", "elevation", "roll",
        "zoom"} (degrees; zoom > 1 comes closer); or {"position", "focal_point", "up"}.
    on : str, tuple, list or None, default None
        Draw only part of the model: a part, a cell set or a node set by its name, ("material", "Steel"), or a list of
        them.
    outside : "ghost" or "hidden", default "ghost"
        With ``on``: the rest of the model in pale grey ("ghost") or not drawn ("hidden").
    arrows : str, dict, list or None, default None
        Vector fields drawn as arrows on the nodes: "loads", "imposed", "reactions", "contact_force"...; or {"field":
        name, "scale": "auto" or a length per unit, "color": a colour, "anchor": "tip" or "tail"}; or a list of them.
    frames : bool, str, list or None, default None
        Draw the local frames of the model (``Setup.frame``) as three arrows, x' red, y' green, z' blue: True for all of
        them, a name, or a list of names. A frame of a material: at the centre of a sample of its cells; of a support:
        at its nodes (at most 200 of each: ``dj.view.scene(..., frames=200)``).
    triad : bool, default True
        Show the x, y, z axes in a corner.

    Returns
    -------
    matplotlib.figure.Figure
        Displayed by a notebook as is; ``fig.savefig(...)`` writes it.

    Examples
    --------
    >>> fig = dj.view.figure(scene, field="von_mises", size=(3.5, None))
    """
    from dyna_jax.view._matplotlib import _figure

    look = _look(scene, _options(locals()))
    return _figure(_View(scene, look), _step(scene, step), size, dpi, raster, ax)
