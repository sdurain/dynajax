"""The staging of a scene drawn with pyvista: the actors (`_Actors`), an image rendered off screen, the vtk.js page
of the backend html and the ipywidgets sliders.

`_Actors` draws what the staging (``_staging._View``) gives: the coloured field, the mesh in grey, the edges, the cell
sets, the primitives (`_Glyphs`, `_Points`, `_Lines`, `_Patch`), the numbers, the title, the legend and the colour
bar, with the fonts, colours and places of its `Style`; then it frames the camera (`_frame`). A 2D scene is viewed in
the xy plane, in parallel projection; what goes flat on its mesh (edges, sets, contacts, a field on its nodes alone) is
raised towards the camera (z) by its level (`LEVELS`), so that it is never hidden by the mesh in the same plane, and
mirrored behind the plane (`_Actors._behind`), so that the html page, which turns, shows it from both sides; the
arrows and cones are solids that lie in the plane, their anchor on their node. In 3D, an arrow along the skin (a
tangential traction) is lifted along its outward normal by the radius of its tip (``_staging._lifted``), so that it
lies on the surface, not half in it. A selection (``on=``) draws the field, the mesh and the edges on a grid of the
shown cells, the nodes selected alone added as vertices and the segments between them (`_subgrid`); the rest of the
model is a pale grey actor ``"outside"`` behind it (``outside="ghost"``), or nothing; the camera frames the
selection.

The layout (step 2b, ``_layout.py``), in one pass before any actor: the camera is oriented (`_orient`), the points to
frame (`_View.frame_points`, or the corners of a box) are projected on its plane, the texts are measured by VTK's text
renderer without a render (`_text_size`), and `_layout` gives the side of the colour bar, the corner of the legend, the
height and the centre of the view; `_frame` then places the camera (the parallel scale, or the distance of the
perspective by `_distance`), and the option ``camera["zoom"]`` multiplies it. An exact camera keeps its frame.

The sizes of the texts: with ``Style.font_size`` given, every text is of that size (pyvista renders at 72 dpi, a point
is a pixel); otherwise they follow the height of the image, as before the style (the title a corner annotation of
VTK, the legend at 1/32 of the height, the colour bar at 0.8 and 0.7 of that, the numbers at 1/64). The dots are
`Style.point_size` pixels wide, else 1/64 of the height (at least 8); the lines of the contacts `Style.line_width`,
else `LINE_WIDTH`.

pyvista, vtk, Pillow, ipywidgets and trame-pyvista are imported inside the functions: ``import dyna_jax`` loads none
of them. A failed off-screen render is not an exception: VTK aborts the process (the tests that render run under the
probe of ``tests/conftest.py``). Every plotter made here is closed before the function returns, but the one `_drawn`
gives to its caller (``view.film``, the tests), who closes it.
"""
from __future__ import annotations

import html
import importlib
import io
import math
from dataclasses import replace

import numpy as np

from dyna_jax.exchange.scene import Scene
from dyna_jax.view._layout import _distance, _layout, _Room
from dyna_jax.view._look import TRIAD_COLORS, _Look
from dyna_jax.view._staging import (ARROW_SHAPE, CONE_RADIUS, LEVELS, _PHASES, _Glyphs, _lifted, _Lines, _Points,
                                    _step_value, _View)

#: The width of the lines of the contacts (`_Lines` of width 1) when `Style.line_width` is None, in pixels.
LINE_WIDTH = 3
#: The place of the colour bar for each side, in parts of the image (pyvista's ``scalar_bar_args``); a vertical bar
#: moves away from its edge when its title or its numbers are wide (`_Actors._room`).
_BAR_PLACES = {"right": {"vertical": True, "position_x": 0.87, "position_y": 0.12, "height": 0.6, "width": 0.05},
               "left": {"vertical": True, "position_x": 0.06, "position_y": 0.12, "height": 0.6, "width": 0.05},
               "bottom": {"vertical": False, "position_x": 0.2, "position_y": 0.03, "height": 0.07, "width": 0.6},
               "top": {"vertical": False, "position_x": 0.35, "position_y": 0.83, "height": 0.07, "width": 0.6}}
#: The least thickness of the band of a horizontal colour bar, in parts of the height (the bar, its numbers and its
#: title, measured at 360 pixels): 0.15 at the bottom, 0.17 at the top.
_BAR_BANDS = {"bottom": 0.15, "top": 0.17}
#: The gap between a text and the edge of the image, in parts of the image.
_EDGE = 0.01
#: The generic families of `Style.font`, which CSS knows by these names.
_GENERIC = ("sans-serif", "serif", "monospace")
#: The side of the square box of the triad (option ``triad``), in parts of the height of the image, at least
#: `TRIAD_LEAST` pixels (and at most 0.3 of the smaller side); the axes are zoomed by `TRIAD_ZOOM` in it (VTK's
#: orientation marker fills about half of its box). The html page keeps the box, not the zoom (vtk.js).
TRIAD = 0.16
TRIAD_LEAST = 64
TRIAD_ZOOM = 1.4


class _Actors:
    """A `_View` drawn in a pyvista plotter: its actors, and their move to another step, amplification or phase
    (`place`). The camera frames ``camera`` (bounds), else ``bounds=``, else the selection of ``on=`` with its arrows
    and cones (`_View.bounds_of`), else what is drawn, then the option ``camera`` turns or places it.
    ``overlays=False`` leaves out the texts (title, legend) and the colour bar of the categories: the backend html
    writes them in HTML."""

    COLOR = "_color"

    def __init__(self, view: _View, plotter, step: int, factor: float = 1.0, phase: float = 0.0, *,
                 size=(1024, 768), camera=None, overlays: bool = True, decided=None):
        import pyvista as pv

        self.view, self.plotter, self.overlays = view, plotter, overlays
        scene, look, style = view.scene, view.look, view.style
        self.width, self.height = size
        self.marker = max(8, round(size[1] / 64))     # the size of the dots, and of the texts without font_size
        self.dot = style.point_size or self.marker     # the diameter of a dot
        self.text = round(style.font_size) if style.font_size else 2 * self.marker      # VTK's size of the legend
        plotter.set_background(style.background or "white")
        plotter.theme.transparent_background = style.background is None
        # the layout, before any actor (the side of the bar): the camera oriented, the points to frame projected
        if camera is None and look.bounds is not None:
            camera = look.bounds
        self.axes = _orient(plotter, view)
        self.layout = self._plan(step, factor, phase, camera, decided)
        types, offsets, connectivity = scene.vtk_cells()
        grid = pv.UnstructuredGrid(np.insert(connectivity, offsets[:-1], np.diff(offsets)), types, scene.nodes.copy())
        grid.point_data["_ids"] = np.arange(scene.n_nodes, dtype=np.int32)   # vtk.js reads no int64
        self.grid = grid
        # what is shown: the whole grid, or the cells of the selection and its nodes alone (dots and segments); the
        # rest in a pale grey behind it
        self.shown, self.ghost = grid, None
        lone = bool(view.lone.any())
        if look.on:
            self.shown = _subgrid(scene, view.cells_shown, np.flatnonzero(view.lone),
                                  self._lone_segments() if lone else np.zeros((0, 2), np.int64))
            if look.outside == "ghost" and not view.cells_shown.all():
                self.ghost = _subgrid(scene, ~view.cells_shown)
                plotter.add_mesh(self.ghost, color=style.ghost_color, opacity=style.ghost_opacity,
                                 lighting=view.dim == 3, name="outside", reset_camera=False)
        if view.field is None or view.sparse:
            ghost = view.field is None and any(location == "cell" for location, _, _ in view.sets)
            color, opacity = (style.ghost_color, style.ghost_opacity) if ghost else (style.mesh_color, view.opacity)
            dots = {"point_size": self.dot, "render_points_as_spheres": True, "line_width": 3} if lone else {}
            self.mesh_actor = plotter.add_mesh(self.shown, color=color, opacity=opacity, lighting=view.dim == 3,
                                               name="mesh", reset_camera=False, **dots)
        self.edges = self._edges() if (look.edges or view.sparse) else None
        if view.field is not None:
            self._draw_field(plotter, step)
        if look.edges:
            plotter.add_mesh(self.edges, color=style.edge_color, line_width=style.edge_width or 1, lighting=False,
                             name="edges", reset_camera=False)
            self._behind("edges")
        self._draw_sets(plotter)
        self.place(step, factor, phase, render=False)
        _frame(plotter, view, self.layout, self.axes, self.depth)
        if self.layout.triad is not None:
            self._triad()

    def _plan(self, step: int, factor: float, phase: float, bounds, decided=None):
        """The layout of the drawing (`_layout`): the points framed (the corners of ``bounds``, the box of a film, of
        the sliders or of ``bounds=``; else `_View.frame_points` of the state) projected on the plane of the oriented
        camera, the points the legend must not cover (those of the state), the room of the texts; an exact camera
        gives its own frame; the legend is placed on the frame zoomed by ``camera["zoom"]``. ``decided``: (the side of
        the bar, the corner of the legend) of a first image, kept by the next ones (the sliders: no jump)."""
        view, style = self.view, self.view.style
        direction, up = self.axes
        right = np.cross(direction, up)
        drawn = view.frame_points([(step, factor, phase)])
        if bounds is not None:
            points = np.array(np.meshgrid(*np.reshape(bounds, (3, 2)), indexing="ij")).reshape(3, -1).T
        else:
            points = drawn
        uv = np.column_stack([points @ right, points @ up])
        marks = np.column_stack([drawn @ right, drawn @ up])
        self.depth = points @ -direction                 # towards the camera
        room = self._room(step, factor)
        frame, camera = None, view.look.camera
        if camera.position is not None:
            focal = np.asarray(camera.focal_point)
            distance = float(np.linalg.norm(np.subtract(camera.position, focal)))
            half = math.radians(self.plotter.camera.view_angle) / 2
            height = 2.0 * distance * (math.sin(half) if camera.parallel else math.tan(half))
            frame = (height / camera.zoom, (float(focal @ right), float(focal @ up)))
        bar = style.bar if room.bar else None
        legend = style.legend if self.overlays else None
        if decided is not None:
            bar, legend = (decided[0] if bar is not None else None), (decided[1] if legend is not None else None)
        aspect, least = self.width / self.height, 0.1 * view.diagonal      # least: a model seen end-on
        layout = _layout(uv, aspect, room, bar=bar, legend=legend, frame=frame, marks=marks, least=least)
        if frame is None and camera.zoom != 1.0 and layout.legend is not None:
            # the same layout without the legend (the triad in the same corner): no band for the legend when their
            # frames agree, and its corner is chosen again on the zoomed frame
            plain = _layout(uv, aspect, replace(room, legend=None), bar=layout.bar, legend=legend, marks=marks,
                            least=least)
            if layout.free == plain.free:
                zoomed = _layout(uv, aspect, room, bar=layout.bar, legend=legend, marks=marks, least=least,
                                 frame=(layout.height / camera.zoom, layout.center))
                layout = replace(layout, legend=zoomed.legend, legend_box=zoomed.legend_box)
        return layout

    def _room(self, step: int, factor: float) -> _Room:
        """The room of the texts, measured without a render: the title (its lines at the size of the legend), the band
        of the colour bar on each side it may take (its numbers or the names of its categories, its title; a vertical
        bar moves away from its edge to keep them in the image, `bar_x`), the legend (its widest entry, its lines)."""
        view, style = self.view, self.view.style
        width, height, line = self.width, self.height, self.text
        title = view.title(step, factor).splitlines() if self.overlays else []
        title_w = (_text_size(title, line, style.font_file)[0] / width + _EDGE) if title else 0.0
        bands, self.bar_x = {}, {}
        if view.field is not None and style.bar is not None and (self.overlays or view.categories is None):
            size = round(style.font_size) if style.font_size else None
            labels = (list(view.categories) if view.categories is not None
                      else [style.bar_format % value for value in view.bar_ticks(step)])
            label_w, label_h = _text_size(labels, size or round(1.4 * self.marker), style.font_file)
            title_w_bar, title_h_bar = _text_size([view.bar_title()], size or round(1.6 * self.marker),
                                                  style.font_file)
            label_w, label_h, title_w_bar = label_w / width, label_h / height, title_w_bar / width
            names = label_w if view.categories is not None else 0.0      # the names on the inner side of the bar
            numbers = 0.0 if view.categories is not None else label_w    # the numbers on its outer side
            self.bar_x["right"] = min(0.87, 1.0 - _EDGE - max(0.05 + numbers, 0.025 + title_w_bar / 2))
            self.bar_x["left"] = max(_EDGE, title_w_bar / 2 + _EDGE - 0.025)
            bands["right"] = 1.0 - self.bar_x["right"] + names
            bands["left"] = self.bar_x["left"] + 0.05 + numbers + names + _EDGE
            extra = label_h if view.categories is not None else 0.0
            bands["bottom"] = max(_BAR_BANDS["bottom"], 0.05 + label_h + title_h_bar / height + _EDGE) + extra
            bands["top"] = _BAR_BANDS["top"] + extra
        legend = None
        entries = view.legend(step) if self.overlays and style.legend is not None else []
        if entries:
            entry_w = _text_size([text for text, _, _ in entries], line, style.font_file)[0]
            legend = (entry_w / width + 2 * _EDGE, (len(entries) + 1.2) * line / height)
        triad = None
        if view.look.triad:
            side = min(max(TRIAD * height, TRIAD_LEAST), 0.3 * min(width, height))
            triad = (side / width, side / height)
        return _Room(title=len(title) * line / height, bar=bands, legend=legend, title_width=title_w, triad=triad)

    def _triad(self) -> None:
        """The x, y, z axes (VTK's orientation marker, red, green, blue as `TRIAD_COLORS`) in the box of the layout:
        they turn with the camera, in the html page too (trame exports the marker); their letters in the colour of
        the texts."""
        x0, x1, y0, y1 = self.layout.triad
        x, y, z = TRIAD_COLORS
        self.plotter.add_axes(interactive=False, color=self.view.style.text_color, line_width=2, x_color=x,
                              y_color=y, z_color=z, viewport=(x0, y0, x1, y1))
        self.plotter.renderer.axes_widget.SetZoom(TRIAD_ZOOM)

    def _lift(self, level: float) -> np.ndarray:
        """The offset towards the camera of what goes on a 2D mesh at a level of `LEVELS` (nothing in 3D)."""
        return np.array([0.0, 0.0, level * 1e-3 * self.view.diagonal if self.view.dim == 2 else 0.0])

    def _behind(self, name: str) -> None:
        """In 2D, the mirror of the actor ``name`` through the plane of the mesh (z to -z), named ``"<name> behind"``:
        what `_lift` raises towards +z is hidden by the mesh seen from -z, which the html page shows when it is
        turned. The mirror shares the mapper and the property of the actor: it follows `place` and its colours. Seen
        from +z (the images), the mesh hides it. Nothing in 3D."""
        if self.view.dim != 2:
            return
        from vtkmodules.vtkRenderingCore import vtkActor

        actor = self.plotter.actors[name]
        mirror = vtkActor()
        mirror.SetMapper(actor.GetMapper())
        mirror.SetProperty(actor.GetProperty())
        mirror.SetScale(1.0, 1.0, -1.0)
        self.plotter.add_actor(mirror, name=f"{name} behind", reset_camera=False, render=False)

    def _lone_segments(self) -> np.ndarray:
        """The node pairs [m, 2] of the sides between two nodes selected alone: from `_View.segments` in 2D, from the
        edges of the cells (VTK extracts them) in 3D."""
        view = self.view
        if view.solid():
            edges = self.grid.extract_all_edges()
            pairs = edges.point_data["_ids"][edges.lines.reshape(-1, 3)[:, 1:]].astype(np.int64)
        else:
            pairs = view.segments()
        return pairs[view.lone[pairs].all(axis=1)]

    def _edges(self):
        """The edges of the shown cells as segments (`_View.segments`), in 3D those of the skin (VTK extracts it). Its
        point data ``_ids`` gives the node of each point."""
        import pyvista as pv

        if self.view.solid():
            from vtkmodules.vtkFiltersGeometry import vtkUnstructuredGridGeometryFilter

            skin = vtkUnstructuredGridGeometryFilter()
            skin.SetInputData(self.shown)
            skin.Update()
            return pv.wrap(skin.GetOutput()).extract_all_edges()
        segments = self.view.segments()                 # every node a point: a mesh of point masses has no edge
        scene = self.view.scene
        edges = pv.PolyData(scene.nodes.copy(), lines=np.column_stack(
            [np.full(len(segments), 2), segments]).ravel() if len(segments) else None)
        edges.point_data["_ids"] = np.arange(scene.n_nodes, dtype=np.int32)
        return edges

    def _draw_field(self, plotter, step: int) -> None:
        import pyvista as pv

        view, style = self.view, self.view.style
        f = view.field
        size = round(style.font_size) if style.font_size else None
        side = self.layout.bar
        place = dict(_BAR_PLACES[side or "right"])
        if side in self.bar_x:
            place["position_x"] = self.bar_x[side]
        bar = {"title": view.bar_title(), "color": style.text_color, "fmt": style.bar_format,
               "title_font_size": size or round(1.6 * self.marker), "label_font_size": size or round(1.4 * self.marker),
               "n_labels": style.bar_ticks if isinstance(style.bar_ticks, int) else 0, "unconstrained_font_size": True,
               **place}
        options = {"show_scalar_bar": side is not None}
        if view.categories is not None:
            count = len(view.categories)
            cmap = view.category_colors()
            options = {"n_colors": count, "annotations": dict(enumerate(view.categories)),
                       "show_scalar_bar": side is not None}
            bar.update(n_labels=0)
        else:
            cmap = view.look.cmap or "viridis"
        if view.sparse:
            # the nodes shown that have a value, and the edges between two of them (not for categories)
            nodes = np.flatnonzero(view.held & view.nodes_shown)
            lines = self.edges.lines.reshape(-1, 3)[:, 1:]
            ids = self.edges.point_data["_ids"]
            lines = ids[lines[np.all(view.held[ids[lines]], axis=1)]] if view.categories is None else lines[:0]
            self.target = pv.PolyData(view.scene.nodes.copy(), verts=np.column_stack(
                [np.ones(nodes.size, dtype=np.int64), nodes]).ravel() if nodes.size else None,
                lines=np.column_stack([np.full(len(lines), 2), lines]).ravel() if len(lines) else None)
            data = self.target.point_data
            extra = {"point_size": 1.2 * self.dot, "render_points_as_spheres": True, "line_width": 5}
        else:
            self.target = self.shown
            data = self.shown.point_data if f.location == "node" else self.shown.cell_data
            extra = {"lighting": view.dim == 3, **({"opacity": view.opacity} if view.opacity < 1.0 else {})}
            if view.lone.any():                                # the nodes selected alone: dots and segments
                extra.update(point_size=1.2 * self.dot, render_points_as_spheres=True, line_width=5)
        data[self.COLOR] = np.zeros(self.target.n_points if f.location == "node" else self.target.n_cells)
        self.actor = plotter.add_mesh(self.target, scalars=self.COLOR,
                                      preference="point" if f.location == "node" else "cell", cmap=cmap,
                                      clim=view.clim(step), nan_color=style.nan_color, interpolate_before_map=True,
                                      scalar_bar_args=bar, name="field", reset_camera=False, **options, **extra)
        if view.sparse:
            self._behind("field")
        self.bar = dict(plotter.scalar_bars.items()).get(bar["title"]) if options["show_scalar_bar"] else None
        if self.bar is not None and view.categories is not None and side in ("left", "bottom"):
            self.bar.SetTextPositionToPrecedeScalarBar()   # the names of the categories inside the image
        if self.bar is not None and style.font_file:
            for prop in (self.bar.GetTitleTextProperty(), self.bar.GetLabelTextProperty(),
                         self.bar.GetAnnotationTextProperty()):
                _font(prop, style.font_file)

    def _draw_sets(self, plotter) -> None:
        view = self.view
        self.cell_sets = []
        for i, ((_, name), (location, label, ids)) in enumerate(zip(view.look.sets, view.sets)):
            ids = ids[view.cells_shown[ids]] if location == "cell" else ids
            if location == "cell" and ids.size:               # an empty set: in the legend only
                part = self.grid.extract_cells(ids)
                self.cell_sets.append(part)
                plotter.add_mesh(part, color=view.style.set_color(i, name), lighting=view.dim == 3,
                                 name=label, reset_camera=False)
                self._behind(label)

    def place(self, step: int, factor: float = 1.0, phase: float = 0.0, *, render: bool = True) -> None:
        """Move the drawing to a step, an amplification and a phase."""
        view, plotter = self.view, self.plotter
        points = view.points(step, factor, phase)
        self.grid.points = points
        if self.shown is not self.grid:
            self.shown.points = points
        if self.ghost is not None:
            self.ghost.points = points + self._lift(LEVELS["outside"])
        if view.field is not None:
            data = self.target.point_data if view.field.location == "node" else self.target.cell_data
            values = view.colors(step, phase)
            if view.field.location == "cell" and self.target is not self.grid:     # the shown cells, then the dots
                values = np.concatenate([values[view.cells_shown],
                                         np.full(self.target.n_cells - np.count_nonzero(view.cells_shown), np.nan)])
            data[self.COLOR] = values
            if view.sparse:
                self.target.points = points + self._lift(LEVELS["field"])
            self.actor.mapper.scalar_range = view.clim(step)
            if self.bar is not None and not isinstance(view.style.bar_ticks, int) and view.categories is None:
                from vtkmodules.vtkCommonCore import vtkDoubleArray

                ticks = vtkDoubleArray()
                for value in view.bar_ticks(step):
                    ticks.InsertNextValue(float(value))
                self.bar.SetUseCustomLabels(True)
                self.bar.SetCustomLabels(ticks)
                self.bar.SetDrawTickLabels(ticks.GetNumberOfTuples() > 0)
        if view.look.edges:
            self.edges.points = points[self.edges.point_data["_ids"]] + self._lift(LEVELS["edges"])
        for part in self.cell_sets:
            part.points = points[part.point_data["_ids"]] + self._lift(LEVELS["cell sets"])
        for item in view.primitives(step, factor, phase):
            self._primitive(item)
        if view.look.labels is not None:
            self._labels(points)
        if self.overlays:
            self._texts(step, factor)
        if render:
            plotter.render()

    def _primitive(self, item) -> None:
        """One primitive of the staging as an actor of its name; an empty one removes the actor of that name."""
        import pyvista as pv

        plotter, view = self.plotter, self.view
        empty = not len(item.points) or (isinstance(item, _Lines) and not len(item.segments))
        if empty:
            plotter.remove_actor([item.name, f"{item.name} behind"], render=False)
            return
        if isinstance(item, _Glyphs):
            # a solid: in 2D its axis lies in the plane of the mesh, which cuts it along its outline (seen from either
            # side, its half on that side shows its whole outline); an arrow along the skin of a 3D mesh lies on
            # it, not half in it (`_lifted`). Its anchor stays on its node, however the page is turned.
            points = _lifted(item)
            cloud = pv.PolyData(points)
            cloud.point_data["direction"] = item.directions
            cloud.point_data["size"] = item.lengths
            glyphs = cloud.glyph(orient="direction", scale="size", factor=1.0, geom=_shape(item.shape, item.anchor))
            glyphs.clear_data()
            plotter.add_mesh(glyphs, color=item.color, lighting=False, name=item.name, reset_camera=False)
            return
        points = np.asarray(item.points, dtype=np.float64) + self._lift(item.level)
        if isinstance(item, _Points):
            plotter.add_points(points, color=item.color, point_size=item.size * self.dot,
                               render_points_as_spheres=True, name=item.name, reset_camera=False)
        elif isinstance(item, _Lines):
            lines = np.column_stack([np.full(len(item.segments), 2), item.segments]).ravel()
            plotter.add_mesh(pv.PolyData(points, lines=lines), color=item.color,
                             line_width=item.width * (view.style.line_width or LINE_WIDTH), lighting=False,
                             name=item.name, reset_camera=False)
        else:                                                  # a _Patch
            faces = np.concatenate([[len(points)], np.arange(len(points))])
            plotter.add_mesh(pv.PolyData(points, faces=faces), color=item.color, opacity=item.opacity,
                             lighting=False, name=item.name, reset_camera=False)
        self._behind(item.name)

    def _labels(self, points: np.ndarray) -> None:
        style = self.view.style
        where, texts = self.view.labels(points + self._lift(LEVELS["labels"]))
        if texts:
            self.plotter.add_point_labels(
                where, texts, font_size=round(style.font_size) if style.font_size else self.marker,
                text_color=style.text_color, font_file=style.font_file, show_points=False, shape_opacity=0.4,
                always_visible=self.view.dim == 2, name="labels", reset_camera=False, render=False)
        else:
            self.plotter.remove_actor("labels-labels", render=False)     # pyvista's name of the labels' actor

    def _texts(self, step: int, factor: float) -> None:
        """The title at the upper left; the legend in the box of its corner (`_Layout.legend_box`: under the title,
        clear of the band of the colour bar), one line per entry, in the colour of the entry."""
        view, style, plotter = self.view, self.view.style, self.plotter
        title = view.title(step, factor)
        margin = 0.006 * self.height
        if title and style.font_size:                      # a text of that size (a corner annotation scales)
            actor = plotter.add_text(title, position=(margin, self.height - margin), font_size=self.text / 2,
                                     color=style.text_color, font_file=style.font_file, name="title", render=False)
            actor.prop.SetVerticalJustificationToTop()
        elif title:
            plotter.add_text(title, position="upper_left", font_size=self.marker, color=style.text_color,
                             font_file=style.font_file, name="title", render=False)
        corner, box = self.layout.legend, self.layout.legend_box
        if corner is None:
            return
        upper, left = corner.startswith("upper"), corner.endswith("left")
        line = self.text
        x0, x1, y0, y1 = (box[0] * self.width, box[1] * self.width, box[2] * self.height, box[3] * self.height)
        top = y1 - 1.6 * line                              # the baseline of the first entry at the top
        bottom = y0 + 0.6 * line                           # that of the last entry at the bottom
        ceiling = self.layout.free[3] * self.height - line  # a lower legend rises up to the band of the title
        floor = self.layout.free[2] * self.height           # an upper one goes down to the band of a bottom bar
        room = max(int((top - floor) // line), 1) if upper else max(int((ceiling - bottom) // line), 1)
        entries = [(text, color) for text, color, _ in view.legend(step)]
        if len(entries) > room:
            entries = entries[:room - 1] + [(f"... and {len(entries) - room + 1} more", style.text_color)]
        for i, (text, color) in enumerate(entries):
            y = top - i * line if upper else bottom + (len(entries) - 1 - i) * line
            actor = plotter.add_text(text, position=(x0 + margin if left else x1 - margin, y),
                                     font_size=self.text / 2, color=color, font_file=style.font_file,
                                     name=f"legend {i}", render=False)
            if not left:
                actor.prop.SetJustificationToRight()


def _subgrid(scene: Scene, cells: np.ndarray, dots=(), segments=np.zeros((0, 2), np.int64)):
    """A grid on every node of the scene (point data ``_ids``, so that it moves with the deformed shape as the whole
    grid does) of the cells of a mask [n_cells], then a vertex at each node of ``dots`` and a line for each node pair
    of ``segments``."""
    import pyvista as pv

    types, offsets, connectivity = scene.vtk_cells()
    keep = np.flatnonzero(cells)
    sizes = np.diff(offsets)[keep]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    index = np.repeat(offsets[keep] - starts, sizes) + np.arange(int(sizes.sum()))
    dots, segments = np.asarray(dots, dtype=np.int64), np.asarray(segments, dtype=np.int64).reshape(-1, 2)
    cell_array = np.concatenate([np.insert(connectivity[index], starts, sizes),
                                 np.column_stack([np.ones(dots.size, np.int64), dots]).ravel(),
                                 np.column_stack([np.full(len(segments), 2), segments]).ravel()]).astype(np.int64)
    cell_types = np.concatenate([types[keep], np.full(dots.size, 1), np.full(len(segments), 3)]).astype(np.uint8)
    grid = pv.UnstructuredGrid(cell_array, cell_types, scene.nodes.copy())        # VTK_VERTEX 1, VTK_LINE 3
    grid.point_data["_ids"] = np.arange(scene.n_nodes, dtype=np.int32)
    return grid


def _font(prop, path: str) -> None:
    """A text property of VTK drawn with the font of a file."""
    from vtkmodules.vtkCommonCore import VTK_FONT_FILE

    prop.SetFontFamily(VTK_FONT_FILE)
    prop.SetFontFile(path)


def _shape(shape: str, anchor: str):
    """The geometry of a glyph along +x, of length 1, its anchor (tip or tail) at the origin."""
    import pyvista as pv

    start = -1.0 if anchor == "tip" else 0.0
    if shape == "cone":
        return pv.Cone(center=(start + 0.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0), height=1.0, radius=CONE_RADIUS,
                       resolution=12)
    return pv.Arrow(start=(start, 0.0, 0.0), direction=(1.0, 0.0, 0.0), scale=1.0, **ARROW_SHAPE)


def _orient(plotter, view: _View) -> tuple:
    """The orientation of the camera, before any framing: the named view of the option ``camera`` (the xy plane in
    parallel projection for a 2D scene), turned (azimuth, elevation, roll), or the exact camera. Returns its direction
    of projection and its view-up, unit vectors."""
    camera = view.look.camera
    {"xy": plotter.view_xy, "xz": plotter.view_xz, "yz": plotter.view_yz,
     "iso": plotter.view_isometric}[camera.view](render=False)
    # pyvista's view_isometric leaves the camera "not set": the next read of plotter.camera, or an actor added or
    # removed, would frame every actor again and undo the framing (bounds=, a selection, a film)
    plotter.camera_set = True
    if view.dim == 2:
        plotter.enable_parallel_projection()
    vtk_camera = plotter.camera
    if camera.position is not None:
        vtk_camera.SetFocalPoint(camera.focal_point)
        vtk_camera.SetPosition(camera.position)
        vtk_camera.SetViewUp(camera.up)
        vtk_camera.OrthogonalizeViewUp()
    elif camera.azimuth or camera.elevation or camera.roll:
        vtk_camera.Azimuth(camera.azimuth)
        vtk_camera.Elevation(camera.elevation)
        vtk_camera.Roll(camera.roll)
        vtk_camera.OrthogonalizeViewUp()
    direction, up = np.array(vtk_camera.GetDirectionOfProjection()), np.array(vtk_camera.GetViewUp())
    direction = direction / np.linalg.norm(direction)
    up = up - (up @ direction) * direction                # the isometric view keeps (0, 0, 1): not orthogonal
    return direction, up / np.linalg.norm(up)


def _frame(plotter, view: _View, layout, axes: tuple, depth: np.ndarray) -> None:
    """The camera on the layout: its focal point at the centre found, on the middle depth of the points framed; in
    parallel projection, the scale of the height found; in perspective, the distance of `_distance`. An exact camera
    stays where it is (in parallel projection, its scale is what its perspective shows at the focal point). Then
    ``camera["zoom"]`` multiplies the framing."""
    camera, vtk_camera = view.look.camera, plotter.camera
    if camera.position is not None:
        if camera.parallel:
            plotter.enable_parallel_projection()
    else:
        direction, up = axes
        right = np.cross(direction, up)
        middle = (float(depth.min()) + float(depth.max())) / 2 if len(depth) else 0.0
        focal = layout.center[0] * right + layout.center[1] * up - middle * direction
        if view.dim == 2:
            distance = layout.height + (float(depth.max()) - middle if len(depth) else 0.0) + view.diagonal
            vtk_camera.SetParallelScale(layout.height / 2)
        else:
            distance = _distance(layout.height, vtk_camera.GetViewAngle(), depth - middle)
        vtk_camera.SetFocalPoint(*focal)
        vtk_camera.SetPosition(*(focal - distance * direction))
        vtk_camera.SetViewUp(*up)
    if camera.zoom != 1.0:
        vtk_camera.Zoom(camera.zoom)
    plotter.reset_camera_clipping_range()


def _text_size(texts, size: int, font_file: str | None) -> tuple[float, float]:
    """The largest width and height in pixels of texts drawn by VTK at a size, measured by its text renderer without a
    render (about 10 microseconds a text)."""
    from vtkmodules.vtkRenderingCore import vtkTextProperty, vtkTextRenderer

    importlib.import_module("vtkmodules.vtkRenderingFreeType")      # registers the FreeType text renderer

    prop = vtkTextProperty()
    prop.SetFontSize(max(int(size), 1))
    if font_file:
        _font(prop, font_file)
    renderer, box, width, height = vtkTextRenderer(), [0, 0, 0, 0], 0.0, 0.0
    for text in texts:
        if text and renderer.GetBoundingBox(prop, str(text), box, 72):
            width, height = max(width, box[1] - box[0] + 1), max(height, box[3] - box[2] + 1)
        elif text:                                         # no FreeType: the usual proportions of a font
            width, height = max(width, 0.6 * size * len(str(text))), max(height, 1.2 * size)
    return width, height


# ------------------------------------------------------------------------------------------------- the renders
def _plotter(size):
    try:
        import pyvista as pv
    except ImportError as error:                                    # pragma: no cover - pyvista is installed here
        raise ImportError("dyna_jax.view draws with pyvista: pip install 'dyna-jax[view]'") from error
    return pv.Plotter(off_screen=True, window_size=list(size))


def _drawn(view: _View, size, step: int, factor: float = 1.0, phase: float = 0.0, *, camera=None,
           overlays: bool = True, decided=None):
    """A new off-screen plotter and the view drawn in it, ``(plotter, actors)``; the plotter is closed if the drawing
    fails, else it is the caller's to close."""
    plotter = _plotter(size)
    try:
        return plotter, _Actors(view, plotter, step, factor, phase, size=size, camera=camera, overlays=overlays,
                                decided=decided)
    except BaseException:
        plotter.close()
        raise


def _image(view: _View, size, step: int, factor: float = 1.0, phase: float = 0.0, camera=None, decided=None,
           layouts=None, axes=None) -> np.ndarray:
    """The image [height, width, 3] of a state (RGBA [..., 4] on a transparent background), by a plotter closed
    before the return. ``decided``: the side of the bar and the corner of the legend to keep; ``layouts``: a list
    that receives the layout of the image; ``axes``: a list that receives the directions of x, y and z on the image
    (to the right and up, unit vectors seen by its camera: a 3D figure draws its triad with them)."""
    plotter, actors = _drawn(view, size, step, factor, phase, camera=camera, decided=decided)
    if layouts is not None:
        layouts.append(actors.layout)
    if axes is not None:
        matrix = plotter.camera.GetViewTransformMatrix()
        axes.append(tuple((matrix.GetElement(0, k), matrix.GetElement(1, k)) for k in range(3)))
    try:
        plotter.render()
        image = np.asarray(plotter.screenshot(return_img=True))
        return image if view.style.background is None else image[..., :3]
    finally:
        plotter.close()


def _png(image: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _css_family(font: str | None, path: str | None) -> str:
    """The CSS font-family of `Style.font`: a generic family by its name, another by the family name of its file."""
    if font is None:
        return "sans-serif"
    if font in _GENERIC:
        return font
    from matplotlib import font_manager

    return f"'{font_manager.get_font(path).family_name}', sans-serif"


def _vtkjs_triad(page: str) -> str:
    """The vtk.js page of trame with its triad drawn as VTK draws it, written into the scene of the page (its
    ``index.json``): trame exports the camera of the orientation marker without its view angle, and vtk.js puts that
    camera at 3.4 times the size of the axes (its ``CameraSync``), where they would take a quarter of their box: the
    view angle, 30 degrees divided by `TRIAD_ZOOM`; vtk.js reads the colours of its axes from ``xConfig``,
    ``yConfig`` and ``zConfig``, not from those trame writes (`TRIAD_COLORS`), and draws them anew only after its
    first render: the page renders once more 200 ms after it loads the scene, by a ``resize`` event (its render
    window listens to them). vtk.js draws no letters. A page without a triad is returned as it is."""
    import base64
    import json
    import re
    import zipfile

    match = re.search(r'const base64Str = "([A-Za-z0-9+/=]+)"', page)
    if match is None:
        return page
    source = zipfile.ZipFile(io.BytesIO(base64.b64decode(match.group(1))))
    index = json.loads(source.read("index.json"))
    synced = {b["dstRenderer"] for b in (index["scene"].get("behaviors") or {}).values()
              if b.get("type") == "CameraSync"}
    if not synced:
        return page

    def walk(node):
        yield node
        for child in node.get("dependencies") or []:
            yield from walk(child)

    from matplotlib.colors import to_rgb

    colors = {f"{axis}Config": {"color": [round(255 * c) for c in to_rgb(color)]}
              for axis, color in zip("xyz", TRIAD_COLORS)}
    for node in walk(index["scene"]):
        if node.get("id") in synced:
            for child in walk(node):
                if "Camera" in child.get("type", ""):
                    child["properties"]["viewAngle"] = 30.0 / TRIAD_ZOOM
                elif child.get("type") == "vtkAxesActor":
                    child["properties"].update(colors)
    written = io.BytesIO()
    with zipfile.ZipFile(written, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            target.writestr(item, json.dumps(index) if item.filename == "index.json" else source.read(item))
    page = page[:match.start(1)] + base64.b64encode(written.getvalue()).decode() + page[match.end(1):]
    load = "OfflineLocalView.load(container, { base64Str });"
    again = " setTimeout(() => window.dispatchEvent(new Event('resize')), 200);"
    return page.replace(load, load + again, 1)


def _html(view: _View, size, step: int) -> str:
    """The backend html: the vtk.js page of the scene in an iframe, its title, the names of its categories and its
    legend in HTML, in the font, size and colours of its `Style` (the legend above the view for an upper corner,
    under it for a lower one; on the right for a right corner). The page keeps the colour bar of a continuous field
    (vtk.js draws it in its own font), not the texts; a transparent background is white in the page."""
    try:
        importlib.import_module("trame_pyvista")                    # registers plotter.trame
    except ImportError as error:
        raise ImportError("view.show(backend='html') needs trame-pyvista: pip install 'dyna-jax[notebooks]'") \
            from error
    plotter, _ = _drawn(view, size, step, overlays=False)
    try:
        page = _vtkjs_triad(plotter.trame.export_html(None).getvalue())
    finally:
        plotter.close()
    style = view.style
    swatch = ('<span style="display:inline-block;width:0.9em;height:0.9em;margin:0 0.3em 0 0.9em;'
              'vertical-align:-0.1em;border:1px solid #888;background:{}"></span>{}')
    above, below = [], []
    title = view.title(step)
    if title:
        above.append("<div><b>" + "<br>".join(html.escape(line) for line in title.splitlines()) + "</b></div>")
    if view.categories is not None and style.bar is not None:
        above.append("<div>" + html.escape(view.bar_title()) + ":" + "".join(
            swatch.format(color, html.escape(name)) for name, color in zip(view.categories, view.category_colors()))
            + "</div>")
    entries = view.legend(step)
    corner = "upper left" if style.legend == "auto" else style.legend         # "auto": above the view, on the left
    if entries and corner is not None:
        align = "right" if corner.endswith("right") else "left"
        (above if corner.startswith("upper") else below).append(
            f'<div style="text-align:{align}">' + "".join(swatch.format(color, html.escape(text))
                                                           for text, color, _ in entries) + "</div>")
    font = (f"font-family:{_css_family(style.font, style.font_file)};"
            f"font-size:{f'{style.font_size:g}pt' if style.font_size else '13px'};line-height:1.5;"
            f"color:{style.text_color};" + (f"background:{style.background};" if style.background else ""))

    def caption(parts, margin):
        return (f'<div style="{html.escape(font, quote=True)}margin:{margin}">' + "".join(parts) + "</div>"
                if parts else "")

    width, height = size
    frame = (f'<iframe srcdoc="{html.escape(page, quote=True)}" style="width:100%;max-width:{width}px;'
             f'aspect-ratio:{width}/{height};border:1px solid #ddd;display:block"></iframe>')
    return caption(above, "2px 0 4px 0") + frame + caption(below, "4px 0 2px 0")


def _sliders(scene: Scene, look: _Look, view: _View, size, step: int):
    """The image of a state and the ipywidgets sliders that render another: step or mode, amplification, phase."""
    try:
        import ipywidgets
    except ImportError as error:
        raise ImportError("view.show(sliders=True) needs ipywidgets: pip install 'dyna-jax[notebooks]'") from error
    steps = range(max(scene.n_steps, 1))
    turning = any(view._phased(spec.field) for spec in look.arrows)            # arrows that follow the phase
    phases = _PHASES if (view.warps or turning) and look.oscillates else (0.0,)
    cameras = {}

    def camera(factor):
        """The deformed shapes of every step and phase at this amplification: the view does not jump from a step
        or a phase to the next, and it follows the amplification."""
        if factor not in cameras:
            cameras[factor] = look.bounds or view.bounds_of([(k, factor, p) for k in steps for p in phases])
        return cameras[factor]

    state = {"step": step, "factor": 1.0, "phase": 0.0}
    first = []                                          # the layout of the first image: its decisions kept after
    image = ipywidgets.Image(value=_png(_image(view, size, step, camera=camera(1.0), layouts=first)), format="png")
    decided = (first[0].bar, first[0].legend)
    controls = {}
    if scene.n_steps > 1:
        label = (scene.meta.get("steps") or {}).get("label") or ("mode" if view.kind == "mode" else "step")
        names = [_step_value(scene, k) for k in steps]
        if len(set(names)) < len(names):                          # a sweep that comes back: numbered names
            names = [f"{k + 1}: {name}" for k, name in enumerate(names)]
        controls["step"] = ipywidgets.SelectionSlider(options=list(zip(names, steps)), value=step,
                                                      description=label, continuous_update=False)
    if view.warps:
        controls["factor"] = ipywidgets.FloatSlider(value=1.0, min=0.0, max=5.0, step=0.1, description="amplification",
                                                    continuous_update=False)
    if look.oscillates and (view.warps or turning or (view.field is not None and view._phased(look.field))):
        controls["phase"] = ipywidgets.FloatSlider(value=0.0, min=0.0, max=360.0, step=10.0,
                                                   description="phase (deg)", continuous_update=False)

    def redraw(change, key):
        state[key] = change["new"]
        image.value = _png(_image(view, size, state["step"], state["factor"], math.radians(state["phase"]),
                                  camera=camera(state["factor"]), decided=decided))

    for key, slider in controls.items():
        slider.observe(lambda change, key=key: redraw(change, key), names="value")
    return ipywidgets.VBox([image, ipywidgets.HBox(list(controls.values()))])
