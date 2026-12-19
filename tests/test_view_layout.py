"""The automatic layout of a drawing (step 2b of the plan ``docs/plans/2026-11-21-viewer-style-vector.md``, its
amendment): ``view/_layout.py``, without rendering.

A wide model takes the colour bar at the bottom, a tall one on the right; the model fills the area the texts leave to
it within the margin, centred; a side or a corner given is kept; the legend goes to the corner over the fewest points;
an exact camera keeps its frame; the distance of a perspective camera bounds every depth; one pass over 200,000 points
takes milliseconds. The references are the boxes of the points, computed apart.
"""
import dataclasses
import time

import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle as mesh_rectangle
from dyna_jax.exchange import Field, Scene
from dyna_jax.view._layout import MARGIN, _distance, _in_image, _layout, _Room
from dyna_jax.view._look import Style
from test_render import beam_modes, drawn, planar_model, planar_result

ASPECT = 4 / 3
ROOM = _Room(title=0.08, bar={"right": 0.15, "left": 0.15, "bottom": 0.15, "top": 0.15}, legend=(0.3, 0.2))


def rectangle(width, height, n=21, centre=(0.0, 0.0)):
    u, v = np.meshgrid(np.linspace(-width / 2, width / 2, n), np.linspace(-height / 2, height / 2, n))
    return np.column_stack([u.ravel() + centre[0], v.ravel() + centre[1]])


def fills(layout, uv):
    """The extents of the points in the image over those of the free area, and the offset of their centre."""
    xy = _in_image(uv, ASPECT, layout.height, layout.center)
    x0, x1, y0, y1 = layout.free
    width = (xy[:, 0].max() - xy[:, 0].min()) / (x1 - x0)
    height = (xy[:, 1].max() - xy[:, 1].min()) / (y1 - y0)
    centre = ((xy[:, 0].max() + xy[:, 0].min()) / 2 - (x0 + x1) / 2, (xy[:, 1].max() + xy[:, 1].min()) / 2
              - (y0 + y1) / 2)
    return width, height, centre


def test_a_wide_model_takes_the_bar_at_the_bottom_and_a_tall_one_on_the_right():
    wide, tall = rectangle(10.0, 1.0, centre=(3.0, -2.0)), rectangle(1.0, 10.0)
    assert _layout(wide, ASPECT, ROOM).bar == "bottom" and _layout(tall, ASPECT, ROOM).bar == "right"
    for uv in (wide, tall, rectangle(4.0, 2.0)):
        layout = _layout(uv, ASPECT, ROOM)
        width, height, centre = fills(layout, uv)
        assert max(width, height) == pytest.approx(1 - 2 * MARGIN) and min(width, height) <= 1 - 2 * MARGIN + 1e-12
        assert np.allclose(centre, 0.0, atol=1e-12)
    # the bar on the right shrinks the width left: the side kept shows the model larger than the other
    assert _layout(wide, ASPECT, ROOM).height < _layout(wide, ASPECT, ROOM, bar="right").height


def test_a_side_or_a_corner_given_is_kept_and_none_takes_no_room():
    uv = rectangle(10.0, 1.0)
    left = _layout(uv, ASPECT, ROOM, bar="left", legend="lower right")
    assert (left.bar, left.legend, left.free[0]) == ("left", "lower right", 0.15)
    assert left.legend_box[1] == pytest.approx(1.0) and left.legend_box[2] == pytest.approx(0.0)
    bare = _layout(uv, ASPECT, ROOM, bar=None, legend=None)
    assert (bare.bar, bare.legend, bare.legend_box, bare.free) == (None, None, None, (0.0, 1.0, 0.0, 1 - ROOM.title))
    no_field = _layout(uv, ASPECT, _Room(title=0.0, bar={}, legend=None))
    assert no_field.bar is None and no_field.free == (0.0, 1.0, 0.0, 1.0)


def test_the_legend_goes_to_the_corner_over_the_fewest_points():
    """An L-shaped model leaves its upper right corner empty: the legend goes there; a full rectangle covers every
    corner alike: the upper left, first on a tie. The legend clears the title and the band of the bar."""
    square = rectangle(4.0, 4.0, n=41)
    shape = square[~((square[:, 0] > 0.0) & (square[:, 1] > 0.0))]
    layout = _layout(shape, ASPECT, ROOM, bar="right")
    assert layout.legend == "upper right" and layout.legend_box[1] == pytest.approx(1 - 0.15)
    assert layout.legend_box[3] == pytest.approx(1 - ROOM.title)
    assert _layout(square, ASPECT, ROOM, bar="right").legend == "upper left"
    low = _layout(rectangle(10.0, 1.0), ASPECT, ROOM, legend="lower left")
    assert low.bar == "bottom" and low.legend_box[2] == pytest.approx(0.15)


def test_a_legend_over_the_model_takes_a_band_of_its_own():
    """A full square leaves no corner free: the legend takes a band on a side and the model, fitted beside it, leaves
    the box of the legend empty; a corner given takes the band of its side."""
    square = rectangle(4.0, 4.0, n=41)
    room = _Room(title=0.08, bar={"right": 0.15, "bottom": 0.15}, legend=(0.3, 0.6))
    for legend, side in (("auto", None), ("lower right", "right"), ("upper left", "left")):
        layout = _layout(square, ASPECT, room, legend=legend)
        xy = _in_image(square, ASPECT, layout.height, layout.center)
        x0, x1, y0, y1 = layout.legend_box
        assert not np.any((xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1))
        if side is not None:
            assert layout.legend == legend
    # a tall legend beside a square: a band on a side; a wide and long legend over a wide model: a band at the top
    # (a free corner needs no band: the legend of a 10 x 2 model sits in the empty corner above it)
    assert _layout(square, ASPECT, room).free[0] == pytest.approx(0.3)
    short = _Room(title=0.08, bar={"right": 0.15, "bottom": 0.15}, legend=(0.5, 0.2))
    layout = _layout(rectangle(10.0, 6.0), ASPECT, short)
    assert layout.legend == "upper left" and layout.free[3] == pytest.approx(1 - 0.08 - 0.2)
    assert _layout(rectangle(10.0, 2.0), ASPECT, short).free[3] == pytest.approx(1 - 0.08)
    # the band costs the model room: smaller than without a legend, but the whole of it in view
    assert _layout(square, ASPECT, room).height > _layout(square, ASPECT, room, legend=None).height


def test_the_triad_takes_a_lower_corner_and_the_model_moves_beside_it():
    """A full square under the box of the triad (0.12 x 0.16): the model moves beside it and leaves the box empty,
    smaller than without a triad; the legend ``"auto"`` does not take its corner; a legend given in the lower left
    sends the triad to the lower right; an L with its lower left quarter empty keeps its frame; an exact camera keeps
    its frame. Boxes compared to 1e-12, measured 0."""
    square = rectangle(4.0, 4.0, n=41)
    room = _Room(title=0.08, bar={"right": 0.15, "bottom": 0.15}, legend=(0.3, 0.2), triad=(0.12, 0.16))
    bare = dataclasses.replace(room, triad=None)
    layout = _layout(square, ASPECT, room, bar="right")
    assert layout.triad == pytest.approx((0.0, 0.12, 0.0, 0.16), abs=1e-12) and layout.legend != "lower left"
    xy = _in_image(square, ASPECT, layout.height, layout.center)
    x0, x1, y0, y1 = layout.triad
    assert not np.any((xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1))
    assert layout.height > _layout(square, ASPECT, bare, bar="right").height
    given = _layout(square, ASPECT, room, bar="right", legend="lower left")
    assert given.legend == "lower left" and given.triad == pytest.approx((0.73, 0.85, 0.0, 0.16), abs=1e-12)
    shape = square[~((square[:, 0] < 0.0) & (square[:, 1] < 0.0))]
    assert _layout(shape, ASPECT, room, bar="right", legend=None).height == \
        _layout(shape, ASPECT, bare, bar="right", legend=None).height
    exact = _layout(square, ASPECT, room, bar="right", frame=(3.0, (0.5, 0.5)))
    assert (exact.height, exact.center, exact.triad) == (3.0, (0.5, 0.5), layout.triad)
    assert _layout(square, ASPECT, bare).triad is None
    # a wide model notched under the triad: the legend takes a band and moves the model under the triad, which then
    # takes its band too (the review: 27 points were left under it)
    wide = rectangle(8.0, 4.0, n=41)
    wide = wide[~((wide[:, 0] < -3.4) & (wide[:, 1] < -1.4))]
    long = _Room(title=0.08, bar={"right": 0.15, "bottom": 0.15}, legend=(0.5, 0.3), triad=(0.12, 0.16))
    layout = _layout(wide, ASPECT, long, bar="right")
    xy = _in_image(wide, ASPECT, layout.height, layout.center)
    x0, x1, y0, y1 = layout.triad
    assert not np.any((xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1))
    assert layout.free != _layout(wide, ASPECT, dataclasses.replace(long, legend=None), bar="right").free


def test_an_exact_camera_keeps_its_frame():
    """With ``frame=``, the height and the centre are those given; the bar goes to the band over fewer points."""
    uv = rectangle(4.0, 4.0, centre=(1.5, 0.0))                  # pushed to the right of the view
    layout = _layout(uv, ASPECT, ROOM, frame=(6.0, (0.0, 0.0)))
    assert (layout.height, layout.center) == (6.0, (0.0, 0.0))
    assert layout.bar == "bottom"                                   # the right band would cover the model


def test_flat_and_empty_models_and_the_room_left():
    line = np.column_stack([np.linspace(0.0, 5.0, 11), np.zeros(11)])
    layout = _layout(line, ASPECT, ROOM)
    assert layout.bar == "bottom" and np.isfinite(layout.height) and layout.height > 0
    assert np.isfinite(_layout(np.zeros((0, 2)), ASPECT, ROOM).height)
    assert np.isfinite(_layout(np.ones((3, 2)), ASPECT, ROOM).height)
    with pytest.raises(ValueError, match="the texts leave no room"):
        _layout(line, ASPECT, _Room(title=0.95, bar={"right": 1.0, "bottom": 0.5}, legend=None))
    assert _layout(line, ASPECT, _Room(title=0.6, bar={"right": 0.5, "bottom": 0.5}, legend=None)).bar == "right"
    # a legend larger than the image has no band that fits: it stays over the model, in its corner
    huge = _layout(rectangle(4.0, 4.0), ASPECT, _Room(title=0.1, bar={}, legend=(1.2, 1.5)))
    assert huge.legend == "upper left" and huge.free == (0.0, 1.0, 0.0, 0.9)


def test_the_marks_of_a_box_and_a_model_seen_end_on():
    """Framing a box (bounds=, a film): its corners set the frame, the points of the model (marks) the corner of the
    legend; all the points on one spot (a wire seen end-on) keep the least extent given."""
    plate = rectangle(4.0, 1.0, n=21)
    corners = np.array([[-2.0, -2.0], [2.0, -2.0], [-2.0, 2.0], [2.0, 2.0]])         # a square box: a corner in each
    on_corners = _layout(corners, ASPECT, ROOM, bar="right")
    on_plate = _layout(corners, ASPECT, ROOM, bar="right", marks=plate)
    assert on_corners.free != on_plate.free == (0.0, 0.85, 0.0, 1 - ROOM.title)           # a band, then none
    assert on_plate.legend == "upper left"
    spot = np.zeros((5, 2))
    assert _layout(spot, ASPECT, ROOM, least=2.0).height >= 2.0
    assert _layout(spot, ASPECT, ROOM).height < 1e-6


def test_the_distance_of_a_perspective_camera_bounds_every_depth():
    """At the distance found, the view at the depth of every point is at least the height asked."""
    rng = np.random.default_rng(0)
    depth = rng.uniform(-2.0, 1.5, 50)
    distance = _distance(4.0, 30.0, depth)
    shown = 2.0 * (distance - depth) * np.tan(np.radians(15.0))
    assert shown.min() == pytest.approx(4.0) and np.all(shown >= 4.0 - 1e-12)
    assert _distance(4.0, 30.0, np.array([-1.0])) == pytest.approx(2.0 / np.tan(np.radians(15.0)))


def test_one_pass_over_many_points_takes_milliseconds():
    uv = np.random.default_rng(1).normal(size=(200_000, 2)) * [5.0, 1.0]
    _layout(uv, ASPECT, ROOM)
    started = time.perf_counter()
    _layout(uv, ASPECT, ROOM)
    assert time.perf_counter() - started < 0.1


# ----------------------------------------------------------------------------------------------- rendering
def on_screen(plotter, points) -> np.ndarray:
    """Points of the model in parts of the image of a plotter, from its lower left corner (VTK's own projection by
    its camera, without a render)."""
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    coordinate, (width, height) = vtkCoordinate(), plotter.window_size
    coordinate.SetCoordinateSystemToWorld()
    out = []
    for point in np.asarray(points, dtype=np.float64).reshape(-1, 3):
        coordinate.SetValue(*point)
        x, y = coordinate.GetComputedDoubleDisplayValue(plotter.renderer)
        out.append((x / width, y / height))
    return np.array(out)


def l_shaped():
    """A quad4 plate 4 x 4 without its upper right quarter, two node sets and a load (entries for the legend)."""
    mesh = mesh_rectangle(8, 8, lx=4.0, ly=4.0)
    centres = mesh.nodes[mesh.cells["quad4"]].mean(axis=1)
    keep = ~((centres[:, 0] > 2.0) & (centres[:, 1] > 2.0))
    cells = mesh.cells["quad4"][keep]
    used = np.unique(cells)
    index = np.full(mesh.n_nodes, -1)
    index[used] = np.arange(used.size)
    x = mesh.nodes[used]
    loads = np.zeros((used.size, 2))
    loads[np.isclose(x[:, 1], 4.0), 1] = -1.0
    sets = {"node": {"TOP": np.flatnonzero(np.isclose(x[:, 1], 4.0)), "LEFT": np.flatnonzero(np.isclose(x[:, 0], 0.0))}}
    return Scene(x, {"quad4": index[cells]}, fields={"loads": Field(loads, static=True)}, sets=sets,
                 meta={"dimension": 2, "title": "an L"})


@pytest.mark.render
def test_the_model_fills_the_room_the_texts_leave(plotters):
    """A wide 2D model: the bar at the bottom, the model above it, filling the free area within the margin; a 3D beam:
    the bar on the right; every point framed lies in the free area, on the screen as VTK projects it."""
    for scene, step, options, side in ((planar_result(), 2, {"field": "von_mises"}, "bottom"),
                                       (beam_modes(), 1, {"field": "von_mises"}, "right")):
        plotter, actors, view = drawn(scene, step, **options)
        try:
            layout = actors.layout
            xy = on_screen(plotter, view.frame_points([(step, 1.0, 0.0)]))
            bar = plotter.scalar_bars["von_mises" + (" [MPa]" if scene.meta["dimension"] == 2 else "")]
        finally:
            plotter.close()
        x0, x1, y0, y1 = layout.free
        assert layout.bar == side and bar.GetOrientation() == (0 if side == "bottom" else 1)
        tolerance = 1e-6
        assert xy[:, 0].min() >= x0 - tolerance and xy[:, 0].max() <= x1 + tolerance
        assert xy[:, 1].min() >= y0 - tolerance and xy[:, 1].max() <= y1 + tolerance
        fill = max(np.ptp(xy[:, 0]) / (x1 - x0), np.ptp(xy[:, 1]) / (y1 - y0))
        if scene.meta["dimension"] == 2:                     # parallel projection: exact
            assert fill == pytest.approx(1 - 2 * MARGIN, rel=1e-6)
        else:                                                # perspective: a bound, the model a little smaller
            assert 0.7 < fill <= 1 - 2 * MARGIN + 1e-6
    tall = Scene(mesh_rectangle(2, 12, lx=1.0, ly=6.0).nodes, mesh_rectangle(2, 12, lx=1.0, ly=6.0).cells,
                 fields={"x": Field(np.linspace(0, 1, 3 * 13), static=True)}, meta={"dimension": 2})
    plotter, actors, _ = drawn(tall, field="x")
    plotter.close()
    assert actors.layout.bar == "right"


@pytest.mark.render
def test_the_legend_avoids_the_model_and_a_choice_given_is_kept(plotters):
    """An L leaves its upper right corner empty: the legend goes there, right-aligned; a corner, a side or a zoom given
    is kept (zoom 2 halves the parallel scale of the automatic framing)."""
    plotter, actors, view = drawn(l_shaped(), sets=True, arrows="loads")
    try:
        legend = [plotter.actors[name] for name in plotter.actors if name.startswith("legend ")]
        assert actors.layout.legend == "upper right" and len(legend) == len(view.legend(0)) == 3
        assert all(actor.prop.GetJustification() == 2 for actor in legend)
        xy = on_screen(plotter, view.frame_points([(0, 1.0, 0.0)]))
        x0, x1, y0, y1 = actors.layout.legend_box
        inside = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
        assert not inside.any()                              # no point of the model under the legend
        scale = plotter.camera.parallel_scale
    finally:
        plotter.close()
    plotter, actors, _ = drawn(planar_result(), field="von_mises", camera={"zoom": 2},
                               style=Style(bar="right", legend="lower left"))
    try:
        assert actors.layout.bar == "right" and plotter.scalar_bars["von_mises [MPa]"].GetOrientation() == 1
        zoomed = plotter.camera.parallel_scale
    finally:
        plotter.close()
    plotter, actors, _ = drawn(planar_result(), field="von_mises", style=Style(bar="right"))
    try:
        assert zoomed == pytest.approx(plotter.camera.parallel_scale / 2)
    finally:
        plotter.close()
    assert scale > 0


@pytest.mark.render
def test_one_layout_per_image_and_no_more(tmp_path, monkeypatch, plotters):
    """The layout is computed once per image: shot 1, a film of 5 frames 1, the sliders 1 then 1 per move; on a mesh of
    about 67,000 nodes it takes well under a second (projection and measures of the texts included)."""
    from dyna_jax.view import _pyvista

    calls, times = [], []
    plan = _pyvista._Actors._plan

    def counted(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return plan(self, *args, **kwargs)
        finally:
            calls.append(1)
            times.append(time.perf_counter() - started)

    monkeypatch.setattr(_pyvista._Actors, "_plan", counted)
    dj.view.shot(planar_result(), tmp_path / "a.png", size=(160, 120))
    assert len(calls) == 1
    dj.view.film(planar_result(5), tmp_path / "a.gif", size=(160, 120))
    assert len(calls) == 2
    large = mesh_rectangle(110, 110).with_degree(2)
    scene = Scene(large.nodes, large.cells, fields={"x": Field(large.nodes[:, 0], static=True)},
                  meta={"dimension": 2})
    assert scene.n_nodes > 36_000
    times.clear()
    dj.view.shot(scene, tmp_path / "b.png", size=(320, 240), field="x", edges=False)
    assert times[0] < 1.0
    pytest.importorskip("ipywidgets")
    pytest.importorskip("IPython")
    monkeypatch.setattr("IPython.display.display", lambda shown: None)
    calls.clear()
    box = dj.view._render._output(planar_result(), sliders=True, size=(160, 120))
    box.children[1].children[0].value = 2
    assert len(calls) == 2


@pytest.mark.render
def test_the_html_legend_of_auto_goes_above_on_the_left(monkeypatch, plotters):
    pytest.importorskip("IPython")
    pytest.importorskip("trame_pyvista")
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    dj.view.show(l_shaped(), backend="html", size=(240, 180), sets=True, arrows="loads")
    above = shown.pop().data.split("<iframe", 1)[0]
    assert "nodes TOP" in above and "text-align:left" in above


# ------------------------------------------------------------------------------------------------- the figure
def figure_panel(scene, width=3.5, **options):
    """The figure and its panel (`_matplotlib._drawn_figure`), ``width`` inches wide."""
    from dyna_jax.view._look import _look
    from dyna_jax.view._matplotlib import _drawn_figure
    from dyna_jax.view._staging import _View

    step = options.pop("step", 0)
    return _drawn_figure(_View(scene, _look(scene, options)), step, (width, None), 300, "auto")


@pytest.mark.render
def test_the_figure_takes_the_decisions_of_pyvista(plotters):
    """The side of the colour bar is the same in both engines (a wide model at the bottom, a tall one and the 3D beam
    on the right); the legend of the L goes to its empty corner in the figure too."""
    pytest.importorskip("matplotlib")
    tall_mesh = mesh_rectangle(2, 12, lx=1.0, ly=6.0)
    tall = Scene(tall_mesh.nodes, tall_mesh.cells, fields={"x": Field(tall_mesh.nodes[:, 1], static=True)},
                 meta={"dimension": 2})
    for scene, options in ((planar_result(), {"field": "von_mises", "step": 2}), (tall, {"field": "x"}),
                           (beam_modes(), {"field": "von_mises", "step": 1})):
        plotter, actors, _ = drawn(scene, options.get("step", 0), **{k: v for k, v in options.items() if k != "step"})
        plotter.close()
        _, panel = figure_panel(scene, **options)
        assert panel.places["bar"] == actors.layout.bar
        assert panel.bar.orientation == ("horizontal" if actors.layout.bar == "bottom" else "vertical")
    # 6 inches wide: the legend fits in the empty quarter of the L (at 3.5, it is as wide as the quarter: a band)
    _, panel = figure_panel(l_shaped(), width=6.0, sets=True, arrows="loads")
    assert panel.places["legend"] == "upper right" and panel.legend._loc == 1           # upper right


@pytest.mark.render
def test_the_legend_of_a_figure_goes_under_it_when_no_corner_is_free(plotters):
    """The annotated rectangle covers every corner of its Axes: the legend goes under the figure (a figure legend in
    the constrained layout, in columns), the Axes keep their limits and the figure grows; a free corner (the L, six
    inches wide) keeps the legend in it and the limits as they are without legend; a corner given is kept."""
    pytest.importorskip("matplotlib")
    fig, panel = figure_panel(planar_model(), sets=True)
    fig.draw_without_rendering()
    assert panel.places["legend"] == "outside" and panel.legend in fig.legends     # one column: its widest entry
    legend, axes = panel.legend.get_window_extent(), fig.axes[0].get_window_extent()
    assert legend.y1 <= axes.y0 + 1e-6                                                 # under the drawing
    bare = figure_panel(planar_model(), sets=True, style=Style(legend=None))[0]
    assert fig.axes[0].get_xlim() == bare.axes[0].get_xlim() and fig.get_figheight() > bare.get_figheight()
    _, short = figure_panel(l_shaped(), sets=True, arrows="loads")                     # 3.5 inches: no corner
    assert short.places["legend"] == "outside" and short.legend._ncols == 2             # two entries a row
    with_legend = figure_panel(l_shaped(), width=6.0, sets=True, arrows="loads")[0].axes[0]
    without = figure_panel(l_shaped(), width=6.0, sets=True, arrows="loads", style=Style(legend=None))[0].axes[0]
    assert with_legend.get_xlim() == without.get_xlim() and with_legend.get_ylim() == without.get_ylim()
    _, given = figure_panel(planar_model(), sets=True, style=Style(legend="lower right"))
    assert given.places["legend"] == "lower right" and given.legend._loc == 4



@pytest.mark.render
def test_the_triad_in_the_image_the_page_and_the_figure(tmp_path, plotters):
    """``triad=True``, the default: VTK's orientation marker in the box of the layout, pixels of the colours of x, y
    and z in that box of the PNG, none without the triad (within 70 of 255 of each colour, its shading: at least 15
    pixels each; measured 77, 90, 22, and 0 without); in the html page, the marker synced to the camera, its view
    angle and the colours of its axes written into the scene, the page rendered again once loaded; in a 2D figure,
    two arrows in the lower left corner (the lower right when the legend is given there), no node of the model under
    them. ``triad=False``: none."""
    pytest.importorskip("trame_pyvista")
    import html

    from matplotlib.colors import to_rgb
    from matplotlib.offsetbox import AnchoredOffsetbox
    from PIL import Image

    from dyna_jax.view._look import TRIAD_COLORS, _look
    from dyna_jax.view._pyvista import TRIAD_ZOOM, _html
    from dyna_jax.view._staging import _View
    from test_view_style import _vtkjs_index

    size = (800, 600)
    plotter, actors, _ = drawn(planar_model(), size=size, sets=True)
    try:
        x0, x1, y0, y1 = actors.layout.triad
        assert plotter.renderer.axes_widget.GetViewport() == pytest.approx((x0, y0, x1, y1))
    finally:
        plotter.close()
    plotter, actors, _ = drawn(planar_model(), size=size, triad=False)
    try:
        assert plotter.renderer.axes_widget is None and actors.layout.triad is None
    finally:
        plotter.close()

    def pixels(path):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=float)[::-1]          # rows from the bottom
        part = rgb[int(y0 * size[1]):int(y1 * size[1]), int(x0 * size[0]):int(x1 * size[0])]
        return [int((np.abs(part - 255 * np.array(to_rgb(c))).max(axis=-1) < 70).sum()) for c in TRIAD_COLORS]

    dj.view.shot(planar_model(), tmp_path / "with.png", size=size, sets=True)
    dj.view.shot(planar_model(), tmp_path / "without.png", size=size, sets=True, triad=False)
    assert min(pixels(tmp_path / "with.png")) >= 15 and max(pixels(tmp_path / "without.png")) == 0 and x1 > x0

    again = "dispatchEvent(new Event('resize'))"
    page = _html(_View(planar_model(), _look(planar_model(), {})), (320, 240), 0)
    index = _vtkjs_index(page)
    assert '"CameraSync"' in index and '"vtkAxesActor"' in index and f'"viewAngle": {30.0 / TRIAD_ZOOM}' in index
    assert '"xConfig": {"color": [255, 99, 71]}' in index and again in html.unescape(page)
    bare = _html(_View(planar_model(), _look(planar_model(), {"triad": False})), (320, 240), 0)
    assert '"vtkAxesActor"' not in _vtkjs_index(bare) and again not in html.unescape(bare)

    fig, panel = figure_panel(planar_model(), sets=True)
    fig.draw_without_rendering()
    assert panel.places["triad"] == "lower left" and panel.counts["triad"] == 2
    triad = next(a for a in panel.ax.artists if isinstance(a, AnchoredOffsetbox)).get_window_extent()
    xy = panel.ax.transData.transform(planar_model().nodes[:, :2])
    assert not np.any((xy[:, 0] > triad.x0) & (xy[:, 0] < triad.x1) & (xy[:, 1] > triad.y0) & (xy[:, 1] < triad.y1))
    _, given = figure_panel(planar_model(), sets=True, style=Style(legend="lower left"))
    assert given.places["triad"] == "lower right"
    _, none = figure_panel(planar_model(), sets=True, triad=False)
    assert none.places["triad"] is None and "triad" not in none.counts
    # 3D: the image without VTK's triad (the same crop as triad=False), x, y, z as its camera sees them, unit vectors
    # seen from the iso view: their lengths sqrt(2/3) for the three (1e-9, measured 1e-16)
    _, solid = figure_panel(beam_modes(), field="von_mises", step=1)
    _, bare = figure_panel(beam_modes(), field="von_mises", step=1, triad=False)
    assert solid.counts["triad"] == 3 and solid.counts["image"] == bare.counts["image"]
    assert np.linalg.norm(solid.axes, axis=1) == pytest.approx([np.sqrt(2 / 3)] * 3, abs=1e-9)


@pytest.mark.render
def test_the_triad_of_a_figure_keeps_its_zoom_and_clears_the_model_whatever_its_size(plotters):
    """The fixes of the review: the limits of a zoomed figure grow for the points within them only (``zoom`` 2: the
    bottom at 0.092, above the bottom of the whole plate, -0.19); a figure of a height given (6 x 2, 6 x 3, 3 x 3
    inches, the legend under it) or an Axes given by ``ax=`` (in a figure of 6 x 2 inches) leaves no node of the plate
    under the triad, nor of the plate with a colour bar at the bottom (counted after the layout: 0 each)."""
    import matplotlib.figure
    from matplotlib.offsetbox import AnchoredOffsetbox

    from dyna_jax.view._look import _look
    from dyna_jax.view._matplotlib import _drawn_figure
    from dyna_jax.view._staging import _View

    whole = figure_panel(planar_model(), sets=True, triad=False)[0].axes[0].get_ylim()
    zoomed = figure_panel(planar_model(), sets=True, camera={"zoom": 2})[0].axes[0].get_ylim()
    bare = figure_panel(planar_model(), sets=True, camera={"zoom": 2}, triad=False)[0].axes[0].get_ylim()
    assert whole[0] < zoomed[0] < bare[0] and zoomed[1] == bare[1]

    def under_triad(fig, panel, nodes):
        fig.draw_without_rendering()
        box = next(a for a in panel.ax.artists if isinstance(a, AnchoredOffsetbox)).get_window_extent()
        xy = panel.ax.transData.transform(nodes[:, :2])
        return int(np.sum((xy[:, 0] > box.x0) & (xy[:, 0] < box.x1) & (xy[:, 1] > box.y0) & (xy[:, 1] < box.y1)))

    for scene, options in ((planar_model(), {"sets": True}), (planar_result(), {"field": "von_mises"})):
        for size in ((6.0, 2.0), (6.0, 3.0), (3.0, 3.0)):
            fig, panel = _drawn_figure(_View(scene, _look(scene, options)), 0, size, 300, "auto")
            assert under_triad(fig, panel, scene.nodes) == 0, size
        ax = matplotlib.figure.Figure(figsize=(6.0, 2.0)).add_subplot()
        fig, panel = _drawn_figure(_View(scene, _look(scene, options)), 0, (3.5, None), 300, "auto", ax)
        assert under_triad(fig, panel, scene.nodes) == 0


def test_the_arrows_and_letters_of_the_triad_fit_in_its_box():
    """The arrows of the triad and the boxes of their letters stay within its square, centred in it, whatever the
    camera (2D, iso, an axis seen end on, random views): the closed form of `_triad_length` to 1e-9 of the side,
    measured 4e-16; the arrows as long as `TRIAD_ARROW` of the side allows in 2D (1.57 font sizes of 3.5), and
    1.44 seen from the iso view (to 0.01, measured 1.438)."""
    from dyna_jax.view._matplotlib import _LETTER, TRIAD_ARROW, _letter_offset, _triad_length

    side, size = 3.5, 1.0
    rng = np.random.default_rng(0)
    iso = np.array([[-1.0, -1.0 / np.sqrt(3.0)], [1.0, -1.0 / np.sqrt(3.0)], [0.0, 2.0 / np.sqrt(3.0)]]) / np.sqrt(2.0)
    views = [np.eye(2), iso, np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])]
    for _ in range(20):
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        views.append(rotation[:2].T)
    for directions in views:
        length, origin = _triad_length(directions, size, side)
        assert 0.0 < length <= TRIAD_ARROW * side
        points = [origin]
        for direction in directions:
            centre = origin + length * direction + _letter_offset(direction, size)
            points += [origin + length * direction, centre - np.array(_LETTER[:2]), centre + np.array(_LETTER[:2])]
        points = np.array(points)
        assert points.min() >= -1e-9 * side and points.max() <= side * (1 + 1e-9)
        assert (points.min(axis=0) + points.max(axis=0)) / 2 == pytest.approx([side / 2] * 2, abs=1e-9)
    assert _triad_length(np.eye(2), size, side)[0] == pytest.approx(TRIAD_ARROW * side)
    assert _triad_length(iso, size, side)[0] == pytest.approx(1.44, abs=0.01)


@pytest.mark.render
def test_the_fixes_of_the_review(monkeypatch, plotters):
    """A wire seen end-on keeps a view; the legend of a zoomed view covers no node; the sliders keep the decisions of
    their first image; an upper legend stops at a bottom bar; the bar of a figure follows the window of bounds=; the
    corners of a 3D image do not count as the model."""
    wire = Scene(np.column_stack([np.linspace(0.0, 4.0, 9), np.zeros(9), np.zeros(9)]),
                 {"line2": np.column_stack([np.arange(8), np.arange(1, 9)])}, meta={"dimension": 3})
    plotter, actors, view = drawn(wire, camera="yz")
    try:
        assert actors.layout.height >= 0.1 * view.diagonal
        assert np.linalg.norm(np.subtract(plotter.camera.position, plotter.camera.focal_point)) > 0.1 * view.diagonal
    finally:
        plotter.close()
    plotter, actors, view = drawn(l_shaped(), sets=True, arrows="loads", camera={"zoom": 1.5})
    try:
        xy = on_screen(plotter, view.frame_points([(0, 1.0, 0.0)]))
        x0, x1, y0, y1 = actors.layout.legend_box
        inside = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
        assert not inside.any()
    finally:
        plotter.close()
    from dyna_jax.view import _pyvista

    decided = []
    plan = _pyvista._Actors._plan
    monkeypatch.setattr(_pyvista._Actors, "_plan", lambda self, *args: (decided.append(args[-1]), plan(self, *args))[1])
    pytest.importorskip("ipywidgets")
    box = dj.view._render._output(planar_result(), sliders=True, size=(160, 120), field="von_mises")
    box.children[1].children[0].value = 3
    assert decided[0] is None and decided[1] is not None and decided[1][0] in ("right", "bottom")
    many = Scene(planar_result().nodes, planar_result().cells,
                 fields={"x": Field(planar_result().nodes[:, 0], static=True)},
                 sets={"node": {f"N{i}": [i] for i in range(30)}}, meta={"dimension": 2})
    plotter, actors, _ = drawn(many, sets=True, field="x", style=Style(bar="bottom", legend="upper left"))
    try:
        ys = [actor.GetPosition()[1] for name, actor in plotter.actors.items() if name.startswith("legend ")]
        assert min(ys) >= actors.layout.free[2] * 240 - 1e-6
    finally:
        plotter.close()
    _, wide = figure_panel(planar_result(), field="von_mises")
    _, tall = figure_panel(planar_result(), field="von_mises", bounds=(1.0, 1.4, 0.0, 2.0))
    assert (wide.places["bar"], tall.places["bar"]) == ("bottom", "right")
    _, beam = figure_panel(beam_modes(), step=1, sets=["END"])
    assert beam.places["legend"] in ("upper left", "upper right", "lower left", "lower right")
