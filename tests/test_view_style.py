"""How a scene is drawn (step 0 of the plan ``docs/plans/2026-11-21-viewer-style-vector.md``): ``view.Style``, the
option ``camera``, the legend of the html page, and the primitives and masks of the staging that the next steps
draw.

Without rendering: the fields of ``Style`` checked and normalised (colours as ``#rrggbb``, the font resolved once into
a file, the dicts read-only), the option ``camera`` and its refusals (a 2D scene takes ``"xy"`` and ``zoom`` only), the
staging that follows the style (the title of the colour bar, its numbers, the colours of the legend and of the
categories), the edges of a 2D mesh as segments, the primitives (cones, arrows, points, lines, plane) and the masks of a
selection. The tests marked ``render`` draw in this process, under the probe of ``conftest.py``, and read back the
actors of VTK: the font, size and colour of the title, the background, the colour bar (orientation, format, numbers),
the colours of the annotations, sets, edges and NaN, the corners of the legend, the html legend, the camera, and
every public function closing its own plotters (``view.plotter``, which left one open, was removed by task E14).
"""
import copy
import dataclasses
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.exchange import Field, Scene
from dyna_jax.view._look import ANNOTATION_COLORS, SET_COLORS, Style, _camera, _look
from dyna_jax.view._pyvista import _Actors
from dyna_jax.view._staging import _Glyphs, _Lines, _Patch, _Points, _select, _View
from test_render import beam_modes, drawn, planar_model, planar_result


def view_of(scene, **options):
    return _View(scene, _look(scene, options))


def hexes(colors):
    return ["#%02x%02x%02x" % tuple(int(round(c)) for c in color[:3]) for color in colors]


# ------------------------------------------------------------------------------------------- the style
def test_a_style_checks_and_normalises_its_fields(tmp_path):
    """Colours as ``#rrggbb`` from names, tuples and grey levels; the font resolved once into a file (a family by
    matplotlib's font manager, a .ttf as it is); counts or values of numbers; dicts read-only; every refusal names
    the field."""
    style = Style()
    assert (style.font, style.font_file, style.font_size, style.bar, style.legend) == (None, None, None, "auto",
                                                                                      "auto")
    assert (style.text_color, style.background, style.ghost_opacity, style.edge_width) == ("#000000", "#ffffff", 0.3,
                                                                                          None)
    assert style.color("loads") == ANNOTATION_COLORS["loads"] and style.set_color(9, "A") == SET_COLORS[1]
    given = Style(font="serif", text_color="navy", background=(1.0, 1.0, 0.0), edge_color="0.5",
                  colors={"loads": "tab:green", "contact_force": "#FF0000"}, set_colors=["red", "blue"],
                  bar_ticks=[0, 1.5, np.float32(3)], names={"von_mises": r"$\sigma_\mathrm{VM}$"})
    assert Path(given.font_file).name == "DejaVuSerif.ttf" and Path(given.font_file).is_file()
    assert (given.text_color, given.background, given.edge_color) == ("#000080", "#ffff00", "#808080")
    assert given.color("loads") == "#2ca02c" and given.color("contact_force") == "#ff0000"
    assert given.color("fixed") == ANNOTATION_COLORS["fixed"] and given.color("stress") is None
    assert [given.set_color(i, "X") for i in range(3)] == ["#ff0000", "#0000ff", "#ff0000"]
    named = Style(set_colors={"TOP": "purple"})
    assert named.set_color(0, "TOP") == "#800080" and named.set_color(1, "LEFT") == SET_COLORS[1]
    assert given.bar_ticks == (0.0, 1.5, 3.0) and Style(bar_ticks=np.int64(3)).bar_ticks == 3
    assert Style(background=None).background is None
    font = tmp_path / "copy.ttf"
    font.write_bytes(Path(given.font_file).read_bytes())
    assert Style(font=font).font_file == str(font.resolve())
    with pytest.raises(TypeError):
        given.names["stress"] = "s"                                  # read-only
    with pytest.raises(dataclasses.FrozenInstanceError):
        given.font_size = 3
    # one style for a paper: a key, sent to another process, copied
    assert pickle.loads(pickle.dumps(given)) == given == copy.deepcopy(given)
    assert hash(given) == hash(copy.deepcopy(given)) and len({Style(), Style(), given}) == 2
    assert pickle.loads(pickle.dumps(given)).font_file == given.font_file
    refusals = [
        (ValueError, "no font 'No Such Font'", dict(font="No Such Font")),
        (FileNotFoundError, "no font file", dict(font=str(tmp_path / "missing.otf"))),
        (TypeError, "font is None", dict(font=3)),
        (ValueError, "font_size is a positive number", dict(font_size=0)),
        (ValueError, "font_size is a positive number", dict(font_size=True)),
        (ValueError, "font_size is a size in points >= 1", dict(font_size=0.4)),
        (ValueError, "text_color is a colour", dict(text_color="nocolour")),
        (ValueError, "background is a colour", dict(background=(2, 0, 0))),
        (ValueError, "bar is 'auto', one of", dict(bar="middle")),
        (ValueError, "bar_format is a printf format", dict(bar_format="{:.3g}")),
        (ValueError, "bar_format is a printf format", dict(bar_format="%d %d")),
        (ValueError, "bar_ticks is a count >= 0", dict(bar_ticks=-1)),
        (ValueError, "bar_ticks is a count >= 0 or finite values", dict(bar_ticks=[0, float("nan")])),
        (ValueError, "bar_ticks is a count >= 0 or finite values", dict(bar_ticks="0 1")),
        (ValueError, "legend is 'auto', one of", dict(legend="top")),
        (TypeError, "colors is a dict", dict(colors=["red"])),
        (ValueError, "colors['loads'] is a colour", dict(colors={"loads": "bad"})),
        (TypeError, "set_colors is colours in turn", dict(set_colors="red")),
        (ValueError, "set_colors holds at least one", dict(set_colors=[])),
        (ValueError, "ghost_opacity is in [0, 1]", dict(ghost_opacity=1.5)),
        (ValueError, "edge_width is a positive number", dict(edge_width=-1)),
        (TypeError, "names is a dict", dict(names={"von_mises": 3})),
        (TypeError, "latex is True or False", dict(latex="yes")),
        (ValueError, "texsystem is one of", dict(texsystem="tex")),
        (TypeError, "preamble is a text", dict(preamble=None)),
    ]
    for error, text, fields in refusals:
        with pytest.raises(error, match=re.escape(text)):
            Style(**fields)
    with pytest.raises(TypeError, match="style is a view.Style"):
        _look(planar_result(), {"style": {"font_size": 9}})


def test_the_camera_option_is_checked_against_the_scene():
    """A named view, a turned view or an exact camera; a 2D scene takes "xy" and zoom only."""
    beam, plate = beam_modes(), planar_result()
    assert _camera(beam, None).view == "iso" and _camera(plate, None).view == "xy"
    assert _camera(beam, "xz").view == "xz" and _camera(plate, {"zoom": np.float64(2)}).zoom == 2.0
    turned = _camera(beam, {"view": "yz", "azimuth": 30, "elevation": -10, "roll": 5, "zoom": 1.5})
    assert (turned.view, turned.azimuth, turned.elevation, turned.roll, turned.zoom) == ("yz", 30.0, -10.0, 5.0, 1.5)
    exact = _camera(beam, {"position": (10, 0, 0), "focal_point": [0, 0, 0], "parallel": True})
    assert (exact.position, exact.focal_point, exact.up, exact.parallel) == ((10.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                                                             (0.0, 0.0, 1.0), True)
    refusals = [
        (ValueError, "a 2D scene is seen in the xy plane", plate, "xz"),
        (ValueError, "a 2D scene is seen in the xy plane", plate, {"azimuth": 10}),
        (ValueError, "a 2D scene is seen in the xy plane", plate, {"position": (0, 0, 1), "focal_point": (0, 0, 0)}),
        (ValueError, "camera['view'] is one of", beam, "top"),
        (ValueError, "got the keys ['azimuth', 'position']", beam, {"azimuth": 1, "position": (1, 1, 1)}),
        (ValueError, "position and focal_point required", beam, {"position": (1, 1, 1)}),
        (ValueError, "got the keys ['distance']", beam, {"distance": 3}),
        (ValueError, "camera['zoom'] is a positive number", beam, {"zoom": 0}),
        (ValueError, "camera['azimuth'] is a finite number", beam, {"azimuth": float("inf")}),
        (ValueError, "camera['position'] is 3 finite numbers", beam, {"position": (1, 2), "focal_point": (0, 0, 0)}),
        (ValueError, "the same point", beam, {"position": (1, 1, 1), "focal_point": (1, 1, 1)}),
        (ValueError, "is along the direction of view", beam, {"position": (0, 0, 5), "focal_point": (0, 0, 0)}),
        (TypeError, "camera['parallel'] is True or False", beam, {"position": (5, 0, 0), "focal_point": (0, 0, 0),
                                                                  "parallel": 1}),
        (TypeError, "camera is a view", beam, 3),
    ]
    for error, text, scene, camera in refusals:
        with pytest.raises(error, match=re.escape(text)):
            _look(scene, {"camera": camera})


def test_the_staging_follows_the_style():
    """The title of the colour bar takes the name given; its numbers are a count spread over the range or the values
    within it; the legend takes the colours of the style; the categories take their colour map sampled evenly."""
    scene = planar_result()
    vm = scene.fields["von_mises"].values
    low, high = vm.min(), vm.max()
    view = view_of(scene, field="von_mises", style=Style(names={"von_mises": "von Mises"}))
    assert view.bar_title() == "von Mises [MPa]" and np.allclose(view.bar_ticks(0), np.linspace(low, high, 5))
    assert view_of(scene, field="stress", component="xy", style=Style(names={"von_mises": "x"})).bar_title() == \
        "stress xy [MPa]"
    chosen = view_of(scene, field="von_mises", style=Style(bar_ticks=(-1.0, low, 1.0, 2.0, 99.0))).bar_ticks(0)
    assert np.allclose(chosen, [low, 1.0, 2.0])
    assert view_of(scene, field="von_mises", style=Style(bar_ticks=0)).bar_ticks(0).size == 0
    style = Style(colors={"fixed": "green", "slave": "#123456"}, set_colors={"TOP": "purple"})
    entries = view_of(planar_model(), sets=True, style=style, arrows=["loads", "imposed"]).legend(0)
    assert [(color, mark) for _, color, mark in entries] == [
        (SET_COLORS[0], "point"), ("#800080", "point"), (SET_COLORS[2], "patch"), ("#008000", "cone"),
        ("#123456", "point"), (ANNOTATION_COLORS["master"], "line"), (ANNOTATION_COLORS["loads"], "arrow"),
        (ANNOTATION_COLORS["imposed"], "arrow")]
    from matplotlib import colormaps

    status = view_of(scene, field="contact_status")
    assert status.category_colors() == hexes(255 * colormaps["tab10"](np.linspace(0, 1, 2)))
    assert view_of(planar_model(), field="part", cmap="viridis").category_colors() == ["#440154", "#fde725"]
    with pytest.raises(ValueError, match="no colour map 'nomap'"):
        view_of(planar_model(), field="part", cmap="nomap").category_colors()


def test_the_edges_of_a_2d_mesh_are_its_sides_once():
    """A quad8 side is two segments through its mid-side node, a shared side is drawn once, no diagonal; a tri6 and a
    line2 next to it bring their sides."""
    scene = planar_model()
    segments = view_of(scene).segments()
    lengths = np.linalg.norm(np.diff(scene.nodes[segments], axis=1)[:, 0], axis=1)
    assert segments.shape == (2 * (4 * 3 + 2 * 5), 2) and np.allclose(lengths, 0.5)
    assert len({tuple(pair) for pair in segments}) == len(segments)
    nodes = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5], [2, 0]], float)
    mixed = Scene(nodes, {"tri6": [[0, 1, 2, 3, 4, 5]], "line2": [[1, 6]], "mass": [[6]]}, meta={"dimension": 2})
    assert {tuple(pair) for pair in view_of(mixed).segments()} == {(0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (0, 5),
                                                                   (1, 6)}
    assert not view_of(mixed).solid() and view_of(beam_modes()).solid()


def test_the_primitives_of_the_annotations_and_the_contacts():
    """The supports a cone per blocked translation, the tip on the node; the slave nodes as points; the rigid plane a
    line in 2D and a square in 3D; the master facets as segments; the node sets as points; then the arrows: the loads
    ending on their nodes, the largest 2.5 reference lengths, the imposed displacements from their nodes."""
    scene = planar_model()
    view = view_of(scene, sets=True, arrows=["loads", "imposed"])
    items = {item.name: item for item in view.primitives(0)}
    assert list(items) == ["node set LEFT", "node set TOP", "fixed", "contact 0 slave", "contact 0 master",
                           "arrows loads", "arrows imposed"]
    fixed, loads, imposed = items["fixed"], items["arrows loads"], items["arrows imposed"]
    assert isinstance(fixed, _Glyphs) and (fixed.shape, fixed.anchor, len(fixed.points)) == ("cone", "tip", 6)
    assert np.allclose(fixed.lengths, 0.6 * view.length())
    x = scene.nodes
    top = np.flatnonzero(np.isclose(x[:, 1], 2.0))
    assert (loads.shape, loads.anchor, imposed.anchor) == ("arrow", "tip", "tail")
    assert np.allclose(loads.points, x[top]) and np.allclose(loads.lengths.max(), 2.5 * view.length())
    load = scene.fields["loads"].values[top]
    assert np.allclose(loads.lengths / loads.lengths.max(), np.abs(load[:, 1]) / np.abs(load[:, 1]).max())
    assert isinstance(items["contact 0 slave"], _Points) and len(items["contact 0 slave"].points) == 9
    plane = items["contact 0 master"]
    assert isinstance(plane, _Lines) and len(plane.points) == 2 and np.allclose(plane.points[:, 1], -0.05)
    assert isinstance(items["node set TOP"], _Points) and len(items["node set TOP"].points) == top.size
    # a 3D rigid plane is a square through its point, normal to its normal; master facets are their outlines
    beam = beam_modes()
    solid = Scene(beam.nodes, beam.cells, meta={"dimension": 3, "contacts": [
        {"slave": [0, 1], "master": {"kind": "plane", "point": [0, 0, -0.1], "normal": [0, 0, 1]}},
        {"slave": [2], "master": {"kind": "surface", "facets": {"quad4": [[0, 1, 2, 3]], "tri3": []}}}]})
    items = {item.name: item for item in view_of(solid, annotate=True).primitives(0)}
    square = items["contact 0 master"]
    assert isinstance(square, _Patch) and square.points.shape == (4, 3) and np.allclose(square.points[:, 2], -0.1)
    facets = items["contact 1 master"]
    assert isinstance(facets, _Lines) and {tuple(sorted(pair)) for pair in facets.segments} == {
        (0, 1), (1, 2), (2, 3), (0, 3)}
    assert [mark for text, _, mark in view_of(solid, annotate=True).entries if "master" in text or "plane" in text] \
        == ["patch", "line"]
    # a flat 3D model and a plane normal to y: a line, and its mark says so
    flat = Scene(scene.nodes, scene.cells, meta={"dimension": 3, "contacts": [
        {"slave": [0], "master": {"kind": "plane", "point": [0, -0.05, 0], "normal": [0, 1, 0]}}]})
    view = view_of(flat, annotate=True)
    assert isinstance(view.primitives(0)[-1], _Lines) and view.entries[-1][2] == "line"


def test_the_masks_of_a_selection():
    """A cell set brings its cells and their nodes; a node set its nodes only; a part path its cells and those of
    the parts under it; a category of a categorical field its items; the union of several; the primitives, the
    segments and the numbers keep to the masks."""
    mesh = rectangle(4, 2, lx=4.0, ly=2.0).with_degree(2)
    x = mesh.nodes
    column = np.floor(x[mesh.cells["quad8"]][:, :, 0].mean(axis=1)).astype(np.int8)       # 0 to 3
    scene = Scene(x, mesh.cells, fields={
        "part": Field(np.minimum(column, 2), "cell", True, categories=("disc/zone", "disc/rest", "plane")),
        "material": Field((column > 1).astype(np.int8), "cell", True, categories=("Steel", "Rubber")),
        "loads": Field(np.where(np.isclose(x[:, 1], 2.0)[:, None], [0.0, -1.0], 0.0), static=True)},
        sets={"node": {"TOP": np.flatnonzero(np.isclose(x[:, 1], 2.0))}, "cell": {"FIRST": [0, 1]}},
        meta={"dimension": 2})
    cells_of = {name: np.flatnonzero(_select(scene, items)[0]) for name, items in {
        "set": [("cell", "FIRST")], "part": [("part", "disc/zone")], "assembly": [("part", "disc")],
        "material": [("material", "Rubber")], "union": [("cell", "FIRST"), ("part", "plane")]}.items()}
    zone = np.flatnonzero(column == 0)
    assert np.array_equal(cells_of["set"], [0, 1]) and np.array_equal(cells_of["part"], zone)
    assert np.array_equal(cells_of["assembly"], np.flatnonzero(column <= 1))
    assert np.array_equal(cells_of["material"], np.flatnonzero(column > 1))
    assert np.array_equal(cells_of["union"], np.union1d([0, 1], np.flatnonzero(column >= 2)))
    cells, nodes = _select(scene, [("part", "disc/zone")])
    assert np.array_equal(np.flatnonzero(nodes), np.unique(mesh.cells["quad8"][zone]))
    cells, nodes = _select(scene, [("node", "TOP")])
    assert not cells.any() and np.array_equal(np.flatnonzero(nodes), scene.sets["node"]["TOP"])
    assert all(mask.all() for mask in _select(scene, ()))
    for items, text in (([("cell", "NONE")], "no element set 'NONE'"), ([("loads", "x")], "'loads' is not a static "
                        "categorical field"), ([("part", "disc/z")], "no part 'disc/z'; close names: 'disc/zone'"),
                        ([("material", "Wood")], "no category 'Wood'")):
        with pytest.raises(ValueError, match=re.escape(text)):
            _look(scene, {"on": items})                     # the option on= checks the items (_look._on)
    look = _look(scene, {"arrows": "loads", "labels": "cells", "on": ("part", "disc/zone")})
    view = _View(scene, look)
    shown = view.nodes_shown
    arrows = next(item for item in view.primitives(0) if item.name == "arrows loads")
    assert len(arrows.points) == np.count_nonzero(shown[scene.sets["node"]["TOP"]]) == 3
    assert np.all(shown[view.segments()]) and len(view.segments()) == 2 * 4 * len(zone) - 2 * (len(zone) - 1)
    assert view.labels(scene.nodes)[1] == [str(i) for i in zone]


# ------------------------------------------------------------------------------------------- rendering
@pytest.mark.render
def test_the_title_the_bar_and_the_background_follow_the_style(plotters):
    """The title in the font, size and colour of the style; the colour bar at the bottom, its format and its numbers
    given; the background; a transparent background gives an alpha channel of 0 where nothing is drawn. Without a
    size, the title stays the corner annotation that scales with the image, the bar on the right."""
    pv = plotters
    paper = Style(font="serif", font_size=14, text_color="navy", background="lightyellow", bar="bottom",
                  bar_format="%.1f", bar_ticks=(1.0, 2.0, 3.0), names={"von_mises": "von Mises"})
    plotter, _, _ = drawn(planar_result(), step=2, size=(480, 360), field="von_mises", style=paper)
    try:
        title = plotter.actors["title"]
        assert isinstance(title, pv.Text) and title.input.startswith("a planar result")
        assert title.prop.GetFontFile() == paper.font_file and title.prop.GetFontSize() == 14
        assert title.prop.color.hex_rgb == "#000080" and plotter.renderer.background_color.hex_rgb == "#ffffe0"
        bar = plotter.scalar_bars["von Mises [MPa]"]
        assert (bar.GetOrientation(), bar.GetLabelFormat(), bar.GetUseCustomLabels()) == (0, "%.1f", True)
        labels = bar.GetCustomLabels()
        assert [labels.GetValue(i) for i in range(labels.GetNumberOfTuples())] == [1.0, 2.0, 3.0]
        assert bar.GetTitleTextProperty().GetFontFile() == paper.font_file
        assert bar.GetLabelTextProperty().GetFontSize() == 14 and bar.GetPosition()[1] < 0.1
    finally:
        plotter.close()
    plotter, _, _ = drawn(planar_result(), size=(480, 360), field="von_mises", style=Style(bar="left"))
    try:
        assert isinstance(plotter.actors["title"], pv.CornerAnnotation)
        bar = plotter.scalar_bars["von_mises [MPa]"]
        assert (bar.GetOrientation(), bar.GetNumberOfLabels(), bar.GetUseCustomLabels()) == (1, 5, False)
        assert bar.GetPosition()[0] < 0.1
    finally:
        plotter.close()
    plotter, _, _ = drawn(planar_result(), size=(160, 120), style=Style(background=None, bar=None))
    try:
        assert not list(plotter.scalar_bars.keys())
        image = plotter.screenshot(return_img=True)
        assert image.shape == (120, 160, 4) and image[0, -1, 3] == 0 and image[60, 80, 3] == 255
    finally:
        plotter.close()


@pytest.mark.render
def test_annotations_sets_edges_and_nan_take_the_colours_of_the_style(plotters):
    """The colours of the annotations and of the sets, the colour and width of the edges, the colour of the mesh,
    of NaN, of the faded mesh under the cell sets, and of the categories (those of the staging)."""
    pv = plotters
    style = Style(colors={"fixed": "green", "loads": "#00ffff", "slave": "orange"}, set_colors={"TOP": "purple"},
                  edge_color="red", edge_width=3, mesh_color="0.9", nan_color="black", ghost_color="blue",
                  ghost_opacity=0.5)
    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        view = view_of(planar_model(), sets=True, field="part", style=style, arrows=["loads", "imposed"])
        drawn = _Actors(view, plotter, 0, size=(300, 200))
        color = {name: plotter.actors[name].prop.color.hex_rgb for name in (
            "fixed", "arrows loads", "arrows imposed", "contact 0 slave", "contact 0 master", "node set TOP",
            "node set LEFT", "cell set RIGHT", "edges")}
        assert color == {"fixed": "#008000", "arrows loads": "#00ffff", "arrows imposed": ANNOTATION_COLORS["imposed"],
                         "contact 0 slave": "#ffa500", "contact 0 master": ANNOTATION_COLORS["master"],
                         "node set TOP": "#800080", "node set LEFT": SET_COLORS[0], "cell set RIGHT": SET_COLORS[2],
                         "edges": "#ff0000"}
        assert plotter.actors["edges"].prop.line_width == 3
        table = drawn.actor.mapper.lookup_table.values
        assert hexes(table) == view.category_colors()
    finally:
        plotter.close()
    for options, mesh in (({"field": "contact_pressure"}, ("#e6e6e6", 1.0)), ({"field": None, "sets": "RIGHT"},
                                                                             ("#0000ff", 0.5))):
        scene = planar_result() if "contact_pressure" in options.values() else planar_model()
        plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
        try:
            drawn = _Actors(view_of(scene, style=style, **options), plotter, 0, size=(300, 200))
            prop = plotter.actors["mesh"].prop
            assert (prop.color.hex_rgb, prop.opacity) == mesh
            if options["field"]:
                assert drawn.actor.mapper.lookup_table.nan_color.hex_rgb == "#000000"
        finally:
            plotter.close()


@pytest.mark.render
def test_the_legend_goes_in_its_corner(plotters):
    """Under the title at the upper left (the default); at the top on the right, right-aligned; from the bottom for
    the lower corners; none with ``legend=None``."""
    width, height = 400, 300
    places = {}
    for corner in ("upper left", "upper right", "lower left", "lower right", None):
        plotter, _, _ = drawn(planar_model(), size=(width, height), sets=True, arrows=["loads", "imposed"],
                                  style=Style(legend=corner))
        try:
            legend = sorted((name for name in plotter.actors if name.startswith("legend ")), key=lambda k: int(k[7:]))
            places[corner] = [(plotter.actors[name].GetPosition(), plotter.actors[name].prop.GetJustification())
                              for name in legend]
        finally:
            plotter.close()
    assert places[None] == [] and all(len(places[c]) == 8 for c in places if c)
    line = 2 * max(8, round(height / 64))
    for corner, entries in places.items():
        if corner is None:
            continue
        (x0, y0), justification = entries[0]
        (x1, y1), _ = entries[-1]
        right = corner.endswith("right")
        assert justification == (2 if right else 0) and (x0 > width / 2) == right
        assert y0 > y1 and (y0 > height / 2) == corner.startswith("upper")
        if corner.startswith("lower"):
            assert y1 == pytest.approx(0.6 * line)
    assert places["upper right"][0][0][1] > places["upper left"][0][0][1]          # no title to go under
    # a legend at the edge of a horizontal colour bar clears it
    for bar, corner in (("bottom", "lower left"), ("top", "upper right")):
        plotter, _, _ = drawn(planar_model(), size=(width, height), field="part",
                                  style=Style(bar=bar, legend=corner))
        try:
            ys = [actor.GetPosition()[1] for name, actor in plotter.actors.items() if name.startswith("legend ")]
            low = plotter.scalar_bars["part"].GetPosition()[1] * height
        finally:
            plotter.close()
        if bar == "bottom":
            assert min(ys) >= 0.15 * height > low
        else:
            assert max(ys) + line <= 0.75 * height < low


@pytest.mark.render
def test_the_html_legend_follows_the_style(monkeypatch, plotters):
    """The caption of the html page in the font family, size and colour of the style; the legend under the view for
    a lower corner, aligned on the right for a right one, none without legend; no colour bar without bar."""
    pytest.importorskip("IPython")
    pytest.importorskip("trame_pyvista")
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    style = Style(font="serif", font_size=9, text_color="navy", background="lightyellow", legend="lower right")
    dj.view.show(planar_model(), backend="html", size=(320, 240), style=style)
    page = shown.pop().data
    above, rest = page.split("<iframe", 1)
    below = rest.split("</iframe>", 1)[1]
    assert "font-family:serif;font-size:9pt" in above                       # a generic family as CSS names it
    assert "color:#000080;background:#ffffe0;" in above and "a planar model" in above and "steel" in above
    assert "supports (5 nodes)" not in above and "supports (5 nodes)" in below and "text-align:right" in below
    dj.view.show(planar_model(), backend="html", size=(320, 240), style=Style(font=style.font_file))
    assert "font-family:&#x27;DejaVu Serif&#x27;, sans-serif;font-size:13px" in shown.pop().data   # from its file
    dj.view.show(planar_model(), backend="html", size=(320, 240), style=Style(legend=None, bar=None))
    page = shown.pop().data
    assert "a planar model" in page and "supports" not in page.split("<iframe", 1)[0] and "steel" not in \
        page.split("<iframe", 1)[0] and "font-family:sans-serif;font-size:13px" in page
    dj.view.show(planar_result(), backend="html", size=(320, 240), field="von_mises", style=Style(bar=None))
    assert "vtkScalarBarActor" not in _vtkjs_index(shown.pop().data)
    dj.view.show(planar_result(), backend="html", size=(320, 240), field="von_mises")
    assert "vtkScalarBarActor" in _vtkjs_index(shown.pop().data)


def _vtkjs_index(page: str) -> str:
    """The index of the vtk.js scene embedded in an html page of ``show``."""
    import base64
    import html
    import io
    import zipfile

    inner = html.unescape(page.split('srcdoc="', 1)[1].split('" style=', 1)[0])
    encoded = re.search(r'const base64Str = "([A-Za-z0-9+/=]+)"', inner).group(1)
    return zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))).read("index.json").decode()


@pytest.mark.render
def test_the_camera(plotters):
    """``"xz"`` looks along +y with z up; azimuth turns about the view-up, elevation lifts the camera; zoom=2 halves
    the parallel scale of a 2D scene and the view angle of a 3D one; an exact camera is that camera; a film frames its
    steps, then applies the camera."""
    beam = beam_modes()

    def camera_of(scene, **options):
        plotter, _, _ = drawn(scene, size=(200, 150), **options)
        try:
            c = plotter.camera
            return {"direction": np.array(c.direction), "up": np.array(c.up), "position": np.array(c.position),
                    "focal": np.array(c.focal_point), "scale": c.parallel_scale, "angle": c.view_angle,
                    "parallel": bool(c.parallel_projection)}
        finally:
            plotter.close()

    xz = camera_of(beam, camera="xz")
    assert np.allclose(xz["direction"], [0, 1, 0]) and np.allclose(xz["up"], [0, 0, 1])
    turned = camera_of(beam, camera={"azimuth": 90})
    iso = camera_of(beam)
    assert np.allclose(-turned["direction"], np.array([-1, 1, 1]) / np.sqrt(3), atol=1e-12)
    assert not np.allclose(turned["focal"], iso["focal"])      # each view framed on its own (test_view_layout.py)
    lifted = camera_of(beam, camera={"view": "xz", "elevation": 30})
    assert np.allclose(lifted["direction"], [0, np.cos(np.pi / 6), -np.sin(np.pi / 6)], atol=1e-12)
    assert camera_of(beam, camera={"zoom": 2})["angle"] == pytest.approx(iso["angle"] / 2)
    plate = planar_result()
    assert camera_of(plate, camera={"zoom": 2})["scale"] == pytest.approx(camera_of(plate)["scale"] / 2)
    exact = camera_of(beam, camera={"position": (1.5, -8, 0.25), "focal_point": (1.5, 0.25, 0.25), "up": (0, 0, 1),
                                    "parallel": True})
    assert np.allclose(exact["position"], [1.5, -8, 0.25]) and np.allclose(exact["focal"], [1.5, 0.25, 0.25])
    assert np.allclose(exact["up"], [0, 0, 1]) and exact["parallel"]
    assert not camera_of(beam)["parallel"] and camera_of(plate)["parallel"]


@pytest.mark.render
def test_every_public_function_closes_its_own_plotters(tmp_path, monkeypatch, plotters):
    """show (static, html, sliders), shot and film leave no plotter open (the fixture); ``view.plotter``, which left
    one open, is no more (task E14). A film refuses a transparent background, a JPEG too."""
    assert not hasattr(dj.view, "plotter") and "plotter" not in dj.view.__all__
    pytest.importorskip("IPython")
    monkeypatch.setattr("IPython.display.display", lambda shown: None)
    style = Style(font="monospace", font_size=10, bar="top", legend="lower left")
    dj.view.show(planar_model(), size=(200, 150), style=style)
    dj.view.shot(planar_result(), tmp_path / "x.png", size=(200, 150), style=style, field="von_mises")
    dj.view.film(beam_modes(), tmp_path / "x.gif", mode=1, images=3, size=(160, 120), style=style,
                 camera={"azimuth": 20})
    pytest.importorskip("trame_pyvista")
    dj.view.show(planar_model(), backend="html", size=(200, 150), style=style)
    pytest.importorskip("ipywidgets")
    dj.view.show(beam_modes(), sliders=True, size=(160, 120), style=style, camera={"elevation": 10})
    transparent = Style(background=None)
    with pytest.raises(ValueError, match="a GIF has no transparency"):
        dj.view.film(planar_result(), tmp_path / "y.gif", style=transparent)
    with pytest.raises(ValueError, match="a JPEG has no transparency"):
        dj.view.shot(planar_result(), tmp_path / "y.jpg", style=transparent)
    from PIL import Image

    path = dj.view.shot(planar_result(), tmp_path / "t.png", size=(160, 120), style=transparent)
    with Image.open(path) as image:
        assert image.mode == "RGBA" and image.getpixel((0, 0))[3] == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.png", "x.gif", "x.png"]
    cube = box(1, 1, 1)
    assert dj.view.shot(Scene(cube.nodes, cube.cells, meta={"dimension": 3}), tmp_path / "c.png", size=(64, 64),
                        camera={"view": "yz", "roll": 90}).is_file()
    masses = Scene(np.eye(3)[:, :2], {"mass": [[0], [1], [2]]}, meta={"dimension": 2})     # no edge to draw
    assert dj.view.shot(masses, tmp_path / "m.png", size=(64, 64), edges=True).is_file()
