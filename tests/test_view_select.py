"""The drawing restricted to a selection and the vector fields drawn as arrows (step 1 of the plan
``docs/plans/2026-11-21-viewer-style-vector.md``; decision ``docs/decisions/2026-11-21-viewer-selection-arrows.md``):
the options ``on``, ``outside`` and ``arrows``.

Without rendering: ``on`` found among the part paths (an assembly by its prefix), the cell sets and the node sets, the
explicit forms and the union, and its refusals (a name in two places, an unknown name, an empty selection, a cell
field on nodes alone); the colour range, the numbers, the annotations, the legend and the reference length of the
selection; a node set as its nodes and the sides between them; the arrows of a field (on the nodes where it is not
zero, the tip on the node for a force, the length in proportion to the norm, the largest 2.5 reference lengths over the
steps, a given scale, the largest value in the legend), turned by the phase of a mode, the loads among them; the
contact forces of a disc pressed on a rigid line, from ``static_analysis``. The tests marked ``render``
draw in this process under the probe of ``conftest.py`` and read the actors back: the cells drawn and the pale grey
of the rest (or none), the framing of the selection, the dots and segments of a node set in 2D and 3D, the arrows in a
plotter, a film and the html page, and no plotter left open.
"""
import re

import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from disc import disc
from dyna_jax.analysis import static_analysis
from dyna_jax.exchange import Field, Scene
from dyna_jax.view._look import ANNOTATION_COLORS, ARROW_COLORS, Style, _Arrows, _look
from dyna_jax.view._staging import GLYPH_FRACTION, LEVELS, _Glyphs, _View
from test_render import beam_modes, drawn, planar_model
from test_view_layout import on_screen


def view_of(scene, **options):
    return _View(scene, _look(scene, options))


def zones(k=3):
    """A quad8 rectangle 4 x 2 (two rows of four columns) at k load cases: the parts ``disc/zone`` (column 0),
    ``disc/rest`` (column 1) and ``plane`` (columns 2 and 3), two materials; the cell sets ``NEAR`` (column 0),
    ``BOTH`` and ``plane``, the node sets ``TOP`` and ``BOTH``, an empty cell set; a displacement, a contact force on
    the bottom nodes from x = 1 (a round-off value at x = 0.5), von Mises on the nodes and an energy on the cells
    that grow with the case, a gap on the nodes of NEAR only (NaN elsewhere); loads on the top nodes, the left side
    blocked along x."""
    mesh = rectangle(4, 2, lx=4.0, ly=2.0).with_degree(2)
    x, n = mesh.nodes, mesh.n_nodes
    quads = mesh.cells["quad8"]
    column = np.floor(x[quads][:, :, 0].mean(axis=1)).astype(np.int8)
    amplitude = np.linspace(0.5, 1.0, k)
    bottom, top = np.isclose(x[:, 1], 0.0), np.flatnonzero(np.isclose(x[:, 1], 2.0))
    u = amplitude[:, None, None] * np.stack([0.01 * x[:, 1], -0.02 * x[:, 0]], axis=1)
    force = np.zeros((k, n, 2))
    touching = bottom & (x[:, 0] >= 1.0)
    force[:, touching, 1] = amplitude[:, None] * (1.0 + x[touching, 0])
    force[:, bottom & np.isclose(x[:, 0], 0.5), 1] = 1e-15                  # round-off: no arrow
    near = np.unique(quads[column == 0])
    gap = np.full((k, n), np.nan)
    gap[:, near] = amplitude[:, None] * x[near, 0]
    loads, fixed = np.zeros((n, 2)), np.zeros((n, 2), np.int8)
    loads[top, 1] = -1.0 - x[top, 0]
    fixed[np.isclose(x[:, 0], 0.0), 0] = 1
    fields = {"displacement": Field(u, unit="mm"), "contact_force": Field(force, unit="N"),
              "von_mises": Field(amplitude[:, None] * (x[:, 0] + 10.0 * x[:, 1]), unit="MPa"),
              "energy": Field(amplitude[:, None] * (column + 1.0)[None], "cell"), "gap": Field(gap),
              "loads": Field(loads, static=True), "fixed": Field(fixed, static=True),
              "part": Field(np.minimum(column, 2), "cell", True, categories=("disc/zone", "disc/rest", "plane")),
              "material": Field((column > 1).astype(np.int8), "cell", True, categories=("Steel", "Rubber"))}
    sets = {"node": {"TOP": top, "BOTH": [0, 1]},
            "cell": {"NEAR": np.flatnonzero(column == 0), "BOTH": [0], "plane": [7], "EMPTY": []}}
    meta = {"dimension": 2, "title": "zones", "steps": {"kind": "case", "label": "delta", "unit": "mm",
                                                        "data": [{"delta": -a} for a in amplitude]}}
    return Scene(x, mesh.cells, steps=np.arange(k, dtype=float), fields=fields, sets=sets, meta=meta)


def column_of(scene):
    x = scene.nodes
    return np.floor(x[scene.cells["quad8"]][:, :, 0].mean(axis=1)).astype(int)


# ------------------------------------------------------------------------------------------- the selection
def test_on_finds_parts_sets_and_categories_and_refuses_what_is_not_one():
    """A name is a part path (exact, or a prefix up to "/": an assembly), a cell set or a node set; the explicit forms
    and a list (the union); a name found in two places, an unknown name, an empty list or selection, a tuple of two
    names, a cell field on nodes alone and an unknown ``outside`` are refused, each naming what to give."""
    scene = zones()
    column = column_of(scene)
    assert _look(scene, {"on": "NEAR"}).on == (("cell", "NEAR"),)
    assert _look(scene, {"on": "TOP"}).on == (("node", "TOP"),)
    assert _look(scene, {"on": "disc/zone"}).on == (("part", "disc/zone"),)
    assert _look(scene, {"on": ["disc", ("node", "BOTH"), "disc"]}).on == (("part", "disc"), ("node", "BOTH"))
    assert _look(scene, {"on": ("material", "Rubber")}).on == (("material", "Rubber"),)
    assert _look(scene, {}).on == () and _look(scene, {}).outside == "ghost"
    cells_of = {name: np.flatnonzero(view_of(scene, on=on).cells_shown) for name, on in {
        "assembly": "disc", "part": "disc/rest", "rubber": ("material", "Rubber"),
        "union": ["NEAR", ("cell", "plane")]}.items()}
    assert np.array_equal(cells_of["assembly"], np.flatnonzero(column <= 1))
    assert np.array_equal(cells_of["part"], np.flatnonzero(column == 1))
    assert np.array_equal(cells_of["rubber"], np.flatnonzero(column >= 2))
    assert np.array_equal(cells_of["union"], np.union1d(np.flatnonzero(column == 0), [7]))
    refusals = [
        (ValueError, "'BOTH' names an element set and a node set that do not give the same items; give ('cell', "
                     "'BOTH') or ('node', 'BOTH')", "BOTH"),
        (ValueError, "'plane' names a part and an element set that do not give the same items; give ('part', "
                     "'plane') or ('cell', 'plane')", "plane"),
        (ValueError, "no part, element set or node set 'disc/z'; close names: 'disc/zone'", "disc/z"),
        (ValueError, "on=[] selects nothing", []),
        (ValueError, "'NEAR' is not a static categorical field of the scene; it cannot select", ("NEAR", "TOP")),
        (ValueError, "no category 'Wood' in 'material'", ("material", "Wood")),
        (ValueError, "no node set 'NEAR'", ("node", "NEAR")),
        (TypeError, "on is a name, (kind, name)", 3),
        (TypeError, "on is a name, (kind, name)", [("cell",)]),
    ]
    for error, text, on in refusals:
        with pytest.raises(error, match=re.escape(text)):
            _look(scene, {"on": on})
    with pytest.raises(ValueError, match=re.escape("selects nothing (empty sets)")):
        view_of(scene, on="EMPTY")
    for on in ("TOP", [("cell", "EMPTY"), "TOP"]):                                  # no cell to colour
        with pytest.raises(ValueError, match=re.escape("selects nodes only: the cell field 'energy' has nothing")):
            _look(scene, {"on": on, "field": "energy"})
    with pytest.raises(ValueError, match=re.escape("outside is one of ('ghost', 'hidden')")):
        _look(scene, {"on": "NEAR", "outside": "faded"})
    # on nodes alone, a model shows no cell field by default (its parts), a result its displacement
    assert _look(planar_model(), {"on": "TOP"}).field is None and _look(planar_model(), {}).field == "part"
    assert _look(scene, {"on": "TOP"}).field == "displacement"


def test_the_colour_range_numbers_annotations_and_legend_keep_to_the_selection():
    """``clim`` over the items shown and every step; the numbers of the nodes and cells shown; the supports and the
    loads (``arrows=``) on the nodes shown, in the legend with the sets; the reference length of the glyphs from the
    diagonal of the selection; the framing on the selection and its glyphs."""
    scene = zones()
    near = scene.sets["cell"]["NEAR"]
    nodes = np.unique(scene.cells["quad8"][near])
    vm, energy = scene.fields["von_mises"].values, scene.fields["energy"].values
    assert view_of(scene, field="von_mises", on="NEAR").clim(1) == (vm[:, nodes].min(), vm[:, nodes].max())
    assert view_of(scene, field="von_mises").clim(1) == (vm.min(), vm.max())
    assert view_of(scene, field="energy", on="NEAR").clim(0) == (energy[:, near].min(), energy[:, near].max())
    assert view_of(scene, field="von_mises", on="NEAR", clim=(0, 1)).clim(0) == (0.0, 1.0)
    beam = beam_modes()                                    # a field that oscillates: its amplitude, per mode
    mid = np.unique(np.concatenate([conn for conn in beam.cells.values()])[beam.sets["cell"]["MID"]])
    reactions = np.linalg.norm(beam.fields["reactions"].values[1], axis=1)
    assert view_of(beam, field="reactions", on="MID").clim(1) == pytest.approx((0.0, reactions[mid].max()))
    assert reactions[mid].max() < reactions.max()
    view = view_of(scene, on="NEAR", sets=True, annotate=True, arrows="loads", labels="nodes")
    assert view.labels(scene.nodes)[1] == [str(i) for i in nodes]
    assert view_of(scene, on="NEAR", labels="cells").labels(scene.nodes)[1] == [str(i) for i in near]
    items = {item.name: item for item in view.primitives(0)}
    x = scene.nodes
    loaded = nodes[np.isclose(x[nodes, 1], 2.0)]                                     # 3 nodes, deformed
    assert np.allclose(items["arrows loads"].points, view.points(0)[loaded])
    assert len(items["fixed"].points) == np.count_nonzero(np.isclose(x[nodes, 0], 0.0)) == 5
    assert [text for text, _, _ in view.legend(0)] == [
        "nodes TOP (3)", "nodes BOTH (2)", "cells NEAR (2)", "cells BOTH (1)", "cells plane (0)", "cells EMPTY (0)",
        "supports (5 nodes)", "loads, largest 2"]
    assert view.length() == pytest.approx(GLYPH_FRACTION * np.sqrt(5.0))         # the column 0: 1 x 2
    assert view_of(scene).length() == pytest.approx(GLYPH_FRACTION * np.sqrt(20.0))
    # the framing: the selection deformed, with the bases of the cones on the left and the tails of the loads above
    low = view.bounds_of([(0, 1.0, 0.0)])
    tails = items["arrows loads"].points[:, 1] + items["arrows loads"].lengths
    assert low[0] == pytest.approx(-0.6 * view.length()) and low[3] == pytest.approx(tails.max())
    assert low[1] == pytest.approx(view.points(0)[nodes, 0].max())
    whole = view_of(scene)                                                     # without on: the model, no glyph
    assert whole.bounds_of([(0, 1.0, 0.0)])[:2] == pytest.approx((0.0, whole.points(0)[:, 0].max()))


def test_a_node_set_is_drawn_as_its_nodes_and_the_sides_between_them():
    """``on`` a node set: no cell, its nodes alone (``lone``), the sides between two of them as segments; with cells
    selected too, the nodes of those cells are not alone."""
    scene = zones()
    top = scene.sets["node"]["TOP"]
    view = view_of(scene, field="von_mises", on="TOP")
    assert not view.cells_shown.any() and np.array_equal(np.flatnonzero(view.lone), top)
    segments = view.segments()
    assert len(segments) == 8 and np.all(np.isin(segments, top))
    assert np.allclose(np.linalg.norm(np.diff(scene.nodes[segments], axis=1)[:, 0], axis=1), 0.5)
    mixed = view_of(scene, on=["NEAR", "TOP"])
    lone = np.flatnonzero(mixed.lone)
    assert np.array_equal(lone, top[scene.nodes[top, 0] > 1.0]) and len(mixed.segments()) == 14 + 5
    assert not view_of(scene).lone.any() and not view_of(scene, on="NEAR").lone.any()
    # a node field with no value outside the selection is drawn as a surface on it, as dots on the whole model
    assert not view_of(scene, field="gap", on="NEAR").sparse and view_of(scene, field="gap").sparse


# --------------------------------------------------------------------------------------------- the arrows
def test_the_arrows_option_is_checked():
    """A name, a list, ``{field, scale, color, anchor}``; the colour of `Style.colors`, else `ARROW_COLORS` in turn;
    the forces end on their node, the other fields start from it; each refusal names what to give."""
    scene = zones()
    assert _look(scene, {"arrows": "contact_force"}).arrows == (
        _Arrows("contact_force", "auto", ARROW_COLORS[0], "tip"),)
    look = _look(scene, {"arrows": ["displacement", {"field": "contact_force", "scale": np.float32(0.5),
                                                     "color": "red", "anchor": "tail"}, "loads"]})
    assert look.arrows == (_Arrows("displacement", "auto", ARROW_COLORS[0], "tail"),
                           _Arrows("contact_force", 0.5, "#ff0000", "tail"),
                           _Arrows("loads", "auto", ANNOTATION_COLORS["loads"], "tip"))
    style = Style(colors={"contact_force": "green"})
    assert _look(scene, {"arrows": ("displacement", "contact_force"), "style": style}).arrows[1].color == "#008000"
    assert _look(scene, {"arrows": None}).arrows == ()
    refusals = [
        (ValueError, "arrows: 'von_mises' is not a vector field of floats on the nodes of the scene; those are "
                     "['contact_force', 'displacement', 'loads']", "von_mises"),
        (ValueError, "'energy' is not a vector field", "energy"),
        (ValueError, "'fixed' is not a vector field", "fixed"),
        (ValueError, "the field 'loads' is given twice", ["loads", {"field": "loads"}]),
        (ValueError, "the scale of 'loads' is 'auto' or a positive length", {"field": "loads", "scale": 0}),
        (ValueError, "the scale of 'loads' is 'auto' or a positive length", {"field": "loads", "scale": "big"}),
        (ValueError, "the anchor of 'loads' is 'tip'", {"field": "loads", "anchor": "middle"}),
        (ValueError, "view: arrows: the colour of the arrows of 'loads' is a colour", {"field": "loads",
                                                                                      "color": "nocolour"}),
        (TypeError, "(field required)", {"scale": 1.0}),
        (TypeError, "(field required)", {"field": "loads", "size": 1.0}),
        (TypeError, "arrows is a field name", 3),
    ]
    for error, text, arrows in refusals:
        with pytest.raises(error, match=re.escape(text)):
            _look(scene, {"arrows": arrows})


def test_the_arrows_of_a_vector_field():
    """On the nodes where the norm passes 1e-12 of its largest, the tip of a force on its node (deformed), along the
    field, the length in proportion to the norm, the largest over the steps 2.5 reference lengths; a given scale is a
    length per unit; the legend gives the largest value at the step; restricted to a selection, the largest arrow of
    the selection; the loads, a field as any other."""
    scene = zones()
    x, force = scene.nodes, scene.fields["contact_force"].values
    touching = np.flatnonzero(np.isclose(x[:, 1], 0.0) & (x[:, 0] >= 1.0))
    view = view_of(scene, field="von_mises", arrows="contact_force")
    length = view.length()
    for step, amplitude in enumerate(np.linspace(0.5, 1.0, 3)):
        arrows = {item.name: item for item in view.primitives(step)}["arrows contact_force"]
        assert isinstance(arrows, _Glyphs) and (arrows.shape, arrows.anchor, arrows.level) == ("arrow", "tip",
                                                                                              LEVELS["arrows"])
        assert np.allclose(arrows.points, view.points(step)[touching])                  # 7 nodes, not x = 0.5
        assert np.allclose(arrows.directions[:, :2], force[step, touching]) and arrows.color == ARROW_COLORS[0]
        assert np.allclose(arrows.lengths, 2.5 * length * force[step, touching, 1] / force[:, :, 1].max())
        assert arrows.lengths.max() == pytest.approx(2.5 * length * amplitude)       # 2.5 L at the last step
        assert view.legend(step)[-1] == (f"contact force, largest {force[step].max():.3g} N", ARROW_COLORS[0],
                                         "arrow")
    given = view_of(scene, arrows={"field": "contact_force", "scale": 0.1})
    assert np.allclose(given.primitives(1)[-1].lengths, 0.1 * force[1, touching, 1])
    named = view_of(scene, arrows="contact_force", style=Style(names={"contact_force": "F_c"}))
    assert named.legend(0)[-1][0] == "F_c, largest 2.5 N"
    # a selection: the arrows of its nodes, the largest of them 2.5 reference lengths of the selection
    near = view_of(scene, arrows="contact_force", on="NEAR")
    arrows = near.primitives(2)[-1]
    corner = np.flatnonzero(np.isclose(x[:, 0], 1.0) & np.isclose(x[:, 1], 0.0))     # the one node of NEAR
    assert np.allclose(arrows.points, near.points(2)[corner])
    assert arrows.lengths.max() == pytest.approx(2.5 * near.length()) and near.legend(2)[-1][0].endswith("2 N")
    # the loads: an arrow of arrows= (annotate draws the supports and the contacts only), red, ending on its node
    loads = view_of(scene, annotate=False, arrows="loads")
    (arrows,) = (item for item in loads.primitives(0) if isinstance(item, _Glyphs))
    top = np.flatnonzero(np.isclose(x[:, 1], 2.0))
    assert (arrows.name, arrows.anchor, arrows.color) == ("arrows loads", "tip", ANNOTATION_COLORS["loads"])
    assert np.allclose(arrows.points, loads.points(0)[top]) and np.allclose(arrows.directions[:, 1], -1.0 - x[top, 0])
    largest = np.abs(scene.fields["loads"].values).max()
    assert [text for text, _, _ in loads.legend(0)] == [f"loads, largest {largest:.3g}"]
    with pytest.raises(ValueError, match=re.escape("(the loads are arrows: arrows='loads')")):
        view_of(scene, annotate="loads")


def test_the_arrows_turn_with_the_phase_of_a_mode():
    """The reactions of a real mode: at the phase pi, the arrows reverse (same nodes, same lengths); the largest is
    2.5 reference lengths in each mode; the legend gives that of the mode."""
    scene = beam_modes()
    view = view_of(scene, arrows="reactions")
    reactions = scene.fields["reactions"].values
    for step in range(scene.n_steps):
        start, half = view.primitives(step)[-1], view.primitives(step, phase=np.pi)[-1]
        assert start.anchor == "tip" and len(start.points) == scene.n_nodes
        assert np.allclose(half.directions, -start.directions) and np.allclose(half.lengths, start.lengths)
        assert start.lengths.max() == pytest.approx(2.5 * view.length())
        largest = np.linalg.norm(reactions[step], axis=1).max()
        assert view.legend(step)[-1][0] == f"reactions, largest {largest:.3g}"
        # the camera of a film and of the sliders takes in the arrows, with or without a selection
        box = np.reshape(view.bounds_of([(step, 1.0, 0.0), (step, 1.0, np.pi)]), (3, 2))
        for glyphs in (start, half):
            ends = np.concatenate([glyphs.points, glyphs.points - glyphs.lengths[:, None] * glyphs.directions
                                   / np.linalg.norm(glyphs.directions, axis=1, keepdims=True)])
            assert np.all(ends >= box[:, 0] - 1e-12) and np.all(ends <= box[:, 1] + 1e-12)


@pytest.fixture(scope="module")
def pressed():
    """A quarter disc (quad8, plane strain) pressed by u_y = -0.01 on its top onto the rigid line y = -1 (as in
    ``tests/test_view.py``): the mesh, the structure and the result."""
    mesh = disc(1.0, 0.1, fine=0.3, cell_type="quad8")
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.elements("disc", formulation="plane_strain")
    setup.displacement("symmetry", nodes="AXIS", x=0.0)
    setup.displacement("press", nodes="TOP", y=-0.01)
    setup.rigid("floor", point=(0.0, -1.0), normal=(0.0, 2.0))
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    structure = setup.build()
    return mesh, structure, static_analysis(structure)


def test_the_contact_forces_of_a_pressed_disc(pressed):
    """A quarter disc pressed on the rigid line y = -1 (``static_analysis``): the arrows of ``contact_force`` on the
    slave nodes that touch (negative gap), pointing up (the line pushes the disc), their tips on the deformed nodes;
    the legend gives the largest force. The imposed displacements are arrows too, starting from the top nodes."""
    mesh, structure, result = pressed
    scene = dj.view.scene(structure, result)
    view = view_of(scene, arrows="contact_force", warp=1.0)
    arrows = view.primitives(0)[-1]
    gap = np.asarray(result.contact.gap)
    touching = np.sort(np.asarray(structure.contact_nodes)[gap < 0.0])
    force = np.asarray(result.contact.force)
    assert 0 < len(arrows.points) == touching.size
    assert np.allclose(arrows.points[:, :2], (mesh.nodes[:, :2] + np.asarray(result.displacement))[touching])
    assert np.all(arrows.directions[:, 1] > 0) and np.allclose(arrows.directions[:, :2], force[touching])
    assert view.legend(0)[-1][0] == f"contact force, largest {np.linalg.norm(force, axis=1).max():.3g}"
    imposed = view_of(scene, arrows="imposed", warp=None).primitives(0)[-1]
    top = np.sort(mesh.node_sets["TOP"])
    assert (imposed.anchor, imposed.color) == ("tail", ANNOTATION_COLORS["imposed"])
    assert np.allclose(imposed.points[:, :2], mesh.nodes[top, :2]) and np.allclose(imposed.directions[:, 1], -0.01)


# ------------------------------------------------------------------------------------------- rendering
def _dataset(plotter, name):
    return plotter.actors[name].mapper.dataset


@pytest.mark.render
def test_the_selection_is_drawn_framed_and_the_rest_in_grey(plotters):
    """The field on the cells of the set, the rest in the pale grey of the style behind it (or not drawn), the edges
    of the selection, the colour range of the selection, the camera on the selection."""
    scene = zones()
    near = scene.sets["cell"]["NEAR"]
    style = Style(ghost_color="blue", ghost_opacity=0.5)
    plotter, _, _ = drawn(scene, size=(320, 240), field="energy", on="NEAR", edges=True, style=style)
    try:
        field, outside = _dataset(plotter, "field"), _dataset(plotter, "outside")
        assert field.n_cells == near.size and set(field.celltypes) == {23}                 # quad8
        assert outside.n_cells == scene.n_cells - near.size
        prop = plotter.actors["outside"].prop
        assert (prop.color.hex_rgb, prop.opacity) == ("#0000ff", 0.5)
        assert np.allclose(outside.points[:, 2], LEVELS["outside"] * 1e-3 * np.sqrt(20.0))  # behind the mesh
        assert _dataset(plotter, "edges").n_cells == 14
        energy = scene.fields["energy"].values
        assert tuple(plotter.actors["field"].mapper.scalar_range) == (energy[:, near].min(), energy[:, near].max())
        assert np.allclose(field.cell_data["_color"], energy[0, near])
        selected = plotter.camera.parallel_scale
        view = view_of(scene, field="energy", on="NEAR", edges=True)
        xy = on_screen(plotter, view.frame_points([(0, 1.0, 0.0)]))           # the selection fills the view
        assert xy.min() >= 0.0 and xy.max() <= 1.0 and np.ptp(xy, axis=0).max() >= 0.75
    finally:
        plotter.close()
    plotter, _, _ = drawn(scene, size=(320, 240), field="energy", on="NEAR", outside="hidden")
    try:
        assert "outside" not in plotter.actors and _dataset(plotter, "field").n_cells == near.size
    finally:
        plotter.close()
    plotter, _, _ = drawn(scene, size=(320, 240), field="energy")
    try:
        # the whole model framed wider than the selection (1.33 times with the tight framing of step 2b)
        assert "outside" not in plotter.actors and plotter.camera.parallel_scale > 1.2 * selected
    finally:
        plotter.close()
    # in 3D (the isometric view, in perspective): the camera on the selection, or on bounds=, stays there (pyvista's
    # view_isometric left it "not set", and reading plotter.camera framed every actor again); the layout of step 2b
    # (test_view_layout.py) centres it in the room the texts leave
    beam = beam_modes()
    selection = view_of(beam, on="MID").frame_points([(1, 1.0, 0.0)])
    box = view_of(beam, on="MID").bounds_of([(1, 1.0, 0.0)])
    corners = np.array(np.meshgrid(*np.reshape(box, (3, 2)), indexing="ij")).reshape(3, -1).T
    for options, frame in (({"on": "MID"}, selection), ({"bounds": box}, corners)):
        plotter, _, _ = drawn(beam, step=1, size=(320, 240), **options)
        try:
            focal, xy = plotter.camera.focal_point, on_screen(plotter, frame)
            assert xy.min() >= 0.0 and xy.max() <= 1.0 and np.ptp(xy, axis=0).max() >= 0.5
            plotter.render()
            assert np.allclose(plotter.camera.focal_point, focal)
        finally:
            plotter.close()


@pytest.mark.render
def test_a_node_set_draws_dots_and_segments(plotters):
    """A node field on a node set: its nodes as vertices and the sides between them as lines, coloured by the field;
    a model on a node set: the same in the colour of the mesh; in 3D, the edges of the cells between the nodes of
    the set."""
    scene = zones()
    top = scene.sets["node"]["TOP"]
    plotter, _, _ = drawn(scene, size=(320, 240), field="von_mises", on="TOP")
    try:
        field = _dataset(plotter, "field")
        assert np.count_nonzero(field.celltypes == 1) == top.size and np.count_nonzero(field.celltypes == 3) == 8
        assert field.n_cells == top.size + 8 and plotter.actors["field"].prop.render_points_as_spheres
        assert np.allclose(field.point_data["_color"], scene.fields["von_mises"].values[0])
        assert _dataset(plotter, "outside").n_cells == scene.n_cells
    finally:
        plotter.close()
    plotter, _, _ = drawn(planar_model(), size=(320, 240), on="TOP")
    try:
        mesh = _dataset(plotter, "mesh")
        assert set(mesh.celltypes) == {1, 3} and "field" not in plotter.actors
    finally:
        plotter.close()
    beam = beam_modes()
    end = beam.sets["node"]["END"]
    plotter, _, _ = drawn(beam, size=(320, 240), on="END")
    try:
        field = _dataset(plotter, "field")
        lines = field.cells_dict[3]
        assert np.count_nonzero(field.celltypes == 1) == end.size and len(lines) > 0
        assert np.all(np.isin(lines, end)) and np.allclose(beam.nodes[np.unique(lines), 0], 3.0)
    finally:
        plotter.close()


@pytest.mark.render
def test_arrows_are_drawn_in_a_plotter_a_film_and_the_html_page(tmp_path, monkeypatch, plotters):
    """The arrows of a field as an actor of their colour, with their legend; moved to another step; in a film of
    the steps and of a mode, and in the legend of the html page; no plotter left open."""
    scene = zones()
    plotter, _, _ = drawn(scene, step=2, size=(400, 300), field="von_mises", arrows="contact_force",
                              on="disc")
    try:
        arrows = plotter.actors["arrows contact_force"]
        assert arrows.prop.color.hex_rgb == ARROW_COLORS[0]
        texts = [actor.input for name, actor in plotter.actors.items() if name.startswith("legend ")]
        assert texts == ["contact force, largest 3 N"]
        x = scene.nodes
        touching = np.flatnonzero(np.isclose(x[:, 1], 0.0) & (x[:, 0] >= 1.0) & (x[:, 0] <= 2.0))
        tips = view_of(scene, on="disc").points(2)[touching]                  # the arrows point up to the nodes
        assert arrows.mapper.dataset.bounds[3] == pytest.approx(tips[:, 1].max())
    finally:
        plotter.close()
    path = dj.view.film(scene, tmp_path / "arrows.gif", size=(160, 120), field="von_mises", arrows="contact_force")
    from PIL import Image

    with Image.open(path) as gif:
        assert gif.n_frames == 3
    path = dj.view.film(beam_modes(), tmp_path / "mode.gif", mode=1, images=4, size=(160, 120), arrows="reactions",
                        on="MID")
    with Image.open(path) as gif:
        assert gif.n_frames == 4
    pytest.importorskip("IPython")
    pytest.importorskip("trame_pyvista")
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    dj.view.show(scene, backend="html", size=(200, 150), arrows="contact_force", on="NEAR")
    assert "contact force, largest 1 N" in shown.pop().data.split("<iframe", 1)[0]          # step 0, on x = 1
    pytest.importorskip("ipywidgets")
    # the sliders offer the phase when only the arrows turn with it
    dj.view.show(beam_modes(), sliders=True, size=(120, 90), field=None, warp=None, arrows="reactions")
    controls = [slider.description for slider in shown.pop().children[1].children]
    assert controls == ["mode", "phase (deg)"]
