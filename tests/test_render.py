"""Drawing scenes (``view.show``, ``shot``, ``film``; step E of the viewer plan), on scenes built by hand.

Without rendering: the options checked against the scene, their defaults, the amplification of the deformed shape
(10 % of the diagonal for the largest displacement, per mode or over the steps), the points drawn x + s u, the phase
Re cos p - Im sin p, the colour ranges, the titles, the components by name. The tests marked ``render`` render off
screen in this process, under the probe of ``conftest.py``: the actors of an annotated model, the points of the
grid drawn, a PNG that is not uniform, a GIF with its number of images, the outputs of ``show`` (an image, an html
page with vtk.js and its colour bar, the sliders), the refusals that come while drawing, and no plotter left open.
"""
import base64
import io
import json
import math
import re
import zipfile

import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.exchange import Field, Scene
from dyna_jax.view._look import _look
from dyna_jax.view._pyvista import _Actors
from dyna_jax.view._staging import WARP_FRACTION, _step_value, _View


# ----------------------------------------------------------------------------------------------- the scenes
def planar_model():
    """A quad8 rectangle 4 x 2 of two parts: supports on the left, loads on the top, imposed displacements on the
    right, a rigid plane under the bottom (the slave nodes), node and cell sets."""
    mesh = rectangle(4, 2, lx=4.0, ly=2.0).with_degree(2)
    x, n, m = mesh.nodes, mesh.n_nodes, mesh.n_cells
    left, top = np.flatnonzero(np.isclose(x[:, 0], 0.0)), np.flatnonzero(np.isclose(x[:, 1], 2.0))
    right, bottom = np.flatnonzero(np.isclose(x[:, 0], 4.0)), np.flatnonzero(np.isclose(x[:, 1], 0.0))
    fixed = np.zeros((n, 2), np.int8)
    fixed[left, 0] = 1
    fixed[left[np.isclose(x[left, 1], 0.0)], 1] = 1                  # the corner: both components
    loads = np.zeros((n, 2))
    loads[top, 1] = -1.0 - x[top, 0]
    imposed = np.zeros((n, 2))
    imposed[right, 0] = 0.01
    part = (x[mesh.cells["quad8"]][:, :, 0].mean(axis=1) > 2.0).astype(np.int8)
    fields = {"fixed": Field(fixed, static=True), "loads": Field(loads, static=True),
              "imposed": Field(imposed, static=True), "part": Field(part, "cell", True, categories=("steel", "rubber")),
              "cell_type": Field(np.zeros(m, np.int8), "cell", True, categories=("quad8",))}
    meta = {"dimension": 2, "hypothesis": "plane_strain", "title": "a planar model",
            "contacts": [{"slave": bottom.tolist(), "penalty": 1e3,
                          "master": {"kind": "plane", "point": [0.0, -0.05], "normal": [0.0, 1.0]}}]}
    sets = {"node": {"LEFT": left, "TOP": top}, "cell": {"RIGHT": np.flatnonzero(part)}}
    return Scene(x, mesh.cells, fields=fields, sets=sets, meta=meta)


def planar_result(k=4):
    """The rectangle at k load cases (a sweep of delta): a displacement that grows, a stress, von Mises, a contact
    pressure and status on the bottom nodes only."""
    mesh = rectangle(4, 2, lx=4.0, ly=2.0).with_degree(2)
    x, n = mesh.nodes, mesh.n_nodes
    amplitude = np.linspace(0.25, 1.0, k)
    u = amplitude[:, None, None] * np.stack([0.002 * x[:, 1] * x[:, 0], -0.01 * x[:, 0] ** 2], axis=1)
    stress = np.zeros((k, n, 3, 3))
    stress[:, :, 0, 0] = x[:, 1] - 1.0
    stress[:, :, 1, 1] = -amplitude[:, None] * x[:, 0]
    stress[:, :, 0, 1] = stress[:, :, 1, 0] = 0.5
    bottom = np.isclose(x[:, 1], 0.0)
    pressure = amplitude[:, None] * np.where(bottom, np.exp(-(x[:, 0] - 2.0) ** 2), np.nan)
    status = np.repeat(np.where(bottom, (x[:, 0] > 1.0), -1)[None], k, axis=0).astype(np.int8)
    fields = {"displacement": Field(u, unit="mm"), "stress": Field(stress, unit="MPa"),
              "von_mises": Field(np.sqrt(np.sum(stress ** 2, axis=(2, 3))), unit="MPa"),
              "contact_pressure": Field(pressure, unit="MPa"),
              "contact_status": Field(status, categories=("open", "closed"))}
    meta = {"dimension": 2, "hypothesis": "plane_strain", "title": "a planar result",
            "steps": {"kind": "case", "label": "delta", "unit": "mm",
                      "data": [{"delta": -0.05 * a} for a in amplitude]}}
    return Scene(x, mesh.cells, steps=np.arange(k, dtype=float), fields=fields, meta=meta)


def beam_modes(k=3, complex_modes=False):
    """A hex20 beam 3 x 0.5 x 0.5 and k bending modes (mode j: amplitude j / 100), complex on demand; a vector
    (reactions), a scalar (von Mises) and the principal values of each mode."""
    mesh = box(6, 2, 2, lx=3.0, ly=0.5, lz=0.5).with_degree(2)
    x, n = mesh.nodes, mesh.n_nodes
    zero = np.zeros(n)
    real = np.stack([np.stack([zero, zero, 0.01 * j * np.sin(j * np.pi * x[:, 0] / 6.0)], axis=1)
                     for j in range(1, k + 1)])
    rng = np.random.default_rng(0)
    fields = {"displacement": Field(real), "reactions": Field(rng.normal(size=(k, n, 3))),
              "von_mises": Field(rng.uniform(size=(k, n))),
              "principal": Field(-np.sort(-rng.normal(size=(k, n, 3)), axis=-1), components=("1", "2", "3"))}
    data = [{"frequency": 100.0 * j * j, "eigenvalue": (200.0 * np.pi * j * j) ** 2} for j in range(1, k + 1)]
    if complex_modes:
        fields["displacement_imag"] = Field(np.stack([np.stack([zero, 0.02 * np.sin(np.pi * x[:, 0] / 3.0), zero],
                                                               axis=1) for _ in range(k)]))
        for d in data:
            d.update(growth_rate=1.5, damping_ratio=-0.01, unstable=True)
    meta = {"dimension": 3, "title": "modes of a beam", "steps": {"kind": "mode", "label": "mode", "data": data}}
    sets = {"node": {"END": np.flatnonzero(np.isclose(x[:, 0], 3.0))}, "cell": {"MID": np.arange(4, 8)}}
    return Scene(x, mesh.cells, steps=np.arange(1.0, k + 1.0), fields=fields, sets=sets, meta=meta)


def view_of(scene, **options):
    return _View(scene, _look(scene, options))


def drawn(scene, step=0, size=(320, 240), **options):
    """The plotter and the actors of a view, drawn off screen as `show` draws it, and the view (the plotter to close):
    what the tests read in place of the public ``view.plotter`` of before (removed by task E14)."""
    from dyna_jax.view._pyvista import _drawn

    view = view_of(scene, **options)
    plotter, actors = _drawn(view, size, step)
    return plotter, actors, view


# ------------------------------------------------------------------------------------ without rendering
def test_the_defaults_follow_the_scene():
    """A model: its parts coloured, its edges, every annotation it holds (the supports and the contacts: the loads
    and the imposed displacements are arrows); a result: its displacement, no edges, no annotation; cell sets and
    parts drawn as sets on a grey mesh (``sets=`` on the regions); modes and complex fields oscillate."""
    model = _look(planar_model(), {})
    assert (model.field, model.edges, model.annotate, model.arrows) == ("part", True, ("fixed", "contacts"), ())
    assert not model.oscillates and model.warp == "auto" and model.sets == () and model.labels is None
    result = _look(planar_result(), {})
    assert (result.field, result.edges, result.annotate, result.oscillates) == ("displacement", False, (), False)
    assert _look(planar_model(), {"sets": "RIGHT"}).field is None
    assert _look(planar_model(), {"sets": "RIGHT", "field": "part"}).field == "part"
    assert _look(planar_model(), {"sets": True}).sets == (("node", "LEFT"), ("node", "TOP"), ("cell", "RIGHT"))
    rubber = _look(planar_model(), {"sets": ["rubber", ("node", "LEFT")]})
    assert rubber.sets == (("part", "rubber"), ("node", "LEFT")) and rubber.field is None
    assert np.array_equal(_View(planar_model(), rubber).sets[0][2], planar_model().sets["cell"]["RIGHT"])
    # a part and a cell set of one name: two sets drawn, by distinct names (actors, primitives) and entries
    model = planar_model()
    named = Scene(model.nodes, model.cells, fields=model.fields, sets={"node": model.sets["node"],
                  "cell": {"rubber": model.sets["cell"]["RIGHT"]}}, meta=model.meta)
    both = _View(named, _look(named, {"sets": [("part", "rubber"), ("cell", "rubber")], "annotate": False}))
    assert [label for _, label, _ in both.sets] == ["part rubber", "cell set rubber"]
    assert [text for text, _, _ in both.entries] == ["part rubber (4)", "cells rubber (4)"]
    assert _look(beam_modes(), {}).oscillates and _look(beam_modes(complex_modes=True), {}).oscillates
    assert _look(planar_result(), {}, oscillates=True).oscillates                # film(mode=)
    assert _look(planar_result(), {"annotate": True}).annotate == ()             # it holds none
    assert _look(planar_model(), {"annotate": ["contacts", "fixed"]}).annotate == ("fixed", "contacts")
    assert _look(planar_model(), {"bounds": (1, 2, 0, 1)}).bounds == (1.0, 2.0, 0.0, 1.0, 0.0, 0.0)
    no_field = Scene(np.zeros((1, 3)), {"mass": [[0]]}, meta={"dimension": 3})
    assert _look(no_field, {}).field is None


def test_components_by_name_and_position():
    scene = planar_result()
    assert _look(scene, {"field": "stress", "component": "yy"}).component == (1, 1)
    xy, yx = (_look(scene, {"field": "stress", "component": c}) for c in ("xy", "yx"))
    assert (xy.component, xy.component_name, yx.component, yx.component_name) == ((0, 1), "xy", (1, 0), "xy")
    assert _look(scene, {"field": "stress", "component": 4}).component == (1, 2)          # yz
    assert _look(scene, {"field": "displacement", "component": "y"}).component == 1
    view = view_of(scene, field="stress", component="xy")
    assert np.allclose(view.colors(0), 0.5)
    norm = view_of(scene, field="stress").colors(2)                                       # Frobenius
    assert np.allclose(norm, np.sqrt(np.sum(scene.fields["stress"].values[2] ** 2, axis=(1, 2))))
    assert view_of(scene, field="stress").bar_title() == "stress (norm) [MPa]"
    assert view_of(scene, field="stress", component="yx").bar_title() == "stress xy [MPa]"


def test_auto_warp_gives_a_tenth_of_the_diagonal_over_the_steps_or_per_mode():
    """A sweep: one amplification for every step (the largest displacement of all the steps takes 10 % of the
    diagonal); modes: one per mode. The points drawn are x + s u, with the slider's factor."""
    scene = planar_result()
    view = view_of(scene)
    u = scene.fields["displacement"].values
    diagonal = np.linalg.norm(scene.nodes.max(axis=0) - scene.nodes.min(axis=0))
    s = WARP_FRACTION * diagonal / np.linalg.norm(u, axis=-1).max()
    assert view.scale(0) == pytest.approx(s) and view.scale(3) == pytest.approx(s)
    for step in (0, 2):
        expected = scene.nodes + 2.0 * s * np.pad(u[step], ((0, 0), (0, 1)))
        assert np.allclose(view.points(step, factor=2.0), expected, rtol=0, atol=1e-14)
    assert np.max(np.linalg.norm(view.points(3) - scene.nodes, axis=1)) == pytest.approx(0.1 * diagonal)
    assert view_of(scene, warp=1.0).scale(1) == 1.0
    assert np.array_equal(view_of(scene, warp=None).points(3), scene.nodes)
    modes = beam_modes()
    mode_view = view_of(modes)
    diagonal = np.linalg.norm(modes.nodes.max(axis=0) - modes.nodes.min(axis=0))
    for k in range(3):
        top = np.linalg.norm(modes.fields["displacement"].values[k], axis=1).max()
        assert mode_view.scale(k) == pytest.approx(0.1 * diagonal / top)
        assert np.max(np.linalg.norm(mode_view.points(k) - modes.nodes, axis=1)) == pytest.approx(0.1 * diagonal)


def test_the_phase_turns_a_complex_mode_and_swings_a_real_one():
    """Re cos p - Im sin p: at p = pi/2 the deformed shape is -Im; a real mode at p = pi is -u. The amplification
    of a complex mode keeps the largest |Re cos p - Im sin p| within 10 % of the diagonal at every phase."""
    real = beam_modes()
    view = view_of(real)
    u = real.fields["displacement"].values[1]
    assert np.allclose(view.values("displacement", 1, math.pi), -u)
    assert np.allclose(view.values("displacement", 1, math.pi / 3), u / 2)
    turned = beam_modes(complex_modes=True)
    view = view_of(turned)
    re, im = turned.fields["displacement"].values[0], turned.fields["displacement_imag"].values[0]
    assert np.allclose(view.values("displacement", 0, math.pi / 2), -im, atol=1e-17)
    diagonal = np.linalg.norm(turned.nodes.max(axis=0) - turned.nodes.min(axis=0))
    phases = np.linspace(0.0, 2.0 * np.pi, 3601)
    envelope = max(np.linalg.norm(re * np.cos(p) - im * np.sin(p), axis=1).max() for p in phases)
    assert view.scale(0) == pytest.approx(0.1 * diagonal / envelope, rel=1e-6)   # the exact envelope
    largest = max(np.linalg.norm(view.points(0, phase=p) - turned.nodes, axis=1).max() for p in phases)
    assert largest == pytest.approx(0.1 * diagonal, rel=1e-6)
    assert view.clim(0) == pytest.approx((0.0, envelope), rel=1e-6)            # the norm over the phases
    # Re and Im parallel: the envelope is the larger norm, not hypot (the upper bound)
    parallel = Scene(turned.nodes, turned.cells, steps=[1.0], meta={"dimension": 3, "steps": {"kind": "mode"}},
                     fields={"displacement": Field(re[None]), "displacement_imag": Field(0.5 * re[None]),
                             "reactions": Field(re[None])})
    view = view_of(parallel)
    assert view.scale(0) == pytest.approx(0.1 * diagonal / (np.sqrt(1.25) * np.linalg.norm(re, axis=1).max()))
    # a complex mode: a field without its imaginary part is shown as it is, not as Re cos p
    assert np.array_equal(view.values("reactions", 0, 1.0), re)
    component = view_of(turned, component="y")
    assert component.clim(0) == pytest.approx((-np.abs(im[:, 1]).max(), np.abs(im[:, 1]).max()))
    # the vectors and tensors of a real mode swing with it; its scalars and principal values keep their values
    reactions = real.fields["reactions"].values[2]
    view = view_of(real)
    assert np.allclose(view.values("reactions", 2, math.pi), -reactions)
    for name in ("von_mises", "principal"):
        assert np.array_equal(view.values(name, 2, math.pi), real.fields[name].values[2])
    assert view_of(real, field="reactions", component="x").clim(2) == pytest.approx(
        (-np.abs(reactions[:, 0]).max(), np.abs(reactions[:, 0]).max()))
    # a field that does not oscillate (von Mises of a sweep) keeps its values at every phase
    sweep = planar_result()
    assert np.array_equal(view_of(sweep, field="von_mises").values("von_mises", 1, 1.0),
                          sweep.fields["von_mises"].values[1])


def test_colour_ranges_over_the_steps_per_mode_and_for_categories():
    scene = planar_result()
    vm = scene.fields["von_mises"].values
    assert view_of(scene, field="von_mises").clim(0) == pytest.approx((vm.min(), vm.max()))
    yy = scene.fields["stress"].values[..., 1, 1]
    assert view_of(scene, field="stress", component="yy").clim(3) == pytest.approx((yy.min(), yy.max()))
    top = np.linalg.norm(scene.fields["displacement"].values, axis=-1).max()
    assert view_of(scene).clim(1) == pytest.approx((0.0, top))
    frobenius = np.sqrt(np.sum(scene.fields["stress"].values ** 2, axis=(2, 3)))
    assert frobenius.min() > 0.5 and view_of(scene, field="stress").clim(2) == pytest.approx((0.0, frobenius.max()))
    pressure = view_of(scene, field="contact_pressure")
    assert pressure.sparse and pressure.clim(0) == pytest.approx((np.nanmin(scene.fields["contact_pressure"].values),
                                                                  np.nanmax(scene.fields["contact_pressure"].values)))
    status = view_of(scene, field="contact_status")
    assert status.sparse and status.clim(0) == (-0.5, 1.5)
    colours = status.colors(0)
    assert np.isnan(colours[~np.isclose(scene.nodes[:, 1], 0.0)]).all()
    assert set(colours[np.isclose(scene.nodes[:, 1], 0.0)]) == {0.0, 1.0}
    assert not view_of(scene, field="von_mises").sparse and not view_of(planar_model()).sparse
    modes = beam_modes()
    tops = [np.linalg.norm(modes.fields["displacement"].values[k], axis=1).max() for k in range(3)]
    assert [view_of(modes).clim(k)[1] for k in range(3)] == pytest.approx(tops)
    assert view_of(modes, clim=(0, 1)).clim(2) == (0.0, 1.0)


def test_the_titles_say_the_step_and_the_amplification():
    view = view_of(planar_result())
    s = view.scale(0)
    assert view.title(1) == f"a planar result\ndelta = -0.025 mm (2/4)   deformed x{s:.3g}"
    assert view_of(planar_result(), warp=1.0, title="Hertz").title(0) == "Hertz\ndelta = -0.0125 mm (1/4)"
    assert view_of(planar_result(), title=False).title(0) == ""
    modes = view_of(beam_modes(complex_modes=True), warp=None)
    assert modes.title(1) == ("modes of a beam\nmode 2: 400 Hz, growth rate +1.500e+00 1/s, damping ratio -0.01, "
                              "UNSTABLE")
    assert view_of(planar_model()).title(0) == "a planar model"
    timed = Scene(np.zeros((1, 3)), {"mass": [[0]]}, steps=[0.0, 0.5], fields={"x": Field(np.zeros((2, 1)))},
                  meta={"dimension": 3, "steps": {"kind": "time", "unit": "s"}})
    assert view_of(timed).title(1) == "t = 0.5 s (2/2)"
    assert _step_value(planar_result(), 2) == "-0.0375" and _step_value(beam_modes(), 2) == "3"


def test_the_options_are_checked_against_the_scene(tmp_path):
    model, result = planar_model(), planar_result()
    refusals = [
        (TypeError, "draws an exchange.Scene", lambda: dj.view.shot("x.vtkhdf", tmp_path / "x.png")),
        (TypeError, "unknown options", lambda: _look(model, {"colour": "red"})),
        (ValueError, "no field 'stress'", lambda: _look(model, {"field": "stress"})),
        (ValueError, "is a scalar field", lambda: _look(result, {"field": "von_mises", "component": "x"})),
        (ValueError, "has the components", lambda: _look(result, {"field": "displacement", "component": "z"})),
        (ValueError, "no position 2", lambda: _look(result, {"field": "displacement", "component": 2})),
        (ValueError, "warp is 'auto'", lambda: _look(result, {"warp": "big"})),
        (ValueError, "warp is 'auto'", lambda: _look(result, {"warp": True})),
        (ValueError, "warp is 'auto'", lambda: _look(result, {"warp": np.ones(2)})),
        (ValueError, "is categorical", lambda: _look(model, {"field": "part", "clim": (0, 1)})),
        (ValueError, "clim is (low, high)", lambda: _look(result, {"clim": (1, 0)})),
        (ValueError, "bounds is", lambda: _look(result, {"bounds": (0, 1, 2)})),
        (ValueError, "bounds is", lambda: _look(beam_modes(), {"bounds": (0, 1, 0, 1)})),
        (ValueError, "view: sets: no part, element set or node set 'BOTTOM'",
         lambda: _look(model, {"sets": ["LEFT", "BOTTOM"]})),
        (TypeError, "view: sets: numbers are no region here", lambda: _look(model, {"sets": [0, 1]})),
        (ValueError, "no 'fixed' to annotate", lambda: _look(result, {"annotate": "fixed"})),
        (ValueError, "(the loads are arrows: arrows='loads')", lambda: _look(model, {"annotate": "loads"})),
        (ValueError, "kinds among", lambda: _look(model, {"annotate": ["supports"]})),
        (ValueError, "labels is None", lambda: _look(model, {"labels": "elements"})),
        (TypeError, "title is True", lambda: _look(model, {"title": 3})),
        (ValueError, "step is an index in [0, 4)", lambda: dj.view.shot(result, tmp_path / "x.png", step=4)),
        (ValueError, "step is an index in [0, 1)", lambda: dj.view.show(model, step=1)),
        (ValueError, "backend is one of", lambda: dj.view.show(result, backend="trame")),
        (ValueError, "the sliders re-render", lambda: dj.view.show(result, backend="html", sliders=True)),
        (ValueError, "cannot draw the numbers", lambda: dj.view.show(result, backend="html", labels="nodes")),
        (ValueError, "no MP4", lambda: dj.view.film(result, tmp_path / "x.mp4")),
        (ValueError, "not both", lambda: dj.view.film(result, tmp_path / "x.gif", steps=[0], mode=1)),
        (ValueError, "images >= 2", lambda: dj.view.film(result, tmp_path / "x.gif", mode=1, images=1)),
        (ValueError, "step is an index", lambda: dj.view.film(result, tmp_path / "x.gif", steps=[0, 9])),
        (ValueError, "no step to film", lambda: dj.view.film(result, tmp_path / "x.gif", steps=[])),
        (ValueError, "fps must be positive", lambda: dj.view.film(result, tmp_path / "x.gif", fps=True)),
        (ValueError, "fps must be positive", lambda: dj.view.film(result, tmp_path / "x.gif", fps=float("inf"))),
        (FileNotFoundError, "no folder", lambda: dj.view.shot(result, tmp_path / "no" / "x.png")),
        (ValueError, "size is", lambda: dj.view.shot(result, tmp_path / "x.png", size=(10, 400))),
    ]
    for error, text, call in refusals:
        with pytest.raises(error, match=re.escape(text)):
            call()
    assert list(tmp_path.iterdir()) == []
    import jax.numpy as jnp

    assert _look(result, {"warp": np.float32(2.0)}).warp == 2.0
    assert _look(result, {"warp": jnp.asarray(1.5)}).warp == 1.5


# ----------------------------------------------------------------------------------------------- rendering
# (the fixture ``plotters``, in conftest.py, checks that a test leaves no plotter open)
@pytest.mark.render
def test_the_annotated_model_has_an_actor_for_each_thing(plotters):
    """Supports (one cone per blocked component, its tip on the node), the loads (arrows ending on the nodes) and
    the imposed displacements (arrows from the nodes) of ``arrows=``, the rigid plane and the slave nodes, the sets,
    the edges with their mid-side nodes, the numbers, the title and the legend."""
    pv = plotters
    scene = planar_model()
    view = view_of(scene, sets=True, labels="nodes", field="part", arrows=["loads", "imposed"])
    plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
    try:
        drawn = _Actors(view, plotter, 0, size=(400, 300))
        names = set(plotter.actors)
        cone = pv.Cone(center=(-0.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0), height=1.0, radius=0.35, resolution=12)
        blocked = int(np.count_nonzero(scene.fields["fixed"].values))
        cones = plotter.actors["fixed"].mapper.dataset
        loads = plotter.actors["arrows loads"].mapper.dataset
        imposed = plotter.actors["arrows imposed"].mapper.dataset
        edges = drawn.edges
        entries = list(view.entries)
    finally:
        plotter.close()
    again = pv.Plotter(off_screen=True, window_size=(400, 300))
    try:
        _Actors(view, again, 0, size=(400, 300))                          # the sliders draw a view again
    finally:
        again.close()
    assert view.entries == entries
    expected = {"field", "edges", "fixed", "arrows loads", "arrows imposed", "contact 0 slave", "contact 0 master",
                "node set LEFT", "node set TOP", "cell set RIGHT", "labels-labels", "title"} | {
                    f"legend {i}" for i in range(len(view.legend(0)))}
    assert expected <= names
    assert cones.n_points == blocked * cone.n_points                       # 5 nodes on x, the corner on y too
    x = scene.nodes
    top = np.flatnonzero(np.isclose(x[:, 1], 2.0))
    assert loads.bounds[2] == pytest.approx(2.0)                            # the arrows end on the top nodes
    assert imposed.bounds[0] == pytest.approx(4.0)                          # and start on the right ones
    assert loads.n_points == top.size * pv.Arrow().n_points
    assert [text for text, _, _ in view.legend(0)] == [
        "nodes LEFT (5)", "nodes TOP (9)", "cells RIGHT (4)", "supports (5 nodes)", "contact 1: slave nodes (9)",
        "contact 1: rigid plane", "loads, largest 5", "imposed, largest 0.01"]
    assert [mark for _, _, mark in view.legend(0)] == ["point", "point", "patch", "cone", "point", "line", "arrow",
                                                       "arrow"]
    # the edges: each quad8 side once, as two segments through its mid-side node; no diagonal
    assert edges.n_cells == 2 * (4 * 3 + 2 * 5)
    ends = edges.lines.reshape(-1, 3)[:, 1:]
    lengths = np.linalg.norm(np.diff(x[edges.point_data["_ids"][ends]], axis=1)[:, 0], axis=1)
    assert np.allclose(lengths, 0.5)


@pytest.mark.render
def test_the_points_drawn_are_the_deformed_shape(plotters):
    """The grid drawn holds x + s u at the step drawn, and at the step, the factor and the phase it is moved to."""
    pv = plotters
    scene = beam_modes(complex_modes=True)
    view = view_of(scene, field="displacement", edges=True)
    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        drawn = _Actors(view, plotter, 1, size=(300, 200))
        assert np.allclose(drawn.grid.points, view.points(1), rtol=0, atol=1e-12)
        s = view.scale(2)
        drawn.place(2, 1.5, math.pi / 2)
        u = scene.fields["displacement"].values[2] * 0.0 - scene.fields["displacement_imag"].values[2]
        assert np.allclose(drawn.grid.points, scene.nodes + 1.5 * s * u, rtol=0, atol=1e-12)
        assert np.allclose(drawn.edges.points, drawn.grid.points[drawn.edges.point_data["_ids"]])
        assert plotter.actors["title"].GetText(2).startswith("modes of a beam\nmode 3: 900 Hz")
    finally:
        plotter.close()


@pytest.mark.render
def test_a_2d_drawing_is_seen_from_both_sides_with_its_glyphs_on_their_nodes(plotters):
    """The html page lets a 2D scene be turned (task E14). What goes flat on its mesh, raised towards +z, has a mirror
    actor ``"<name> behind"`` through the plane (scale (1, 1, -1), the same mapper and property), seen from -z; the
    surface and the glyphs have none, nor has a 3D scene. The cones of the supports and the arrows of the loads lie in
    the plane (their z symmetric about 0) and the tip of each is a point of its node: tolerance 1e-12 of the diagonal
    (measured: 0 for both)."""
    pv = plotters
    scene = planar_model()
    view = view_of(scene, sets=True, field="part", edges=True, arrows=["loads", "imposed"])
    plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
    try:
        _Actors(view, plotter, 0, size=(400, 300))
        actors = dict(plotter.actors)
        for name in ("edges", "cell set RIGHT", "node set LEFT", "node set TOP", "contact 0 slave", "contact 0 master"):
            mirror = actors[f"{name} behind"]
            assert mirror.GetMapper() is actors[name].GetMapper(), name
            assert mirror.GetProperty() is actors[name].GetProperty(), name
            assert tuple(mirror.GetScale()) == (1.0, 1.0, -1.0), name
            assert actors[name].mapper.dataset.points[:, 2].min() > 0.0, name           # raised towards +z
        for name in ("field", "fixed", "arrows loads", "arrows imposed"):
            assert f"{name} behind" not in actors
        x, tolerance = scene.nodes, 1e-12 * view.diagonal
        fixed = np.flatnonzero(np.asarray(scene.fields["fixed"].values).any(axis=1))
        top = np.flatnonzero(np.isclose(x[:, 1], 2.0))
        for name, nodes in (("fixed", fixed), ("arrows loads", top)):
            points = np.asarray(actors[name].mapper.dataset.points)
            assert abs(points[:, 2].max() + points[:, 2].min()) <= tolerance, name       # the axes in the plane
            gaps = np.linalg.norm(points[None, :, :] - x[nodes][:, None, :], axis=2).min(axis=1)
            assert gaps.max() <= tolerance, (name, gaps.max())                           # a tip on each node
    finally:
        plotter.close()
    solid = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        _Actors(view_of(beam_modes(), sets=["END", "MID"], edges=True, arrows="reactions"), solid, 0, size=(300, 200))
        assert not [name for name in solid.actors if name.endswith(" behind")]
    finally:
        solid.close()


@pytest.mark.render
def test_shot_writes_an_image_of_the_scene(tmp_path, plotters):
    from PIL import Image

    model = dj.view.shot(planar_model(), tmp_path / "model.png", size=(480, 320), sets=True, labels="cells")
    result = dj.view.shot(planar_result(), tmp_path / "vm.png", step=2, size=(400, 300), field="von_mises",
                          bounds=(1, 3, 0, 1), edges=True)
    mode = dj.view.shot(beam_modes(), tmp_path / "mode.png", step=1, size=(400, 300), sets=["END", "MID"])
    for path, size in ((model, (480, 320)), (result, (400, 300)), (mode, (400, 300))):
        image = np.asarray(Image.open(path).convert("RGB"))
        assert image.shape == (size[1], size[0], 3)
        assert image.std() > 10 and len(np.unique(image.reshape(-1, 3), axis=0)) > 20     # not a blank image


@pytest.mark.render
def test_film_writes_a_gif_with_one_image_per_step_or_phase(tmp_path, plotters):
    from PIL import Image

    sweep = dj.view.film(planar_result(5), tmp_path / "sweep.gif", size=(320, 240), field="von_mises",
                         fps=np.int64(10))
    every_other = dj.view.film(planar_result(5), tmp_path / "some.gif", steps=[0, 2, 4], size=(320, 240))
    swing = dj.view.film(beam_modes(complex_modes=True), tmp_path / "mode.gif", mode=1, images=8, cycles=2,
                         size=(320, 240))
    for path, count in ((sweep, 5), (every_other, 3), (swing, 16)):
        with Image.open(path) as gif:
            assert (gif.format, gif.n_frames, gif.size) == ("GIF", count, (320, 240))
            assert gif.info["loop"] == 0
    with Image.open(sweep) as gif:
        assert gif.info["duration"] == 100
        first = np.asarray(gif.convert("RGB"))
        gif.seek(4)
        last = np.asarray(gif.convert("RGB"))
    assert not np.array_equal(first, last)
    # one palette for every image: the colour bar (the same in each) keeps its colours, no flicker; it is where the
    # layout puts it (at the bottom of this wide model, view/_layout.py). Not to the bit: the off-screen render moves a
    # few pixels by a level. 300 films on a loaded machine: 8 pixels of 3264 at most (0.25 %), in one film out of ten;
    # a palette per image moves 979 at least (30 %). Tolerance: 1 %.
    plotter, _, _ = drawn(planar_result(5), size=(320, 240), field="von_mises")
    try:
        (x, y), (width, height) = plotter.scalar_bars["von_mises [MPa]"].GetPosition(), \
            plotter.scalar_bars["von_mises [MPa]"].GetPosition2()
    finally:
        plotter.close()
    bar = (slice(round((1 - y - height) * 240), round((1 - y) * 240)), slice(round(x * 320), round((x + width) * 320)))
    assert first[bar].std() > 10 and np.any(first[bar] != last[bar], axis=-1).mean() < 0.01


@pytest.mark.render
def test_film_plays_in_the_notebook_and_puts_modes_side_by_side(tmp_path, monkeypatch, plotters):
    """``path=None``: no file, an ``IPython.display.Image`` of the GIF (its bytes those of a GIF of the images of the
    period). ``mode=[0, 2]``: the panels side by side (twice the width), every image of the period, one colour range
    for both (modes of amplitude 0.01 and 0.03: the range of the larger, exactly) and the titles of ``panels`` in place
    of that of the scene; a mode opposite to the first drawn shifted by pi, in phase with it (atol 1e-12, measured
    0); the panels without a list of modes, or not one per mode, are refused (task T02.14)."""
    import io

    from PIL import Image

    played = dj.view.film(beam_modes(), None, mode=1, images=6, size=(320, 240))
    assert played.format == "gif" and not list(tmp_path.iterdir())
    with Image.open(io.BytesIO(played.data)) as gif:
        assert (gif.format, gif.n_frames, gif.size) == ("GIF", 6, (320, 240))
    from dyna_jax.view import _render

    seen, real = [], _render._drawn

    def recorded(view, *args, **kwargs):
        seen.append((view.look.clim, view.title(args[1])))
        return real(view, *args, **kwargs)

    monkeypatch.setattr(_render, "_drawn", recorded)
    both = dj.view.film(beam_modes(), tmp_path / "both.gif", mode=[0, 2], images=6, size=(320, 240),
                        panels=["FOM", "ROM"], component="z")
    with Image.open(both) as gif:
        assert (gif.n_frames, gif.size) == (6, (640, 240))
    (clim_a, title_a), (clim_b, title_b) = seen
    assert clim_a == clim_b == (-0.03, 0.03)
    assert title_a.startswith("FOM\nmode 1") and title_b.startswith("ROM\nmode 3")
    opposed = beam_modes(complex_modes=True)              # the second mode the first turned by pi: drawn in phase
    for name in ("displacement", "displacement_imag"):
        opposed.fields[name].values[1] = -opposed.fields[name].values[0]
    seen.clear()
    monkeypatch.setattr(_render, "_drawn", lambda view, *args, **kwargs: (seen.append(args[3]), real(view, *args,
                                                                                                     **kwargs))[1])
    dj.view.film(opposed, None, mode=[0, 1], images=2, size=(160, 120))
    np.testing.assert_allclose(np.cos(seen), [1.0, -1.0], atol=1e-12)                    # 0 and pi (or -pi)
    with pytest.raises(ValueError, match="one title per mode"):
        dj.view.film(beam_modes(), None, mode=[0, 2], panels=["FOM"])
    with pytest.raises(ValueError, match="one title per mode"):
        dj.view.film(beam_modes(), None, panels=["FOM"])                     # a sweep of the steps: no panel


@pytest.mark.render
def test_show_displays_an_image_an_html_page_or_sliders(monkeypatch, plotters):
    """The static backend: a PNG image. The backend html: vtk.js in an iframe, the scene with its colour bar, the
    title and the legends in HTML above it, about 1 MB. The sliders: an image re-rendered at each move."""
    pytest.importorskip("IPython")
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    assert dj.view.show(planar_result(), step=1, size=(320, 240)) is None
    image = shown.pop()
    assert type(image).__name__ == "Image" and image.data[:8] == b"\x89PNG\r\n\x1a\n"

    pytest.importorskip("trame_pyvista")
    dj.view.show(planar_result(), step=1, backend="html", size=(320, 240), field="von_mises")
    page = shown.pop().data
    assert 0.5e6 < len(page.encode()) < 5e6
    caption, frame = page.split("<iframe", 1)
    assert "a planar result<br>delta = -0.025 mm (2/4)" in caption
    assert 'srcdoc="' in frame and "vtk" in frame
    import html

    inner = html.unescape(frame.split('srcdoc="', 1)[1].split('" style=', 1)[0])
    encoded = re.search(r'const base64Str = "([A-Za-z0-9+/=]+)"', inner).group(1)
    index = zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))).read("index.json").decode()
    assert '"vtkScalarBarActor"' in index and "von_mises [MPa]" in index
    dj.view.show(planar_model(), backend="html", size=(320, 240))
    caption = shown.pop().data.split("<iframe", 1)[0]
    assert all(text in caption for text in ("a planar model", "part:", "steel", "rubber", "supports (5 nodes)",
                                            "contact 1: rigid plane"))

    pytest.importorskip("ipywidgets")
    dj.view.show(beam_modes(complex_modes=True), sliders=True, size=(240, 160))
    box = shown.pop()
    image, controls = box.children[0], box.children[1].children
    assert [c.description for c in controls] == ["mode", "amplification", "phase (deg)"]
    assert [label for label, _ in controls[0].options] == ["1", "2", "3"]
    before = image.value
    controls[0].value = 2
    assert image.value != before and image.value[:4] == b"\x89PNG"
    before = image.value
    controls[2].value = 90.0
    assert image.value != before
    dj.view.show(planar_model(), sliders=True, size=(240, 160))
    assert len(shown.pop().children[1].children) == 0                     # a model: nothing to slide
    dj.view.show(beam_modes(), sliders=True, size=(240, 160), warp=None, field="reactions", component="x")
    assert [c.description for c in shown.pop().children[1].children] == ["mode", "phase (deg)"]


@pytest.mark.render
def test_too_many_numbers_are_refused_and_no_plotter_stays_open(tmp_path, plotters):
    large = rectangle(30, 30).with_degree(2)
    scene = Scene(large.nodes, large.cells, meta={"dimension": 2})
    with pytest.raises(ValueError, match="more than 1000; give bounds="):
        dj.view.shot(scene, tmp_path / "x.png", labels="nodes", size=(200, 200))
    path = dj.view.shot(scene, tmp_path / "x.png", labels="nodes", bounds=(0, 0.2, 0, 0.2), size=(200, 200))
    assert path.is_file()
    assert json.dumps(_look(scene, {}).annotate) == "[]"


@pytest.mark.render
def test_empty_sets_are_listed_and_a_failed_film_leaves_no_file(tmp_path, monkeypatch, plotters):
    """An empty node or cell set (an empty NSET of a deck) is in the legend with its count, and draws nothing. A
    film that fails half-way leaves neither the GIF nor its partial file."""
    model = planar_model()
    sets = {"node": dict(model.sets["node"], EMPTY=[]), "cell": dict(model.sets["cell"], NONE=[])}
    scene = Scene(model.nodes, model.cells, fields=model.fields, sets=sets, meta=model.meta)
    view = view_of(scene, sets=True)
    pv = plotters
    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        _Actors(view, plotter, 0, size=(300, 200))
        assert "node set EMPTY" not in plotter.actors and "cell set NONE" not in plotter.actors
    finally:
        plotter.close()
    assert {"nodes EMPTY (0)", "cells NONE (0)"} <= {text for text, _, _ in view.entries}
    assert dj.view.shot(scene, tmp_path / "sets.png", sets=True, size=(300, 200)).is_file()

    calls = []
    place = _Actors.place

    def failing(self, *args, **kwargs):
        calls.append(args)
        if len(calls) == 4:
            raise RuntimeError("a render that fails")
        return place(self, *args, **kwargs)

    monkeypatch.setattr(_Actors, "place", failing)
    with pytest.raises(RuntimeError, match="a render that fails"):
        dj.view.film(planar_result(5), tmp_path / "sweep.gif", size=(160, 120))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sets.png"]


@pytest.mark.render
def test_categories_on_their_nodes_rotations_and_a_long_legend(tmp_path, plotters):
    """A categorical node field is drawn on its nodes only (between two nodes, the colour of a third category
    would show). Supports and loads (``arrows=``) of 6 components (with rotations) are drawn by their translations.
    A legend longer than the image ends with the count of the entries left out."""
    pv = plotters
    status = view_of(planar_result(), field="contact_status")
    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        drawn = _Actors(status, plotter, 0, size=(300, 200))
        assert drawn.target.n_lines == 0 and drawn.target.n_verts == 9      # the 9 bottom nodes, no segment
    finally:
        plotter.close()

    mesh = box(2, 1, 1)
    n = mesh.n_nodes
    fixed = np.zeros((n, 6), np.int8)
    fixed[:4, :] = 1                                                        # 4 nodes, 3 translations each
    loads = np.zeros((n, 6))
    loads[-2:, 2], loads[-2:, 4] = -1.0, 5.0                                # a force and a moment
    sets = {"node": {f"N{i}": [i] for i in range(n)}}                       # 12 sets: 14 entries
    scene = Scene(mesh.nodes, mesh.cells, fields={"fixed": Field(fixed, static=True),
                                                  "loads": Field(loads, static=True)}, sets=sets,
                  meta={"dimension": 3})
    view = view_of(scene, sets=True, arrows="loads")
    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        _Actors(view, plotter, 0, size=(300, 200))
        cone = pv.Cone(center=(-0.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0), height=1.0, radius=0.35, resolution=12)
        assert plotter.actors["fixed"].mapper.dataset.n_points == 12 * cone.n_points
        arrows = plotter.actors["arrows loads"].mapper.dataset
        assert arrows.n_points == 2 * pv.Arrow().n_points
        assert arrows.bounds[4] == pytest.approx(mesh.nodes[-2:, 2].min())   # along -z, ending on the nodes
        legend = sorted((name for name in plotter.actors if name.startswith("legend ")), key=lambda k: int(k[7:]))
        last = plotter.actors[legend[-1]].GetInput()
    finally:
        plotter.close()
    assert len(legend) < len(view.legend(0)) == 14 and last == f"... and {14 - len(legend) + 1} more"
    assert dj.view.shot(scene, tmp_path / "rotations.png", size=(300, 200)).is_file()
