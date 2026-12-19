"""The scene of the contacts in 3D and of a load path, and their drawing (step V of the plan
``docs/plans/2026-11-24-contact.md``; decision ``docs/decisions/2026-11-25-scene-schema-2.md``): the schema
``dyna_jax-scene/2``.

Without rendering: the statuses of the pairs from their pressure (open where it is zero; closed without friction,
stuck or sliding with it), a node in two pairs showing its pair of largest pressure; the tangential tractions and the
slips on the slave nodes; the scene of a load path, a step per increment (kind ``"increment"``, numbered 1, 2, ...),
each increment the scene of its values alone (no friction: no history), its imposed displacements and its rigid plane
moved by the path; the refusals (several cases on a path, one increment taken out of it, ``steps=`` that names no
number per increment); the rigid sphere in ``meta["contacts"]`` and moved by a path, written and read back; the
staging of the sphere (an arc in 2D, a cage of parallels and meridians in 3D, on the sphere and in the box of the
model), the outward normals of the skin (hex8, tet4, hex20) that lift the arrows along the surface, the arrows of the
tangential tractions (a force: their tip on the node, green). Marked ``render``, under the probe of
``conftest.py``: the arrows and the sphere in a plotter, lifted above the surface, and in a vector figure of a planar
scene; no plotter left open.
"""
import dataclasses

import numpy as np
import pytest
import jax
import jax.numpy as jnp

import dyna_jax as dj
from box import box, rectangle
from dyna_jax.analysis import static_analysis
from dyna_jax.exchange import read_scene, write_scene
from dyna_jax.view import _matplotlib as figures
from dyna_jax.view._look import ANNOTATION_COLORS, _look
from dyna_jax.view._staging import _cylinder, _glyph_ends, _Glyphs, _lifted, _Lines, _skin_normals, _sphere, _View
from test_render import drawn

STATUS = ("open", "closed", "stuck", "sliding")


def view_of(scene, **options):
    return _View(scene, _look(scene, options))


def polymer(mesh, hypothesis="plane_strain"):
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=200.0, nu=0.3)
    if hypothesis is not None:
        setup.elements("body", formulation=hypothesis)
    return setup


@pytest.fixture(scope="module")
def roller():
    """``(mesh, structure, centres, history)``: a block 4 x 1 of 20 x 4 quad4 (plane strain, held at its base y = -1)
    whose top y = 0 is pressed by a rigid cylinder of radius 3 ("roller", friction 0.3), then rolled along x on a path
    of 8 increments (the first two press it, the others drag it: stuck and sliding pairs); its top is also the slave
    of a frictionless contact "lid" against a rigid plane 2 above, always open: every slave node is in two pairs."""
    mesh = rectangle(20, 4, 4.0, 1.0, origin=(-2.0, -1.0))
    setup = polymer(mesh)
    setup.displacement("base", nodes="y0", x=0.0, y=0.0)
    setup.rigid("roller", shape="sphere", point=(-1.0, 3.0), radius=3.0)
    setup.rigid("lid", point=(0.0, 2.0), normal=(0.0, -1.0))
    setup.contact("touch", slave="y1", master="roller", friction=0.3)
    setup.contact("cover", slave="y1", master="lid")
    structure = setup.build()
    t = np.linspace(0.0, 1.0, 8)
    centres = np.stack([-1.0 + 1.5 * np.maximum(t - 0.25, 0.0) / 0.75,
                        3.0 - 0.02 * np.minimum(t / 0.25, 1.0)], axis=1)
    history = static_analysis(structure, None, {"roller.point": jnp.asarray(centres)})
    return mesh, structure, centres, history


def test_the_statuses_tractions_and_slips_on_the_slave_nodes(roller):
    """``contact_status`` from the pressure (open where it is zero; with friction the status of the pair, stuck or
    sliding), the codes of the schema; each slave node is in a pair of each contact and shows the pair of the roller,
    of the largest pressure where it is closed, of the smallest gap where both are open; its traction and slip are
    those of that pair; NaN and -1 off the pairs. Without friction, closed (a frictionless contact pressed alone)."""
    mesh, structure, centres, history = roller
    scene = dj.view.scene(structure, history)
    status = scene.fields["contact_status"]
    assert status.categories == STATUS and status.values.dtype == np.int8
    nodes = structure.contact_nodes
    half = nodes.size // 2
    assert np.array_equal(nodes[:half], nodes[half:])                       # two pairs per slave node
    state = jax.tree.map(np.asarray, history.contact)
    others = np.setdiff1d(np.arange(mesh.n_nodes), nodes)
    seen = set()
    for k in range(len(centres)):
        pressure, gap = state.pressure[k], state.gap[k]
        assert not np.any(pressure[half:]) and np.all(gap[half:] > 1.9)    # the lid: open
        lead = np.where((pressure[:half] >= pressure[half:]) & (gap[:half] <= gap[half:]), np.arange(half),
                        np.arange(half, 2 * half))
        assert np.array_equal(lead, np.arange(half))                         # the roller's pairs everywhere
        code = np.where(pressure[:half] > 0.0, state.status[k, :half] + 1, 0)
        assert np.array_equal(status.values[k, nodes[:half]], code)
        assert np.all(status.values[k, others] == -1)
        for name, values in (("contact_traction", state.traction), ("contact_slip", state.slip)):
            f = scene.fields[name].values
            assert f.shape == (len(centres), mesh.n_nodes, 2) and np.all(np.isnan(f[k, others]))
            assert np.array_equal(f[k, nodes[:half]], values[k, :half])
        sliding = code == 3
        traction = state.traction[k, :half]
        np.testing.assert_allclose(np.linalg.norm(traction[sliding], axis=1), 0.3 * pressure[:half][sliding],
                                   rtol=1e-9)
        seen |= set(code.tolist())
    assert seen == {0, 2, 3}                                                 # open, stuck and sliding met
    # frictionless: closed where the pressure is positive (Lagrange: the gap of a closed pair is zero to the
    # round-off, of either sign, which the rule of the schema /1, closed where the gap is negative, misread)
    pressed = polymer(rectangle(8, 4, 1.0, 0.5))
    pressed.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    pressed.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    pressed.contact("touch", slave="y0", master="floor", method="lagrange")
    model = pressed.build()
    result = static_analysis(model)
    codes = dj.view.scene(model, result).fields["contact_status"].values[0, model.contact_nodes]
    assert np.array_equal(codes, (np.asarray(result.contact.pressure) > 0.0).astype(np.int8))
    assert np.all(codes == 1) and np.max(np.abs(np.asarray(result.contact.gap))) < 1e-15


def test_the_scene_of_a_load_path(roller, tmp_path):
    """A step per increment (kind ``"increment"``, numbered 1 to n), its Newton iterations in its data; ``steps=``
    names the increments by values or by a number of the path; the rigid cylinder of each increment in
    ``master["steps"]`` (the declared one in the master), the open plane without them; written and read back."""
    mesh, structure, centres, history = roller
    scene = dj.view.scene(structure, history)
    n = len(centres)
    assert scene.steps.tolist() == list(range(1, n + 1))
    assert scene.meta["steps"] == {"kind": "increment", "label": "increment", "unit": "",
                                   "data": [{"iterations": int(i)} for i in np.asarray(history.iterations)]}
    touch, cover = scene.meta["contacts"]
    assert touch["master"]["kind"] == "sphere" and touch["master"]["point"] == [-1.0, 3.0]
    assert touch["master"]["radius"] == 3.0 and len(touch["master"]["steps"]) == n
    for k, moved in enumerate(touch["master"]["steps"]):
        assert moved == {"point": centres[k].tolist(), "radius": 3.0}
    assert (touch["method"], touch["sliding"], touch["friction"], touch["penalty"]) == ("penalty", "small", 0.3, 10.0)
    assert cover["master"] == {"kind": "plane", "point": [0.0, 2.0], "normal": [0.0, -1.0]}
    assert cover["friction"] is None
    named = dj.view.scene(structure, history, steps={"x": centres[:, 0]})
    assert named.meta["steps"]["label"] == "x" and named.steps.tolist() == list(range(1, n + 1))   # not increasing
    assert [d["x"] for d in named.meta["steps"]["data"]] == centres[:, 0].tolist()
    assert view_of(named, warp=1.0).title(4) == "x = -0.357143 (5/8)"
    assert view_of(scene, warp=1.0).title(4) == f"increment 5/{n}"
    given = dj.view.scene(structure, history, steps={"increment": np.linspace(0.25, 2.0, n)})
    assert view_of(given, warp=1.0).title(0) == "increment = 0.25 (1/8)"            # named, not numbered
    back = read_scene(write_scene(scene, tmp_path / "path.vtkhdf", precision="float64"))
    assert back.meta == scene.meta and back.steps.tolist() == scene.steps.tolist()
    for name, field in scene.fields.items():
        np.testing.assert_array_equal(back.fields[name].values, field.values)
        assert back.fields[name].categories == field.categories


def test_each_increment_of_a_frictionless_path_is_the_scene_of_its_values():
    """A block pressed by its top (``press.y``) on a rigid line that rises (``floor.point``), both on the path: each
    increment of the scene equals the scene of the analysis of its values alone (no friction: no history), its
    imposed displacements, its stresses, its contact fields, and the line where it put it; ``steps="press.y"`` labels
    the increments by the number of the path."""
    mesh = rectangle(6, 3, 1.0, 0.5)
    setup = polymer(mesh)
    setup.displacement("press", nodes="y1", x=0.0, y=0.0)
    setup.rigid("floor", point=(0.0, -1e-3), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor")
    structure = setup.build()
    press = -2e-3 * np.arange(1, 5)
    floors = np.stack([np.zeros(4), -1e-3 + 2e-4 * np.arange(4)], axis=1)
    path = {"press.y": jnp.asarray(press), "floor.point": jnp.asarray(floors)}
    scene = dj.view.scene(structure, static_analysis(structure, None, path, tol=1e-12), steps="press.y")
    assert scene.meta["steps"]["label"] == "press.y" and scene.steps.tolist() == [1.0, 2.0, 3.0, 4.0]   # decreasing
    assert not scene.fields["imposed"].static
    for k in range(4):
        values = {"press.y": press[k], "floor.point": jnp.asarray(floors[k])}
        alone = dj.view.scene(structure, static_analysis(structure, values, tol=1e-12))
        for name, field in alone.fields.items():
            if field.static:
                assert np.array_equal(field.values, scene.fields[name].values) or name == "imposed", name
                continue
            expected = field.values[0]
            scale = np.nanmax(np.abs(expected)) or 1.0
            np.testing.assert_allclose(scene.fields[name].values[k], expected, rtol=0, atol=1e-9 * scale,
                                       equal_nan=True, err_msg=name)
        assert scene.meta["contacts"][0]["master"]["steps"][k]["point"] == floors[k].tolist()
        assert alone.meta["contacts"][0]["master"]["point"] == floors[k].tolist()
        np.testing.assert_array_equal(scene.fields["imposed"].values[k], alone.fields["imposed"].values)
        assert scene.meta["steps"]["data"][k]["press.y"] == press[k]


def test_the_refusals_of_the_scene_of_a_path(roller):
    """Several cases on a path (``jax.vmap``) and one increment taken out of a path are refused with what to draw;
    ``steps=`` with a name that is not a number per increment of the path."""
    mesh, structure, centres, history = roller
    sweep = jax.vmap(static_analysis, in_axes=(None, 0, None))(
        structure, {"touch.friction": jnp.array([0.2, 0.3])}, {"roller.point": jnp.asarray(centres[:3])})
    with pytest.raises(ValueError, match=r"several cases on a load path .* draw one case, a step per increment: "
                                         r"scene\(structure, jax.tree.map\(lambda a: a\[i\], result\)\)"):
        dj.view.scene(structure, sweep)
    one = dj.view.scene(structure, jax.tree.map(lambda a: a[1], sweep))
    assert one.n_steps == 3 and one.meta["steps"]["kind"] == "increment"
    with pytest.raises(ValueError, match="one increment taken out of a load path"):
        dj.view.scene(structure, jax.tree.map(lambda a: a[2], history))
    with pytest.raises(ValueError, match=r"steps='roller.point': one number per increment is expected, got shape "
                                         r"\[8, 2\]"):
        dj.view.scene(structure, history, steps="roller.point")
    with pytest.raises(ValueError, match=r"steps='polymer.E' names a value given to each increment; it is not in "
                                         r"the path of the result \['roller.point'\]"):
        dj.view.scene(structure, history, steps="polymer.E")
    with pytest.raises(ValueError, match=r"'iterations' is a key of the data of each increment"):
        dj.view.scene(structure, history, steps={"iterations": np.arange(8.0)})


def test_a_rigid_sphere_in_3d_written_and_read_back(tmp_path):
    """A block under a rigid sphere: its name and its master in ``meta["contacts"]`` (no steps for one case), the
    statuses (no friction: closed), written in float32 and read back, the categories of the statuses kept; the legend
    names the contact by its declaration (task E6)."""
    mesh = box(4, 4, 2, 1.0, 1.0, 0.5)
    setup = polymer(mesh, None)
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.rigid("ball", shape="sphere", point=(0.5, 0.5, 2.5), radius=2.0)
    setup.contact("touch", slave="z1", master="ball")
    structure = setup.build()
    scene = dj.view.scene(structure, static_analysis(structure, {"ball.point": jnp.array([0.5, 0.5, 2.5 - 2e-3])}))
    entry, = scene.meta["contacts"]
    assert entry["master"] == {"kind": "sphere", "point": [0.5, 0.5, 2.5 - 2e-3], "radius": 2.0}
    assert entry["method"] == "penalty" and entry["friction"] is None and entry["name"] == "touch"
    codes = scene.fields["contact_status"].values[0, structure.contact_nodes]
    assert set(codes.tolist()) == {0, 1}
    back = read_scene(write_scene(scene, tmp_path / "ball.vtkhdf"))
    assert back.meta == scene.meta and back.fields["contact_status"].categories == STATUS
    np.testing.assert_array_equal(back.fields["contact_status"].values, scene.fields["contact_status"].values)
    model = dj.view.scene(structure)                                     # the model: the sphere drawn
    view = view_of(model, annotate="contacts")
    lines, = (item for item in view.primitives(0) if item.name == "contact 0 master")
    assert isinstance(lines, _Lines) and len(lines.segments) > 100
    assert [text for text, _, _ in view.legend(0)][-2:] == ["touch: slave nodes (25)", "touch: rigid sphere"]


def test_the_sphere_drawn_in_2d_and_3d():
    """`_sphere`: its points on the sphere (to the round-off) and in the box of the model widened by a tenth of its
    diagonal; in 2D an arc of its circle (z = 0), in 3D parallels about the point that faces the model (its pole, the
    lowest point of a sphere above a block: no segment through it) and meridians; a sphere away from the model drawn
    whole on the side that faces it."""
    extent = (np.array([-2.0, -1.0, 0.0]), np.array([2.0, 0.0, 0.0]))
    centre, radius = np.array([1.0, 2.98]), 3.0
    points, segments = _sphere(centre, radius, extent)
    margin = 0.1 * np.hypot(4.0, 1.0)
    assert segments.shape[1] == 2 and np.all(points[:, 2] == 0.0)
    np.testing.assert_allclose(np.linalg.norm(points[:, :2] - centre, axis=1), radius, rtol=1e-14)
    assert np.all(points[:, 1] <= margin + 1e-12) and np.all(np.abs(points[:, 0]) <= 2.0 + margin + 1e-12)
    assert np.all(np.linalg.norm(points[segments[:, 1]] - points[segments[:, 0]], axis=1) < 0.1)   # joined
    extent = (np.array([0.0, 0.0, -1.0]), np.array([4.0, 2.0, 0.0]))
    centre = np.array([1.0, 1.0, 5.0 - 0.01])
    points, segments = _sphere(centre, 5.0, extent)
    np.testing.assert_allclose(np.linalg.norm(points - centre, axis=1), 5.0, rtol=1e-14)
    margin = 0.1 * np.sqrt(21.0)
    assert np.all(points >= extent[0] - margin - 1e-12) and np.all(points <= extent[1] + margin + 1e-12)
    lowest = np.linalg.norm(points[:, :2] - centre[:2], axis=1)
    assert lowest.min() > 0.05                                              # the pole clear
    middles = (points[segments[:, 0]] + points[segments[:, 1]]) / 2
    assert np.all(np.linalg.norm(middles[:, :2] - centre[:2], axis=1) > 0.05)
    far, _ = _sphere(np.array([30.0, 1.0, 0.0]), 2.0, extent)               # away: its side that faces the model
    assert len(far) and np.all(far[:, 0] < 30.0) and np.all(np.linalg.norm(far - [30.0, 1.0, 0.0], axis=1) > 1.99)


def test_a_rigid_cylinder_in_3d_written_and_read_back(tmp_path):
    """A block under a rigid cylinder of axis y (given as (0, 2, 0)): its master in ``meta["contacts"]`` (its point, its
    unit axis and its radius; at each increment of a load path that moves it, ``master["steps"]``), written in float32
    and read back; the model drawn with the cylinder (`_Lines`) and the legend that names it."""
    mesh = box(4, 4, 2, 1.0, 1.0, 0.5)
    setup = polymer(mesh, None)
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.rigid("bolt", shape="cylinder", point=(0.5, 0.5, 2.5), axis=(0.0, 2.0, 0.0), radius=2.0)
    setup.contact("touch", slave="z1", master="bolt")
    structure = setup.build()
    scene = dj.view.scene(structure, static_analysis(structure, {"bolt.point": jnp.array([0.5, 0.5, 2.5 - 2e-3])}))
    entry, = scene.meta["contacts"]
    assert entry["master"] == {"kind": "cylinder", "point": [0.5, 0.5, 2.5 - 2e-3], "axis": [0.0, 1.0, 0.0],
                               "radius": 2.0}
    back = read_scene(write_scene(scene, tmp_path / "bolt.vtkhdf"))
    assert back.meta == scene.meta
    path = {"bolt.point": jnp.array([[0.5, 0.5, 2.5 - 1e-3], [0.5, 0.5, 2.5 - 2e-3]])}
    steps = dj.view.scene(structure, static_analysis(structure, None, path)).meta["contacts"][0]["master"]["steps"]
    assert steps == [{"point": [0.5, 0.5, 2.5 - d], "axis": [0.0, 1.0, 0.0], "radius": 2.0} for d in (1e-3, 2e-3)]
    view = view_of(dj.view.scene(structure), annotate="contacts")              # the model: the cylinder drawn
    lines, = (item for item in view.primitives(0) if item.name == "contact 0 master")
    assert isinstance(lines, _Lines) and len(lines.segments) > 100
    assert [text for text, _, _ in view.legend(0)][-2:] == ["touch: slave nodes (25)", "touch: rigid cylinder"]


def test_the_cylinder_drawn_in_3d():
    """`_cylinder`: its points at the radius from the axis (to the round-off), in the box of the model widened by a
    tenth of its diagonal, 13 circles across the axis over the span of that box and 16 generatrices, each of short
    segments (joined); a bolt through a plate kept whole; an oblique axis cut to the box; a cylinder away from the
    model drawn whole."""
    extent = (np.array([-30.0, -40.0, -3.75]), np.array([30.0, 40.0, 3.75]))      # a plate around a bolt along z
    point, radius = np.array([0.0, -1.3, 0.0]), 15.0
    points, segments = _cylinder(point, np.array([0.0, 0.0, 2.0]), radius, extent)
    np.testing.assert_allclose(np.hypot(points[:, 0], points[:, 1] + 1.3), radius, rtol=1e-14)
    margin = 0.1 * np.linalg.norm(extent[1] - extent[0])
    assert np.all(points >= extent[0] - margin - 1e-9) and np.all(points <= extent[1] + margin + 1e-9)
    assert len(segments) == 13 * 192 + 16 * 96
    np.testing.assert_allclose(np.unique(points[:, 2].round(9))[[0, -1]], [-3.75 - margin, 3.75 + margin])
    assert np.all(np.linalg.norm(points[segments[:, 1]] - points[segments[:, 0]], axis=1) < 1.0)   # joined
    extent = (np.array([0.0, 0.0, -1.0]), np.array([4.0, 2.0, 0.0]))
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    centre = np.array([1.0, 1.0, 0.5])
    points, segments = _cylinder(centre, 3.0 * axis, 0.8, extent)
    d = points - centre
    np.testing.assert_allclose(np.linalg.norm(d - np.outer(d @ axis, axis), axis=1), 0.8, rtol=1e-13)
    margin = 0.1 * np.sqrt(21.0)
    assert np.all(points >= extent[0] - margin - 1e-12) and np.all(points <= extent[1] + margin + 1e-12)
    assert 0 < len(segments) < 13 * 192 + 16 * 96                          # cut to the box
    far, segments = _cylinder(np.array([30.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2.0, extent)
    assert len(segments) == 13 * 192 + 16 * 96 and np.all(far[:, 0] > 27.9)


@pytest.mark.parametrize("cell", ["hex8", "tet4", "hex20"])
def test_the_outward_normals_of_the_skin(cell):
    """`_skin_normals` on a box (its faces of one cell): the normal of its face on a face node, inside none; the mean
    of the faces met at an edge or a corner; the middle nodes of a quadratic box too; on a deformed shape, the normal
    of the deformed face."""
    mesh = box(3, 2, 2, 1.5, 1.0, 1.0, cell_type="tet4" if cell == "tet4" else "hex8")
    mesh = mesh.with_degree(2) if cell == "hex20" else mesh
    scene = dj.view.scene(mesh)
    normals = _skin_normals(scene, scene.nodes)
    x = scene.nodes
    top = np.isclose(x[:, 2], 1.0) & (x[:, 0] > 1e-9) & (x[:, 0] < 1.5 - 1e-9) & (x[:, 1] > 1e-9) & (x[:, 1] < 1 - 1e-9)
    assert top.sum() >= 2 and np.allclose(normals[top], [0.0, 0.0, 1.0], atol=1e-12)
    inside = np.all((x > 1e-9) & (x < [1.5 - 1e-9, 1.0 - 1e-9, 1.0 - 1e-9]), axis=1)
    assert np.all(normals[inside] == 0.0)
    corner = np.flatnonzero(np.all(np.isclose(x, [1.5, 1.0, 1.0]), axis=1))
    assert normals[corner] @ np.ones(3) > 1.5 and np.all(normals[corner] > 0.2)    # the mean of three faces
    sheared = x + np.c_[0.2 * x[:, 2], np.zeros(len(x)), np.zeros(len(x))]        # the top moved along itself
    tilted = x.copy()
    tilted[:, 2] += 0.1 * x[:, 0] * x[:, 2]                                       # the top z = 1 + 0.1 x
    lifted = _skin_normals(scene, tilted)[top]
    np.testing.assert_allclose(lifted, np.tile([-0.1, 0.0, 1.0], (top.sum(), 1)) / np.sqrt(1.01), atol=1e-12)
    np.testing.assert_allclose(_skin_normals(scene, sheared)[top], normals[top], atol=1e-12)


def test_the_arrows_of_the_tangential_tractions(roller):
    """``arrows="contact_traction"``: a force (its tip on the node), green by default, on the nodes where the
    traction is not zero (none off the slave nodes: NaN); planar, no normals; in 3D the normals of the skin."""
    mesh, structure, centres, history = roller
    scene = dj.view.scene(structure, history)
    view = view_of(scene, arrows="contact_traction", annotate="contacts")
    arrows, = (item for item in view.primitives(7) if isinstance(item, _Glyphs))
    assert (arrows.name, arrows.anchor, arrows.color) == ("arrows contact_traction", "tip",
                                                          ANNOTATION_COLORS["contact_traction"])
    traction = np.asarray(history.contact.traction)[7, :structure.contact_nodes.size // 2]
    touching = structure.contact_nodes[:traction.shape[0]][np.linalg.norm(traction, axis=1) > 0]
    np.testing.assert_allclose(arrows.points[:, :2], view.points(7)[np.sort(touching), :2])
    assert arrows.normals is None
    roller_lines, = (item for item in view.primitives(7) if item.name == "contact 0 master")
    np.testing.assert_allclose(np.linalg.norm(roller_lines.points[:, :2] - centres[7], axis=1), 3.0, rtol=1e-14)
    first, = (item for item in view.primitives(0) if item.name == "contact 0 master")
    assert not np.allclose(first.points.mean(axis=0), roller_lines.points.mean(axis=0))     # moved with the path


@pytest.fixture(scope="module")
def ball():
    """A hex8 block 3 x 1 x 1 under a rigid ball of radius 4 (friction 0.3) pressed then dragged along x on a path of
    5 increments: the scene of its path."""
    mesh = box(12, 4, 4, 3.0, 1.0, 1.0, origin=(-1.5, 0.0, -1.0))
    setup = polymer(mesh, None)
    setup.displacement("base", nodes="z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("symmetry", nodes="y0", y=0.0)
    setup.rigid("ball", shape="sphere", point=(-0.5, 0.0, 4.0), radius=4.0)
    setup.contact("touch", slave="z1", master="ball", friction=0.3)
    structure = setup.build()
    t = np.linspace(0.0, 1.0, 5)
    centres = np.stack([-0.5 + np.maximum(t - 0.25, 0.0) / 0.75, 0.0 * t, 4.0 - 0.02 * np.minimum(t / 0.25, 1.0)],
                       axis=1)
    history = static_analysis(structure, None, {"ball.point": jnp.asarray(centres)})
    return structure, dj.view.scene(structure, history)


def test_the_arrows_in_3d_carry_the_normals_of_the_skin(ball):
    structure, scene = ball
    view = view_of(scene, arrows="contact_traction", annotate="contacts", warp=1.0)
    arrows, = (item for item in view.primitives(4) if isinstance(item, _Glyphs))
    cut = np.isclose(arrows.points[:, 1], 0.0)                     # on the plane of symmetry: its edge with the top
    assert cut.any() and not cut.all() and np.allclose(np.linalg.norm(arrows.normals, axis=1), 1.0)
    assert np.allclose(arrows.normals[~cut, 2], 1.0, atol=1e-2)                          # the top face, dented
    np.testing.assert_allclose(arrows.normals[cut][:, [1, 2]], np.tile([-1.0, 1.0], (cut.sum(), 1)) / np.sqrt(2.0),
                               atol=3e-2)
    # drawn lifted along the normal by the depth of the base of their tips below the tangent plane (the radius of
    # the tip, 0.12 L, along the surface), and framed there
    lift = np.sum((_lifted(arrows) - arrows.points) * arrows.normals, axis=1)
    c = np.abs(np.sum(arrows.directions * arrows.normals, axis=1)) / np.linalg.norm(arrows.directions, axis=1)
    np.testing.assert_allclose(lift, arrows.lengths * np.maximum(0.0, 0.12 * np.sqrt(1 - c ** 2) - 0.3 * c),
                               rtol=1e-12)
    assert np.all(c < 0.05) and np.all(lift > 0.1 * arrows.lengths)          # tangential: lifted by about 0.12 L
    np.testing.assert_allclose(_glyph_ends(arrows)[:len(arrows.points)], _lifted(arrows))
    loads = dataclasses.replace(arrows, directions=-arrows.normals)                  # across the surface: not lifted
    np.testing.assert_allclose(_lifted(loads), arrows.points)


@pytest.mark.render
def test_the_sphere_and_the_tangential_arrows_in_a_plotter_and_a_figure(ball, roller, plotters):
    """The cage of the sphere as lines, the arrows of the tractions green and lifted above the top face by the radius
    of their tips (3D); a vector figure of the planar roller: its arc and its arrows, their tips on the nodes, and the
    legend; no plotter left open."""
    structure, scene = ball
    plotter, _, _ = drawn(scene, step=4, size=(400, 300), field="contact_pressure", arrows="contact_traction",
                          annotate="contacts", warp=1.0)
    try:
        arrows = plotter.actors["arrows contact_traction"]
        assert arrows.prop.color.hex_rgb == ANNOTATION_COLORS["contact_traction"]
        top = scene.nodes[:, 2].max() + scene.fields["displacement"].values[4][:, 2].max()
        low = arrows.mapper.dataset.bounds[4]
        assert low > top - 0.05 * (arrows.mapper.dataset.bounds[1] - arrows.mapper.dataset.bounds[0])
        master = plotter.actors["contact 0 master"]
        assert master.mapper.dataset.n_lines > 100
        texts = [actor.input for name, actor in plotter.actors.items() if name.startswith("legend ")]
        assert "touch: rigid sphere" in texts and texts[-1].startswith("contact traction, largest ")
    finally:
        plotter.close()
    mesh, model, centres, history = roller
    planar = dj.view.scene(model, history)
    view = view_of(planar, field="contact_pressure", arrows="contact_traction", annotate="contacts", warp=1.0)
    fig, panel = figures._drawn_figure(view, 7, (3.5, None), 300, "auto")
    for item in view.primitives(7):
        assert panel.counts[item.name] == (len(item.segments) if isinstance(item, _Lines) else len(item.points))
    assert panel.counts["arrows contact_traction"] > 0 and panel.counts["contact 0 master"] > 100
    assert [t.get_text() for t in panel.legend.get_texts()] == [text for text, _, _ in view.legend(7)]
