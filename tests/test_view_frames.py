"""The local frames in the viewer (task MD5, decision ``docs/decisions/2026-12-15-view-frames.md``): the frames of
the materials (``Setup.assign(..., frame=)``, T03.4) and of the supports (``Setup.displacement(..., frame=)``, T05.4)
drawn as three arrows, x' red, y' green, z' blue, by ``view.show``, ``shot``, ``film`` and ``figure`` (``frames=``).

Without rendering: the directions and the places of the arrows against oracles written here in NumPy (the axes of a
frame turned by an angle, the radial and tangential directions from the coordinates of the cell centres and of the
nodes; the columns of the axes that the kernels read, ``Structure._frames``), the sample bounded on a large mesh, the
deformed shape, the model in plane and in axisymmetry (the axes in the plane of the view), the shells, the selection
(``on=``), the refusals, the file of the scene. The tests marked ``render`` render off screen: the image with the
frames differs from that without, and the image of a scene without ``frames=`` is the same bit for bit whether the
scene holds frames or not.
"""
import jax
import numpy as np
import pytest
from scipy.spatial import Delaunay

import dyna_jax as dj
from box import box, rectangle, tube
from dyna_jax.exchange import read_scene, write_scene
from dyna_jax.model import Mesh, Setup
from dyna_jax.view._look import TRIAD_COLORS, _look
from dyna_jax.view._scene import _spread
from dyna_jax.view._staging import FRAME_LENGTH, _View
from test_orthotropic import COMPOSITE, ORTHO

jax.config.update("jax_enable_x64", True)

#: Tolerance of the directions and of the places drawn against the oracles: round-off of one normalization (1e-12;
#: measured: 0 for the rectangular frames and the supports, 1.1e-16 for the cylindrical frame of the cells).
TOL = 1e-12


def drawn(scene, **options):
    """The arrows of the frames of a scene, ``{"x'": glyphs, ...}`` per name, at the first step, undeformed."""
    view = _View(scene, _look(scene, options))
    return view, {g.name: g for g in view.primitives(0) if g.name.startswith("frames")}


def centres(mesh):
    """The centre of each cell, the mean of its nodes, in the global order of the cells."""
    return np.concatenate([mesh.nodes[conn].mean(axis=1) for conn in mesh.cells.values()])


def turned_plate(angle, d=3, n=4):
    """A plate (a quad4 sheet in plane stress, or a hex8 block) of the composite, its fibres at ``angle`` about z in
    ``fibres`` on its second half and the first half left without frame; clamped on x0 and pulled on x1."""
    mesh = rectangle(n, 2, lx=4.0, ly=2.0) if d == 2 else tube(n, 2 * n, 2, 1.0, 2.0, 1.0, np.pi / 2)
    c, s = np.cos(angle), np.sin(angle)
    setup = Setup(mesh)
    if d == 2:
        setup.elements("all", formulation="plane_stress")
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("fibres", axes=[[c, s], [-s, c]] if d == 2 else [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    half = np.arange(mesh.n_cells // 2, mesh.n_cells)
    setup.assign("ply", cells=half, frame="fibres")
    setup.assign("ply", cells=np.arange(mesh.n_cells // 2), name="bare")
    setup.displacement("clamp", nodes="x0" if d == 2 else "start", **dict.fromkeys("xyz"[:d], 0.0))
    setup.force("pull", nodes="x1" if d == 2 else "end", x=1.0, total=True)
    return mesh, half, setup.build()


# ----------------------------------------------------------------------------------------- the directions drawn
def test_a_rectangular_frame_is_drawn_along_its_axes_at_the_centres_of_its_cells():
    """The fibres at 30 degrees on the second half of a 3D block: three arrows per sampled cell, at its centre, along
    the columns x_m, y_m, z_m of the axes that the kernels read (``Structure._frames``) and of the oracle in NumPy
    (x_m = (c, s, 0), y_m = (-s, c, 0), z_m = z), within 1e-12 (measured 0); only the cells of the frame; the
    colours are those of the triad; the length is the reference length times `FRAME_LENGTH`; the legend counts them."""
    angle = np.pi / 6
    mesh, half, structure = turned_plate(angle)
    scene = dj.view.scene(structure)
    view, arrows = drawn(scene, frames="fibres")
    expected = np.array([[np.cos(angle), np.sin(angle), 0.0], [-np.sin(angle), np.cos(angle), 0.0], [0, 0, 1.0]])
    R = np.asarray(structure._frames(structure.values)[0])                      # [n_cells, 3, 3], columns x_m, y_m, z_m
    item, = scene.meta["frames"]
    cells = np.asarray(item["cells"])
    assert (item["name"], item["kind"]) == ("fibres", "material") and np.isin(cells, half).all()
    assert cells.size == half.size and set(arrows) == {"frames fibres x'", "frames fibres y'", "frames fibres z'"}
    for k, letter in enumerate("xyz"):
        glyphs = arrows[f"frames fibres {letter}'"]
        assert np.abs(glyphs.points - centres(mesh)[cells]).max() < TOL
        assert np.abs(glyphs.directions - expected[k]).max() < TOL
        assert np.abs(glyphs.directions - R[cells][:, :, k]).max() < TOL
        assert glyphs.color == TRIAD_COLORS[k] and glyphs.shape == "arrow" and glyphs.anchor == "tail"
        assert np.allclose(glyphs.lengths, FRAME_LENGTH * view.length())
    assert view.legend(0)[-1] == (f"frame fibres ({half.size})", "#000000", "arrow")


def test_a_cylindrical_frame_is_drawn_along_the_directions_of_each_cell():
    """The radial, tangential and axial directions at the centre of each cell of a quarter tube, from its coordinates
    (radial = (x, y, 0) / r, tangential = z x radial, axial = z) in NumPy, within 1e-12 (measured 1.1e-16): they
    differ from cell to cell, which a single rectangular frame would not give."""
    mesh = tube(4, 8, 2, 1.0, 2.0, 1.0, np.pi / 2)
    setup = Setup(mesh)
    setup.material("wound", law=ORTHO, **COMPOSITE)
    setup.frame("hoop", shape="cylindrical", axis="z")
    setup.assign("wound", cells=np.arange(mesh.n_cells), frame="hoop")
    setup.displacement("clamp", nodes="start", x=0.0, y=0.0, z=0.0)
    scene = dj.view.scene(setup.build())
    _, arrows = drawn(scene, frames=True)
    where = centres(mesh)
    radial = where[:, :2] / np.linalg.norm(where[:, :2], axis=1, keepdims=True)
    radial = np.column_stack([radial, np.zeros(len(where))])
    up = np.tile([0.0, 0.0, 1.0], (len(where), 1))
    for k, direction in enumerate([radial, np.cross([0.0, 0.0, 1.0], radial), up]):
        glyphs = arrows[f"frames hoop {'xyz'[k]}'"]
        assert len(glyphs.points) == mesh.n_cells == 64
        assert np.abs(glyphs.points - where).max() < TOL and np.abs(glyphs.directions - direction).max() < TOL
    assert np.ptp(arrows["frames hoop x'"].directions[:, 0]) > 0.5                  # the radial direction turns


def test_the_frame_of_the_supports_is_drawn_at_the_nodes_it_holds():
    """A cylindrical frame and a rectangular one with axes per node (a rotation at each node) on supports: the
    arrows at the nodes of the displacements, along ``axes_at`` of the oracle (the radial and tangential directions of
    the coordinates in NumPy; the rows of the axes given), within 1e-12 (measured 0 for both); a node on the axis of
    a cylindrical frame (no radial direction) is left out, not drawn as NaN."""
    mesh = tube(3, 6, 1, 1.0, 2.0, 1.0, np.pi / 2)
    nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 2], 0.0))
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.assign("ply", cells=np.arange(mesh.n_cells))
    setup.frame("bore", shape="cylindrical", axis="z")
    setup.displacement("floor", nodes=nodes, x=0.0, y=0.0, frame="bore")
    scene = dj.view.scene(setup.build())
    item, = scene.meta["frames"]
    assert (item["name"], item["kind"]) == ("bore", "support") and np.array_equal(item["nodes"], nodes)
    _, arrows = drawn(scene, frames="bore")
    x = mesh.nodes[nodes]
    radial = np.column_stack([x[:, :2] / np.linalg.norm(x[:, :2], axis=1, keepdims=True), np.zeros(nodes.size)])
    assert np.abs(arrows["frames bore x'"].points - x).max() < TOL
    assert np.abs(arrows["frames bore x'"].directions - radial).max() < TOL
    assert np.abs(arrows["frames bore y'"].directions - np.cross([0, 0, 1.0], radial)).max() < TOL
    assert np.abs(arrows["frames bore z'"].directions - [0, 0, 1.0]).max() < TOL

    angles = np.linspace(0.0, 1.0, mesh.n_nodes)                                  # axes per node: rotated about z
    c, s = np.cos(angles), np.sin(angles)
    axes = np.zeros((mesh.n_nodes, 3, 3))
    axes[:, 0, 0], axes[:, 0, 1], axes[:, 1, 0], axes[:, 1, 1], axes[:, 2, 2] = c, s, -s, c, 1.0
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.assign("ply", cells=np.arange(mesh.n_cells))
    setup.frame("each", axes=axes)
    setup.displacement("floor", nodes=nodes, x=0.0, frame="each")
    scene = dj.view.scene(setup.build())
    _, arrows = drawn(scene, frames=True)
    for k in range(3):
        assert np.abs(arrows[f"frames each {'xyz'[k]}'"].directions - axes[nodes][:, k]).max() < TOL

    block = box(2, 2, 1)
    on_axis = Setup(block)
    on_axis.material("ply", law=ORTHO, **COMPOSITE)
    on_axis.assign("ply", cells=np.arange(block.n_cells))
    on_axis.frame("spindle", shape="cylindrical", axis="z")
    held = np.flatnonzero(np.isclose(block.nodes[:, 2], 0.0))
    on_axis.displacement("floor", nodes=held, z=0.0, frame="spindle")
    kept = dj.view.scene(on_axis.build()).meta["frames"][0]
    axis = held[np.hypot(block.nodes[held, 0], block.nodes[held, 1]) < 1e-12]
    assert axis.size == 1 and sorted(kept["nodes"]) == sorted(set(held) - set(axis))
    assert not np.isnan(np.asarray(kept["axes"])).any()


def fibre_axes(angle):
    """NumPy oracle: the rows x', y', z' of the fibres turned by ``angle`` about z, [3, 3]."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def test_the_axes_of_a_frame_named_by_a_value_follow_the_values_of_the_structure_and_of_the_result():
    """The axes drawn are those of the values of the structure, then of the result: the fibres declared at 0.4 rad
    are drawn at 0.4; ``static_analysis(values={"fibres.axes": 1.0 rad})`` is drawn at 1.0 (not at the declared
    angle); a sweep of 4 angles by ``jax.vmap`` draws at each step its own angle (``"per_step"``, axes [4, m, 3, 3]),
    the directions of the arrows of each step equal to the NumPy rows, x', y', z' at the centres, within 1e-12
    (measured 0 at the declared angle, at the angle of the result and at each of the 4 of the sweep).
    A frame shared by a material and by supports is drawn
    twice under its name (one entry per use), counted together in the legend."""
    mesh, half, structure = turned_plate(0.4)
    got = np.asarray(dj.view.scene(structure).meta["frames"][0]["axes"])
    assert np.abs(got - fibre_axes(0.4)).max() < TOL and got.shape == (half.size, 3, 3)
    one = fibre_axes(1.0)
    result = dj.analysis.static_analysis(structure, {"fibres.axes": one})
    item = dj.view.scene(structure, result).meta["frames"][0]
    assert not item.get("per_step") and np.abs(np.asarray(item["axes"]) - one).max() < TOL
    angles = np.array([0.0, 0.5, 1.0, 1.5])
    stack = np.stack([fibre_axes(a) for a in angles])
    swept = jax.vmap(lambda a: dj.analysis.static_analysis(structure, {"fibres.axes": a}))(stack)
    scene = dj.view.scene(structure, swept)
    item = scene.meta["frames"][0]
    assert item["per_step"] and np.asarray(item["axes"]).shape == (4, half.size, 3, 3)
    view = _View(scene, _look(scene, {"frames": True}))
    for step, angle in enumerate(angles):
        arrows = {g.name: g for g in view.primitives(step) if g.name.startswith("frames")}
        for k, letter in enumerate("xyz"):
            glyphs = arrows[f"frames fibres {letter}'"]
            assert np.abs(glyphs.directions - fibre_axes(angle)[k]).max() < TOL
    shared = Setup(tube(2, 4, 1, 1.0, 2.0, 1.0, np.pi / 2))
    shared.material("ply", law=ORTHO, **COMPOSITE)
    shared.frame("round", shape="cylindrical", axis="z")
    shared.assign("ply", cells=np.arange(shared._mesh.n_cells), frame="round")
    shared.displacement("planes", nodes=["start", "end"], y=0.0, frame="round")
    shared.displacement("ends", nodes=["z0", "z1"], z=0.0)
    scene = dj.view.scene(shared.build())
    assert [(f["name"], f["kind"]) for f in scene.meta["frames"]] == [("round", "material"), ("round", "support")]
    view, arrows = drawn(scene, frames="round")
    count = len(arrows["frames round x'"].points)
    assert count == 8 + len(scene.meta["frames"][1]["nodes"])
    assert view.legend(0)[-1][0] == f"frame round ({count})"


# ------------------------------------------------------------------------------------------ the sample
def covered(centres_, ids, bins=10):
    """The part of the ``bins`` x ``bins`` boxes over the box of ``centres_`` [n, 2] that hold one of ``ids``."""
    low, high = centres_.min(axis=0), centres_.max(axis=0)
    h, _, _ = np.histogram2d(centres_[ids, 0], centres_[ids, 1], bins=bins, range=list(zip(low, high)))
    return np.count_nonzero(h) / bins ** 2


def test_the_number_of_arrows_is_bounded_on_a_large_mesh():
    """3600 cells (60 x 60) in a frame: at most 200 samples per use by default, `view.scene(frames=n)` sets the bound,
    None keeps none; the samples are cells of the frame, increasing, one arrow per sample (200 of them: 196, the
    boxes of a 14 x 14 grid, measured); a frame used by a material and by supports is bounded at each use (two
    items of at most 200); a small region keeps all its cells."""
    mesh = rectangle(60, 60, lx=6.0, ly=6.0)
    setup = Setup(mesh)
    setup.elements("all", formulation="plane_stress")
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("fibres", axes=[[0.6, 0.8], [-0.8, 0.6]])
    setup.assign("ply", cells=np.arange(mesh.n_cells), frame="fibres")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, frame="fibres")
    structure = setup.build()
    scene = dj.view.scene(structure)
    cells = np.asarray(scene.meta["frames"][0]["cells"])
    assert 150 < cells.size <= 200 and (np.diff(cells) > 0).all()
    assert [f["kind"] for f in scene.meta["frames"]] == ["material", "support"]
    _, arrows = drawn(scene, frames=True)
    assert len(arrows["frames fibres x'"].points) == cells.size + len(scene.meta["frames"][1]["nodes"])
    assert len(dj.view.scene(structure, frames=50).meta["frames"][0]["cells"]) <= 50
    assert "frames" not in dj.view.scene(structure, frames=None).meta
    with pytest.raises(ValueError, match="frames is the most samples"):
        dj.view.scene(structure, frames=0)
    mesh, half, small = turned_plate(0.1, n=2)
    assert len(dj.view.scene(small).meta["frames"][0]["cells"]) == half.size < 200


def test_the_samples_cover_the_region_whatever_the_numbering_of_the_cells():
    """The sample is one cell per box of a grid over the centres (`_spread`), not every k-th cell of the numbering,
    which folds on a structured mesh (the numbering runs along the lines: 22 % of the boxes of a 10 x 10 grid
    covered on a 100 x 100 sheet and 11 % on a 199 x 199 one, measured with the evenly spaced sample this replaces).
    Part of the 10 x 10 boxes holding a sample, at most 200 samples, deterministic: 1.00 (196 samples) on the
    60 x 60, 100 x 100 and 199 x 199 sheets, 0.95 (196) on 5976 triangles of a Delaunay mesh of random points; at
    least 0.9 asked; a sample of the cells of a half of the sheet covers that half (1.00 of the boxes of its own)."""
    for n in (60, 100, 199):
        c = rectangle(n, n).cell_centers()[:, :2]
        ids = _spread(c, np.arange(len(c)), 200)
        assert ids.size <= 200 and covered(c, ids) >= 0.9, n
        assert np.array_equal(ids, _spread(c, np.arange(len(c)), 200))
    points = np.random.default_rng(1).random((3000, 2))
    mesh = Mesh(points, {"tri3": Delaunay(points).simplices})
    c = mesh.cell_centers()[:, :2]
    ids = _spread(c, np.arange(len(c)), 200)
    assert ids.size <= 200 and covered(c, ids) >= 0.9
    c = rectangle(100, 100).cell_centers()[:, :2]
    half = np.flatnonzero(c[:, 0] < 0.5 * c[:, 0].max())
    ids = _spread(c, half, 200)
    assert ids.size <= 200 and np.isin(ids, half).all() and c[ids, 0].max() < 0.5 * c[:, 0].max()
    assert covered(c[half], np.searchsorted(half, ids)) >= 0.9


def test_a_frame_whose_samples_all_lie_on_its_axis_is_not_written():
    """box(3, 3, 1) with a cylindrical frame whose axis z goes through (1.5, 1.5), on the one cell at the centre: its
    only sample is on the axis (NaN), so the scene writes no entry (and no ``meta["frames"]``), and ``frames=True``
    is refused saying so, not an array of size 0 (the crash of the review)."""
    mesh = box(3, 3, 1, lx=3.0, ly=3.0, lz=1.0)
    setup = Setup(mesh)
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("round", shape="cylindrical", origin=(1.5, 1.5, 0.0), axis="z")
    middle = mesh.cells_where(lambda x, y, z: (abs(x - 1.5) < 0.1) & (abs(y - 1.5) < 0.1))
    assert middle.size == 1
    setup.assign("ply", cells=middle, frame="round", name="middle")
    setup.assign("ply", cells=np.setdiff1d(np.arange(mesh.n_cells), middle), name="rest")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    scene = dj.view.scene(setup.build())
    assert "frames" not in scene.meta
    with pytest.raises(ValueError, match="no local frame"):
        dj.view.show(scene, frames=True)


# ------------------------------------------------------------------------- deformed, plane, shells, selection
def test_the_arrows_follow_the_deformed_shape():
    """With a displacement the arrows start from the deformed centres of the cells (the mean of their displaced
    nodes) and from the displaced nodes, along the same axes: the points of the view at the step (warp 1), within
    1e-12 (measured 0); the directions do not change."""
    mesh, half, structure = turned_plate(0.3)
    scene = dj.view.scene(structure, dj.analysis.static_analysis(structure))
    view, arrows = drawn(scene, frames=True, warp=1.0)
    points = view.points(0, 1.0)
    assert np.abs(points - mesh.nodes).max() > 1e-6
    cells = np.asarray(scene.meta["frames"][0]["cells"])
    moved = np.concatenate([points[conn].mean(axis=1) for conn in mesh.cells.values()])[cells]
    assert np.abs(arrows["frames fibres x'"].points - moved).max() < TOL
    undeformed = drawn(scene, frames=True, warp=None)[1]
    assert np.abs(undeformed["frames fibres x'"].points - centres(mesh)[cells]).max() < TOL
    assert np.abs(undeformed["frames fibres x'"].directions - arrows["frames fibres x'"].directions).max() == 0.0


def test_a_planar_model_draws_two_arrows_and_an_axisymmetric_one_the_radius_and_the_axis():
    """Plane stress: x' and y' of the frame in the plane (the normal z' is out of the view: no arrow), along
    (c, s) and (-s, c); axisymmetric: the radius and the axis of revolution, x' = (1, 0) and z' = (0, 1) in the
    (r, z) plane, the hoop direction y' (out of the plane) not drawn; within 1e-12 (measured 0)."""
    angle = 0.5
    mesh, _, structure = turned_plate(angle, d=2)
    scene = dj.view.scene(structure)
    _, arrows = drawn(scene, frames=True)
    assert set(arrows) == {"frames fibres x'", "frames fibres y'", "frames fibres z'"}
    assert len(arrows["frames fibres z'"].points) == 0
    assert np.abs(arrows["frames fibres x'"].directions - [np.cos(angle), np.sin(angle), 0.0]).max() < TOL
    assert np.abs(arrows["frames fibres y'"].directions - [-np.sin(angle), np.cos(angle), 0.0]).max() < TOL
    assert (arrows["frames fibres x'"].points[:, 2] == 0.0).all()

    meridian = rectangle(4, 2, lx=1.0, ly=2.0, origin=(1.0, 0.0))
    setup = Setup(meridian)
    setup.elements("all", formulation="axisymmetric")
    setup.material("wound", law=ORTHO, **COMPOSITE)
    setup.frame("revolution", shape="cylindrical")
    setup.assign("wound", cells=np.arange(meridian.n_cells), frame="revolution")
    setup.displacement("base", nodes="y0", y=0.0)
    _, arrows = drawn(dj.view.scene(setup.build()), frames=True)
    assert len(arrows["frames revolution x'"].points) == len(arrows["frames revolution z'"].points) == 8
    assert len(arrows["frames revolution y'"].points) == 0
    assert np.abs(arrows["frames revolution x'"].directions - [1.0, 0.0, 0.0]).max() < TOL
    assert np.abs(arrows["frames revolution z'"].directions - [0.0, 1.0, 0.0]).max() < TOL


def test_the_frame_of_a_shell_support_is_drawn_and_the_selection_keeps_to_what_is_shown():
    """A plate of shells whose edge is held in a rotated frame: its arrows at the nodes of the edge, along the rows of
    the axes (1e-12, measured 0). ``on=`` keeps the arrows of the nodes and of the cells shown (the sample of a frame
    of the materials restricted to a cell set); the legend counts what is shown."""
    mesh = rectangle(4, 2, lx=4.0, ly=2.0)
    angle = 0.7
    c, s = np.cos(angle), np.sin(angle)
    axes = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
    setup = Setup(mesh)
    setup.elements("plate", formulation="shell", thickness=0.1)
    setup.material("steel", law="isotropic_elastic", E=210e3, nu=0.3)
    setup.assign("steel", cells=np.arange(mesh.n_cells))
    setup.frame("edge", axes=axes)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0, frame="edge")
    scene = dj.view.scene(setup.build())
    _, arrows = drawn(scene, frames="edge")
    for k in range(3):
        assert np.abs(arrows[f"frames edge {'xyz'[k]}'"].directions - np.array(axes)[k]).max() < TOL
    assert len(arrows["frames edge x'"].points) == np.count_nonzero(np.isclose(mesh.nodes[:, 0], 0.0))

    mesh, half, structure = turned_plate(0.2, d=2)
    scene = dj.view.scene(structure)
    scene = type(scene)(scene.nodes, scene.cells, scene.steps, scene.fields, {"cell": {"LOW": half[:3]}}, scene.meta)
    view, arrows = drawn(scene, frames=True, on=("cell", "LOW"))
    assert len(arrows["frames fibres x'"].points) == 3 and view.legend(0)[-1][0] == "frame fibres (3)"


# ------------------------------------------------------------------------------------------ the option
def test_the_option_is_checked_and_a_scene_without_frames_refuses_it():
    """True (all), a name, a list, False and None; a scene that holds none refuses True and a name, saying how to
    have one; an unknown name lists those of the scene; a number is a TypeError."""
    scene = dj.view.scene(turned_plate(0.1)[2])
    assert _look(scene, {}).frames == () and _look(scene, {"frames": False}).frames == ()
    assert _look(scene, {"frames": True}).frames == _look(scene, {"frames": ["fibres"]}).frames == ("fibres",)
    with pytest.raises(ValueError, match=r"no frame 'bolts' in the scene; it holds \['fibres'\]"):
        _look(scene, {"frames": "bolts"})
    with pytest.raises(TypeError, match="frames is True, False, None, the name of a frame or a list"):
        _look(scene, {"frames": 3})
    none = dj.view.scene(Mesh(*(lambda m: (m.nodes, m.cells))(rectangle(2, 2))))
    with pytest.raises(ValueError, match="frames=True, and the scene holds no local frame"):
        _look(none, {"frames": True})
    with pytest.raises(ValueError, match="no frame 'fibres'"):
        _look(none, {"frames": "fibres"})


def test_the_frames_survive_the_file_of_the_scene(tmp_path):
    """``write_scene`` then ``read_scene``: the samples and the axes of ``meta["frames"]`` come back equal (JSON, to
    the digits written: 1e-15, measured 0), and the arrows drawn from the file are those of the scene to the float32
    of its nodes (1e-6)."""
    pytest.importorskip("h5py")
    scene = dj.view.scene(turned_plate(0.4)[2])
    write_scene(scene, tmp_path / "frames.vtkhdf")
    back = read_scene(tmp_path / "frames.vtkhdf")
    a, b = scene.meta["frames"][0], back.meta["frames"][0]
    assert (a["name"], a["kind"], a["cells"]) == (b["name"], b["kind"], b["cells"])
    assert np.abs(np.asarray(a["axes"]) - np.asarray(b["axes"])).max() < 1e-15
    again, first = (drawn(s, frames=True)[1]["frames fibres y'"].points for s in (back, scene))
    gap = again - first
    assert np.abs(gap).max() < 1e-6                         # the nodes are written in float32: 4e-8 measured


# --------------------------------------------------------------------------------------------- the images
@pytest.mark.render
def test_the_frames_are_in_the_image_only_when_asked(tmp_path):
    """``shot`` in 3D (pyvista), in 2D as a PNG and as a vector figure (matplotlib: PDF), and the film of a result:
    the image with ``frames=True`` differs from the one without (more than 20 pixels), and the one without is the
    same bit for bit whether the scene holds frames or not (``frames=None`` of ``view.scene``), the image of a scene
    unchanged by this task. Measured: 20642 pixels differ in the 3D image of 320 x 240 (asked: more than 20)."""
    from PIL import Image

    structure = turned_plate(0.3)[2]
    kept, bare = dj.view.scene(structure), dj.view.scene(structure, frames=None)
    paths = {name: tmp_path / f"{name}.png" for name in ("with", "without", "bare")}
    dj.view.shot(kept, paths["with"], frames=True, size=(320, 240))
    dj.view.shot(kept, paths["without"], size=(320, 240))
    dj.view.shot(bare, paths["bare"], size=(320, 240))
    images = {name: np.asarray(Image.open(path)) for name, path in paths.items()}
    assert np.array_equal(images["without"], images["bare"])
    assert np.count_nonzero(np.any(images["with"] != images["without"], axis=-1)) > 20

    flat = dj.view.scene(turned_plate(0.3, d=2)[2])
    pdf = dj.view.shot(flat, tmp_path / "frames.pdf", frames=True)
    assert pdf.stat().st_size > 1000
    result = dj.analysis.static_analysis(turned_plate(0.3, d=2)[2])
    gif = dj.view.film(dj.view.scene(turned_plate(0.3, d=2)[2], result), tmp_path / "f.gif", frames=True,
                       size=(160, 120))
    assert gif.exists()
    assert dj.view.figure(flat, frames="fibres") is not None


def test_what_the_review_found():
    """np.bool_ is accepted as a bool; ``frames=0`` is refused for a mesh alone too; a selection that holds no
    sample leaves no legend line and the solid opaque (opacity 1.0)."""
    mesh, half, structure = turned_plate(0.2)
    scene = dj.view.scene(structure)
    assert _look(scene, {"frames": np.array(["fibres"])}).frames == ("fibres",)
    assert _look(scene, {"frames": np.True_}).frames == ("fibres",) and _look(scene, {"frames": np.False_}).frames == ()
    with pytest.raises(ValueError, match="frames is the most samples"):
        dj.view.scene(rectangle(2, 2), frames=0)
    bare = np.setdiff1d(np.arange(mesh.n_cells), half)
    scene = type(scene)(scene.nodes, scene.cells, scene.steps, scene.fields, {"cell": {"BARE": bare}}, scene.meta)
    view, arrows = drawn(scene, frames=True, on=("cell", "BARE"))
    assert not len(arrows["frames fibres x'"].points) and view.opacity == 1.0
    assert not any(text.startswith("frame ") for text, _, _ in view.legend(0))
    assert _View(scene, _look(scene, {"frames": True})).opacity < 1.0


def test_the_repr_of_a_scene_with_frames_stays_short():
    """``repr(scene)`` writes the long lists of ``meta`` as their length: a frame of 3600 cells has a repr of less than
    4000 characters (measured 2909, 2798 without the frame, against 11.8k when the samples were written in full)."""
    mesh = rectangle(60, 60)
    setup = Setup(mesh)
    setup.elements("all", formulation="plane_stress")
    setup.material("ply", law=ORTHO, **COMPOSITE)
    setup.frame("fibres", axes=[[0.6, 0.8], [-0.8, 0.6]])
    setup.assign("ply", cells=np.arange(mesh.n_cells), frame="fibres")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    scene = dj.view.scene(setup.build())
    assert len(scene.meta["frames"][0]["cells"]) > 100
    assert len(repr(scene)) < 4000 and "list of" in repr(scene)
