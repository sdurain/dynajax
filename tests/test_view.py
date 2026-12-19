"""The viewer's foundations (step 0 of the viewer plan): ``import dyna_jax`` loads none of the viewer's libraries,
the render probe of ``conftest.py`` reports each way a render subprocess fails, and pyvista exports an
interactive HTML page off screen (the notebook backend ``html``, from trame-pyvista).

The scene of a model or of its results, ``view.scene(structure, result)`` (step D; step C2 of the plan of the
setup), below the render tests: the fields of a model built by ``Setup`` (cell types, parts of its tree, materials
of its cells, supports, loads, imposed displacements) and ``meta["contacts"]``, and those of a mesh alone; the
fields and steps of each kind of result (a static case, cases grouped by ``jax.vmap`` over named values, real modes,
complex modes), the stresses of the values of the result, the extra fields, the file round
trip, the refusals. The references are independent of ``view.scene``: the arrays of the results read directly, the
dofs by their global index, loads and a uniaxial tension in closed form, a phase found by brute force, a single
case solved apart from the sweep.
The tests of ``show``, ``shot`` and ``film`` (step E) are in ``test_render.py``.
"""
import re
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import _probe_render

import dyna_jax as dj
from box import box, rectangle
from devices import on_the_gpu
from disc import disc
from dyna_jax.analysis import ModalResult, modal_analysis, modal_settings, static_analysis
from dyna_jax.elements import materials
from dyna_jax.exchange import Field, Scene
from dyna_jax.model import Assembly, Part, PartDefinition, ProductTree, Setup, Zone
from helpers import clamped_beam, stack

ROOT = Path(__file__).resolve().parents[1]

#: The libraries of the viewer and of the scene files: optional, imported inside the functions that use them.
VIEWER_LIBRARIES = ("pyvista", "vtk", "vtkmodules", "h5py", "ipywidgets", "trame", "matplotlib")


def test_importing_dyna_jax_loads_no_viewer_library():
    """In a fresh interpreter (the tests' process may already hold them): ``import dyna_jax`` imports the package
    ``view`` but neither pyvista, vtk, h5py, trame (any of its distributions), ipywidgets nor matplotlib (which
    `view.Style` imports only to read a colour name or find a font)."""
    code = ("import sys, dyna_jax; print(dyna_jax.__file__); print('dyna_jax.view' in sys.modules); "
            "print(' '.join(sorted({name.split('.')[0] for name in sys.modules})))")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300,
                          check=True)
    origin, view, modules = done.stdout.strip().splitlines()
    assert Path(origin).resolve().parents[1] == ROOT                 # this checkout's dyna_jax
    assert view == "True"
    loaded = [name for name in modules.split() if name.startswith(VIEWER_LIBRARIES)]
    assert loaded == []


def test_the_render_probe_reports_how_the_subprocess_failed():
    """The probe's verdicts without rendering: an abort (what VTK does without a display), an exit code with
    the last line of stderr, a success that writes no image, a hang; and None for a written image."""
    no_core = "import resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); "
    assert "killed by SIGABRT" in _probe_render(code=no_core + "import os; os.abort()")
    reason = _probe_render(code="import sys; sys.exit('bad X server connection')")
    assert "exit code 1; bad X server connection" in reason
    assert "no image written" in _probe_render(code="pass")
    assert "rendered nothing in 1 s" in _probe_render(timeout=1, code="import time; time.sleep(60)")
    assert _probe_render(code="import sys, pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'png')") is None


@pytest.mark.render
def test_pyvista_exports_an_interactive_html_page_off_screen(tmp_path):
    """``plotter.trame.export_html`` (what ``Plotter.export_html``, deprecated in pyvista 0.49, calls): a
    self-contained vtk.js page of about 1 MB, the page the notebook backend ``html`` puts in the cell."""
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("trame_pyvista")
    sphere = pv.Sphere()
    sphere["height"] = sphere.points[:, 2]
    plotter = pv.Plotter(off_screen=True, window_size=(320, 240))
    try:
        plotter.add_mesh(sphere, scalars="height")
        plotter.trame.export_html(tmp_path / "sphere.html")
    finally:
        plotter.close()
    page = (tmp_path / "sphere.html").read_text()
    assert len(page) > 100_000 and "<html" in page.lower() and "vtk" in page.lower()


# ------------------------------------------------------------------------------------------ view.scene (step D)
E, NU = 1000.0, 0.3


def nodal(structure, free_vector):
    """A free-dof vector [n_free] as a nodal field [n_nodes, d], by the global index of each free dof (the
    reference of ``dofmap.expand``)."""
    full = np.zeros(structure.dofmap.n_dofs, dtype=np.asarray(free_vector).dtype)
    full[structure.dofmap.free] = np.asarray(free_vector)
    return full.reshape(structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)


def planar(mesh, hypothesis="plane_strain"):
    """A `Setup` of a planar mesh: the material ``polymer`` (E, NU) and the elements of every cell."""
    setup = Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("body", formulation=hypothesis)
    return setup


def two_blocks(penalty=20.0):
    """The upper block on the lower one, its bottom (the slave) on the top of the lower one (the master)."""
    mesh = stack(rectangle(5, 2, 1.0, 1.0, origin=(0.0, -1.0)), rectangle(3, 2, 1.0, 1.0))
    setup = planar(mesh)
    setup.displacement("sides", nodes=["lower_x0", "upper_x0"], x=0.0)
    setup.displacement("base", nodes="lower_y0", y=0.0)
    setup.displacement("press", nodes="upper_y1", y=-0.01)
    setup.contact("touch", slave="upper_y0", master="lower_y1", penalty=penalty)
    return mesh, setup.build()


@pytest.fixture(scope="module")
def pressed_disc():
    """A quarter disc (quad8, plane strain) pressed on the rigid line y = -1 by u_y = -0.01 on its top: (mesh,
    structure, the result)."""
    mesh = disc(1.0, 0.1, fine=0.3, cell_type="quad8")
    setup = planar(mesh)
    setup.displacement("symmetry", nodes="AXIS", x=0.0)
    setup.displacement("press", nodes="TOP", y=-0.01)
    setup.rigid("floor", point=(0.0, -1.0), normal=(0.0, 2.0))
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    structure = setup.build()
    return mesh, structure, static_analysis(structure)


def test_the_model_scene_holds_the_cell_types_supports_loads_and_imposed_displacements():
    """A hex8 + tet4 box clamped on x0, its z imposed on x1 (a field per node), loaded on x1: ``fixed`` is 1 on the
    prescribed components; ``loads`` the forces declared on every component of x1 (its z, prescribed, included: it
    goes to the reactions), zero elsewhere; ``imposed`` the field on x1's z only; ``material`` the material of the
    cells; ``cell_type`` the index of each cell's type; the sets and the dimension; no step, no contact. A
    pressure on the face x1 and a gravity add their totals, -p A e_x and rho g V."""
    mesh = box(4, 2, 2, 2.0, 1.0, 1.0, cell_type="hex8", tet_from_x=1.0)
    s = mesh.node_sets
    setup = Setup(mesh)
    setup.material("steel", E=210e3, nu=0.3, rho=2.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    field = np.random.default_rng(0).normal(size=mesh.n_nodes)
    setup.displacement("slide", nodes="x1", z=field)                   # read on x1 only
    setup.force("push", nodes="x1", x=1.0, y=2.0, z=3.0)
    structure = setup.build()
    scene = dj.view.scene(structure)

    assert isinstance(scene, Scene) and scene.n_steps == 0 and "steps" not in scene.meta
    assert scene.meta["dimension"] == 3 and "hypothesis" not in scene.meta and "contacts" not in scene.meta
    assert list(scene.fields) == ["cell_type", "material", "fixed", "loads", "imposed"]
    assert all(f.static for f in scene.fields.values())
    cell_type = scene.fields["cell_type"]
    assert cell_type.location == "cell" and cell_type.categories == ("hex8", "tet4")
    n_hex = mesh.cells["hex8"].shape[0]
    assert np.all(cell_type.values[:n_hex] == 0) and np.all(cell_type.values[n_hex:] == 1)
    assert scene.fields["material"].categories == ("steel",) and np.all(scene.fields["material"].values == 0)
    expected = np.zeros((mesh.n_nodes, 3), np.int8)
    expected[s["x0"]] = 1
    expected[s["x1"], 2] = 1
    fixed = scene.fields["fixed"].values
    assert fixed.dtype == np.int8 and np.array_equal(fixed, expected)
    expected = np.zeros((mesh.n_nodes, 3))
    expected[s["x1"]] = [1.0, 2.0, 3.0]
    assert np.array_equal(scene.fields["loads"].values, expected)
    expected = np.zeros((mesh.n_nodes, 3))
    expected[s["x1"], 2] = field[s["x1"]]
    assert np.array_equal(scene.fields["imposed"].values, expected)
    assert list(scene.sets["node"]) == list(s) and all(np.array_equal(scene.sets["node"][k], s[k]) for k in s)

    # a pressure on the face x = 2 (area 1, outward +x) and a gravity along -z: their totals in closed form
    setup.pressure("wall", facets="x1", p=5.0)
    setup.gravity("weight", z=-10.0)
    loads = dj.view.scene(setup.build()).fields["loads"].values
    n1 = s["x1"].size
    np.testing.assert_allclose(loads.sum(axis=0), [n1 - 5.0, 2.0 * n1, 3.0 * n1 - 2.0 * 10.0 * 2.0], rtol=1e-12)
    # supports alone: no load, no imposed displacement drawn
    bare = Setup(mesh)
    bare.material("steel", E=210e3, nu=0.3)
    bare.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    assert list(dj.view.scene(bare.build()).fields) == ["cell_type", "material", "fixed"]


def test_a_mesh_alone_and_a_planar_structure():
    """A mesh alone gives its cell types only; a planar mesh (z = 0) has dimension 2, a box 3. A planar structure
    writes its hypothesis and 2 components per node."""
    flat = rectangle(3, 2, cell_type="quad4", tri_from_x=0.5)
    scene = dj.view.scene(flat)
    assert list(scene.fields) == ["cell_type"] and scene.meta["dimension"] == 2
    assert scene.fields["cell_type"].categories == ("quad4", "tri3")
    assert dj.view.scene(box(1, 1, 1)).meta["dimension"] == 3
    setup = planar(flat, "axisymmetric")
    setup.displacement("hold", nodes="y0", x=0.0, y=0.0)
    scene = dj.view.scene(setup.build())
    assert scene.meta["dimension"] == 2 and scene.meta["hypothesis"] == "axisymmetric"
    assert scene.fields["fixed"].values.shape == (flat.n_nodes, 2)


def test_parts_and_materials_come_from_the_tree():
    """A mesh alone with a tree: ``part``, the index of each cell's part in the paths of the tree, the first part of
    the tree for a cell in two, -1 for a cell in none; ``material``, the material of that part in the tree (a
    definition's included). A structure: its tree's parts (``structure.tree``) and the materials of its cells,
    the tree's for the cells of its parts, an ``assign`` for the cell in no part."""
    mesh = box(4, 1, 1, 4.0)
    centres = mesh.cell_centers()[:, 0]
    mesh = mesh.with_sets(element_sets={"LEFT": np.flatnonzero(centres < 2.0), "RIGHT": np.flatnonzero(centres > 2.0),
                                        "MIDDLE": np.flatnonzero((centres > 1.0) & (centres < 2.0))})
    tree = ProductTree(Assembly("bench", children=[
        Part("left", zone=Zone(elements="LEFT"), material="Steel"),
        Assembly("tip", children=[Part("right", definition="R", zone=Zone(elements="RIGHT"))]),
        Part("middle", zone=Zone(elements="MIDDLE"), material="Steel"),
        Part("empty", zone=Zone(nodes="x0"), material="Glass"),
    ]), definitions={"R": PartDefinition("R", material="Alu")})
    mesh = mesh.with_sets(element_sets={**mesh.element_sets, "RIGHT": mesh.element_sets["RIGHT"][:-1]})
    scene = dj.view.scene(mesh, tree=tree)
    part, material = scene.fields["part"], scene.fields["material"]
    assert part.categories == ("bench/left", "bench/tip/right", "bench/middle", "bench/empty")
    assert part.values.tolist() == [0, 0, 1, -1] and part.values.dtype == np.int32
    assert material.categories == ("Steel", "Alu") and material.values.tolist() == [0, 0, 1, -1]
    assert part.location == material.location == "cell" and part.static and material.static
    # a cell in two parts of different materials (tree.material_index refuses it): the first part's material
    clash = tree.with_material("bench/middle", "Glass")
    with pytest.raises(ValueError, match="shares 1 cells"):
        clash.material_index(mesh)
    scene = dj.view.scene(mesh, tree=clash)
    assert scene.fields["part"].values.tolist() == [0, 0, 1, -1]
    assert scene.fields["material"].categories == ("Steel", "Alu")
    assert scene.fields["material"].values.tolist() == [0, 0, 1, -1]

    setup = Setup(mesh, tree)
    for name, E_ in (("Steel", 210e3), ("Alu", 70e3)):
        setup.material(name, E=E_, nu=0.25)
    # Steel and Alu are those of the tree; Glass too (its part "empty" has no cell), so that it takes no cell that
    # remains: the cell in no part has it by cells=
    setup.material("Glass", E=60e3, nu=0.25)
    setup.assign("Glass", cells=[3])
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    scene = dj.view.scene(structure)
    assert scene.fields["part"].categories == part.categories and scene.fields["part"].values.tolist() == [0, 0, 1, -1]
    material = scene.fields["material"]
    assert [material.categories[i] for i in material.values] == ["Steel", "Steel", "Alu", "Glass"]
    with pytest.raises(ValueError, match="a structure has its tree"):
        dj.view.scene(structure, tree=tree)


def test_contacts_are_declared_on_the_structure_and_written_in_meta():
    """`Structure.contacts`: the names of the declarations, in their order. ``meta["contacts"]``: the slave nodes
    (those of the slave facets), a rigid line as its point and unit normal; a deformable master as its nodes and
    its facets, here the 5 line2 edges of the lower block's top, each on y = 0, outward (+y: the tangent turned
    clockwise); the penalty."""
    mesh, structure = two_blocks()
    s = mesh.node_sets
    assert structure.contacts == ("touch",)
    entry, = dj.view.scene(structure).meta["contacts"]
    assert entry["slave"] == np.sort(s["upper_y0"]).tolist() and entry["penalty"] == 20.0
    master = entry["master"]
    assert master["kind"] == "surface" and master["nodes"] == np.sort(s["lower_y1"]).tolist()
    facets = np.array(master["facets"]["line2"])
    assert list(master["facets"]) == ["line2"] and facets.shape == (5, 2)
    assert np.all(mesh.nodes[facets, 1] == 0.0) and set(facets.ravel()) == set(s["lower_y1"].tolist())
    tangent = mesh.nodes[facets[:, 1], :2] - mesh.nodes[facets[:, 0], :2]
    assert np.all(-tangent[:, 0] > 0.0)                                  # normal (t_y, -t_x) along +y

    plate = rectangle(4, 2, 1.0, 0.5)
    setup = planar(plate)
    setup.displacement("side", nodes="x0", x=0.0)
    setup.displacement("top", nodes="y1", y=0.0)
    assert setup.copy().build().contacts == ()
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 3.0))
    setup.contact("touch", slave="y0", master="floor")
    entry, = dj.view.scene(setup.build()).meta["contacts"]
    assert entry["master"] == {"kind": "plane", "point": [0.0, 0.0], "normal": [0.0, 1.0]}
    assert entry["slave"] == np.sort(plate.node_sets["y0"]).tolist() and entry["penalty"] == 10.0


def test_a_static_result_with_contact(pressed_disc):
    """One step (case 0, its Newton iterations): the displacement, reactions and contact forces of the result; the
    gap and pressure of each pair on its slave node (NaN elsewhere), ``contact_status`` closed where the pressure is
    positive (a contact without friction: there, the gap negative), open where it is zero, -1 off the pairs; the
    traction (zero without friction) and the slip (the tangential motion) of each pair on its node; the stresses of
    `Structure.stress_state` with the values of the structure; the imposed displacements of its declarations (u_y =
    -0.01 on TOP, 0 on the axis)."""
    mesh, structure, result = pressed_disc
    scene = dj.view.scene(structure, result)
    assert scene.steps.tolist() == [0.0]
    assert scene.meta["steps"] == {"kind": "case", "label": "case", "unit": "", "data": [
        {"iterations": int(result.iterations)}]}
    assert list(scene.fields) == ["cell_type", "material", "fixed", "imposed", "displacement", "reactions",
                                  "contact_force", "contact_gap", "contact_pressure", "contact_status",
                                  "contact_traction", "contact_slip", "stress", "strain", "von_mises", "principal",
                                  "pressure"]
    f = {name: field.values for name, field in scene.fields.items()}
    assert all(scene.fields[name].static for name in list(f)[:4])
    assert not any(scene.fields[name].static for name in list(f)[4:])
    imposed = np.zeros((mesh.n_nodes, 2))
    imposed[mesh.node_sets["TOP"], 1] = -0.01
    assert np.array_equal(f["imposed"], imposed)
    for name, values in (("displacement", result.displacement), ("reactions", result.reactions),
                         ("contact_force", result.contact.force)):
        assert np.array_equal(f[name], np.asarray(values)[None])
    pairs = structure.contact_nodes
    gap, pressure = np.asarray(result.contact.gap), np.asarray(result.contact.pressure)
    assert np.array_equal(f["contact_gap"][0, pairs], gap)
    assert np.array_equal(f["contact_pressure"][0, pairs], pressure)
    others = np.setdiff1d(np.arange(mesh.n_nodes), pairs)
    assert np.all(np.isnan(f["contact_gap"][0, others])) and np.all(np.isnan(f["contact_pressure"][0, others]))
    status = scene.fields["contact_status"]
    assert status.categories == ("open", "closed", "stuck", "sliding") and status.values.dtype == np.int8
    assert np.array_equal(status.values[0, pairs], (pressure > 0.0).astype(np.int8))
    assert np.all(status.values[0, others] == -1)
    assert 0 < np.sum(gap < 0.0) < pairs.size and np.all((pressure > 0.0) == (gap < 0.0))
    for name, values in (("contact_traction", result.contact.traction), ("contact_slip", result.contact.slip)):
        assert f[name].shape == (1, mesh.n_nodes, 2) and np.all(np.isnan(f[name][0, others]))
        assert np.array_equal(f[name][0, pairs], np.asarray(values))
    assert not np.any(f["contact_traction"][0, pairs]) and np.any(f["contact_slip"][0, pairs])
    state = structure.stress_state(result.displacement)
    np.testing.assert_allclose(f["stress"][0], state.stress, rtol=0, atol=1e-12 * np.abs(state.stress).max())
    np.testing.assert_allclose(f["strain"][0], state.strain, rtol=0, atol=1e-12 * np.abs(state.strain).max())
    assert scene.fields["principal"].components == ("1", "2", "3")


def test_the_stress_fields_of_a_uniaxial_tension():
    """A quad8 plate in plane stress stretched by a along x: sigma_xx = E a everywhere, so von Mises E a, the
    principal stresses (E a, 0, 0), the pressure -E a / 3, eps_yy = eps_zz = -nu a (closed form, to 1e-10: measured
    1.2e-14 on the CPU; on the GPU to 1e-9, measured 2.3e-10: its default solve, Jacobi, stops the Newton at ``tol``,
    1e-10, task T01.8). Cases grouped by ``jax.vmap`` over E (a number per case, or a field per cell): the stresses
    of each case's E, from ``result.values``, never given to the scene."""
    mesh = rectangle(4, 2, 2.0, 1.0).with_degree(2)
    a = 1e-3
    setup = planar(mesh, "plane_stress")
    setup.displacement("left", nodes="x0", x=0.0)
    setup.displacement("bottom", nodes="y0", y=0.0)
    setup.displacement("pull", nodes="x1", x=2.0 * a)
    structure = setup.build()
    result = static_analysis(structure)
    f = {k: v.values[0] for k, v in dj.view.scene(structure, result).fields.items() if not v.static}
    sigma = E * a
    rtol = 1e-9 if on_the_gpu() else 1e-10
    np.testing.assert_allclose(f["von_mises"], sigma, rtol=rtol)
    np.testing.assert_allclose(f["principal"], np.broadcast_to([sigma, 0.0, 0.0], (mesh.n_nodes, 3)),
                               atol=rtol * sigma)
    np.testing.assert_allclose(f["pressure"], -sigma / 3.0, rtol=rtol)
    np.testing.assert_allclose(f["stress"][:, 0, 0], sigma, rtol=rtol)
    np.testing.assert_allclose(f["strain"][:, [1, 2], [1, 2]], -NU * a, rtol=rtol)

    over = jax.vmap(static_analysis, in_axes=(None, 0))
    Es = np.array([500.0, 1000.0, 2000.0])
    for given in (Es, np.repeat(Es[:, None], structure.n_cells, axis=1)):
        cases = over(structure, {"polymer.E": given})
        von_mises = dj.view.scene(structure, cases).fields["von_mises"].values
        np.testing.assert_allclose(von_mises, np.broadcast_to(Es[:, None] * a, von_mises.shape), rtol=rtol)
    named = dj.view.scene(structure, over(structure, {"polymer.E": Es}), steps="polymer.E")
    assert np.array_equal(named.steps, Es) and named.meta["steps"]["label"] == "polymer.E"
    assert "imposed" in named.fields and named.fields["imposed"].static         # the same for every case


def test_cases_grouped_by_vmap_are_the_steps(pressed_disc):
    """``jit(vmap(static_analysis))`` over 4 values of ``press.y``: one step per case; ``steps={"delta": ...}``,
    increasing, gives the step values, decreasing leaves the case numbers and keeps the values in the data, and
    ``steps="press.y"`` names them by the value of the result; each step equals the scene of the case solved
    alone; ``imposed`` over the steps; the stresses of each step."""
    mesh, structure, single = pressed_disc
    deltas = jnp.array([0.004, 0.006, 0.01, 0.012])
    sweep = jax.jit(jax.vmap(static_analysis, in_axes=(None, 0)))(structure, {"press.y": -deltas})
    scene = dj.view.scene(structure, sweep, steps={"delta": deltas})
    assert np.array_equal(scene.steps, np.asarray(deltas)) and scene.meta["steps"]["label"] == "delta"
    assert [d["delta"] for d in scene.meta["steps"]["data"]] == np.asarray(deltas).tolist()
    imposed = scene.fields["imposed"]
    assert not imposed.static and imposed.values.shape == (4, mesh.n_nodes, 2)
    np.testing.assert_array_equal(imposed.values[:, mesh.node_sets["TOP"], 1], np.repeat(-np.asarray(deltas)[:, None],
                                                                                         mesh.node_sets["TOP"].size, 1))
    alone = dj.view.scene(structure, single)
    for name, field in alone.fields.items():
        if not field.static:
            np.testing.assert_allclose(scene.fields[name].values[2], field.values[0], rtol=0, equal_nan=True,
                                       atol=1e-9 * np.nanmax(np.abs(field.values)))
    assert scene.meta["steps"]["data"][2]["iterations"] == alone.meta["steps"]["data"][0]["iterations"]

    backwards = dj.view.scene(structure, sweep, steps=-deltas)
    assert backwards.steps.tolist() == [0.0, 1.0, 2.0, 3.0] and backwards.meta["steps"]["label"] == "value"
    assert [d["value"] for d in backwards.meta["steps"]["data"]] == (-np.asarray(deltas)).tolist()
    named = dj.view.scene(structure, sweep, steps="press.y")
    assert named.meta["steps"]["label"] == "press.y" and named.steps.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert [d["press.y"] for d in named.meta["steps"]["data"]] == (-np.asarray(deltas)).tolist()
    assert dj.view.scene(structure, sweep).meta["steps"]["data"][0] == {"iterations": int(sweep.iterations[0])}
    # a rigid plane of one case is drawn where the result put it; a sweep shows the declared one
    lowered = static_analysis(structure, {"floor.point": jnp.array([0.0, -1.001])})
    assert dj.view.scene(structure, lowered).meta["contacts"][0]["master"]["point"] == [0.0, -1.001]
    assert scene.meta["contacts"][0]["master"]["point"] == [0.0, -1.0]


@pytest.fixture(scope="module")
def beam():
    """The hex8 cantilever of steel of `helpers.clamped_beam` (clamped on x0, 1 kN along -z on x1): (mesh,
    structure, K, M)."""
    mesh, structure = clamped_beam()
    return mesh, structure, structure.stiffness(), structure.mass()


def test_modes_are_the_steps(beam):
    """A step per mode (1, 2, ...): the mode on the free dofs by their global index, zero on the clamped ones; its
    frequency and eigenvalue in the data; no stress (a modal result keeps no values: the scene cannot tie a stress
    to them) and no load drawn (the operators of a modal analysis are not its declarations)."""
    mesh, structure, K, M = beam
    modal = modal_analysis(K, M, 3, settings=modal_settings(method="dense"))
    scene = dj.view.scene(structure, modal)
    assert scene.steps.tolist() == [1.0, 2.0, 3.0] and scene.meta["steps"]["kind"] == "mode"
    data = scene.meta["steps"]["data"]
    assert [d["frequency"] for d in data] == np.asarray(modal.frequencies).tolist()
    assert [d["eigenvalue"] for d in data] == np.asarray(modal.eigenvalues).tolist()
    for k in range(3):
        assert np.array_equal(scene.fields["displacement"].values[k], nodal(structure, modal.modes[:, k]))
    assert np.all(scene.fields["displacement"].values[:, mesh.node_sets["x0"]] == 0.0)
    assert list(scene.fields) == ["cell_type", "material", "fixed", "displacement"]
    # the stresses of a mode with the values of its analysis, added under another name
    state = structure.stress_state(nodal(structure, modal.modes[:, 1]))
    added = dj.view.scene(structure, modal, point_data={"mode_von_mises": np.broadcast_to(
        materials.von_mises(state.stress), (3, mesh.n_nodes))})
    assert np.array_equal(added.fields["mode_von_mises"].values[1], materials.von_mises(state.stress))


def test_complex_modes_are_turned_to_their_most_real_phase(beam):
    """Modes (a + i b) e^{i alpha} with a, b orthogonal real vectors, |a| > |b|: the scene holds +-a and +-b (the
    same sign), and no phase p gives a larger real part than the one kept (brute force over p); complex
    eigenvalues give the growth rate, the damping ratio and the stability; real ones the eigenvalue. No stress of
    complex modes (the schema has no imaginary part of them)."""
    mesh, structure, K, M = beam
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, structure.dofmap.n_free, 2))
    b -= a * np.sum(a * b, axis=0) / np.sum(a * a, axis=0)               # orthogonal to a, mode by mode
    b *= 0.5 * np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)
    modes = (a + 1j * b) * np.exp(1j * np.array([0.3, 2.5]))
    eigenvalues = np.array([-2.0 + 100.0j, 3.0 + 400.0j])
    scene = dj.view.scene(structure, ModalResult(eigenvalues, modes, np.array([100.0, 400.0]) / (2 * np.pi)))
    real, imag = scene.fields["displacement"].values, scene.fields["displacement_imag"].values
    for k in range(2):
        sign = np.sign(np.sum(real[k] * nodal(structure, a[:, k])))
        np.testing.assert_allclose(real[k], sign * nodal(structure, a[:, k]), atol=1e-12)
        np.testing.assert_allclose(imag[k], sign * nodal(structure, b[:, k]), atol=1e-12)
        best = max(np.linalg.norm((modes[:, k] * np.exp(1j * p)).real) for p in np.linspace(0.0, np.pi, 721))
        assert np.linalg.norm(real[k]) >= best - 1e-12
    first, second = scene.meta["steps"]["data"]
    assert first == {"frequency": 100.0 / (2 * np.pi), "growth_rate": -2.0, "damping_ratio": 2.0 / abs(eigenvalues[0]),
                     "unstable": False}
    assert second["growth_rate"] == 3.0 and second["damping_ratio"] == -3.0 / abs(eigenvalues[1]) and second["unstable"]
    assert "stress" not in scene.fields and "von_mises" not in scene.fields
    real_values = dj.view.scene(structure, ModalResult(np.array([4.0, 9.0]), modes, np.array([1.0, 2.0])))
    assert [d["eigenvalue"] for d in real_values.meta["steps"]["data"]] == [4.0, 9.0]
    typed = dj.view.scene(structure, ModalResult(eigenvalues, modes, eigenvalues.imag / (2 * np.pi) + 0j))
    assert typed.meta["steps"]["data"] == scene.meta["steps"]["data"]
    with pytest.raises(ValueError, match="frequencies of a ModalResult are real"):
        dj.view.scene(structure, ModalResult(eigenvalues, modes, eigenvalues / (2 * np.pi)))


def test_extra_fields_on_the_nodes_and_the_cells(pressed_disc):
    """``point_data`` and ``cell_data``: [n_steps, n, ...] over the steps, [n, ...] once; a `Field` kept as it is;
    a name of the scene's own fields refused, a Field on the wrong location too."""
    mesh, structure, result = pressed_disc
    temperature = np.linspace(0.0, 1.0, mesh.n_nodes)
    scene = dj.view.scene(structure, result,
                          point_data={"temperature": temperature,
                                      "doubled": 2.0 * np.asarray(result.displacement)[None],
                                      "flag": Field(np.ones((1, mesh.n_nodes), np.int8))},
                          cell_data={"cell_id": np.arange(mesh.n_cells)})
    assert scene.fields["temperature"].static and np.array_equal(scene.fields["temperature"].values, temperature)
    assert not scene.fields["doubled"].static and not scene.fields["flag"].static
    assert scene.fields["cell_id"].location == "cell" and scene.fields["cell_id"].static
    with pytest.raises(ValueError, match="'displacement' is a field the scene writes itself"):
        dj.view.scene(structure, result, point_data={"displacement": temperature})
    with pytest.raises(ValueError, match="lies on the nodes, not the cells"):
        dj.view.scene(structure, cell_data={"t": Field(temperature, static=True)})
    with pytest.raises(ValueError, match="'t' is in both point_data and cell_data"):
        dj.view.scene(structure, point_data={"t": temperature}, cell_data={"t": np.arange(mesh.n_cells)})
    with pytest.raises(ValueError, match="'loads' is a field the scene writes itself"):
        dj.view.scene(structure, point_data={"loads": np.zeros((mesh.n_nodes, 2))})   # even without it
    with pytest.raises(ValueError, match=r"point_data 't' is \[\d+, ...\] once for all, or \[1, \d+, ...\] over"):
        dj.view.scene(structure, result, point_data={"t": np.zeros((1, mesh.n_nodes - 1))})
    with pytest.raises(ValueError, match="this scene has no step"):
        dj.view.scene(structure, cell_data={"t": np.zeros((2, mesh.n_cells))})


def test_the_scene_of_a_result_round_trips_through_its_file(pressed_disc, tmp_path):
    """``write_scene`` in float64 then ``read_scene``: the same fields (NaN of the gaps included), steps, sets and
    meta (the contacts, the data of the steps)."""
    pytest.importorskip("h5py")
    mesh, structure, result = pressed_disc
    scene = dj.view.scene(structure, result)
    back = dj.exchange.read_scene(dj.exchange.write_scene(scene, tmp_path / "disc.vtkhdf", precision="float64"))
    assert back.meta == scene.meta and np.array_equal(back.steps, scene.steps)
    assert list(back.fields) == list(scene.fields)
    for name, field in scene.fields.items():
        assert np.array_equal(back.fields[name].values, field.values, equal_nan=True), name
        assert (back.fields[name].static, back.fields[name].categories) == (field.static, field.categories)


def test_the_refusals(pressed_disc, beam):
    mesh, structure, result = pressed_disc
    beam_mesh, beam_structure, K, M = beam
    modal = modal_analysis(K, M, 2, settings=modal_settings(method="dense"))
    stacked = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), result)
    refusals = [
        (TypeError, "scene: draws a model.Structure (setup.build()) or a model.Mesh alone, got ndarray",
         lambda: dj.view.scene(mesh.nodes)),
        (ValueError, "a result needs the structure that gave it", lambda: dj.view.scene(mesh, result)),
        (TypeError, "unexpected keyword argument 'theta'", lambda: dj.view.scene(structure, result, theta={})),
        (ValueError, "this scene has no result, so no step", lambda: dj.view.scene(structure, steps=[1.0])),
        (ValueError, "steps of a ModalResult are its modes",
         lambda: dj.view.scene(beam_structure, modal, steps=[1.0, 2.0])),
        (ValueError, "must be finite", lambda: dj.view.scene(structure, result, steps=[np.nan])),
        (ValueError, "2 values", lambda: dj.view.scene(structure, stacked, steps=[1.0])),
        (ValueError, "one name", lambda: dj.view.scene(structure, result, steps={"a": [1.0], "b": [2.0]})),
        (ValueError, "'iterations' is a key of the data of each case",
         lambda: dj.view.scene(structure, result, steps={"iterations": [1.0]})),
        (ValueError, "steps='press.y' names a value given to each case; it is not in a result of several cases",
         lambda: dj.view.scene(structure, result, steps="press.y")),
        (ValueError, "it is not in the values of the result []", lambda: dj.view.scene(structure, stacked,
                                                                                      steps="press.y")),
        (ValueError, "the values ['press.y'] of the result have no leading axis of its 2 cases",
         lambda: dj.view.scene(structure, stacked._replace(values={"press.y": jnp.asarray(-0.01)}))),
        (ValueError, "the StaticResult has displacements",
         lambda: dj.view.scene(beam_structure, result._replace(displacement=jnp.zeros((5, 2))))),
        (ValueError, "free dofs of the structure", lambda: dj.view.scene(beam_structure,
                                                                        modal._replace(modes=modal.modes[:-1]))),
        (TypeError, "StaticResult, a ModalResult or a TransientResult, got",
         lambda: dj.view.scene(structure, result.displacement)),
        (TypeError, "model.ProductTree", lambda: dj.view.scene(mesh, tree={"root": "x"})),
    ]
    for error, text, call in refusals:
        with pytest.raises(error, match=re.escape(text)):
            call()


# ----------------------------------------------------------------- end to end: the scenes of view.scene drawn by E
def blank(path) -> bool:
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"))
    return image.std() <= 10 or len(np.unique(image.reshape(-1, 3), axis=0)) <= 20


@pytest.mark.render
def test_the_scenes_of_a_model_and_of_its_results_are_drawn(tmp_path, pressed_disc, beam):
    """``view.shot`` and ``view.film`` (step E) on scenes built by ``view.scene`` from real models: the annotated
    pressed disc (supports, the rigid line, the slave nodes) with the arrows of its imposed displacements, and two
    blocks in contact (the master's facets); von Mises zoomed on the contact and the contact pressure (NaN off the
    pairs) of the static case; a GIF of a sweep grouped by vmap, one image per case; a GIF of the oscillation of a
    mode. Each image is not blank, and no plotter stays open."""
    from PIL import Image
    pv = pytest.importorskip("pyvista")
    from pyvista.plotting.plotter import _ALL_PLOTTERS

    before = set(_ALL_PLOTTERS)
    mesh, structure, result = pressed_disc
    size = (400, 300)
    images = [dj.view.shot(dj.view.scene(structure), tmp_path / "model.png", size=size, arrows="imposed")]
    _, two = two_blocks()
    images.append(dj.view.shot(dj.view.scene(two), tmp_path / "blocks.png", size=size))
    static = dj.view.scene(structure, result)
    images.append(dj.view.shot(static, tmp_path / "vm.png", size=size, field="von_mises", bounds=(0, 0.4, -1, -0.6)))
    images.append(dj.view.shot(static, tmp_path / "pressure.png", size=size, field="contact_pressure"))
    for path in images:
        assert Image.open(path).size == size and not blank(path), path.name

    deltas = jnp.array([0.004, 0.008, 0.012])
    sweep = jax.jit(jax.vmap(static_analysis, in_axes=(None, 0)))(structure, {"press.y": -deltas})
    scene = dj.view.scene(structure, sweep, steps={"delta": deltas})
    _, beam_structure, K, M = beam
    modes = dj.view.scene(beam_structure, modal_analysis(K, M, 2, settings=modal_settings(method="dense")))
    for path, count in ((dj.view.film(scene, tmp_path / "sweep.gif", size=(320, 240), field="von_mises"), 3),
                        (dj.view.film(modes, tmp_path / "mode.gif", mode=1, images=4, size=(320, 240)), 4)):
        with Image.open(path) as gif:
            assert (gif.format, gif.n_frames) == ("GIF", count)
    assert set(_ALL_PLOTTERS) <= before and pv is not None
