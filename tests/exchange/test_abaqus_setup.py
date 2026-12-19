"""The model setup of an Abaqus deck: ``read_deck(..., setup=True)`` and ``Setup.from_deck`` (task T12.3, decisions
``docs/decisions/2026-12-04-deck-setup.md`` and ``docs/decisions/2026-12-04-abaqus-setup-reader.md``).

The decks are written in ``tmp_path`` (a box of C3D8 of ``meshes/box.py``, the bracket of notebook 10 of
``meshes/bracket.py``) and completed by the keywords under test; each declaration read is compared with the same one
written by hand, its values with the numbers of the file, and the conventions of the format with independent oracles
(a compliance written from the definition of the engineering constants, the reactions of a gravity, the force of a
pressure). The numbers of the tests of the fiche (§6) are cited in each docstring. Test 7 (``static_bolt`` computed)
waits for T05.2 (the coupling of ``RP-1``).
"""
import copy
import dataclasses
import logging
import os
import textwrap
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from bracket import write_bracket
from devices import run_on
from dyna_jax.exchange import read_deck
from dyna_jax.model import Setup

#: The keyword lines written after the mesh, for the bracket of notebook 10 (test 1): its two materials, its sections,
#: its clamp, the pressure of the joint, the force on the screw heads (on each node: -500 / n), its weight.
BRACKET = """\
*Elset, elset=ALL
PLATE, SCREW_1, SCREW_2, SCREW_3, SCREW_4
*Material, name=alu
*Density
2.7e-09,
*Elastic
70000., 0.33
*Material, name=steel
*Density
7.85e-09,
*Elastic
210000., 0.3
*Solid Section, elset=PLATE, material=alu
,
*Solid Section, elset=SCREW_1, material=steel
*Solid Section, elset=SCREW_2, material=steel
*Solid Section, elset=SCREW_3, material=steel
*Solid Section, elset=SCREW_4, material=steel
** Name: BC-1 (a comment, never a name)
*Boundary
BASE, ENCASTRE
*Step, name=Load
*Static
*Dsload
FACE_JOINT, P, 2.
*Cload
SCREW_HEADS, 3, {force!r}
*Dload
ALL, GRAV, 9810., 0., 0., -1.
*End Step
"""


def relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def write_box(path, extra: str, n=(2, 2, 2), size=(1.0, 1.0, 1.0), element="C3D8") -> Path:
    """A flat deck of the box of ``meshes/box.py`` (C3D8, ids from 1, the element set ``ALL``, the node sets ``X0``
    to ``Z1`` of its faces), then the keyword lines ``extra``."""
    mesh = box(*n, *size)
    lines = ["*Node"] + [f"{k + 1}, {x!r}, {y!r}, {z!r}" for k, (x, y, z) in enumerate(mesh.nodes.tolist())]
    lines += [f"*Element, type={element}, elset=ALL"]
    lines += [", ".join(str(i + 1) for i in [k, *cell]) for k, cell in enumerate(mesh.cells["hex8"].tolist())]
    for name, ids in mesh.node_sets.items():
        lines += [f"*Nset, nset={name.upper()}"]
        ids = [str(i + 1) for i in np.asarray(ids).tolist()]
        lines += [", ".join(ids[k:k + 16]) for k in range(0, len(ids), 16)]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n" + textwrap.dedent(extra).lstrip("\n"))
    return path


def write_two_boxes(path, extra: str) -> Path:
    """Two cubes of 2 x 2 x 2 C3D8, the second 0.01 above the first (their own nodes): the element sets ``LOWER`` and
    ``UPPER``, the surfaces ``LOWER_TOP`` (S2 of the top layer of the lower cube) and ``UPPER_BOTTOM`` (S1 of the
    bottom layer of the upper one), the node sets ``LOWER_BASE`` and ``UPPER_TOP``; then ``extra``."""
    mesh = box(2, 2, 2)
    n = mesh.n_nodes
    lines = ["*Node"]
    for k, (x, y, z) in enumerate(mesh.nodes.tolist()):
        lines += [f"{k + 1}, {x!r}, {y!r}, {z!r}", f"{k + 1 + n}, {x!r}, {y!r}, {z + 1.01!r}"]
    cells = mesh.cells["hex8"]
    lines += ["*Element, type=C3D8, elset=LOWER"]
    lines += [", ".join(str(i + 1) for i in [k, *cell]) for k, cell in enumerate(cells.tolist())]
    lines += ["*Element, type=C3D8, elset=UPPER"]
    lines += [", ".join(str(i + 1) for i in [k + 100, *(c + n for c in cell)]) for k, cell in enumerate(cells.tolist())]
    centre = mesh.cell_centers()[:, 2]
    lines += ["*Elset, elset=LOWER_TOP_CELLS"] + [", ".join(str(k + 1) for k in np.flatnonzero(centre > 0.5))]
    lines += ["*Elset, elset=UPPER_BOTTOM_CELLS"] + [", ".join(str(k + 101) for k in np.flatnonzero(centre < 0.5))]
    lines += ["*Surface, type=ELEMENT, name=LOWER_TOP", "LOWER_TOP_CELLS, S2"]
    lines += ["*Surface, type=ELEMENT, name=UPPER_BOTTOM", "UPPER_BOTTOM_CELLS, S1"]
    lines += ["*Nset, nset=LOWER_BASE"] + [", ".join(str(i + 1) for i in mesh.node_sets["z0"].tolist())]
    lines += ["*Nset, nset=UPPER_TOP"] + [", ".join(str(i + 1 + n) for i in mesh.node_sets["z1"].tolist())]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n" + textwrap.dedent(extra).lstrip("\n"))
    return path


def read(path, **options):
    options.setdefault("units", "mm")
    return read_deck(path, setup=True, **options)


def body(deck, name, step=None):
    bodies = deck.setup["declarations"] if step is None else deck.setup["steps"][step]["declarations"]
    (found,) = [b for b in bodies if b["name"] == name]
    return found


def reasons(deck, card) -> list:
    return [u.reason for u in deck.unsupported if u.card == card]


def plastic_not_read(count=1) -> list:
    """The report of the ``count`` ``*PLASTIC`` of a file, one entry (plasticity is not in dyna_jax 1.0, its material
    is elastic)."""
    return [f"{count} *PLASTIC: plasticity: not read (dyna_jax has no plasticity: a material is declared with its "
            "elastic constants alone)"]


MATERIAL = """\
*Material, name=steel
*Density
7.85e-09,
*Elastic
210000., 0.3
*Solid Section, elset=ALL, material=steel
"""


# ------------------------------------------------------------------------------------------------- test 1, test 9
@pytest.fixture(scope="module")
def bracket(tmp_path_factory):
    """The bracket of notebook 10 read with its setup (`BRACKET`), and the setup of notebook 10 written by hand on
    the same mesh (its product tree gives the materials, its force a total)."""
    folder = tmp_path_factory.mktemp("bracket")
    mesh_only = read_deck(write_bracket(folder / "mesh.inp"), units="mm")
    heads = mesh_only.node_sets["SCREW_HEADS"].size
    path = write_bracket(folder / "bracket.inp")
    path.write_text(path.read_text() + BRACKET.format(force=-500.0 / heads))
    deck = read(path)
    mesh = dj.model.Mesh.from_deck(deck)
    Part, Zone = dj.model.Part, dj.model.Zone
    plate = Part("plate", zone=Zone(elements="PLATE"), material="alu")
    screws = [Part(f"screw_{k}", "M8", zone=Zone(elements=f"SCREW_{k}")) for k in range(1, 5)]
    tree = dj.model.ProductTree(dj.model.Assembly("bracket", [plate, *screws]),
                                definitions={"M8": dj.model.PartDefinition("M8", material="steel")})
    hand = Setup(mesh, tree)
    hand.material("alu", E=70e3, nu=0.33, rho=2.7e-9)
    hand.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    hand.displacement("clamp", nodes="BASE", x=0.0, y=0.0, z=0.0)
    hand.pressure("joint", facets="FACE_JOINT", p=2.0)
    hand.force("screws", nodes="SCREW_HEADS", z=-500.0, total=True)
    hand.gravity("weight", z=-9810.0)
    return deck, mesh, hand, heads


def test_the_bracket_of_notebook_10_read_equals_its_setup_written_by_hand(bracket):
    """Test 1: the bracket of notebook 10 (hex20) completed by its materials, sections, clamp (``ENCASTRE``), the
    pressure of its joint (``*DSLOAD``), the force on the screw heads (``*CLOAD``, -500 / n on each of its n nodes) and
    its weight (``*DLOAD GRAV``), in one static step: the declarations read, their named values equal to those of
    notebook 10 (the force: n times the value of a node is the total), the structure built equal to the one of the
    setup written by hand. The static displacements 1e-12 relative (measured 0: the same matrices and loads), the
    reactions 1e-12 (measured 0), the six first frequencies 1e-12 (measured 0), the path of the step (one increment,
    the ramp of a static step at its end) gives the same static, 1e-12 (measured 0)."""
    deck, mesh, hand, heads = bracket
    setup = Setup.from_deck(deck)
    assert [(d["kind"], d["name"]) for d in deck.setup["declarations"]] == [
        ("material", "alu"), ("material", "steel"), ("displacement", "displacement_1")]
    (step,) = deck.setup["steps"]
    assert (step["name"], step["analysis"], step["inactive"], step["times"]) == ("Load", "static", [], [1.0])
    assert [(d["kind"], d["name"]) for d in step["declarations"]] == [
        ("pressure", "pressure_1"), ("force", "force_1"), ("gravity", "gravity_1")]
    assert step["path"] == {"pressure_1.p": [2.0], "force_1.z": [-500.0 / heads], "gravity_1.z": [-9810.0]}
    assert deck.unsupported == []                       # every keyword of the setup translated
    assert body(deck, "steel")["cells"] == ["SCREW_1", "SCREW_2", "SCREW_3", "SCREW_4"]
    assert body(deck, "displacement_1")["values"] == {"x": 0.0, "y": 0.0, "z": 0.0}
    structure, reference = setup.build(), hand.build()
    named = {"alu.E": "alu.E", "alu.nu": "alu.nu", "alu.rho": "alu.rho", "steel.E": "steel.E", "steel.nu": "steel.nu",
             "steel.rho": "steel.rho", "displacement_1.x": "clamp.x", "displacement_1.y": "clamp.y",
             "displacement_1.z": "clamp.z", "pressure_1.p": "joint.p", "gravity_1.z": "weight.z"}
    for mine, theirs in named.items():
        assert float(structure.values[mine]) == float(reference.values[theirs]), mine
    assert float(structure.values["force_1.z"]) * heads == pytest.approx(-500.0, rel=1e-15)
    static, expected = dj.analysis.static_analysis(structure), dj.analysis.static_analysis(reference)
    assert relative(static.displacement, expected.displacement) < 1e-12
    assert relative(static.reactions, expected.reactions) < 1e-12
    along = dj.analysis.static_analysis(structure, None, step["path"])
    assert relative(along.displacement[-1], expected.displacement) < 1e-12
    modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 6)
    reference_modes = dj.analysis.modal_analysis(reference.stiffness(), reference.mass(), 6)
    assert relative(modes.frequencies, reference_modes.frequencies) < 1e-12


@pytest.mark.gpu
def test_the_static_of_the_bracket_on_the_gpu_equals_the_cpu(bracket):
    """Test 9: the static of the bracket read (test 1) on the GPU (``preconditioner="jacobi"``) against the CPU (its
    factorization), 1e-8 relative (measured 7.8e-13); the times in the decision."""
    deck, _, _, _ = bracket
    structure = Setup.from_deck(deck).build()
    cpu = run_on("cpu", lambda: dj.analysis.static_analysis(structure).displacement)
    gpu = run_on("gpu", lambda: dj.analysis.static_analysis(structure, preconditioner="jacobi").displacement)
    assert {d.platform for d in gpu.result.devices()} == {"gpu"}
    assert relative(gpu.result, cpu.result) < 1e-8


def write_plate(path, element: str, extra: str) -> Path:
    """A flat deck of two planar quads (``element``: CPS4, CPE4, CAX4) in the plane x, y, 1 x 1 each, the element set
    ``ALL`` and the node sets ``LEFT`` and ``RIGHT``; then ``extra``."""
    nodes = [(x, y) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)]
    lines = ["*Node"] + [f"{k + 1}, {x!r}, {y!r}" for k, (x, y) in enumerate(nodes)]
    lines += [f"*Element, type={element}, elset=ALL", "1, 1, 2, 5, 4", "2, 2, 3, 6, 5"]
    lines += ["*Nset, nset=LEFT", "1, 4", "*Nset, nset=RIGHT", "3, 6"]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n" + textwrap.dedent(extra).lstrip("\n"))
    return path


# ------------------------------------------------------------------------------------------------------- test 2
def test_a_material_its_density_its_damping_and_the_places_of_its_values(tmp_path):
    """Test 2 (materials): ``*MATERIAL`` with ``*ELASTIC``, ``*DENSITY`` and ``*DAMPING, ALPHA=, BETA=`` (its
    ``damping_mass`` and ``damping_stiffness``) on the cells of its ``*SOLID SECTION``, its name that of the file; each
    value at the line and the field where the file writes it (exact: the numbers of the file); a material without
    density has no ``rho``; a material that no section names, or without ``*ELASTIC``, is reported (not declared), two
    ``*DAMPING`` in one material too (neither read); a name that `Setup` refuses becomes ``material_<k>``."""
    deck = read(write_box(tmp_path / "box.inp", """\
        *Material, name=steel
        *Density
        7.85e-09,
        *Elastic
        210000., 0.3
        *Damping, alpha=2.5, beta=1e-05
        *Material, name=light
        *Elastic
        1000., 0.25
        *Material, name=spare
        *Elastic
        5., 0.2
        *Material, name=nothing
        *Density
        1.,
        *Solid Section, elset=ALL, material=steel
        """))
    lines = (tmp_path / "box.inp").read_text().splitlines()
    steel = body(deck, "steel")
    assert steel["cells"] == "ALL" and "law" not in steel
    assert steel["values"] == {"E": 210000.0, "nu": 0.3, "rho": 7.85e-09, "damping_mass": 2.5,
                               "damping_stiffness": 1e-05}
    for key, (line, column) in steel["source"]["values"].items():
        if not key.startswith("damping"):
            assert float(lines[line - 1].split(",")[column]) == steel["values"][key], key
    for key, written in (("damping_mass", "alpha=2.5"), ("damping_stiffness", "beta=1e-05")):
        line, column = steel["source"]["values"][key]
        assert lines[line - 1].split(",")[column].strip() == written, key
    assert [d["name"] for d in deck.setup["declarations"]] == ["steel"]
    unread, why = reasons(deck, "*MATERIAL"), " ".join(reasons(deck, "*MATERIAL"))
    assert sum(u.count for u in deck.unsupported if u.card == "*MATERIAL") == 3     # light, spare; nothing
    assert "no *SOLID SECTION" in why and "without elastic constants" in why and len(unread) == 2
    structure = Setup.from_deck(deck).build()
    assert float(structure.values["steel.rho"]) == 7.85e-09 and float(structure.values["steel.damping_mass"]) == 2.5
    refused = read(write_box(tmp_path / "named.inp", MATERIAL.replace("name=steel", "name=a/b").replace(
        "material=steel", "material=a/b")))
    (material,) = refused.setup["declarations"]
    assert material["name"] == "material_1" and material["source"]["name"] == "a/b"
    twice = read(write_box(tmp_path / "twice.inp", MATERIAL.replace(
        "*Solid Section", "*Damping, alpha=1.0\n*Damping, beta=1e-06\n*Solid Section")))
    assert not any(key.startswith("damping") for key in body(twice, "steel")["values"])
    assert sum(u.count for u in twice.unsupported if u.card == "*DAMPING") == 2
    assert "several *DAMPING in one material: none read (one Rayleigh damping per material)" in \
        " ".join(reasons(twice, "*DAMPING"))


@pytest.mark.parametrize("element, formulation, thickness", [
    ("CPS4", "plane_stress", "2.5"), ("CPE4", "plane_strain", ""), ("CAX4", "axisymmetric", "")])
def test_a_section_on_planar_elements_declares_their_hypothesis_and_thickness(tmp_path, element, formulation,
                                                                              thickness):
    """Test 2 (sections): a ``*SOLID SECTION`` on planar continuum elements declares ``elements_<ELSET>``, their
    hypothesis and the thickness of its first data line (1, the default of the format, when the line is empty or
    absent; none for the axisymmetric ones); the model is planar (a support ``ENCASTRE`` holds x and y, its z and
    rotations moot; the gravity takes x and y); the structure builds."""
    deck = read(write_plate(tmp_path / "plate.inp", element, f"""\
        *Material, name=steel
        *Density
        7.85e-09,
        *Elastic
        210000., 0.3
        *Solid Section, elset=ALL, material=steel
        {thickness},
        *Boundary
        LEFT, ENCASTRE
        *Step
        *Static
        *Dload
        ALL, GRAV, 9810., 0., -1., 0.
        *End Step
        """))
    elements = body(deck, "elements_ALL")
    assert (elements["cells"], elements["formulation"]) == ("ALL", formulation)
    expected = {} if formulation == "axisymmetric" else {"thickness": float(thickness or 1.0)}
    assert elements["values"] == expected
    assert body(deck, "displacement_1")["values"] == {"x": 0.0, "y": 0.0}
    assert body(deck, "gravity_1", 0)["values"] == {"y": -9810.0}
    structure = Setup.from_deck(deck).build()
    assert structure.dofmap.dofs_per_node == 2


@pytest.mark.parametrize("line, values", [
    ("Z0, ENCASTRE", {"x": 0.0, "y": 0.0, "z": 0.0}), ("Z0, PINNED", {"x": 0.0, "y": 0.0, "z": 0.0}),
    ("Z0, XSYMM", {"x": 0.0}), ("Z0, YSYMM", {"y": 0.0}), ("Z0, ZSYMM", {"z": 0.0}),
    ("Z0, 1, 3", {"x": 0.0, "y": 0.0, "z": 0.0}), ("Z0, 2, 2, 0.5", {"y": 0.5}), ("Z0, 3", {"z": 0.0}),
    ("z0, 1, 6", {"x": 0.0, "y": 0.0, "z": 0.0})])
def test_each_support_of_the_format_is_a_displacement(tmp_path, line, values):
    """Test 2 (supports): the types of ``*BOUNDARY`` (``ENCASTRE``, ``PINNED``, ``XSYMM``...) and its dofs (first,
    last, magnitude; an empty last dof: the first; the rotations of nodes of solids moot), on a set named in any
    case: one ``displacement`` of its translations."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + "*Boundary\n" + line + "\n"))
    (support,) = [d for d in deck.setup["declarations"] if d["kind"] == "displacement"]
    assert (support["name"], support["nodes"], support["values"]) == ("displacement_1", "Z0", values)
    assert reasons(deck, "*BOUNDARY") == []


def test_supports_on_node_numbers_are_on_an_added_set(tmp_path):
    """Test 2 (node numbers): the lines of ``*BOUNDARY`` on node numbers become a node set added to the deck under
    the name of the declaration (listed in ``setup["sets"]``), one declaration per distinct value; a node of no cell
    (a reference node) is reported with the task that reads its coupling."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Node
        1000, 5., 5., 5.
        *Boundary
        1, 1, 3
        2, 1, 3
        3, 2, 2, 0.25
        1000, 1, 3
        """))
    first, second = [d for d in deck.setup["declarations"] if d["kind"] == "displacement"]
    assert (first["nodes"], first["values"]) == ("displacement_1", {"x": 0.0, "y": 0.0, "z": 0.0})
    assert (second["nodes"], second["values"]) == ("displacement_2", {"y": 0.25})
    assert deck.setup["sets"] == {"node": ["displacement_1", "displacement_2"], "element": [], "surface": []}
    assert deck.node_sets["displacement_1"].tolist() == [1, 2] and deck.node_sets["displacement_2"].tolist() == [3]
    assert any("T05.2" in r and "'1000'" in r for r in reasons(deck, "*BOUNDARY"))
    assert deck.check() == []


def test_a_concentrated_load_on_a_set_of_four_nodes_is_four_times_its_value(tmp_path):
    """Test 2 (``*CLOAD``): the value of the format is on each node of the set (the sense of ``Setup.force`` without
    ``total``): on the four nodes of the face x = 1 of a cube, the load of the structure sums to 4 F (exact: four
    times the number); its node numbers (a set added) and the structure equal to the one written by hand."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Boundary
        X0, ENCASTRE
        *Step
        *Static
        *Cload
        X1, 1, 12.5
        *End Step
        """, n=(1, 1, 1)))
    structure = Setup.from_deck(deck).build()
    load = np.asarray(structure.dofmap.expand(structure.load()))
    assert load[:, 0].sum() == 4 * 12.5 and np.abs(load[:, 1:]).max() == 0.0
    mesh = dj.model.Mesh.from_deck(deck)
    hand = Setup(mesh)
    hand.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    hand.displacement("clamp", "X0", x=0.0, y=0.0, z=0.0)
    hand.force("f", "X1", x=12.5)
    assert np.array_equal(load, np.asarray(hand.build().dofmap.expand(hand.build().load())))


def test_a_pressure_on_element_numbers_and_on_a_surface(tmp_path):
    """Test 2 (``*DLOAD P2``, ``*DSLOAD P``): a pressure on the face S2 of element numbers is on a surface added to the
    deck (rows (element, face) of ``DeckData.surfaces``), one per value; on a surface of the deck, that surface;
    each the facets of the hand declaration on the same faces."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Surface, type=ELEMENT, name=TOP
        ALL, S2
        *Surface, type=ELEMENT, name=BOTTOM
        ALL, S1
        *Boundary
        Z0, ENCASTRE
        *Step
        *Static
        *Dload
        5, P2, 3.
        6, P2, 3.
        7, P2, 4.
        *Dsload
        BOTTOM, P, 1.5
        *End Step
        """))
    names = [d["name"] for d in deck.setup["steps"][0]["declarations"]]
    assert names == ["pressure_1", "pressure_2", "pressure_3"]
    assert body(deck, "pressure_1", 0)["facets"] == "pressure_1" and body(deck, "pressure_3", 0)["facets"] == "BOTTOM"
    face = deck.surfaces["TOP"][0, 1]
    assert deck.surfaces["pressure_1"].tolist() == [[5, face], [6, face]]
    assert deck.surfaces["pressure_2"].tolist() == [[7, face]]
    assert deck.setup["sets"]["surface"] == ["pressure_1", "pressure_2"]
    assert body(deck, "pressure_2", 0)["values"] == {"p": 4.0}


def test_an_initial_velocity_a_frequency_step_and_a_dynamic_step(tmp_path):
    """Test 2 (``*INITIAL CONDITIONS, TYPE=VELOCITY``, ``*FREQUENCY``, ``*DYNAMIC``): the velocity of a set; a
    frequency step is ``modal`` with its number of modes (no path); a dynamic step is ``transient``, its times from
    0 to its period by its increment (the times of its path, exact), its load held (the default amplitude of a
    dynamic step: no path for it)."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Initial Conditions, type=VELOCITY
        Z1, 3, -2.
        *Boundary
        Z0, ENCASTRE
        *Step, name=Modes
        *Frequency
        6,
        *End Step
        *Step, name=Shock
        *Dynamic
        0.1, 1., , 0.25
        *Cload
        Z1, 3, -1.
        *End Step
        """))
    assert body(deck, "initial_velocity_1")["values"] == {"z": -2.0}
    modes, shock = deck.setup["steps"]
    assert (modes["name"], modes["analysis"], modes["settings"], modes["path"], modes["times"]) == (
        "Modes", "modal", {"n_modes": 6}, {}, [])
    assert (shock["name"], shock["analysis"]) == ("Shock", "transient")
    assert shock["times"] == [0.0, 0.25, 0.5, 0.75, 1.0] and shock["path"] == {"time": shock["times"]}
    assert [d["name"] for d in shock["declarations"]] == ["force_1"]
    structure = Setup.from_deck(deck, step=1).build()
    assert float(structure.values["initial_velocity_1.z"]) == -2.0 and float(structure.values["force_1.z"]) == -1.0


def test_a_contact_pair_its_slave_its_friction_and_its_sliding(tmp_path):
    """Test 2 (``*CONTACT PAIR``): the first surface the slave, the second the master; a hard ``*SURFACE BEHAVIOR``
    the method ``"augmented"``; ``*FRICTION`` its coefficient; the finite sliding of the format ``sliding="large"``,
    ``SMALL SLIDING`` the default of `Setup` (small); another law of pressure is reported. The structure builds."""
    contact = """\
        *Material, name=steel
        *Elastic
        210000., 0.3
        *Solid Section, elset=LOWER, material=steel
        *Solid Section, elset=UPPER, material=steel
        *Surface Interaction, name=FRIC
        *Friction
        0.2,
        *Surface Behavior, pressure-overclosure=HARD
        *Contact Pair, interaction=FRIC{small}
        UPPER_BOTTOM, LOWER_TOP
        *Boundary
        LOWER_BASE, ENCASTRE
        UPPER_TOP, 1, 2
        """
    deck = read(write_two_boxes(tmp_path / "large.inp", contact.format(small="")))
    pair = body(deck, "contact_1")
    assert (pair["slave"], pair["master"], pair["method"], pair["sliding"]) == (
        "UPPER_BOTTOM", "LOWER_TOP", "augmented", "large")
    assert pair["values"] == {"friction": 0.2}
    assert reasons(deck, "*CONTACT PAIR") == [] and reasons(deck, "*FRICTION") == []
    Setup.from_deck(deck).build()
    small = read(write_two_boxes(tmp_path / "small.inp", contact.format(small=", small sliding")))
    assert "sliding" not in body(small, "contact_1")
    soft = read(write_two_boxes(tmp_path / "soft.inp", contact.format(small="").replace(
        "pressure-overclosure=HARD", "pressure-overclosure=EXPONENTIAL")))
    assert [d["kind"] for d in soft.setup["declarations"]] == ["material", "displacement", "displacement"]
    assert any("not hard" in r for r in reasons(soft, "*CONTACT PAIR"))


def test_the_cards_not_translated_stay_reported_with_their_task(tmp_path):
    """Test 2 (what is not read): each card that the reader does not translate stays in ``DeckData.unsupported``,
    with the task that would take it (a plasticity: not read, its material elastic; the coupling T05.2, the tie T05.3;
    the large transformations: not read); a load outside a step and an unknown card too; the comment before a card is
    never the name of its declaration."""
    deck = read(write_box(tmp_path / "box.inp", """\
        *Material, name=steel
        *Elastic
        210000., 0.3
        *Plastic, hardening=KINEMATIC
        250., 0.
        300., 0.1
        *Solid Section, elset=ALL, material=steel
        *Surface, type=ELEMENT, name=TOP
        ALL, S2
        *Node
        1000, 0.5, 0.5, 2.
        *Nset, nset=RP
        1000
        *Coupling, constraint name=C1, ref node=RP, surface=TOP
        *Kinematic
        *Tie, name=T1
        TOP, TOP
        *Cload
        Z1, 3, 1.
        *Frobnicate
        ** Name: Clamp
        *Boundary
        Z0, ENCASTRE
        *Step, nlgeom=YES
        *Static
        *End Step
        """))
    assert reasons(deck, "*PLASTIC") == plastic_not_read()
    assert "T05.2" in reasons(deck, "*COUPLING")[0] and "T05.2" in reasons(deck, "*KINEMATIC")[0]
    assert "T05.3" in reasons(deck, "*TIE")[0]
    assert "outside a step" in reasons(deck, "*CLOAD")[0]
    assert "not read by the setup reader" in reasons(deck, "*FROBNICATE")[0]
    assert "(NLGEOM=YES): not read" in reasons(deck, "*STEP")[0]
    assert [d["name"] for d in deck.setup["declarations"]] == ["steel", "displacement_1"]
    assert body(deck, "steel")["values"] == {"E": 210000.0, "nu": 0.3}


@pytest.mark.parametrize("kind, line", [("R", "1., 1., 0., 0., 0., 1."), ("C", "0., 0., 0., 0., 0., 1.")])
def test_the_conditions_of_transformed_nodes_are_reported_not_declared(tmp_path, kind, line):
    """Task T05.4: the components of a support, a load and an equation on nodes of a ``*TRANSFORM``, rectangular or
    cylindrical, are along its axes: each is reported with ``frame=``, none is declared along the global axes; a support
    whose three translations are zero is the same in any axes: declared. An initial velocity is along the global axes
    whatever the transformation (the rule of the format): declared. The nodes of the other sets are read as before."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + f"""\
*Transform, nset=X1, type={kind}
{line}
*Boundary
X0, 1, 3
X1, 1, 1
*Boundary
X1, 1, 3, 0.
*Initial Conditions, type=VELOCITY
X1, 1, 2.
Y0, 1, 2.
*Equation
2
X1, 1, 1., Z1, 1, -1.
*Step
*Static
*Cload
X1, 2, 3.
X0, 2, 3.
*End Step
"""))
    assert not reasons(deck, "*INITIAL CONDITIONS")
    for card, count in (("*BOUNDARY", 1), ("*EQUATION", 1), ("*CLOAD", 1)):
        told = reasons(deck, card)
        assert len(told) == count and "frame=" in told[0] and "'X1'" in told[0], card
    supports = [d for d in deck.setup["declarations"] if d["kind"] == "displacement"]
    assert [(d["nodes"], d["values"]) for d in supports] == [("X0", {"x": 0.0, "y": 0.0, "z": 0.0}),
                                                             ("X1", {"x": 0.0, "y": 0.0, "z": 0.0})]
    assert not [d for d in deck.setup["declarations"] if d["kind"] == "constraint"]
    velocities = [d for d in deck.setup["declarations"] if d["kind"] == "initial_velocity"]
    assert [(d["nodes"], d["values"]) for d in velocities] == [(["X1", "Y0"], {"x": 2.0})]
    (load,) = [d for d in deck.setup["steps"][0]["declarations"] if d["kind"] == "force"]
    assert load["nodes"] == "X0"
    assert list(deck.frames) == (["X1_FRAME"] if kind == "R" else [])
    assert len(reasons(deck, "*TRANSFORM")) == (0 if kind == "R" else 1)


# ------------------------------------------------------------------------------------------------- *PLASTIC
PLASTIC = """\
*Material, name=steel
*Elastic
210000., 0.3
*Plastic{options}
{lines}
*Solid Section, elset=ALL, material=steel
*Boundary
Z0, ENCASTRE
"""


@pytest.mark.parametrize("options, lines", [
    ("", "250., 0.\n300., 0.1\n320., 0.25"),
    ("", "250., 0.\n300., 0.1"),
    ("", "250.,"),
    ("", "300., 0.\n250., 0.1"),
    (", hardening=COMBINED", "250., 0.\n300., 0.1"),
    (", hardening=KINEMATIC", "250., 0.\n300., 0.1"),
    (", extrapolation=LINEAR", "250., 0.\n300., 0.1"),
    (", rate=0.1", "250., 0.\n300., 0.1"),
    (", scalestress", "250., 0.\n300., 0.1"),
    (", dependencies=1", "250., 0., , 1.\n300., 0.1, , 1."),
    ("", "250., 0., 20.\n300., 0.1, 20."),
    ("", "250., 0.1"),
    ("", "250., 0.\n*Plastic\n260., 0."),
    ("", "<sy0>, 0.\n300., 0.1"),
])
def test_a_plastic_card_is_reported_and_its_material_stays_elastic(tmp_path, options, lines):
    """Plasticity is not in dyna_jax 1.0 (decision of 16/12/2026, the J2 law archived): every ``*PLASTIC`` (a table,
    one line, any option, two in one material, a field that is not a number) stays in ``DeckData.unsupported`` (the
    cards of a file in one entry, their count), with the one reason of the reader, and the material is declared from
    its ``*ELASTIC`` alone (E, nu, no law; the numbers of the file, exact); `Setup.from_deck` builds it. The same for
    an orthotropic material (its engineering constants) and for a material in plane stress."""
    deck = read(write_box(tmp_path / "box.inp", PLASTIC.format(options=options, lines=lines)))
    assert reasons(deck, "*PLASTIC") == plastic_not_read(1 + lines.count("*Plastic"))  # one entry a file
    steel = body(deck, "steel")
    assert "law" not in steel and steel["values"] == {"E": 210000.0, "nu": 0.3}
    Setup.from_deck(deck).build()
    constants = "*Elastic, type=ENGINEERING CONSTANTS\n2e5, 1e5, 1e5, 0.3, 0.3, 0.3, 5e4, 5e4,\n5e4"
    orthotropic = read(write_box(tmp_path / "orthotropic.inp", PLASTIC.format(options="", lines="250., 0.").replace(
        "*Elastic\n210000., 0.3", constants)))
    assert body(orthotropic, "steel")["law"] == "orthotropic_elastic"
    assert reasons(orthotropic, "*PLASTIC") == plastic_not_read()
    plane = read(write_plate(tmp_path / "plate.inp", "CPS4", PLASTIC.format(options="", lines="250., 0.\n300., 0.1")
                             .replace("*Boundary\nZ0, ENCASTRE\n", "")))
    assert "law" not in body(plane, "steel") and reasons(plane, "*PLASTIC") == plastic_not_read()
    Setup.from_deck(plane).build()


# ------------------------------------------------------------------------------------------------------- test 3
def test_the_engineering_constants_give_the_compliance_of_their_definition(tmp_path):
    """Test 3: ``*ELASTIC, TYPE=ENGINEERING CONSTANTS`` (E1, E2, E3, nu12, nu13, nu23, G12, G13, G23 on two lines)
    declares the orthotropic law in the global axes, whose compliance is that of the definition of the constants of
    the format, written here from it: under sigma_i alone, eps_i = sigma_i / E_i and eps_j = -nu_ij sigma_i / E_i; a
    shear stress tau_ij gives gamma_ij = tau_ij / G_ij. The compliance of the stiffness of the law (its Hessian),
    1e-14 relative (measured 3.4e-17)."""
    constants = [200000.0, 150000.0, 100000.0, 0.3, 0.25, 0.2, 60000.0, 50000.0, 40000.0]
    deck = read(write_box(tmp_path / "box.inp", f"""\
        *Material, name=ply
        *Density
        1.5e-09,
        *Elastic, type=ENGINEERING CONSTANTS
        {", ".join(map(repr, constants[:8]))}
        {constants[8]!r},
        *Solid Section, elset=ALL, material=ply
        """))
    ply = body(deck, "ply")
    assert ply["law"] == "orthotropic_elastic"
    E1, E2, E3, nu12, nu13, nu23, G12, G13, G23 = constants
    assert ply["values"] == {"Ex": E1, "Ey": E2, "Ez": E3, "nu_xy": nu12, "nu_xz": nu13, "nu_yz": nu23,
                             "G_xy": G12, "G_xz": G13, "G_yz": G23, "rho": 1.5e-09}
    values = {k: v for k, v in ply["values"].items() if k != "rho"}

    def energy(e):                                      # e = (eps_11, eps_22, eps_33, gamma_12, gamma_13, gamma_23)
        eps = jnp.array([[e[0], e[3] / 2, e[4] / 2], [e[3] / 2, e[1], e[5] / 2], [e[4] / 2, e[5] / 2, e[2]]])
        return dj.elements.materials.orthotropic_elastic(eps, **values)

    stiffness = np.asarray(jax.hessian(energy)(jnp.zeros(6)))
    compliance = np.linalg.inv(stiffness)
    definition = np.zeros((6, 6))
    definition[:3, :3] = [[1 / E1, -nu12 / E1, -nu13 / E1], [-nu12 / E1, 1 / E2, -nu23 / E2],
                          [-nu13 / E1, -nu23 / E2, 1 / E3]]
    definition[3:, 3:] = np.diag([1 / G12, 1 / G13, 1 / G23])
    assert relative(compliance, definition) < 1e-14
    Setup.from_deck(deck).build()


@pytest.mark.parametrize("elastic", ["ENGINEERING CONSTANTS", "ISOTROPIC"])
def test_the_orientation_of_an_anisotropic_section_is_said_at_warning_level(tmp_path, caplog, elastic):
    """A solid section with ``ORIENTATION=`` (task T03.4: the axes of a material are given by ``Setup.frame`` and
    ``Setup.assign(..., frame=)``, the frames of a deck are T12.2 to T12.4): with an anisotropic material (``*ELASTIC,
    TYPE=ENGINEERING CONSTANTS``) a WARNING says that its axes are not read, that the material is in the global axes,
    and what to declare (exact message); with an isotropic one, no WARNING (the orientation changes nothing). Both
    keep the reason of the parameter not read."""
    constants = ["*Elastic, type=ENGINEERING CONSTANTS", "150., 10., 12., 0.3, 0.25, 0.45, 5., 4.5,", "3.5,"] \
        if elastic != "ISOTROPIC" else ["*Elastic", "2e5, 0.3"]
    path = write_box(tmp_path / "ori.inp", "\n".join([
        "*Orientation, name=ORI, system=RECTANGULAR", "0.866025, 0.5, 0., -0.5, 0.866025, 0.", "*Material, name=ply",
        *constants, "*Solid Section, elset=ALL, material=ply, orientation=ORI", ""]))
    with caplog.at_level(logging.WARNING, logger="dyna_jax.exchange"):
        deck = read(path)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "orientation" in
              r.getMessage()]
    assert any("solid section: its parameters ['ORIENTATION'] are not read (the axes of a material: "
               "Setup.assign(material, cells, frame=))" in reason for reason in reasons(deck, "*SOLID SECTION"))
    if elastic == "ISOTROPIC":
        assert warned == []
        return
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if text.startswith("*Solid Section"))
    assert warned == [f"setup: ori.inp:{line}: the solid section of the element set 'ALL' gives its material 'ply' "
                      "(*ELASTIC, TYPE=ENGINEERING CONSTANTS) the axes of the orientation 'ORI', which are not "
                      "read: the material is in the global axes of the mesh; declare its axes, setup.frame(name, "
                      "axes=...) (or shape='cylindrical'), then setup.assign(material, cells, frame=name) on these "
                      "cells"]


# ------------------------------------------------------------------------------------------------------- test 4
def test_the_reactions_of_a_gravity_and_the_force_of_a_pressure(tmp_path):
    """Test 4: a cube of 1 x 2 x 3 clamped at z = 0 under ``*DLOAD GRAV`` (9810 along -z): the vertical reactions sum
    to m g = rho V g, 1e-12 relative (measured 3.5e-16); a pressure ``P2`` on the top faces of the elements of
    the top layer (by their numbers): its load sums to -p A n (n = +z the outward normal of S2, A = 1 x 2), 1e-13
    relative (measured 0), the other components 1e-13 of it (measured 1.1e-16), at the end of the second step,
    whose ``OP=NEW`` ramps the gravity of the first down to zero (its path)."""
    mesh = box(2, 2, 2, 1.0, 2.0, 3.0)
    top = [str(k + 1) for k in np.flatnonzero(mesh.cell_centers()[:, 2] > 1.5)]
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + f"""\
        *Boundary
        Z0, ENCASTRE
        *Step
        *Static
        *Dload
        , GRAV, 9810., 0., 0., -1.
        *End Step
        *Step
        *Static
        *Dload, op=NEW
        {", P2, 4.\n        ".join(top)}, P2, 4.
        *End Step
        """, size=(1.0, 2.0, 3.0)))
    gravity = Setup.from_deck(deck, step=0).build()
    reactions = np.asarray(dj.analysis.static_analysis(gravity).reactions)
    weight = 7.85e-9 * 6.0 * 9810.0
    assert abs(reactions[:, 2].sum() - weight) / weight < 1e-12
    assert body(deck, "gravity_1", 0)["values"] == {"z": -9810.0}
    assert "cells" not in body(deck, "gravity_1", 0)                   # an empty element set: every element
    second = deck.setup["steps"][1]                     # OP=NEW ramps the gravity down to zero over the step
    assert [d["name"] for d in second["declarations"]] == ["gravity_1", "pressure_1"]
    assert second["path"] == {"gravity_1.z": [0.0], "pressure_1.p": [4.0]} and second["inactive"] == []
    pressure = Setup.from_deck(deck, step=1).build()
    load = np.asarray(pressure.dofmap.expand(pressure.load({k: v[-1] for k, v in second["path"].items()})))
    assert abs(load[:, 2].sum() - (-4.0 * 2.0)) / 8.0 < 1e-13 and np.abs(load[:, :2].sum(0)).max() < 1e-13 * 8.0


# ------------------------------------------------------------------------------------------------------- test 5
STEPS = """\
*Amplitude, name=A1
0., 0., 0.5, 1., 1., 0.5
*Boundary
Z0, ENCASTRE
*Step, name=Push
*Static
0.1, 1., 1e-05, 0.25
*Cload, amplitude=A1
Z1, 3, -1.
*Boundary
X0, 1, 1
*End Step
*Step, name=Release
*Static
0.25, 1., 1e-05, 0.25
*Boundary, op=NEW
Z0, 1, 3
*Cload, op=MOD
Z1, 3, -2.
*End Step
"""


def test_two_steps_their_supports_new_and_modified_and_the_path_of_an_amplitude(tmp_path):
    """Test 5: two static steps. The first adds a support (``OP=MOD``, the default) and a force under a tabular
    amplitude (0, 0), (0.5, 1), (1, 0.5), by increments of 0.25: its times are the breakpoints refined by the
    increment, its path the amplitude at them times the value, exact (the numbers -0.5, -1, -0.75, -0.5). The
    second removes the supports in effect (``OP=NEW``: the clamp of the model data inactive, the support of the first
    step not inherited, its freed dofs reported), declares its own, and replaces the force of the same region and
    component (``OP=MOD``): a ramp from its value at the end of the first step (-1 times 0.5) to its own, exact.
    ``Setup.from_deck`` refuses a file of two steps without ``step=``; the static of the second step equals that of
    the setup written by hand, 1e-12 relative (measured 0)."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + STEPS))
    push, release = deck.setup["steps"]
    assert [d["name"] for d in deck.setup["declarations"]] == ["steel", "displacement_1"]
    assert (push["name"], push["inactive"], [d["name"] for d in push["declarations"]]) == (
        "Push", [], ["force_1", "displacement_2"])
    assert push["times"] == [0.25, 0.5, 0.75, 1.0]
    assert push["path"] == {"force_1.z": [-0.5, -1.0, -0.75, -0.5]}
    assert (release["name"], release["inactive"]) == ("Release", ["displacement_1"])
    assert [d["name"] for d in release["declarations"]] == ["displacement_3", "force_2"]
    assert release["times"] == [0.25, 0.5, 0.75, 1.0]
    assert release["path"] == {"force_2.z": [-0.875, -1.25, -1.625, -2.0]}     # from -0.5, A1 at the end of Push
    assert any("OP=NEW frees 6" in r for r in reasons(deck, "*STEP"))
    with pytest.raises(ValueError, match=r"2 steps \['Push', 'Release'\]: give step="):
        Setup.from_deck(deck)
    for wrong in (2, -1, True, "Push"):
        with pytest.raises(ValueError, match="step= is an index"):
            Setup.from_deck(deck, step=wrong)
    structure = Setup.from_deck(deck, step=1).build()
    assert "displacement_1.x" not in structure.values and "displacement_2.x" not in structure.values
    hand = Setup(dj.model.Mesh.from_deck(deck))
    hand.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    hand.displacement("clamp", "Z0", x=0.0, y=0.0, z=0.0)
    hand.force("push", "Z1", z=-2.0)
    static = dj.analysis.static_analysis(structure)
    assert relative(static.displacement, dj.analysis.static_analysis(hand.build()).displacement) < 1e-12
    along = dj.analysis.static_analysis(Setup.from_deck(deck, step=0).build(), None, push["path"])
    assert np.asarray(along.displacement).shape[0] == 4


def test_a_load_that_clashes_with_an_inherited_one_is_reported(tmp_path):
    """Test 5 (propagation): a load of a step on some of the nodes of a load inherited from the previous step (a
    declaration of its own for those nodes, which the reader does not split) is reported, not read; a step whose
    procedure dyna_jax does not run is reported with its cards."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Nset, nset=CORNER
        27
        *Boundary
        Z0, ENCASTRE
        *Step
        *Static
        *Cload
        Z1, 3, -1.
        *End Step
        *Step
        *Static
        *Cload
        CORNER, 3, -5.
        *End Step
        *Step
        *Buckle
        3,
        *Cload
        Z1, 3, -1.
        *End Step
        """))
    assert len(deck.setup["steps"]) == 2
    assert [d["name"] for d in deck.setup["steps"][1]["declarations"]] == ["force_1"]
    assert any("not all of its region" in r for r in reasons(deck, "*CLOAD"))
    assert any("*BUCKLE" in r for r in reasons(deck, "*BUCKLE"))



def test_a_load_on_numbers_changed_in_a_later_step_replaces_it_from_its_value(tmp_path):
    """Test 5 (``OP=MOD`` by dofs): a force on a node number and a pressure on an element number, changed in the next
    step on the same dofs, replace those of the first step (the dofs, not the names of the sets the reader added),
    and the ramp of the static step goes from the value of the first step to the new one: 10 to 20 and 3 to 4 at the
    increments 0.5 and 1, exact."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Boundary
        Z0, ENCASTRE
        *Step, name=One
        *Static
        *Cload
        27, 2, 10.
        *Dload
        5, P2, 3.
        *End Step
        *Step, name=Two
        *Static
        0.5, 1., , 0.5
        *Cload
        27, 2, 20.
        *Dload
        5, P2, 4.
        *End Step
        """))
    two = deck.setup["steps"][1]
    assert [d["name"] for d in two["declarations"]] == ["force_2", "pressure_2"]
    assert two["path"] == {"force_2.y": [15.0, 20.0], "pressure_2.p": [3.5, 4.0]}
    assert reasons(deck, "*CLOAD") == [] and reasons(deck, "*DLOAD") == []


def test_a_later_step_that_changes_some_components_splits_the_declaration(tmp_path):
    """Test 5 (``OP=MOD`` by components): a step that changes the z of a force on x and z of the first step replaces
    that component; its x stays, a declaration of its own (``force_3``) held at its value; the load of the second
    step sums to 9 x 5 along x and 9 x -2 along z on the nine nodes of the face (exact)."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Boundary
        Z0, ENCASTRE
        *Step, name=One
        *Static
        *Cload
        Z1, 1, 5.
        Z1, 3, -1.
        *End Step
        *Step, name=Two
        *Static
        *Cload
        Z1, 3, -2.
        *End Step
        """))
    assert body(deck, "force_1", 0)["values"] == {"x": 5.0, "z": -1.0}
    two = deck.setup["steps"][1]
    assert [d["name"] for d in two["declarations"]] == ["force_3", "force_2"]
    assert (body(deck, "force_3", 1)["nodes"], body(deck, "force_3", 1)["values"]) == ("Z1", {"x": 5.0})
    assert two["path"] == {"force_2.z": [-2.0]}
    structure = Setup.from_deck(deck, step=1).build()
    load = np.asarray(structure.dofmap.expand(structure.load())).sum(0)
    assert load.tolist() == [45.0, 0.0, -18.0]


def test_a_frequency_step_neither_advances_the_time_nor_passes_its_changes(tmp_path):
    """Test 5 (linear perturbation): a frequency step between two static ones takes the supports of the first and
    its own (its ``OP=NEW`` holds in it only), none of the loads; the third step continues the first: the clamp of
    the model data active, the time of an amplitude in total time 2 at its end (not 3), its force -2 x 2 = -4; the
    force of the first, removed by ``OP=NEW``, ramped down to zero (exact)."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Amplitude, name=T, time=TOTAL TIME
        0., 0., 3., 3.
        *Boundary
        Z0, ENCASTRE
        *Step, name=Load
        *Static
        *Cload, amplitude=T
        Z1, 3, -1.
        *End Step
        *Step, name=Modes
        *Frequency
        4,
        *Boundary, op=NEW
        Z0, 1, 1
        *End Step
        *Step, name=More
        *Static
        *Cload, amplitude=T, op=NEW
        Z1, 3, -2.
        *End Step
        """))
    load, modes, more = deck.setup["steps"]
    assert load["path"] == {"force_1.z": [-1.0]}
    assert [d["name"] for d in modes["declarations"]] == ["displacement_2"] and modes["inactive"] == ["displacement_1"]
    assert more["inactive"] == [] and [d["name"] for d in more["declarations"]] == ["force_1", "force_2"]
    assert more["path"] == {"force_1.z": [0.0], "force_2.z": [-4.0]}
    assert "displacement_1.z" in Setup.from_deck(deck, step=2).build().values


def test_a_field_that_is_not_a_number_leaves_its_card_reported(tmp_path):
    """A field of a setup card that is not a number (a parameter ``<name>`` of the file) makes that card not read and
    reported; the rest of the deck is read (as without ``setup=True``)."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL.replace("210000.", "<modulus>") + """\
        *Boundary
        Z0, ENCASTRE
        *Step
        *Static
        *Cload
        Z1, 3, <load>
        *End Step
        """))
    assert "is not a number" in reasons(deck, "*CLOAD")[0] and "is not a number" in reasons(deck, "*MATERIAL")[0]
    assert [d["name"] for d in deck.setup["declarations"]] == ["displacement_1"]
    assert deck.setup["steps"][0]["declarations"] == []


def test_the_names_the_reader_adds_and_the_reasons_of_other_elements(tmp_path):
    """The sets of the terms of an equation on numbers are free names (a set ``constraint_1_1`` of the deck makes it
    ``constraint_2``); the damage of a material is reported once, as a material option; a support on the nodes of a
    shell names the task of the shells (T04.4), not that of the couplings."""
    deck = read(write_box(tmp_path / "box.inp", """\
        *Node
        1001, 0., 0., 2.
        1002, 1., 0., 2.
        1003, 1., 1., 2.
        1004, 0., 1., 2.
        *Element, type=S4R, elset=SKIN
        1000, 1001, 1002, 1003, 1004
        *Nset, nset=SKIN_NODES
        1001, 1002, 1003, 1004
        *Nset, nset=constraint_1_1
        1
        *Material, name=steel
        *Elastic
        210000., 0.3
        *Damage Initiation, criterion=DUCTILE
        0.1, 0., 0.
        *Solid Section, elset=ALL, material=steel
        *Equation
        2
        27, 1, 1., 26, 1, -1.
        *Boundary
        SKIN_NODES, ENCASTRE
        """))
    (relation,) = [d for d in deck.setup["declarations"] if d["kind"] == "constraint"]
    assert relation["name"] == "constraint_2" and [t["nodes"] for t in relation["terms"]] == [
        "constraint_2_1", "constraint_2_2"]
    assert deck.node_sets["constraint_1_1"].tolist() == [1]
    (damage,) = reasons(deck, "*DAMAGE INITIATION")
    assert "SURFACE INTERACTION" not in damage
    assert "T04.4" in reasons(deck, "*BOUNDARY")[0] and "T05.2" not in reasons(deck, "*BOUNDARY")[0]


def test_the_z_of_a_planar_model_is_moot_when_zero_and_reported_otherwise(tmp_path):
    """In a planar model (no z): the dof 3 held at zero is moot (``ENCASTRE``, ``1, 3``); prescribed to a value, a
    force, a velocity or a relation along it are reported."""
    deck = read(write_plate(tmp_path / "plate.inp", "CPS4", """\
        *Material, name=steel
        *Elastic
        210000., 0.3
        *Solid Section, elset=ALL, material=steel
        *Boundary
        LEFT, 1, 3
        RIGHT, 3, 3, 0.5
        *Initial Conditions, type=VELOCITY
        RIGHT, 3, 1.
        *Equation
        2
        3, 3, 1., 6, 3, -1.
        *Step
        *Static
        *Cload
        RIGHT, 3, 1.
        *End Step
        """))
    assert body(deck, "displacement_1")["values"] == {"x": 0.0, "y": 0.0}
    assert len(deck.setup["declarations"]) == 3                       # the material, its elements, the support
    for card in ("*BOUNDARY", "*INITIAL CONDITIONS", "*EQUATION", "*CLOAD"):
        assert reasons(deck, card), card
    Setup.from_deck(deck).build()

# ------------------------------------------------------------------------------------------------------- test 6
def usecases() -> Path:
    root = os.environ.get("HYTWIN_USECASES")
    if not root or not (Path(root) / "static_bolt" / "04_Abaqus_INPUTS.zip").is_file():
        pytest.skip("real data absent: set HYTWIN_USECASES to the folder holding static_bolt/")
    return Path(root)


@pytest.mark.slow
def test_the_72_decks_of_static_bolt_read_their_setup(tmp_path):
    """Test 6: the 72 decks of ``static_bolt`` (Abaqus, one specimen and one, two or four rigid bolts) read with
    their setup: the material of the specimen (E, nu, rho of the file; its plasticity reported, not read), its two
    supports of the model data made inactive by the step (``OP=NEW``) and declared again in it, the one static step
    (NLGEOM reported, not read) of 100 increments of 0.01; the couplings (T05.2), the rigid bolts and their contact
    pairs (an analytic rigid of ``Setup.rigid`` to declare by hand) and the supports of the reference nodes reported;
    the structure of the step builds on each (the rigid elements R3D4 of the bolts dropped at reading: dyna_jax
    computes no meshed rigid body)."""
    with zipfile.ZipFile(usecases() / "static_bolt" / "04_Abaqus_INPUTS.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".inp"))
        archive.extractall(tmp_path, members=names)
    assert len(names) == 72
    for name in names:
        deck = read(tmp_path / name, skip_elements=("R3D4",))
        assert deck.check() == [], name
        n_bolts = {"SB": 1, "TB": 2, "FB": 4}[Path(name).name.split("_")[2]]
        (material,) = [d for d in deck.setup["declarations"] if d["kind"] == "material"]
        assert material["cells"] == "Specimen-1.ALL" and "law" not in material, name
        assert set(material["values"]) == {"E", "nu", "rho"}, name
        (step,) = deck.setup["steps"]
        assert step["analysis"] == "static" and len(step["times"]) == 100 and step["times"][-1] == 1.0, name
        assert step["inactive"] == ["displacement_1", "displacement_2"], name
        assert reasons(deck, "*PLASTIC") == plastic_not_read() and \
            "(NLGEOM=YES): not read" in reasons(deck, "*STEP")[0], name
        assert "T05.2" in reasons(deck, "*COUPLING")[0], name
        pairs = reasons(deck, "*CONTACT PAIR")
        assert len(pairs) == n_bolts and all("Setup.rigid" in r for r in pairs), name
        assert any("T05.2" in r for r in reasons(deck, "*BOUNDARY")), name
        Setup.from_deck(deck, step=0).build()


# ------------------------------------------------------------------------------------------------------- test 8
def test_without_setup_the_deck_is_that_of_the_mesh_reader(tmp_path, bracket):
    """Test 8: ``setup=False`` (the default) reads what the reader read before T12.3 (``DeckData.setup`` None, the
    setup cards reported as before: the comparison with main of the branch is in the decision); with ``setup=True``
    the mesh, its sets and its materials are the same, plus the sets that the setup adds (listed in
    ``setup["sets"]``), and the cards that the setup takes leave ``unsupported``."""
    path = write_box(tmp_path / "box.inp", MATERIAL + STEPS + """\
        *Step
        *Static
        *Dload
        1, P2, 3.
        *End Step
        """)
    plain, read_setup = read_deck(path, units="mm"), read(path)
    assert plain.setup is None and "setup=" not in repr(plain)
    assert np.array_equal(plain.coords, read_setup.coords) and plain.node_ids.tolist() == read_setup.node_ids.tolist()
    assert [b.connectivity.tolist() for b in plain.elements] == [b.connectivity.tolist() for b in read_setup.elements]
    assert plain.materials == read_setup.materials
    added = read_setup.setup["sets"]
    assert added == {"node": [], "element": [], "surface": ["pressure_1"]}
    assert set(read_setup.surfaces) - set(plain.surfaces) == {"pressure_1"}
    assert {k: v.tolist() for k, v in plain.node_sets.items()} == {k: v.tolist() for k, v in
                                                                   read_setup.node_sets.items()}
    cards = {u.card for u in plain.unsupported}
    assert {"*MATERIAL", "*BOUNDARY", "*CLOAD", "*STEP", "*AMPLITUDE"} <= cards
    (note,) = read_setup.unsupported                   # the supports of X0 that OP=NEW frees in the step Release
    assert note.card == "*STEP" and "OP=NEW frees 6 supported dofs" in note.reason


# ------------------------------------------------------------------------------------------------------ test 10
def test_an_equation_is_the_constraint_written_by_hand(tmp_path):
    """Test 10: ``*EQUATION`` (2 terms: u_x of each node of the face z = 1 equals u_x of the centre node) is the
    ``constraint`` of its terms, the first the slave; the static under a force on that face equals the one of the
    constraint written by hand, 1e-13 relative (measured 0). On node numbers, its terms are sets added to the deck
    (``constraint_<k>_<t>``)."""
    mesh = box(2, 2, 2)
    centre = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, 0.5), axis=1))[0]) + 1
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + f"""\
        *Nset, nset=CENTRE
        {centre}
        *Equation
        2
        Z1, 1, 1., CENTRE, 1, -1.
        *Boundary
        Z0, ENCASTRE
        *Step
        *Static
        *Cload
        Z1, 1, 1.
        *End Step
        """))
    relation = body(deck, "constraint_1")
    assert relation["terms"] == [{"nodes": "Z1", "component": "x", "coefficient": 1.0},
                                 {"nodes": "CENTRE", "component": "x", "coefficient": -1.0}]
    hand = Setup(dj.model.Mesh.from_deck(deck))
    hand.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    hand.displacement("clamp", "Z0", x=0.0, y=0.0, z=0.0)
    hand.constraint("tie", [("Z1", "x", 1.0), ("CENTRE", "x", -1.0)])
    hand.force("f", "Z1", x=1.0)
    static = dj.analysis.static_analysis(Setup.from_deck(deck).build())
    expected = dj.analysis.static_analysis(hand.build())
    assert relative(static.displacement, expected.displacement) < 1e-13
    numbers = read(write_box(tmp_path / "numbers.inp", MATERIAL + f"""\
        *Equation
        2
        27, 2, 1., {centre}, 2, -0.5
        """))
    terms = body(numbers, "constraint_1")["terms"]
    assert [t["nodes"] for t in terms] == ["constraint_1_1", "constraint_1_2"]
    assert numbers.node_sets["constraint_1_2"].tolist() == [centre]


# ----------------------------------------------------------------------------------- Setup.from_deck, read_deck
def test_from_deck_converts_the_fields_by_id_and_prefixes_its_errors_by_the_card(tmp_path):
    """``Setup.from_deck``: a value given as a field by id of the file (``{"ids", "values"}``) becomes the array of
    the size of the mesh (the values at the cells or nodes of those ids, exact); an error of a declaration is raised
    prefixed by the file and line of its card; a deck read without setup, or of another schema, is refused."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + "*Boundary\nZ0, ENCASTRE\n"))
    setup = copy_setup(deck)
    steel = setup["declarations"][0]
    steel["values"]["E"] = {"ids": deck.element_sets["ALL"].tolist(), "values": [2e5 + k for k in range(8)]}
    edited = dataclasses.replace(deck, setup=setup)
    structure = Setup.from_deck(edited).build()
    mesh = dj.model.Mesh.from_deck(deck)
    assert np.asarray(structure.values["steel.E"]).tolist() == [2e5 + k for k in
                                                                 np.argsort(np.argsort(mesh.cell_ids)).tolist()]
    broken = copy_setup(deck)
    broken["declarations"][1]["values"] = {"w": 0.0}
    line = broken["declarations"][1]["source"]["line"]
    with pytest.raises(TypeError, match=rf"^box\.inp:{line}: "):
        Setup.from_deck(dataclasses.replace(deck, setup=broken))
    with pytest.raises(ValueError, match="setup=True"):
        Setup.from_deck(read_deck(tmp_path / "box.inp", units="mm"))
    other = copy_setup(deck)
    other["schema"] = "dyna_jax-deck-setup/0"
    with pytest.raises(ValueError, match="dyna_jax-deck-setup/1"):
        Setup.from_deck(dataclasses.replace(deck, setup=other))


def copy_setup(deck) -> dict:
    return copy.deepcopy(deck.setup)


def test_read_deck_refuses_setup_for_the_other_formats_and_a_setup_not_bool(tmp_path):
    """``read_deck(setup=...)``: a value other than True or False is a TypeError; ``setup=True`` for a format whose
    reader does not read its setup yet is a ValueError that names its task (before reading the file)."""
    with pytest.raises(TypeError, match="True or False"):
        read_deck(tmp_path / "x.inp", setup="yes")
    with pytest.raises(ValueError, match="T12.4"):
        read_deck(tmp_path / "x.bdf", setup=True)
    with pytest.raises(ValueError, match="T12.2"):
        read_deck(tmp_path / "x.cdb", setup=True)


def test_deck_check_lists_the_setup_sets_that_are_missing(tmp_path):
    """``DeckData.check``: a declaration of the setup on a set that the deck does not have, or an added set that is
    not in the deck, is listed; the form of ``DeckData.setup`` is checked at the construction."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + "*Boundary\n1, 1, 3\n"))
    assert deck.check() == []
    broken = copy_setup(deck)
    broken["declarations"][1]["nodes"] = "NOPE"
    assert any("NOPE" in p for p in dataclasses.replace(deck, setup=broken).check())
    del deck.node_sets["displacement_1"]
    assert any("displacement_1" in p for p in deck.check())
    with pytest.raises((TypeError, ValueError)):
        dataclasses.replace(deck, setup={"schema": "dyna_jax-deck-setup/1"})


def test_the_product_tree_by_sets_ignores_the_sets_of_the_setup(tmp_path):
    """``ProductTree.from_deck(deck, "sets")``: an element set that the setup added (a gravity on element numbers)
    makes no part; its metadata says why."""
    deck = read(write_box(tmp_path / "box.inp", MATERIAL + """\
        *Step
        *Static
        *Dload
        1, GRAV, 9810., 0., 0., -1.
        *End Step
        """))
    assert deck.setup["sets"]["element"] == ["gravity_1"]
    tree = dj.model.ProductTree.from_deck(deck, "sets")
    assert [tree.node(p).name for p in tree.paths("part")] == ["ALL"]
    assert tree.metadata["ignored_sets"]["gravity_1"] == "setup"


def test_a_structure_read_passes_jit_vmap_eval_shape_and_repr(tmp_path, bracket):
    """The structure of a deck read with its setup: its load of the named values passes ``jax.jit`` (equal to the
    call, exact), ``jax.vmap`` over the value of the force (equal to the loop, 1e-15 relative, measured 0),
    ``jax.eval_shape``; the ``repr`` of the deck leaves its setup out, those of the setup and the structure are
    short."""
    deck, _, _, heads = bracket
    setup = Setup.from_deck(deck)
    structure = setup.build()
    values = dict(structure.values)
    assert np.array_equal(jax.jit(structure.load)(values), structure.load(values))
    forces = jnp.array([-1.0, -2.0, -3.0])
    swept = jax.vmap(lambda f: structure.load({**values, "force_1.z": f}))(forces)
    loop = np.stack([np.asarray(structure.load({**values, "force_1.z": f})) for f in forces])
    assert relative(swept, loop) < 1e-15
    shape = jax.eval_shape(structure.load, values)
    assert shape.shape == (structure.dofmap.n_free,)
    assert "setup=" not in repr(deck) and "declarations" not in repr(deck)      # the field of the setup: repr=False
    assert len(repr(setup)) < 2000 and len(repr(structure)) < 2000
