"""``exchange.write_deck``: a deck patched with new coordinates and new values of its setup (task T12.5, decision
``docs/decisions/2026-12-15-patched-deck-writer.md``).

Abaqus ``.inp`` (nodes, instances, values) and ANSYS ``.cdb`` (nodes); Nastran is outside the task (T12.4 is withdrawn
from the plan) and refused by name. The decks are written in ``tmp_path`` (the box of ``meshes/box.py``, the cube of
the ANSYS tests, two instances of a part); the oracles are the file itself (bytes, SHA-256, a ``diff`` of lines), the
numbers given to ``write_deck`` against those a second ``read_deck`` returns, and, for the values, the static analysis
of the setup read from the written deck against that of the original at the new values. The real decks (test 7) are
marked ``slow``.
"""
import dataclasses
import hashlib
import logging
import os
import time
from pathlib import Path

import jax
import numpy as np
import pytest

import dyna_jax as dj
from dyna_jax.exchange import read_deck, write_deck
from dyna_jax.exchange._abaqus import place_nodes
from dyna_jax.model import Setup
from helpers import same
from test_ansys_additions import CUBE, eblock, nblock, write_cdb
from test_abaqus_setup import MATERIAL, write_box


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def moved(coords, seed=0, size=1e-3):
    """A translation and a small random deformation of the coordinates (fixed seed)."""
    rng = np.random.default_rng(seed)
    return coords + np.array([0.3, -0.2, 0.1]) + size * rng.standard_normal(coords.shape)


def rest(deck):
    """The deck without what a patch changes: the coordinates and the file it was read from."""
    return dataclasses.replace(deck, coords=np.zeros_like(deck.coords), source={})


def each(a, b) -> float:
    """The largest relative difference of the coordinates one by one."""
    return float((np.abs(a - b) / np.abs(b).clip(1e-300)).max())


def changed_lines(a, b, encoding="latin-1"):
    one = Path(a).read_bytes().decode(encoding).splitlines(True)
    two = Path(b).read_bytes().decode(encoding).splitlines(True)
    assert len(one) == len(two)
    return [k for k, (x, y) in enumerate(zip(one, two)) if x != y]


def relative(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(b).max())


def write_inp(path, text, crlf=False):
    if crlf:
        text = text.replace("\n", "\r\n")
    Path(path).write_bytes(text.encode("latin-1"))
    return Path(path)


INSTANCES = """\
*Heading
** a comment with an accent: \xe9
*Part, name=Plate
*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*Element, type=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
*End Part
*Assembly, name=Assembly
*Instance, name=P-1, part=Plate
*End Instance
*Instance, name=P-2, part=Plate
10., 0., 0.
0., 0., 0., 0., 0., 1., 90.
*End Instance
*End Assembly
"""


# ------------------------------------------------------------------------------------------------- test 1
def abaqus_files(tmp_path, crlf):
    folder = tmp_path / "in"
    (folder / "sub").mkdir(parents=True)
    box_path = write_box(tmp_path / "box.inp", MATERIAL)
    text = box_path.read_text().split("*Element")
    inner = "\n".join(text[0].splitlines()[1:]) + "\n"
    write_inp(folder / "sub" / "nodes.inp", inner, crlf)
    head = "** accents \xe9\xe8\n*Node\n*Include, input=sub/nodes.inp\n*Element"
    write_inp(folder / "model.inp", head + text[1], crlf)
    return folder / "model.inp"


@pytest.mark.parametrize("crlf", [False, True])
def test_without_patch_the_written_files_are_the_originals_byte_for_byte(tmp_path, crlf):
    """Test 1: Abaqus with an included file (LF and CRLF, latin-1) and ANSYS (CRLF): ``write_deck(deck, path)`` writes
    the same bytes, the included file beside it; the same with ``nodes=deck.coords`` (a coordinate equal to the one
    read is not rewritten) and ``values`` equal to the values read. Measured: SHA-256 equal, 0 lines changed."""
    model = abaqus_files(tmp_path, crlf)
    deck = read_deck(model, units="mm", setup=True)
    out = tmp_path / "out" / "model.inp"
    assert write_deck(deck, out) == out
    assert sha(out) == sha(model) and sha(out.parent / "sub" / "nodes.inp") == sha(model.parent / "sub" / "nodes.inp")
    same_values = {"steel.E": 210000.0, "steel.nu": 0.3, "steel.rho": 7.85e-09}
    write_deck(deck, tmp_path / "again" / "model.inp", nodes=deck.coords, values=same_values)
    assert sha(tmp_path / "again" / "model.inp") == sha(model)
    cdb = write_cdb(tmp_path, "cube.cdb", "ET,1,185", nblock(CUBE), eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]),
                    crlf=crlf)
    mesh = read_deck(cdb, units="m")
    write_deck(mesh, tmp_path / "w" / "cube.cdb", nodes=mesh.coords)
    assert sha(tmp_path / "w" / "cube.cdb") == sha(cdb)


# ------------------------------------------------------------------------------------------------- test 2
@pytest.mark.parametrize("crlf", [False, True])
def test_the_coordinates_of_an_abaqus_deck_read_back_exactly_and_only_its_node_lines_change(tmp_path, crlf):
    """Test 2 (Abaqus): a translation and a random deformation (seed 0, 1e-3) of the 27 nodes of the box, the nodes in
    an included file; the second reading has the coordinates given (exactly: the numbers are written by ``repr``),
    the rest of the ``DeckData`` equal (``same``) and the diff touches the 27 node lines of the include only.
    Measured: 0 difference on the coordinates, 27 lines changed of 27."""
    model = abaqus_files(tmp_path, crlf)
    deck = read_deck(model, units="mm")
    new = moved(deck.coords)
    out = write_deck(deck, tmp_path / "out" / "model.inp", nodes=new)
    again = read_deck(out, units="mm")
    assert np.array_equal(again.coords, new) and same(rest(again), rest(deck))
    assert changed_lines(model, out) == []
    lines = changed_lines(model.parent / "sub" / "nodes.inp", out.parent / "sub" / "nodes.inp")
    assert len(lines) == deck.n_nodes == 27


def test_a_plane_model_keeps_its_z_and_one_coordinate_changes_one_field(tmp_path):
    """Test 2 (Abaqus): ``nodes`` of two columns keep the z of the file; changing one x rewrites that field only (the
    blanks of the line are kept). Measured: one line changed, its other fields byte-equal."""
    path = write_inp(tmp_path / "m.inp", "*Node\n1,  0.,  0.,  2.\n2,  1., 0., 2.\n3, 0.5, 1., 2.\n")
    deck = read_deck(path, units="mm")
    new = deck.coords[:, :2].copy()
    new[1, 0] = 1.25
    out = write_deck(deck, tmp_path / "o" / "m.inp", nodes=new)
    assert out.read_text().splitlines()[2] == "2,  1.25, 0., 2."
    assert changed_lines(path, out) == [2]
    assert read_deck(out, units="mm").coords[1].tolist() == [1.25, 0.0, 2.0]


def test_the_coordinates_of_an_ansys_deck_read_back_to_1e_12_and_only_its_node_lines_change(tmp_path):
    """Test 2 (ANSYS): the NBLOCK ``(3i9,6e21.13e3)`` of the cube with its apex, patched by a translation and a
    deformation (seed 0, 1e-3); read again the coordinates agree to 1e-12 relative, the rest of the ``DeckData`` is
    equal, only the node lines change and each keeps its columns. Measured: relative difference 2.9e-14 to the largest
    coordinate (14 digits written), 9 lines changed of 9."""
    cdb = write_cdb(tmp_path, "cube.cdb", "ET,1,185", nblock(CUBE), eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]),
                    crlf=True)
    deck = read_deck(cdb, units="m")
    new = moved(deck.coords)
    out = write_deck(deck, tmp_path / "w" / "cube.cdb", nodes=new)
    again = read_deck(out, units="m")
    assert relative(again.coords, new) < 1e-12 and same(rest(again), rest(deck))
    lines = changed_lines(cdb, out)
    assert len(lines) == deck.n_nodes
    old, now = cdb.read_text().splitlines(), out.read_text().splitlines()
    assert all(len(old[k]) == len(now[k]) and old[k][:27] == now[k][:27] for k in lines)
    assert out.read_bytes().count(b"\r\n") == cdb.read_bytes().count(b"\r\n")


def test_an_ansys_nblock_line_cut_after_the_x_gets_its_y_and_z_in_their_columns(tmp_path):
    """Test 2 (ANSYS): a node line with fewer fields than the format (only x written) takes a patched z in its columns,
    the missing y read as zero and written as zero. Measured: the node reads back (1, 0, 0.25) with a difference
    of 0.0 (1 and 0.25 are exact in 14 digits)."""
    rows = nblock(CUBE)
    rows[3] = rows[3][:27 + 21]                       # the line of node 2, cut after its x
    cdb = write_cdb(tmp_path, "cut.cdb", "ET,1,185", rows, eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]))
    deck = read_deck(cdb, units="m")
    assert deck.coords[1].tolist() == [1.0, 0.0, 0.0]
    new = deck.coords.copy()
    new[1, 2] = 0.25
    out = write_deck(deck, tmp_path / "w" / "cut.cdb", nodes=new)
    assert np.abs(read_deck(out, units="m").coords[1] - [1.0, 0.0, 0.25]).max() < 1e-14


# ------------------------------------------------------------------------------------------------- test 3
def test_the_instances_are_written_in_the_frame_of_their_part(tmp_path):
    """Test 3: two instances of a part, one translated and turned by 90 degrees about z; a patch that gives both the
    same new shape of the part (placed by each instance with ``place_nodes``) reads back equal to 1e-12, the part's
    nodes written once; a patch that gives the part two shapes is refused naming the part and its two instances;
    a patch of the first instance alone too. Measured: coordinates equal exactly (0.0 difference), 8 lines changed,
    two refusals."""
    path = write_inp(tmp_path / "i.inp", INSTANCES)
    deck = read_deck(path, units="mm")
    part = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    shape = part * [1.0, 2.0, 0.5] + 0.1 * np.sin(np.arange(24)).reshape(8, 3)
    info = deck.instances
    new = np.concatenate([place_nodes(shape, info[n].get("translation"), info[n].get("rotation"))
                          for n in ("P-1", "P-2")])
    assert np.array_equal(deck.node_ids[:8], np.arange(1, 9))
    out = write_deck(deck, tmp_path / "o" / "i.inp", nodes=new)
    again = read_deck(out, units="mm")
    assert relative(again.coords, new) < 1e-12 and same(rest(again), rest(deck))
    assert len(changed_lines(path, out)) == 8
    bad = new.copy()
    bad[8:] += 0.05
    with pytest.raises(ValueError, match="read 2 times"):
        write_deck(deck, tmp_path / "o" / "bad.inp", nodes=bad)
    once = deck.coords.copy()
    once[:8] = new[:8]
    with pytest.raises(ValueError, match=r"read 2 times \(by P-1, P-2\)"):
        write_deck(deck, tmp_path / "o" / "bad.inp", nodes=once)


# ------------------------------------------------------------------------------------------------- test 4
def clamped(setup):
    setup.displacement("clamp", "Z0", x=0.0, y=0.0, z=0.0)
    setup.force("pull", "Z1", z=-1.0)
    return setup


def test_the_values_of_a_material_written_give_the_setup_and_the_static_of_the_new_values(tmp_path):
    """Test 4 (Abaqus): E and rho of the material of a 2 x 2 x 2 box patched; ``Setup.from_deck`` of the written deck
    has the new values (1e-12), its static displacement equals that of a deck whose two numbers are replaced in the
    text by hand, and the diff touches the two lines of ``*Elastic`` and ``*Density``. Measured: values equal
    exactly, displacement relative difference 0, 2 lines changed."""
    model = write_box(tmp_path / "box.inp", MATERIAL)
    deck = read_deck(model, units="mm", setup=True)
    out = write_deck(deck, tmp_path / "o" / "box.inp", values={"steel.E": 1.28e5, "steel.rho": 8.1e-09})
    again = read_deck(out, units="mm", setup=True)
    steel = [b for b in again.setup["declarations"] if b["name"] == "steel"][0]["values"]
    assert steel == {"E": 1.28e5, "nu": 0.3, "rho": 8.1e-09}
    assert len(changed_lines(model, out)) == 2
    by_hand = write_box(tmp_path / "hand.inp", MATERIAL.replace("210000., 0.3", "128000., 0.3").replace(
        "7.85e-09,", "8.1e-09,"))
    got = dj.analysis.static_analysis(clamped(Setup.from_deck(again)).build())
    expected = dj.analysis.static_analysis(clamped(Setup.from_deck(read_deck(by_hand, units="mm", setup=True))).build())
    assert relative(got.displacement, expected.displacement) < 1e-12


def test_a_poisson_ratio_written_in_a_card_of_engineering_constants_and_a_damping_parameter(tmp_path):
    """Test 4 (Abaqus): the nine engineering constants of an orthotropic material and the ``ALPHA=`` of its damping
    (a field of the keyword line) are rewritten in their fields. Measured: read back equal, 1 line per card."""
    model = write_box(tmp_path / "b.inp", """\
*Material, name=wood
*Elastic, type=ENGINEERING CONSTANTS
12000., 800., 600., 0.4, 0.45, 0.3, 700., 650.,
500.
*Damping, alpha=0.5, beta=0.001
*Density
5e-10,
*Solid Section, elset=ALL, material=wood
""")
    deck = read_deck(model, units="mm", setup=True)
    out = write_deck(deck, tmp_path / "o" / "b.inp", values={"wood.Ex": 1.3e4, "wood.nu_xy": 0.41,
                                                             "wood.G_yz": 5.5e2, "wood.damping_mass": 0.75})
    wood = [b for b in read_deck(out, units="mm", setup=True).setup["declarations"] if b["name"] == "wood"][0]
    assert (wood["values"]["Ex"], wood["values"]["nu_xy"], wood["values"]["G_yz"],
            wood["values"]["damping_mass"]) == (1.3e4, 0.41, 5.5e2, 0.75)
    assert wood["values"]["Ey"] == 800.0 and wood["values"]["damping_stiffness"] == 0.001
    assert len(changed_lines(model, out)) == 3


# ------------------------------------------------------------------------------------------------- test 6
def test_the_refusals_say_what_to_do(tmp_path, caplog):
    """Test 6: a changed original (its SHA-256), the original as output, a wrong extension, a key without place (the
    ``G`` of an isotropic material is not written), an unknown declaration or keyword, a deck without ``setup``,
    values for ANSYS and a Nastran deck, a wrong shape of ``nodes``, a traced value under ``jax.jit`` and an absolute
    include that would have to be patched. Measured: 12 refusals, each with its reason."""
    model = write_box(tmp_path / "box.inp", MATERIAL)
    deck = read_deck(model, units="mm", setup=True)
    out = tmp_path / "o"
    with pytest.raises(ValueError, match="read from"):
        write_deck(deck, model)
    with pytest.raises(ValueError, match="extension"):
        write_deck(deck, out / "box.cdb")
    with pytest.raises(ValueError, match="no declaration named 'nothing'"):
        write_deck(deck, out / "a.inp", values={"nothing.E": 1.0})
    with pytest.raises(ValueError, match="has no value 'G'"):
        write_deck(deck, out / "a.inp", values={"steel.G": 1.0})
    with pytest.raises(ValueError, match=r"expected '<declaration>\.<keyword>'"):
        write_deck(deck, out / "a.inp", values={"steel": 1.0})
    with pytest.raises(ValueError, match="setup=True"):
        write_deck(read_deck(model, units="mm"), out / "a.inp", values={"steel.E": 1.0})
    with pytest.raises(ValueError, match="shape"):
        write_deck(deck, out / "a.inp", nodes=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="NaN"):
        write_deck(deck, out / "a.inp", nodes=np.full((deck.n_nodes, 3), np.nan))
    seen = []

    def traced(E):
        seen.append(write_deck(deck, out / "a.inp", values={"steel.E": E}))
        return E

    with pytest.raises(TypeError, match="outside jit"):
        jax.jit(traced)(1.0)
    cdb = write_cdb(tmp_path, "cube.cdb", "ET,1,185", nblock(CUBE), eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]))
    with pytest.raises(ValueError, match="T12.2"):
        write_deck(read_deck(cdb, units="m"), tmp_path / "w" / "cube.cdb", values={"MAT_1.E": 1.0})
    with pytest.raises(ValueError, match="extension"):
        write_deck(read_deck(cdb, units="m"), tmp_path / "w" / "cube.inp")
    model.write_text(model.read_text() + "** touched\n")
    with pytest.raises(ValueError, match="changed since its reading"):
        write_deck(deck, out / "a.inp")
    assert not (out / "a.inp").exists()


def test_a_deck_of_another_format_and_a_hand_made_deck_are_refused(tmp_path):
    """Test 6: the Nastran format has no writer (named), a deck built by hand has no file to copy. Measured: 2
    refusals."""
    pytest.importorskip("pyNastran")
    bdf = tmp_path / "m.bdf"
    bdf.write_text("BEGIN BULK\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nCROD,1,1,1,2\nPROD,1,1,1.\nMAT1,1,2.1e5,,0.3\n"
                   "ENDDATA\n")
    deck = read_deck(bdf, units="mm", skip_elements=["CROD"])
    with pytest.raises(ValueError, match="nastran"):
        write_deck(deck, tmp_path / "o.bdf")
    hand = dj.exchange.DeckData(np.arange(1, 3, dtype=np.int64), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="no writer"):
        write_deck(hand, tmp_path / "h.inp")


def include_deck(folder, text_of, name="nodes.inp", nodes_in=None):
    """A box whose nodes are in a file included by the line ``text_of(path of the node file)``; returns the deck."""
    folder.mkdir(parents=True, exist_ok=True)
    head, tail = write_box(folder / "box.inp", MATERIAL).read_text().split("*Element", 1)
    nodes = (nodes_in or folder) / name
    nodes.parent.mkdir(exist_ok=True)
    nodes.write_text(head)
    model = write_inp(folder / "model.inp", f"{text_of(nodes)}\n*Element{tail}")
    return read_deck(model, units="mm")


@pytest.mark.parametrize("case, text_of, name", [
    ("absolute path inside the folder", lambda n: f"*INCLUDE, INPUT={n}", "nodes.inp"),
    ("keyword line continued", lambda n: f"*INCLUDE,\n INPUT={n}", "nodes.inp"),
    ("quoted absolute path with a space", lambda n: f'*INCLUDE, INPUT="{n}"', "my nodes.inp"),
    ("relative path that goes up and back", lambda n: "*INCLUDE, INPUT=../model/nodes.inp", "nodes.inp"),
])
def test_a_patched_include_that_the_written_deck_would_not_read_is_refused(tmp_path, case, text_of, name):
    """Review of T12.5, scenarios O1 to O3 of the reviewer and the absolute path: an included node file copied beside
    the output while the include line of the written deck leads to the original would lose the patch and say it
    wrote it. The refusal names the line and says what to do; the deck of the 'goes up and back' case is written in a
    sibling folder. Measured: 4 refusals, no file written; the same decks without a patch of the nodes are written."""
    deck = include_deck(tmp_path / "model", text_of, name)
    out = tmp_path / "out" / "model.inp"
    with pytest.raises(ValueError, match="would not read its copy"):
        write_deck(deck, out, nodes=deck.coords + 1.0)
    assert not out.exists()
    write_deck(deck, tmp_path / "plain" / "model.inp")


def test_an_include_that_stays_in_the_folder_is_written_beside_the_output_and_patched(tmp_path):
    """Test 1 and 2: a relative include in a sub-folder, then the output in a sibling of the folder of the deck: the
    copy is found by the written deck. Measured: coordinates read back exactly, 27 lines changed of the include."""
    deck = include_deck(tmp_path / "model", lambda n: "*INCLUDE, INPUT=nodes.inp")
    new = deck.coords + 1.0
    out = write_deck(deck, tmp_path / "out" / "deeper" / "model.inp", nodes=new)
    assert np.array_equal(read_deck(out, units="mm").coords, new)


def test_an_include_that_is_not_patched_and_leads_elsewhere_from_its_new_place_is_said(tmp_path, caplog):
    """Test 1: an unchanged include by a path that leaves the folder is not copied and the written deck reads another
    file (or none) from its new place: a WARNING says it and names the file; an absolute path is silent (it reads the
    original). Measured: 1 warning for the relative one, none for the absolute one."""
    (tmp_path / "a").mkdir()
    deck = include_deck(tmp_path / "a" / "model", lambda n: "*INCLUDE, INPUT=../far/nodes.inp",
                        nodes_in=tmp_path / "a" / "far")
    with caplog.at_level(logging.WARNING, logger="dyna_jax.exchange"):
        write_deck(deck, tmp_path / "o" / "model.inp")
    assert "reads other files" in caplog.text
    caplog.clear()
    deck = include_deck(tmp_path / "b", lambda n: f"*INCLUDE, INPUT={n}")
    with caplog.at_level(logging.WARNING, logger="dyna_jax.exchange"):
        write_deck(deck, tmp_path / "p" / "model.inp")
    assert caplog.text == ""


PARTS = """*Part, name=A
*Node
*Include, input=nodes.inp
*Element, type=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
*End Part
*Part, name=B
*Node
*Include, input=nodes.inp
*Element, type=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
*End Part
*Assembly, name=Assembly
*Instance, name=A-1, part=A
*End Instance
*Instance, name=B-1, part=B
{shift}*End Instance
*End Assembly
"""
CUBE_NODES = "".join(f"{k + 1}, {x}., {y}., {z}.\n" for k, (x, y, z) in enumerate(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]))


def test_a_node_file_included_by_two_parts_takes_one_shape_or_is_refused(tmp_path):
    """Review of T12.5, scenario M: two parts include one node file. A scaled alone while B is unchanged (or only
    translated) would write the line twice and keep the last; the writer indexes by line, finds two shapes and refuses.
    The same shape for both (B translated by 5) is written once and reads back exactly. Measured: 1 refusal naming the
    line and the instances, then exact coordinates (difference 0.0)."""
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "nodes.inp").write_text(CUBE_NODES)
    for shift in ("", "5., 0., 0.\n"):
        (folder / "m.inp").write_text(PARTS.format(shift=shift))
        deck = read_deck(folder / "m.inp", units="mm")
        new = deck.coords.copy()
        new[:8] *= 2.0
        with pytest.raises(ValueError, match=r"read 2 times \(by A-1, B-1\)"):
            write_deck(deck, tmp_path / "o" / "m.inp", nodes=new)
    both = deck.coords.copy()
    both[:8] *= 2.0
    both[8:] = both[:8] + [5.0, 0.0, 0.0]
    out = write_deck(deck, tmp_path / "ok" / "m.inp", nodes=both)
    assert np.array_equal(read_deck(out, units="mm").coords, both)
    assert len(changed_lines(folder / "nodes.inp", out.parent / "nodes.inp")) == 7      # node 1 stays at the origin


def two_spellings(folder, shift_b="5., 0., 0."):
    """Part A includes ``nodes.inp``, part B includes ``sub/b.inp`` which includes ``../nodes.inp``: one file, two
    spellings of its path."""
    (folder / "sub").mkdir(parents=True)
    (folder / "nodes.inp").write_text(CUBE_NODES)
    (folder / "sub" / "b.inp").write_text(PARTS.split("*Part, name=B")[1].split("*End Part")[0].join(
        ["*Part, name=B", "*End Part\n"]).replace("input=nodes.inp", "input=../nodes.inp"))
    head = PARTS.split("*Part, name=B")[0] + "*Include, input=sub/b.inp\n*Assembly" + PARTS.split("*Assembly")[1]
    (folder / "m.inp").write_text(head.format(shift=f"{shift_b}\n"))
    return read_deck(folder / "m.inp", units="mm")


def test_a_file_included_by_two_spellings_of_its_path_is_one_file(tmp_path):
    """Second review of T12.5, scenario I1: ``nodes.inp`` reached as ``nodes.inp`` (part A) and as ``sub/../nodes.inp``
    (part B, through ``sub/b.inp``) is one file: one list of lines, one copy, one agreement check. A scaled alone, or B
    alone, is two shapes of one line and refused (the last write used to win); both scaled the same way is written
    once and read back exactly. Measured: 2 refusals, then coordinates equal (difference 0.0), 7 lines changed."""
    deck = two_spellings(tmp_path / "m")
    assert len(deck.source["files"]) == 3               # nodes.inp twice (two spellings) and sub/b.inp
    for scale_a, scale_b in ((2.0, 1.0), (1.0, 2.0)):
        new = deck.coords.copy()
        new[:8] *= scale_a
        new[8:] = (deck.coords[8:] - [5, 0, 0]) * scale_b + [5, 0, 0]
        with pytest.raises(ValueError, match="read 2 times"):
            write_deck(deck, tmp_path / "o" / "m.inp", nodes=new)
    new = deck.coords.copy()
    new[:8] *= 2.0
    new[8:] = new[:8] + [5.0, 0.0, 0.0]
    out = write_deck(deck, tmp_path / "ok" / "m.inp", nodes=new)
    assert np.array_equal(read_deck(out, units="mm").coords, new)
    assert len(changed_lines(tmp_path / "m" / "nodes.inp", out.parent / "nodes.inp")) == 7


def test_an_include_through_a_folder_that_is_not_written_is_refused_and_one_through_a_written_folder_is_not(tmp_path):
    """Second review of T12.5, scenario of ``INPUT=sub/../nodes.inp``: the deck written beside ``sub/`` that does not
    exist cannot open ``sub/../nodes.inp`` (the file system needs ``sub``), so the patched copy would not be read:
    refused. When ``sub/`` is written (another file of the deck lives in it) the same line leads to the copy: written.
    Measured: 1 refusal, then coordinates read back exactly."""
    (tmp_path / "a" / "sub").mkdir(parents=True)                  # there when the deck is read, empty: not written
    deck = include_deck(tmp_path / "a", lambda n: "*INCLUDE, INPUT=sub/../nodes.inp")
    with pytest.raises(ValueError, match="folder that is not written"):
        write_deck(deck, tmp_path / "o" / "model.inp", nodes=deck.coords + 1.0)
    (tmp_path / "b" / "sub").mkdir(parents=True)
    include_deck(tmp_path / "b", lambda n: "*INCLUDE, INPUT=sub/../nodes.inp")
    (tmp_path / "b" / "sub" / "empty.inp").write_text("** nothing\n")
    model = tmp_path / "b" / "model.inp"
    model.write_text("*INCLUDE, INPUT=sub/empty.inp\n" + model.read_text())
    deck = read_deck(tmp_path / "b" / "model.inp", units="mm")
    out = write_deck(deck, tmp_path / "ok" / "model.inp", nodes=deck.coords + 1.0)
    assert np.array_equal(read_deck(out, units="mm").coords, deck.coords + 1.0)


def test_lines_are_cut_at_the_line_ends_only_as_the_code_of_the_files_does(tmp_path):
    """Second review of T12.5, scenario of ``exp8``: a cp1252 ellipsis (byte 0x85) in a comment, read as latin-1, is not
    a line end (``str.splitlines`` cut there and the reader lost the material that follows); a form feed and
    the byte 0x1c neither, in Abaqus and in ANSYS files; ``write_deck`` numbers the same lines, so a value after such
    a comment is patched at its own line. Measured: E, nu and rho read, 1 line changed, 0 lines moved."""
    from dyna_jax.exchange._write import text_lines
    assert text_lines("a\x85b\x0cc\x1cd\r\ne\rf\ng") == ["a\x85b\x0cc\x1cd", "e", "f", "g"]
    assert text_lines("a\r\nb\n", True) == ["a\r\n", "b\n"] and text_lines("") == []
    box_path = write_box(tmp_path / "box.inp", MATERIAL)
    text = box_path.read_text().replace("*Elastic\n", "*Elastic\n** module mesure\x85 0.5, 0.1\n")
    model = tmp_path / "m.inp"
    model.write_bytes(text.encode("latin-1"))
    deck = read_deck(model, units="mm", setup=True)
    steel = [d for d in deck.setup["declarations"] if d["name"] == "steel"][0]["values"]
    assert steel == {"E": 210000.0, "nu": 0.3, "rho": 7.85e-09}
    out = write_deck(deck, tmp_path / "o" / "m.inp", values={"steel.rho": 8.0e-09})
    assert len(changed_lines(model, out)) == 1
    cdb = write_cdb(tmp_path, "cube.cdb", "ET,1,185", "! cut\x85here", nblock(CUBE),
                    eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]))
    mesh = read_deck(cdb, units="m")
    out = write_deck(mesh, tmp_path / "w" / "cube.cdb", nodes=mesh.coords + 1.0)
    assert len(changed_lines(cdb, out)) == mesh.n_nodes


def test_a_value_read_from_an_included_option_has_no_place_and_a_utf8_deck_keeps_its_lines(tmp_path):
    """Review of T12.5, scenarios B and C: an ``*ELASTIC`` in an included file has no place (the places of a material
    are those of its own file), so E is refused saying why while rho, in the main file, is written; in a UTF-8 deck
    whose comment holds the byte 0x85 (a line end for latin-1) the ``ALPHA=`` of a ``*DAMPING`` is found and patched
    at the right line. Measured: 1 refusal for E, rho and damping read back exactly."""
    box_path = write_box(tmp_path / "box.inp", MATERIAL)
    mesh_text, _, after = box_path.read_text().partition("*Material")
    folder = tmp_path / "b"
    folder.mkdir()
    (folder / "elastic.inp").write_text("** props\n*Elastic\n210000., 0.3\n")
    rest = after.replace("*Elastic\n210000., 0.3\n", "*Include, input=elastic.inp\n")
    (folder / "m.inp").write_text(mesh_text + "*Material" + rest)
    deck = read_deck(folder / "m.inp", units="mm", setup=True)
    with pytest.raises(ValueError, match="no place in the file"):
        write_deck(deck, tmp_path / "bo" / "m.inp", values={"steel.E": 1.5e5})
    out = write_deck(deck, tmp_path / "bo" / "m.inp", values={"steel.rho": 8.0e-09})
    assert read_deck(out, units="mm", setup=True).setup["declarations"][0]["values"]["rho"] == 8.0e-09
    folder = tmp_path / "c"
    folder.mkdir()
    damped = after.replace("*Density", "*Damping, alpha=0.5, beta=0.001\n*Density")
    text = mesh_text + "** \xc5ngstr\xf6m\n*Material" + damped
    (folder / "m.inp").write_bytes(text.encode("utf-8"))
    deck = read_deck(folder / "m.inp", units="mm", setup=True, encoding="utf-8")
    out = write_deck(deck, tmp_path / "co" / "m.inp", values={"steel.damping_mass": 0.75})
    again = read_deck(out, units="mm", setup=True, encoding="utf-8")
    assert again.setup["declarations"][0]["values"]["damping_mass"] == 0.75
    assert len(changed_lines(folder / "m.inp", out, encoding="utf-8")) == 1


def test_an_ansys_deck_whose_coordinates_were_replaced_is_still_patched_from_the_text(tmp_path):
    """Review of T12.5: the ANSYS writer compares with the text of the file, not with ``deck.coords``: a deck whose
    coordinates were overwritten (``dataclasses.replace``) and given back as ``nodes`` rewrites the nodes that differ
    from the file. Measured: 9 lines changed, read back to 2.9e-14."""
    cdb = write_cdb(tmp_path, "cube.cdb", "ET,1,185", nblock(CUBE), eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]))
    deck = read_deck(cdb, units="m")
    new = moved(deck.coords)
    stale = dataclasses.replace(deck, coords=new.copy())
    out = write_deck(stale, tmp_path / "w" / "cube.cdb", nodes=new)
    assert len(changed_lines(cdb, out)) == deck.n_nodes
    assert relative(read_deck(out, units="m").coords, new) < 1e-12


def test_the_report_says_the_file_and_the_counts(tmp_path, caplog):
    """Test 5 of the fiche, for the formats written: the INFO message names the file, the nodes and the values
    rewritten. Measured: ``27 nodes and 1 values rewritten``."""
    model = write_box(tmp_path / "box.inp", MATERIAL)
    deck = read_deck(model, units="mm", setup=True)
    with caplog.at_level(logging.INFO, logger="dyna_jax.exchange"):
        write_deck(deck, tmp_path / "o" / "box.inp", nodes=deck.coords + 1.0, values={"steel.E": 2.0e5})
    assert "27 nodes and 1 values rewritten" in caplog.text


# ------------------------------------------------------------------------------------------------- test 7
def usecases():
    folder = os.environ.get("HYTWIN_USECASES")
    if not folder or not Path(folder).expanduser().is_dir():
        pytest.skip("HYTWIN_USECASES is not set")
    return Path(folder).expanduser()


@pytest.mark.slow
def test_the_real_brake_deck_is_patched_on_its_119186_nodes(tmp_path):
    """Test 7: ``pin_disc/frein.cdb`` unpatched is the same file; patched on its 119 186 nodes (a translation and a
    deformation, seed 0) it reads back to 1e-12 with the rest of the ``DeckData`` equal and 119 186 lines changed.
    Measured (CPU, 1 socket, idle): read 3.2 s, write 2.4 s, largest relative difference per coordinate 5.0e-14."""
    cdb = usecases() / "pin_disc" / "frein.cdb"
    if not cdb.is_file():
        pytest.skip("pin_disc/frein.cdb is missing")
    deck = read_deck(cdb, units="m")
    write_deck(deck, tmp_path / "same" / "frein.cdb")
    assert sha(tmp_path / "same" / "frein.cdb") == sha(cdb)
    new = moved(deck.coords)
    began = time.perf_counter()
    out = write_deck(deck, tmp_path / "w" / "frein.cdb", nodes=new)
    seconds = time.perf_counter() - began
    again = read_deck(out, units="m")
    assert seconds < 30                                # 2.4 s measured: a loop that grew would show
    assert each(again.coords, new) < 1e-12 and same(rest(again), rest(deck))
    assert len(changed_lines(cdb, out)) == deck.n_nodes == 119186


@pytest.mark.slow
def test_a_real_abaqus_deck_of_static_bolt_is_patched_in_e_and_in_100_nodes(tmp_path):
    """Test 7: a deck of ``static_bolt`` read with ``setup=True``: its E patched (read back 1e-12, the line only) and
    100 nodes moved (read back exactly). Measured: 1 line changed for E, 100 for the nodes."""
    folder = usecases() / "static_bolt"
    decks = sorted(folder.rglob("*.inp")) if folder.is_dir() else []
    if not decks:
        pytest.skip("static_bolt is missing")
    path = decks[0]
    deck = read_deck(path, units="mm", setup=True, skip_elements=["R3D4"])
    material = [b for b in deck.setup["declarations"] if b["kind"] == "material"][0]
    out = write_deck(deck, tmp_path / "o" / path.name, values={f"{material['name']}.E": 1.9e5})
    again = read_deck(out, units="mm", setup=True, skip_elements=["R3D4"])
    assert [b for b in again.setup["declarations"] if b["name"] == material["name"]][0]["values"]["E"] == 1.9e5
    assert len(changed_lines(path, out)) == 1
    new = deck.coords.copy()
    pick = np.arange(100)
    new[pick] += 0.01
    out = write_deck(deck, tmp_path / "n" / path.name, nodes=new)
    assert np.array_equal(read_deck(out, units="mm", skip_elements=["R3D4"]).coords, new)
