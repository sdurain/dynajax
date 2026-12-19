"""Acceptance tests of hytwin WP35: Abaqus .inp mesh reader -> DeckData (D-018).

Each test cites the requirement of the sheet that it checks (FICHE_WP35.md, section 6: C1 to
C3, A1 to A18). The decks are written here, modelled on those of EX3 (Studer and Taras, 2024:
Specimen and Bolt parts, instances, reference points, surfaces). The test on the 72 real decks
of EX3 is slow (--slow) and is skipped if the data are not on the machine (environment
variable HYTWIN_USECASES = directory that contains static_bolt/04_Abaqus_INPUTS.zip).
"""
import hashlib
import os
import re
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from dyna_jax.exchange.deck import ELEMENT_TYPES, FACES, DeckData
from helpers import same
from dyna_jax.exchange._abaqus import (
    DEFAULT_REASON,
    ELEMENT_NOTES,
    UNSUPPORTED_REASONS,
    AbaqusInpError,
    Keyword,
    element_options,
    merge_units,
    parse_keyword_line,
    place_nodes,
    read_abaqus_inp,
    read_keywords,
    unknown_element_message,
)

F64 = np.float64

#: Template of the unknown element message (D-018 point 5), the same for all the readers (WP36).
R5_PATTERN = re.compile(
    r"^(?P<fmt>[^:]+): element type '(?P<key>[^']+)' unknown to dyna_jax \((?P<n>\d+) "
    r"element\(s\), first occurrence (?P<where>[^)]+)\); types read: (?P<read>.*); what to do: "
    r"convert it in the mesher \(example: C3D27 -> C3D20\), or element_map=\{'(?P=key)': "
    r"'<neutral type>'\} if its geometry is that of a neutral type \((?P<neutral>[^)]*)\), or "
    r"skip_elements=\{'(?P=key)'\} to skip it \(reported\)$")


def write_deck(directory, name, text):
    """Write a deck (dedented text) and return its path."""
    p = Path(directory) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="ascii")
    return p


def ids(t):
    return [int(x) for x in t.tolist()]


def xyz(deck, nid):
    """Coordinates of the node with id nid."""
    k = ids(deck.node_ids).index(nid)
    return [float(v) for v in deck.coords[k]]


def cards_of(deck):
    """{card: UnsupportedCard} (only one per card in these single-file decks)."""
    out = {}
    for u in deck.unsupported:
        assert u.card not in out, f"card {u.card} reported twice for the same file"
        out[u.card] = u
    return out


def read_inp(p, **options):
    options.setdefault("units", "mm")
    return read_abaqus_inp(p, **options)


# Deck modelled on EX3: a specimen (2 C3D8R hexahedra), two bolts (square tubes of
# 4 R3D4), three reference points in the assembly. Expected numbering: Specimen-1
# nodes 1-12, elements 1-2; Bolt-1 nodes 13-20, elements 3-6; Bolt-2 nodes 21-28,
# elements 7-10; nodes of the assembly 29-31.
MINI_EX3 = """
*Heading
** Job name: mini_ex3
*Preprint, echo=NO, model=NO, history=NO, contact=NO
**
** PARTS
**
*Part, name=Bolt
*Node
      1,  -0.2,  -0.2,  -1.
      2,   0.2,  -0.2,  -1.
      3,   0.2,   0.2,  -1.
      4,  -0.2,   0.2,  -1.
      5,  -0.2,  -0.2,   1.
      6,   0.2,  -0.2,   1.
      7,   0.2,   0.2,   1.
      8,  -0.2,   0.2,   1.
*Element, type=R3D4
1, 1, 2, 6, 5
2, 2, 3, 7, 6
3, 3, 4, 8, 7
4, 4, 1, 5, 8
*End Part
**
*Part, name=Specimen
*Node
 1, 0., 0., 0.
 2, 1., 0., 0.
 3, 2., 0., 0.
 4, 0., 1., 0.
 5, 1., 1., 0.
 6, 2., 1., 0.
 7, 0., 0., 1.
 8, 1., 0., 1.
 9, 2., 0., 1.
10, 0., 1., 1.
11, 1., 1., 1.
12, 2., 1., 1.
*Element, type=C3D8R
1, 1, 2, 5, 4, 7, 8, 11, 10
2, 2, 3, 6, 5, 8, 9, 12, 11
*Nset, nset=EDGE, internal
 1, 4,
*Elset, elset=ALL, internal, generate
 1,  2,  1
** Section: Section-1
*Solid Section, elset=ALL, material=Steel
,
*End Part
**
** ASSEMBLY
**
*Assembly, name=Assembly
**
*Instance, name=Specimen-1, part=Specimen
0., 0., -0.5
*End Instance
**
*Instance, name=Bolt-1, part=Bolt
0.5, 0.5, 0.
*End Instance
**
*Instance, name=Bolt-2, part=Bolt
1.5, 0.5, 0.
1.5, 0.5, 0., 1.5, 0.5, 1., 90.
*End Instance
**
*Node
1, 1., 0.5, 2.
*Node
2, 0.5, 0.5, 0.
*Node
3, 1.5, 0.5, 0.
*Nset, nset=RP-1, internal
1,
*Nset, nset=RP-2, internal
2,
*Nset, nset=RP-3, internal
3,
*Nset, nset=TOP, internal, instance=Specimen-1
 7, 8, 9, 10, 11, 12
*Nset, nset=Bottom, internal, instance=Specimen-1, generate
 1, 6, 1
*Elset, elset=Bolt1, internal, instance=Bolt-1, generate
 1, 4, 1
*Elset, elset=Bolt2, internal, instance=Bolt-2, generate
 1, 4, 1
*Elset, elset=Hole, internal, instance=Specimen-1
 1, 2

*Surface, type=NODE, name=S_TOP, internal
TOP, 1.
*Surface, type=ELEMENT, name=S_Bolt1, internal
Bolt1, SNEG
*Surface, type=ELEMENT, name=S_Bolt2, internal
Bolt2, SNEG
*Surface, type=ELEMENT, name=S_Hole, internal
Hole, S3
** Constraint: Constraint-1
*Coupling, constraint name=Constraint1, ref node=RP-1, surface=S_TOP
*Kinematic
1, 3
** Constraint: Constraint-2
*Rigid Body, ref node=RP-2, elset=Bolt1
** Constraint: Constraint-3
*Rigid Body, ref node=RP-3, elset=Bolt2
*End Assembly
**
*Amplitude, name=Amp-1
             0.,              0.,              1.,              1.
**
** MATERIALS
**
*Material, name=Steel
*Density
 7.85e-09,
*Elastic
 210000., 0.3
*Plastic
 355., 0.
 400., 0.02
**
*Surface Interaction, name=IntProp-1
1.,
*Surface Behavior, pressure-overclosure=HARD
**
*Boundary
RP-2, ENCASTRE
*Contact Pair, interaction=IntProp-1, type=SURFACE TO SURFACE, adjust=0.0
S_Hole, S_Bolt1
S_Hole, S_Bolt2
** ----------------------------------------------------------------
*Step, name=Load, nlgeom=YES, inc=100
*Static
0.1, 1., 1e-05, 0.1
*Boundary, op=NEW, amplitude=Amp-1
RP-1, 2, 2, 0.5
*Boundary, op=NEW
RP-2, ENCASTRE
*Output, field, variable=PRESELECT
*Output, history
*End Step
"""


def mini_line(prefix):
    """Number (1-based) of the first line of MINI_EX3 that starts with prefix."""
    lines = MINI_EX3.lstrip("\n").split("\n")
    return 1 + next(k for k, s in enumerate(lines) if s.startswith(prefix))


@pytest.fixture
def mini(tmp_path):
    """The path of the MINI_EX3 deck written in tmp_path."""
    return write_deck(tmp_path, "mini_ex3.inp", MINI_EX3)


# Abaqus faces (Elements Guide) as Abaqus nodes numbered from 1.
ABAQUS_FACES = {
    "C3D4": {"S1": (1, 2, 3), "S2": (1, 4, 2), "S3": (2, 4, 3), "S4": (3, 4, 1)},
    "C3D8": {"S1": (1, 2, 3, 4), "S2": (5, 8, 7, 6), "S3": (1, 5, 6, 2), "S4": (2, 6, 7, 3),
             "S5": (3, 7, 8, 4), "S6": (4, 8, 5, 1)},
    "C3D6": {"S1": (1, 2, 3), "S2": (4, 6, 5), "S3": (1, 4, 5, 2), "S4": (2, 5, 6, 3),
             "S5": (3, 6, 4, 1)},
}


# ----------------------------------------------------------------------------- shared rules
def test_shared_units():
    """C1 (D-018 point 3, shared text of WP36 3.6): merge_units. units None, string (length)
    or dict (keys of UNIT_KEYS); merge with the units of the file, keys sorted; a value
    contrary to that of the file and a missing length raise ValueError with exact
    messages; wrong type, empty value: TypeError; unknown key: ValueError."""
    assert merge_units({}, "mm", fmt="Abaqus", name="d.inp") == {"length": "mm"}
    u = merge_units({}, {"time": "s", "length": "mm", "mass": "t"}, fmt="Abaqus", name="d.inp")
    assert list(u.items()) == [("length", "mm"), ("mass", "t"), ("time", "s")]
    u = merge_units({"length": "m", "force": "N"}, {"length": "m", "time": "s"}, fmt="UNV",
                    name="m.unv")
    assert list(u.items()) == [("force", "N"), ("length", "m"), ("time", "s")]
    assert merge_units({"length": "mm"}, None, fmt="UNV", name="m.unv") == {"length": "mm"}
    with pytest.raises(ValueError) as e:
        merge_units({"length": "m"}, "mm", fmt="UNV", name="m.unv")
    assert str(e.value) == ("UNV: unit length of the file m.unv = 'm', units= gives 'mm': the "
                            "two differ; remove units= or fix the file (DeckData stays in the "
                            "units of the file)")
    with pytest.raises(ValueError) as e:
        merge_units({}, {"mass": "t"}, fmt="Abaqus", name="d.inp")
    assert str(e.value) == ("Abaqus: the file d.inp does not state the length unit; pass "
                            'units="mm" (or "m"...), the unit of the coordinates in the file')
    with pytest.raises(ValueError):
        merge_units({}, None, fmt="Abaqus", name="d.inp")
    with pytest.raises(ValueError):
        merge_units({}, {"length": "mm", "size": "mm"}, fmt="Abaqus", name="d.inp")
    for bad in (1000, ("mm", "N", "t"), {"length": ""}, {"length": 1.0}):
        with pytest.raises(TypeError):
            merge_units({}, bad, fmt="Abaqus", name="d.inp")


def test_element_options():
    """C2 (D-018 point 5, shared text of WP36 3.6): element_options. element_map: dict of
    non-empty string keys to a neutral type; skip_elements: set, frozenset, list or tuple
    of non-empty strings; single string, non-iterable object, non-string key: TypeError;
    unknown neutral type (the message lists the neutral types) and key in both: ValueError.
    The keys do not change case."""
    mp, sk = element_options({"C3D27": "hex20", "118": "tet10"}, ["C3D8R", "122"])
    assert mp == {"C3D27": "hex20", "118": "tet10"} and sk == frozenset({"C3D8R", "122"})
    assert element_options() == ({}, frozenset())
    assert element_options(None, ("c3d27",)) == ({}, frozenset({"c3d27"}))
    with pytest.raises(ValueError) as e:
        element_options({"C3D27": "hexa27"})
    assert ", ".join(sorted(ELEMENT_TYPES)) in str(e.value)
    for args in (({"C3D27": "hex20"}.items(), None), ([("C3D27", "hex20")], None), ({118: "tet10"}, None),
                 ({"": "tet10"}, None), (None, "C3D27"), (None, 5), (None, {122}), (None, [""])):
        with pytest.raises(TypeError):
            element_options(*args)
    with pytest.raises(ValueError):
        element_options({"C3D27": "hex20"}, ["C3D27"])


def test_unknown_element_message():
    """C3 (D-018 point 5, shared text of WP36 3.6): the R5 message, character for character:
    one sentence per unknown type, keys sorted, joined by a line break; each one follows the
    template R5_PATTERN (format, key, count, first occurrence, types read sorted, neutral
    types sorted)."""
    neutral = ", ".join(sorted(ELEMENT_TYPES))
    m = unknown_element_message("Abaqus", {"CPS4": (1, "b.inp:3"), "C3D27": (2, "deck.inp:7")},
                                ["S4R", "C3D8", "C3D8"])
    sentences = m.split("\n")
    assert sentences[0] == (
        "Abaqus: element type 'C3D27' unknown to dyna_jax (2 element(s), first occurrence "
        "deck.inp:7); types read: C3D8, S4R; what to do: convert it in the mesher "
        "(example: C3D27 -> C3D20), or element_map={'C3D27': '<neutral type>'} if its geometry "
        f"is that of a neutral type ({neutral}), or skip_elements={{'C3D27'}} to skip it "
        "(reported)")
    assert len(sentences) == 2
    for sentence, (key, n, where) in zip(sentences, (("C3D27", "2", "deck.inp:7"),
                                                     ("CPS4", "1", "b.inp:3"))):
        r = R5_PATTERN.match(sentence)
        assert r and (r["fmt"], r["key"], r["n"], r["where"]) == ("Abaqus", key, n, where)
        assert r["read"] == "C3D8, S4R" and r["neutral"] == neutral
    empty = unknown_element_message("UNV", {"122": (1, "m.unv:40")}, [])
    assert R5_PATTERN.match(empty)["read"] == "none"


# ----------------------------------------------------------------------------- syntax
def test_line_syntax(tmp_path):
    """A1: parse_keyword_line (normalization, flags, values kept, errors) and
    read_keywords (comments, empty lines, continued keyword, trailing empty fields removed,
    internal fields kept, location file:line)."""
    assert parse_keyword_line("*Nset, nset=Bottom, internal, instance=Specimen-1") == (
        "NSET", {"NSET": "Bottom", "INTERNAL": True, "INSTANCE": "Specimen-1"})
    assert parse_keyword_line('  *Rigid  body , ref node = RP-2,elset="Bolt 1"') == (
        "RIGID BODY", {"REF NODE": "RP-2", "ELSET": "Bolt 1"})
    for bad in ("** comment", "1, 2, 3", "*", "*Nset, =x", "*Nset, nset=a, NSET=b"):
        with pytest.raises(AbaqusInpError):
            parse_keyword_line(bad)
    p = write_deck(tmp_path, "s.inp", """
        ** header
        *Node,
          nset=N
        1, 0., 0., 0.

        2, 1., 0., 0.,
        ** comment in the middle
        *Surface Smoothing, name=x
        , S_Bolt1, CIRCUMFERENTIAL, 0.
        """)
    kws = read_keywords(p)
    assert [k.name for k in kws] == ["NODE", "SURFACE SMOOTHING"]
    assert kws[0] == Keyword("NODE", {"NSET": "N"}, [["1", "0.", "0.", "0."], ["2", "1.", "0.", "0."]],
                             "s.inp:2")
    assert kws[1].data == [["", "S_Bolt1", "CIRCUMFERENTIAL", "0."]] and kws[1].location == "s.inp:8"
    with pytest.raises(AbaqusInpError):
        read_keywords(write_deck(tmp_path, "d.inp", "1, 2, 3\n*Node\n"))
    with pytest.raises(FileNotFoundError):
        read_keywords(tmp_path / "absent.inp")


def test_include(tmp_path):
    """A2: *INCLUDE read in place, path relative to the including file, data lines that
    continue the current keyword; files = included files (the main one is not in it);
    location in the included file; recursive inclusion refused; source["files"]."""
    write_deck(tmp_path, "sub/nodes.inp", "2, 1., 0., 0.\n3, 0., 1., 0.\n*Nset, nset=B\n2, 3\n")
    p = write_deck(tmp_path, "main.inp", """
        *Node
        1, 0., 0., 0.
        *Include, input=sub/nodes.inp
        *Element, type=S3
        1, 1, 2, 3
        """)
    files = []
    kws = read_keywords(p, files=files)
    assert files == [str(tmp_path / "sub" / "nodes.inp")]
    assert [(k.name, k.location) for k in kws] == [("NODE", "main.inp:1"), ("NSET", "nodes.inp:3"),
                                                   ("ELEMENT", "main.inp:4")]
    assert len(kws[0].data) == 3
    d = read_inp(p)
    assert d.source["files"] == files and ids(d.node_sets["B"]) == [2, 3]
    write_deck(tmp_path, "a.inp", "*Node\n1, 0, 0, 0\n*Include, input=b.inp\n")
    write_deck(tmp_path, "b.inp", "*Include, input=a.inp\n")
    with pytest.raises(AbaqusInpError):
        read_keywords(tmp_path / "a.inp")
    with pytest.raises(FileNotFoundError):
        read_keywords(write_deck(tmp_path, "c.inp", "*Include, input=absent.inp\n"))


def test_place_nodes():
    """A3: translation then rotation (degrees, right hand about a -> b): worked example of
    the sheet (3.3), and properties on random draws: the distances are kept, the rotation
    by the opposite angle brings the points back (up to rounding noise, 1e-12 on coordinates
    of order 1), the input is not modified, shape errors."""
    x = np.asarray([[-0.2, -0.2, -1.0]], dtype=F64)
    y = place_nodes(x, (1.5, 0.5, 0.0), (1.5, 0.5, 0.0, 1.5, 0.5, 1.0, 90.0))
    assert y.dtype == F64 and np.allclose(y, np.asarray([[1.7, 0.3, -1.0]], dtype=F64),
                                             atol=1e-14)
    assert np.array_equal(x, np.asarray([[-0.2, -0.2, -1.0]], dtype=F64))
    assert np.array_equal(place_nodes([[1.0, 2.0, 3.0]]), np.asarray([[1.0, 2.0, 3.0]], dtype=F64))
    for seed in range(5):
        g = np.random.default_rng(seed)
        pts = g.random((7, 3)) * 4 - 2
        t = (g.random((3)) - 0.5).tolist()
        a = g.random((3))
        b = a + g.random((3)) + 0.1
        ang = float(g.random()) * 720 - 360
        rot = a.tolist() + b.tolist() + [ang]
        q = place_nodes(pts, t, rot)
        assert np.allclose(cdist(q, q), cdist(pts, pts), atol=1e-12)
        back = place_nodes(q, None, a.tolist() + b.tolist() + [-ang])
        assert np.allclose(back, pts + np.asarray(t, dtype=F64), atol=1e-12)
        k = (b - a) / np.linalg.norm(b - a)
        on_axis = place_nodes(a.reshape(1, 3) + 2 * k, None, rot)   # a point of the axis does not move
        assert np.allclose(on_axis, a.reshape(1, 3) + 2 * k, atol=1e-12)
    for args in (([[1.0, 2.0]],), ([[0.0, 0.0, 0.0]], (1.0, 2.0)),
                 ([[0.0, 0.0, 0.0]], None, (0, 0, 0, 1, 1, 1)),
                 ([[0.0, 0.0, 0.0]], None, (1, 1, 1, 1, 1, 1, 30.0))):
        with pytest.raises(ValueError):
            place_nodes(*args)


# ----------------------------------------------------------------------------- flat deck
def test_flat_deck_against_meshio(tmp_path):
    """A4: a deck without *PART written by meshio (reference R12, MIT): same ids,
    coordinates and connectivities as the reading by meshio; ids of the customer kept,
    no instance; the C3D8RH variant that meshio writes is read as hex8 and reported; the
    title (*HEADING) is reported, not dropped silently."""
    meshio = pytest.importorskip("meshio")
    pts = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1],
                           [1, 1, 1], [0, 1, 1], [0.5, 0.5, 2.0]], dtype=F64)
    cells = [("hexahedron", [[0, 1, 2, 3, 4, 5, 6, 7]]), ("tetra", [[4, 5, 6, 8], [4, 6, 7, 8]])]
    p = tmp_path / "flat.inp"
    meshio.write(str(p), meshio.Mesh(pts, cells), file_format="abaqus")
    ref = meshio.read(str(p), file_format="abaqus")
    d = read_inp(p)
    assert d.instances == {} and d.assemblies == {} and "assembly" not in d.source
    assert ids(d.node_ids) == list(range(1, 10))
    assert np.allclose(d.coords, np.asarray(ref.points, dtype=F64), rtol=0, atol=1e-14)
    types = {"hexahedron": "hex8", "tetra": "tet4"}
    got = {(b.type, tuple(c)) for b in d.elements for c in b.connectivity.tolist()}
    expected = {(types[c.type], tuple(int(i) + 1 for i in row)) for c in ref.cells for row in c.data}
    assert got == expected
    assert [(b.type, b.source_type, b.property, b.data) for b in d.elements] == [
        ("hex8", "C3D8RH", None, {}), ("tet4", "C3D4", None, {})]
    c = cards_of(d)
    assert c["C3D8RH"].count == 1 and c["C3D8RH"].reason == "1 C3D8RH: " + ELEMENT_NOTES["C3D8RH"]
    assert "C3D4" not in c and c["*HEADING"].location == "flat.inp:1"
    assert d.units == {"length": "mm"} and d.check() == []


def test_flat_sets(tmp_path):
    """A5: *NSET / *ELSET: ids, GENERATE (step 1 by default), names already defined,
    same name redefined (case ignored) = union under the first name, NSET= of *NODE and ELSET=
    of *ELEMENT; sorted without duplicates, int64; unknown name, unknown id, reversed
    GENERATE: AbaqusInpError that names the line."""
    p = write_deck(tmp_path, "e.inp", """
        *Node, nset=EVERY
        10, 0., 0., 0.
        20, 1., 0., 0.
        30, 1., 1., 0.
        40, 0., 1., 0.
        *Element, type=S4R, elset=Plate
        7, 10, 20, 30, 40
        *Element, type=S3
        8, 10, 20, 30
        9, 10, 30, 40
        *Nset, nset=Corners, generate
        10, 30, 10
        *Nset, nset=corners
        40, 10
        *Nset, nset=All2
        Corners, 20
        *Elset, elset=Tri, generate
        8, 9
        *Elset, elset=E
        Tri, Plate
        """)
    d = read_inp(p)
    assert ids(d.node_sets["EVERY"]) == [10, 20, 30, 40]
    assert "corners" not in d.node_sets and ids(d.node_sets["Corners"]) == [10, 20, 30, 40]
    assert ids(d.node_sets["All2"]) == [10, 20, 30, 40]
    assert ids(d.element_sets["Plate"]) == [7] and ids(d.element_sets["Tri"]) == [8, 9]
    assert ids(d.element_sets["E"]) == [7, 8, 9]
    assert all(t.dtype == np.int64 for t in list(d.node_sets.values()) + list(d.element_sets.values()))
    assert d.check() == []
    base = "*Node\n1, 0, 0, 0\n2, 1, 0, 0\n"
    for name, tail in (("name", "*Nset, nset=A\nUnknown\n"), ("id", "*Nset, nset=A\n1, 99\n"),
                       ("gen", "*Nset, nset=A, generate\n2, 1, 1\n")):
        with pytest.raises(AbaqusInpError) as e:
            read_inp(write_deck(tmp_path, f"{name}.inp", base + tail))
        assert f"{name}.inp:4" in str(e.value)


# ----------------------------------------------------------------------------- parts
def test_instance_numbering(mini):
    """A6: deck with parts. Cumulative offsets of the instances (largest local id of the
    previous ones), assembly after; node_ids in the order of the containers; instances (part,
    offsets, translation and rotation as read); node_sets and element_sets under the name of
    each instance; assemblies = {assembly: instances}; source["assembly"]."""
    d = read_inp(mini)
    assert ids(d.node_ids) == list(range(1, 32))
    assert d.instances["Specimen-1"] == {"part": "Specimen", "node_offset": 0, "element_offset": 0,
                                         "translation": (0.0, 0.0, -0.5)}
    assert d.instances["Bolt-1"] == {"part": "Bolt", "node_offset": 12, "element_offset": 2,
                                     "translation": (0.5, 0.5, 0.0)}
    assert d.instances["Bolt-2"] == {"part": "Bolt", "node_offset": 20, "element_offset": 6,
                                     "translation": (1.5, 0.5, 0.0),
                                     "rotation": (1.5, 0.5, 0.0, 1.5, 0.5, 1.0, 90.0)}
    assert ids(d.node_sets["Bolt-2"]) == list(range(21, 29))
    assert ids(d.element_sets["Bolt-2"]) == [7, 8, 9, 10]
    assert ids(d.element_sets["Specimen-1"]) == [1, 2]
    assert d.assemblies == {"Assembly": ["Specimen-1", "Bolt-1", "Bolt-2"]}
    assert d.source["assembly"] == {"name": "Assembly", "node_offset": 28, "element_offset": 10}
    blocks = [(b.type, b.source_type, ids(b.ids)) for b in d.elements]
    assert blocks == [("hex8", "C3D8R", [1, 2]), ("quad4", "R3D4", list(range(3, 11)))]
    r3d4 = d.elements[1].connectivity.tolist()
    assert r3d4[0] == [13, 14, 18, 17] and r3d4[4] == [21, 22, 26, 25]
    assert d.check() == []


def test_instance_coordinates(mini, tmp_path):
    """A7: global coordinates (translation then rotation; nodes of the assembly as they
    are); a single line of 7 numbers = rotation without translation; independent instance
    (mesh in the *INSTANCE block) placed like its part; malformed instance line:
    AbaqusInpError."""
    d = read_inp(mini)
    assert xyz(d, 1) == pytest.approx([0.0, 0.0, -0.5], abs=1e-14)
    assert xyz(d, 13) == pytest.approx([0.3, 0.3, -1.0], abs=1e-14)
    assert xyz(d, 21) == pytest.approx([1.7, 0.3, -1.0], abs=1e-14)
    assert xyz(d, 29) == [1.0, 0.5, 2.0]
    p = write_deck(tmp_path, "rot.inp", """
        *Part, name=P
        *Node
        1, 1., 0., 0.
        *End Part
        *Part, name=Q
        *End Part
        *Assembly, name=A
        *Instance, name=I, part=P
        0., 0., 0., 0., 0., 1., 90.
        *End Instance
        *Instance, name=J, part=Q
        0., 0., 5.
        *Node
        3, 1., 0., 0.
        *End Instance
        *End Assembly
        """)
    r = read_inp(p)
    assert r.instances["I"] == {"part": "P", "node_offset": 0, "element_offset": 0,
                                "rotation": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 90.0)}
    assert xyz(r, 1) == pytest.approx([0.0, 1.0, 0.0], abs=1e-14)
    assert r.instances["J"]["node_offset"] == 1 and xyz(r, 4) == [1.0, 0.0, 5.0]
    assert r.assemblies == {"A": ["I", "J"]}
    bad = MINI_EX3.replace("1.5, 0.5, 0., 1.5, 0.5, 1., 90.", "1.5, 0.5, 0., 1.5, 0.5")
    with pytest.raises(AbaqusInpError):
        read_inp(write_deck(tmp_path, "bad.inp", bad))


def test_names_and_tokens(mini, tmp_path):
    """A8: a part set is stored per instance under "I.name" (Specimen-1.ALL); a set of
    the assembly keeps its name (Bottom, TOP); INSTANCE=I: local ids of I; tokens "I.n"
    and "I.name" in the assembly; case is ignored in the lookup; a set of the assembly with
    the name of an instance: AbaqusInpError."""
    d = read_inp(mini)
    assert ids(d.element_sets["Specimen-1.ALL"]) == [1, 2]
    assert ids(d.node_sets["Specimen-1.EDGE"]) == [1, 4]
    assert ids(d.node_sets["TOP"]) == [7, 8, 9, 10, 11, 12]
    assert ids(d.node_sets["Bottom"]) == [1, 2, 3, 4, 5, 6]
    assert ids(d.element_sets["Bolt2"]) == [7, 8, 9, 10]
    assert ids(d.node_sets["RP-3"]) == [31]
    assert "ALL" not in d.element_sets and "Bolt.ALL" not in d.element_sets
    addition = """*Nset, nset=Mix
Bolt-2.1, specimen-1.edge, rp-1
*Elset, elset=Two, instance=Bolt-1
2, 3
*End Assembly"""
    p = write_deck(tmp_path, "tokens.inp", MINI_EX3.replace("*End Assembly", addition, 1))
    r = read_inp(p)
    assert ids(r.node_sets["Mix"]) == [1, 4, 21, 29]
    assert ids(r.element_sets["Two"]) == [4, 5]
    clash = MINI_EX3.replace("*Nset, nset=RP-3, internal", "*Nset, nset=bolt-1, internal")
    with pytest.raises(AbaqusInpError):
        read_inp(write_deck(tmp_path, "clash.inp", clash))


def test_element_based_surfaces(tmp_path):
    """A9: *SURFACE, TYPE=ELEMENT: (element, face) with the face in the sense of FACES; the
    nodes of the face are those of the Abaqus face Sn and the normal of FACES points out of
    the element. Shell: SPOS -> -1, SNEG -> -2. Face impossible for the type (S5 on a
    tetrahedron, S1 on a shell): AbaqusInpError."""
    p = write_deck(tmp_path, "faces.inp", """
        *Node
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 1., 1., 0.
        4, 0., 1., 0.
        5, 0., 0., 1.
        6, 1., 0., 1.
        7, 1., 1., 1.
        8, 0., 1., 1.
        9, 0.3, 0.2, 2.
        *Element, type=C3D8, elset=H
        1, 1, 2, 3, 4, 5, 6, 7, 8
        *Element, type=C3D4, elset=T
        2, 5, 6, 8, 9
        *Element, type=C3D6, elset=W
        3, 1, 2, 4, 5, 6, 8
        *Element, type=S4, elset=C
        4, 5, 6, 7, 8
        *Surface, name=SH
        H, S1
        H, S2
        H, S3
        H, S4
        H, S5
        H, S6
        *Surface, name=ST
        T, S1
        T, S2
        T, S3
        T, S4
        *Surface, name=SW
        W, S1
        W, S2
        W, S3
        W, S4
        W, S5
        *Surface, name=SC
        C, SPOS
        4, SNEG
        """)
    d = read_inp(p)
    conn = {int(e): (b.type, b.connectivity[k].tolist())
            for b in d.elements for k, e in enumerate(b.ids.tolist())}
    pos = {int(n): k for k, n in enumerate(d.node_ids.tolist())}
    for name, abq, eid in (("SH", "C3D8", 1), ("ST", "C3D4", 2), ("SW", "C3D6", 3)):
        rows = d.surfaces[name].tolist()
        assert [r[0] for r in rows] == [eid] * len(ABAQUS_FACES[abq])
        t, c = conn[eid]
        center = d.coords[[pos[n] for n in c]].mean(0)
        for (e, f), lab in zip(rows, ABAQUS_FACES[abq]):
            nodes = [c[k] for k in FACES[t][f]]
            assert set(nodes) == {c[k - 1] for k in ABAQUS_FACES[abq][lab]}, (name, lab)
            x = d.coords[[pos[n] for n in nodes]]
            normal = np.cross(x[1] - x[0], x[2] - x[0])
            assert float(normal @ (x.mean(0) - center)) > 0, (name, lab)
    assert d.surfaces["SC"].tolist() == [[4, -1], [4, -2]]
    assert d.surfaces["SC"].dtype == np.int64 and d.check() == []
    base = "*Node\n1,0,0,0\n2,1,0,0\n3,0,1,0\n4,0,0,1\n"
    for name, tail in (("t5", "*Element, type=C3D4\n1, 1, 2, 3, 4\n*Surface, name=X\n1, S5\n"),
                       ("c1", "*Element, type=S3\n1, 1, 2, 3\n*Surface, name=X\n1, S1\n")):
        with pytest.raises(AbaqusInpError):
            read_inp(write_deck(tmp_path, f"{name}.inp", base + tail))


def test_mini_and_node_based_surfaces(mini, tmp_path):
    """A9: surfaces of the assembly through instance sets (S_Bolt1 on the R3D4 of Bolt-1,
    negative face; S_Hole, face S3 of the hexahedra); TYPE=NODE -> node set (S_TOP,
    weight not read); a line with a face not read (E1, or missing face) is reported
    (*SURFACE) and skipped."""
    d = read_inp(mini)
    assert d.surfaces["S_Bolt1"].tolist() == [[3, -2], [4, -2], [5, -2], [6, -2]]
    assert d.surfaces["S_Hole"].tolist() == [[1, 2], [2, 2]]
    assert ids(d.node_sets["S_TOP"]) == [7, 8, 9, 10, 11, 12]
    assert "S_TOP" not in d.surfaces and "*SURFACE" not in cards_of(d)
    p = write_deck(tmp_path, "e1.inp", "*Node\n1,0,0,0\n2,1,0,0\n3,0,1,0\n*Element, type=S3\n"
                                       "1, 1, 2, 3\n*Surface, name=X\n1, E1\n1\n1, SPOS\n")
    r = read_inp(p)
    assert r.surfaces["X"].tolist() == [[1, -1]]
    assert cards_of(r)["*SURFACE"].count == 2 and cards_of(r)["*SURFACE"].location == "e1.inp:7"


# ----------------------------------------------------------------------------- types
def test_element_types(tmp_path):
    """A10 (D-018 point 1): formulation variants brought back to their geometric type,
    source_type kept, reported (text of ELEMENT_NOTES, count per element); R3D4 read as
    quad4 and flagged as a rigid surface; SPRING1, SPRING2 and MASS elements: blocks spring1,
    spring, mass, connectivity read; *SPRING and *MASS (their values) reported; a C3D20R on
    two lines; quadratic beam B32 written end, middle, end and returned in the order of
    beam3 (ends, then middle: ABAQUS_PERMUTATIONS)."""
    nodes = "\n".join(f"{i}, {i % 3}., {(i // 3) % 3}., {i // 9}." for i in range(1, 28))
    p = write_deck(tmp_path, "types.inp", "*Node\n" + nodes + """
*Element, type=C3D10M
1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
*Element, type=C3D20R
3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
16, 17, 18, 19, 20
*Element, type=R3D4
4, 1, 2, 5, 4
*Element, type=SPRING2, elset=Springs
5, 21, 22
*Element, type=SPRING1, elset=Ground
6, 23
*Element, type=MASS, elset=Masses
7, 24
8, 25
*Spring, elset=Springs
1, 1
1000.
*Mass, elset=Masses
0.5
*Element, type=B32
9, 26, 27, 25
""")
    d = read_inp(p)
    blocks = [(b.type, b.source_type, ids(b.ids)) for b in d.elements]
    assert blocks == [("tet10", "C3D10M", [1, 2]), ("hex20", "C3D20R", [3]), ("quad4", "R3D4", [4]),
                      ("spring", "SPRING2", [5]), ("spring1", "SPRING1", [6]), ("mass", "MASS", [7, 8]),
                      ("beam3", "B32", [9])]
    assert d.elements[6].connectivity.tolist() == [[26, 25, 27]]
    assert d.elements[1].connectivity.tolist() == [list(range(1, 21))]
    assert d.elements[3].connectivity.tolist() == [[21, 22]]
    assert d.elements[5].connectivity.tolist() == [[24], [25]]
    c = cards_of(d)
    assert c["C3D10M"].count == 2 and c["C3D10M"].reason.startswith(
        "2 C3D10M: topology read, the formulation of dyna_jax used")
    assert c["C3D10M"].location == "types.inp:29"
    assert c["R3D4"].reason.startswith("1 R3D4: rigid surface, no stiffness: dyna_jax.model.Setup has no "
                                       "meshed rigid body")
    assert c["*SPRING"].reason == "1 *SPRING: " + UNSUPPORTED_REASONS["SPRING"]
    assert c["*MASS"].count == 1
    assert not {"SPRING2", "SPRING1", "MASS", "B32"} & set(c)
    assert d.check() == []


def test_unknown_type_and_options(tmp_path):
    """A11 (D-018 point 5): an unknown type stops the reading (ValueError, message of C3:
    format "Abaqus", key, count, first occurrence, types read); element_map reads it (key in
    upper case; no effect on a type of the table) without reporting it; wrong number of nodes:
    error; skip_elements removes it from the blocks, sets and surfaces, and reports it (one
    card per key, shared text)."""
    text = """*Node
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
*Element, type=S4R, elset=E
1, 1, 2, 3, 4
*Element, type=M3D4, elset=E
2, 1, 2, 3, 4
3, 2, 3, 4, 1
*Surface, name=S
E, SPOS
"""
    p = write_deck(tmp_path, "inc.inp", text)
    with pytest.raises(ValueError) as e:
        read_inp(p)
    assert isinstance(e.value, AbaqusInpError)
    assert str(e.value) == unknown_element_message("Abaqus", {"M3D4": (2, "inc.inp:8")}, ["S4R"])
    r = R5_PATTERN.match(str(e.value))
    assert r and r["fmt"] == "Abaqus" and r["key"] == "M3D4" and r["n"] == "2" and r["where"] == "inc.inp:8"
    with pytest.raises(ValueError) as e:
        read_inp(p, element_map={"cps4": "quad4"})
    assert R5_PATTERN.match(str(e.value))["key"] == "M3D4"
    m = read_inp(p, element_map={"M3D4": "quad4", "S4R": "tri3"})
    assert [(b.type, b.source_type, ids(b.ids)) for b in m.elements] == [
        ("quad4", "S4R", [1]), ("quad4", "M3D4", [2, 3])]
    assert m.elements[1].connectivity.tolist() == [[1, 2, 3, 4], [2, 3, 4, 1]]
    assert "M3D4" not in cards_of(m)
    with pytest.raises(AbaqusInpError):
        read_inp(p, element_map={"M3D4": "tri3"})
    s = read_inp(p, skip_elements={"M3D4"})
    assert [b.source_type for b in s.elements] == ["S4R"]
    assert ids(s.element_sets["E"]) == [1] and s.surfaces["S"].tolist() == [[1, -1]]
    c = cards_of(s)["M3D4"]
    assert c.reason == ("2 element(s) M3D4 skipped by skip_elements: absent from the mesh and "
                        "from the sets")
    assert c.count == 2 and c.location == "inc.inp:8" and s.check() == []


def test_units_mandatory(mini):
    """A12 (D-018 point 3): Abaqus never gives the unit: without units (or without "length"),
    ValueError with the message of C1, checked before reading the file; string or dict;
    DeckData.units = the merge, keys sorted; coordinates in the units of the file."""
    with pytest.raises(ValueError) as e:
        read_abaqus_inp(mini)
    assert str(e.value) == ("Abaqus: the file mini_ex3.inp does not state the length unit; "
                            'pass units="mm" (or "m"...), the unit of the coordinates in the file')
    with pytest.raises(ValueError) as e:
        read_abaqus_inp(mini.parent / "absent.inp")
    assert "absent.inp does not state" in str(e.value)
    with pytest.raises(ValueError):
        read_abaqus_inp(mini, units={"mass": "t"})
    with pytest.raises(TypeError):
        read_abaqus_inp(mini, units=("mm", "N", "t"))
    d = read_abaqus_inp(mini, units="m")
    assert d.units == {"length": "m"} and xyz(d, 29) == [1.0, 0.5, 2.0]
    d = read_abaqus_inp(mini, units={"time": "s", "mass": "t", "length": "mm", "force": "N"})
    assert list(d.units) == ["force", "length", "mass", "time"]


def test_cards_not_read(mini, tmp_path):
    """A13 (D-018 point 4): nothing silent. One UnsupportedCard per keyword and per file:
    first occurrence, count, reason "<n> <card>: <text>" (UNSUPPORTED_REASONS, otherwise
    DEFAULT_REASON); parameter not read of a keyword read (*SURFACE has no INSTANCE parameter:
    it is reported and has no effect, the surface cites the instance through its tokens); part
    not instantiated."""
    d = read_inp(mini)
    c = cards_of(d)
    for card, n, prefix in (("*SOLID SECTION", 1, "*Solid Section"), ("*RIGID BODY", 2, "*Rigid Body"),
                            ("*BOUNDARY", 3, "*Boundary"), ("*CONTACT PAIR", 1, "*Contact Pair"),
                            ("*MATERIAL", 1, "*Material"), ("*PLASTIC", 1, "*Plastic"),
                            ("*OUTPUT", 2, "*Output"), ("*END STEP", 1, "*End Step"),
                            ("*COUPLING", 1, "*Coupling"), ("*HEADING", 1, "*Heading")):
        assert c[card].count == n and c[card].location == f"mini_ex3.inp:{mini_line(prefix)}", card
        name = card[1:]
        assert c[card].reason == f"{n} {card}: " + UNSUPPORTED_REASONS.get(name, DEFAULT_REASON)
    assert "*NODE" not in c and "*INSTANCE" not in c and "*NSET" not in c
    p = write_deck(tmp_path, "param.inp", """
        *Part, name=Unused
        *Node
        1, 0, 0, 0
        *End Part
        *Part, name=P
        *Node
        1, 0, 0, 0
        *Nset, nset=A, unsorted
        1
        *End Part
        *Assembly, name=A1
        *Instance, name=I, part=P
        *End Instance
        *Tie, name=T1
        *Surface, type=NODE, name=SS, instance=I
        I.1
        *End Assembly
        *Frobnicate
        """)
    d = read_inp(p)
    r = cards_of(d)
    assert r["*SURFACE, INSTANCE"].reason == "1 *SURFACE, INSTANCE: parameter not read"
    assert r["*SURFACE, INSTANCE"].location == "param.inp:15" and ids(d.node_sets["SS"]) == [1]
    assert r["*NSET, UNSORTED"].reason == "1 *NSET, UNSORTED: parameter not read"
    assert r["*PART"].reason == "1 *PART: part not instantiated: not read" and r["*PART"].location == "param.inp:1"
    assert r["*TIE"].location == "param.inp:14"
    assert r["*FROBNICATE"].reason == "1 *FROBNICATE: " + DEFAULT_REASON


def test_structure_errors(tmp_path):
    """A14: R5 errors (AbaqusInpError, a ValueError, message that names file:line when
    there is one): keyword that would change the mesh, INPUT= on *NODE, non-Cartesian
    coordinate system, block not closed, unknown part, deck with parts without an assembly,
    mesh outside a part, wrong number of nodes, unknown node, duplicate node, assembly with
    the name of an instance."""
    nodes = "*Node\n1, 0, 0, 0\n2, 1, 0, 0\n3, 0, 1, 0\n"
    cases = {
        "ngen": (nodes + "*Ngen, nset=X\n1, 3\n", "ngen.inp:5"),
        "input": ("*Node, input=n.txt\n", "input.inp:1"),
        "system": ("*Node, system=C\n1, 1., 0., 0.\n", "system.inp:1"),
        "open": ("*Part, name=P\n" + nodes, None),
        "part": ("*Part, name=P\n*End Part\n*Assembly, name=A\n*Instance, name=I, part=Q\n"
                 "*End Instance\n*End Assembly\n", None),
        "no_assembly": ("*Part, name=P\n" + nodes + "*End Part\n", None),
        "outside_part": (nodes + "*Part, name=P\n*End Part\n*Assembly, name=A\n*End Assembly\n", None),
        "n_nodes": (nodes + "*Element, type=S3\n1, 1, 2\n", "n_nodes.inp:5"),
        "unknown": (nodes + "*Element, type=S3\n1, 1, 2, 9\n", None),
        "double": (nodes + "*Node\n2, 5, 5, 5\n", None),
        "assembly_name": ("*Part, name=P\n*End Part\n*Assembly, name=I\n*Instance, name=I, part=P\n"
                          "*End Instance\n*End Assembly\n", None),
    }
    for name, (text, loc) in cases.items():
        with pytest.raises(AbaqusInpError) as e:
            read_inp(write_deck(tmp_path, f"{name}.inp", text))
        assert isinstance(e.value, ValueError)
        if loc:
            assert loc in str(e.value), (name, str(e.value))
    with pytest.raises(FileNotFoundError):
        read_inp(tmp_path / "absent.inp")


def test_deck_contract(mini):
    """A15: DeckData contract (schema 3): check() empty, two equal readings, file not
    modified, source (format, path, files), types and dtypes."""
    before = hashlib.sha256(mini.read_bytes()).hexdigest()
    d = read_inp(mini)
    assert isinstance(d, DeckData) and d.check() == []
    assert d.node_ids.dtype == np.int64 and d.coords.dtype == F64
    assert same(d, read_inp(mini))
    assert d.source["format"] == "abaqus-inp" and d.source["path"] == str(mini)
    assert d.source["files"] == []
    assert hashlib.sha256(mini.read_bytes()).hexdigest() == before
    assert all(b.property is None and b.data == {} for b in d.elements)


def test_read_deck(mini, tmp_path):
    """A16: read_deck picks this reader for the .inp extension (case ignored) or for
    format="abaqus", and returns the DeckData of the direct reading."""
    from dyna_jax.exchange import read_deck
    assert same(read_deck(mini, units="mm"), read_inp(mini))
    copy = tmp_path / "MODEL.INP"
    copy.write_bytes(mini.read_bytes())
    assert read_deck(copy, units="mm").n_elements == read_inp(mini).n_elements
    other = tmp_path / "model.txt"
    other.write_bytes(mini.read_bytes())
    assert read_deck(other, format="abaqus", units="mm").n_elements == read_inp(mini).n_elements


def _random_deck(g):
    """A flat deck drawn at random: non-contiguous ids, arbitrary coordinates, hexahedra
    and tetrahedra, sets by list and by GENERATE, varied case and line breaks. Returns
    (text, expected)."""
    n = int(g.integers(12, 40))
    nid = (g.permutation(500)[:n] + 1).tolist()
    xyz_ = (g.random((n, 3)) * 200 - 100).tolist()
    lines = ["*NODE" if int(g.integers(0, 2)) else "*node"]
    lines += [f"{i}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in zip(nid, xyz_)]
    blocks, eid, e_ids = [], 1000, []
    for t, k in (("C3D8", 8), ("C3D4", 4)):
        m = int(g.integers(1, 6))
        lines.append(f"*Element, type={t.lower() if int(g.integers(0, 2)) else t}")
        ids_, conn = [], []
        for _ in range(m):
            eid += 1
            c = [nid[int(j)] for j in g.permutation(n)[:k]]
            ids_.append(eid)
            conn.append(c)
            fields = [str(eid)] + [str(x) for x in c]
            cut = int(g.integers(1, len(fields)))
            lines.append(", ".join(fields[:cut]) + ",")
            lines.append(", ".join(fields[cut:]))
        blocks.append((t, ids_, conn))
        e_ids += ids_
    picked = sorted(nid[int(j)] for j in g.permutation(n)[:5])
    lines += ["*Nset, nset=Picked", ", ".join(str(x) for x in picked) + ","]
    a, b = min(e_ids), max(e_ids)
    lines += ["*Elset, elset=Gen, generate", f"{a}, {b}, 2"]
    gen = list(range(a, b + 1, 2))
    return "\n".join(lines) + "\n", (nid, xyz_, blocks, picked, gen)


def test_random_deck_properties(tmp_path):
    """A17 (property, reading <- writing): on flat decks drawn at random (6 seeds), the
    reading returns exactly what was written: ids, coordinates (exact repr of the floats),
    blocks and connectivities in file order, sets; check() empty."""
    for seed in range(6):
        g = np.random.default_rng(100 + seed)
        text, (nid, xyz_, blocks, picked, gen) = _random_deck(g)
        p = tmp_path / f"random{seed}.inp"
        p.write_text(text, encoding="ascii")
        d = read_abaqus_inp(p, units="mm")
        assert ids(d.node_ids) == nid
        assert np.array_equal(d.coords, np.asarray(xyz_, dtype=F64))
        assert [(b.source_type, ids(b.ids), b.connectivity.tolist()) for b in d.elements] == blocks
        assert ids(d.node_sets["Picked"]) == picked
        assert ids(d.element_sets["Gen"]) == gen
        assert d.check() == [], seed


# ----------------------------------------------------------------------------- EX3 (real)
def usecase(subdirectory):
    """Directory of the real data, or skip of the test."""
    here = Path(__file__).resolve()
    candidates = [Path(os.environ["HYTWIN_USECASES"])] if os.environ.get("HYTWIN_USECASES") else []
    candidates += [here.parents[4] / "usecase_exemple"]
    for c in candidates:
        if (c / subdirectory).is_dir():
            return c / subdirectory
    pytest.skip("real data missing (HYTWIN_USECASES)")


@pytest.mark.slow
def test_ex3_the_72_decks(tmp_path):
    """A18 (R13): the 72 Abaqus decks of EX3 read without exception (units="mm"): C3D10 and
    R3D4 only; one specimen and one, two or four bolts (SB, TB, FB); check() empty; sets of
    the instances and of the assembly; R3D4 flagged; *RIGID BODY and *CONTACT PAIR reported,
    one per bolt. Geometric check: the nodes of each bore surface (S_Hole*) are at
    16.3-16.5 mm from the axis of the matching bolt (S_Bolt*, radius 15 mm), over the
    thickness of the specimen: offsets, translations and faces are right."""
    zip_ = usecase("static_bolt") / "04_Abaqus_INPUTS.zip"
    with zipfile.ZipFile(zip_) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".inp"))
        z.extractall(tmp_path, members=names)
    assert len(names) == 72
    for name in names:
        d = read_abaqus_inp(tmp_path / name, units="mm")
        assert d.check() == [], name
        n_bolts = {"SB": 1, "TB": 2, "FB": 4}[Path(name).name.split("_")[2]]
        assert list(d.instances) == ["Specimen-1"] + [f"Bolt-{k}" for k in range(1, n_bolts + 1)]
        assert [(b.type, b.source_type) for b in d.elements] == [("tet10", "C3D10"), ("quad4", "R3D4")]
        assert "Specimen-1.ALL" in d.element_sets and "Specimen-1.TOP" in d.node_sets
        c = cards_of(d)
        assert c["*RIGID BODY"].count == n_bolts and c["*CONTACT PAIR"].count == n_bolts, name
        assert c["R3D4"].reason.endswith(ELEMENT_NOTES["R3D4"]) and "C3D10" not in c
        pos = {int(n): k for k, n in enumerate(d.node_ids.tolist())}
        conn = {}
        for b in d.elements:
            for k, e in enumerate(b.ids.tolist()):
                conn[e] = (b.type, b.connectivity[k].tolist())

        def surface_nodes(surface):
            out = set()
            for e, f in d.surfaces[surface].tolist():
                t, cn = conn[e]
                out.update(cn if f < 0 else [cn[k] for k in FACES[t][f]])
            return d.coords[[pos[n] for n in sorted(out)]]

        bolts = sorted(s for s in d.surfaces if s.startswith("S_Bolt"))
        assert len(bolts) == n_bolts, name
        for sb in bolts:
            bolt, hole = surface_nodes(sb), surface_nodes("S_Hole" + sb[len("S_Bolt"):])
            axis = bolt[:, :2].mean(0)
            r_b = np.linalg.norm(bolt[:, :2] - axis, axis=1)
            r_t = np.linalg.norm(hole[:, :2] - axis, axis=1)
            assert np.allclose(r_b, np.full_like(r_b, 15.0), atol=1e-5), (name, sb)
            assert float(r_t.max()) <= 16.5 + 1e-6 and float(r_t.min()) >= 16.3, (name, sb)
            assert float(hole[:, 2].min()) == pytest.approx(-3.75, abs=1e-9)
            assert float(hole[:, 2].max()) == pytest.approx(3.75, abs=1e-9)
