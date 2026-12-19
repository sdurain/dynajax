"""Additional tests of WP35: cases not covered by the public acceptance tests.

Each test cites the requirement of the sheet (FICHE_WP35.md, section 6) that it checks. The
decks are written in ``tmp_path``; the expectations are computed by hand (cumulative offsets,
translation then rotation), never copied from the code.

Requirements covered on their own (section 6): A2 (an ``*INCLUDE`` in an included file),
A6/A7 (independent instance with sets, rotation about an inclined axis), A9 (faces of the
C3D5 pyramid, ``I.n`` token of a surface), A10 (C3D15, B32H), A8 (two definitions of the
same set in two instances), A11 (unknown type in the assembly, ``skip_elements`` on a type
of the table).
"""
import textwrap
from pathlib import Path

import numpy as np
import pytest

from dyna_jax.exchange.deck import FACES
from dyna_jax.exchange._abaqus import (
    ELEMENT_NOTES,
    AbaqusInpError,
    FACE_LABELS,
    read_abaqus_inp,
    read_keywords,
)

F64 = np.float64


def write_deck(directory, name, text):
    """Write a deck (dedented text) and return its path."""
    p = Path(directory) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="ascii")
    return p


def ids(t):
    return [int(x) for x in t.tolist()]


def xyz(deck, nid):
    k = ids(deck.node_ids).index(nid)
    return [float(v) for v in deck.coords[k]]


def cards_of(deck):
    return {u.card: u for u in deck.unsupported}


def read_inp(p, **options):
    options.setdefault("units", "mm")
    return read_abaqus_inp(p, **options)


def test_nested_include(tmp_path):
    """A2: an included file includes another one, relative to its own directory; the data
    lines at the start of each included file continue the current keyword; ``files`` lists
    them in reading order."""
    write_deck(tmp_path, "sub/b.inp", """
        3, 0., 1., 0.
        *Nset, nset=B
        1, 2
        """)
    write_deck(tmp_path, "sub/a.inp", """
        2, 1., 0., 0.
        *Include, input=b.inp
        *Nset, nset=A
        3,
        """)
    p = write_deck(tmp_path, "main.inp", """
        *Node
        1, 0., 0., 0.
        *Include, input=sub/a.inp
        *Element, type=S3
        1, 1, 2, 3
        """)
    d = read_inp(p)
    assert ids(d.node_ids) == [1, 2, 3]
    assert ids(d.node_sets["B"]) == [1, 2] and ids(d.node_sets["A"]) == [3]
    assert d.source["files"] == [str(tmp_path / "sub" / "a.inp"),
                                 str(tmp_path / "sub" / "b.inp")]
    assert d.check() == []
    kws = read_keywords(p)
    assert [k.name for k in kws] == ["NODE", "NSET", "NSET", "ELEMENT"]
    assert kws[0].location == "main.inp:1" and kws[1].location == "b.inp:2"


def test_independent_instance_sets(tmp_path):
    """A6/A8: independent instance (mesh in the *INSTANCE block, added to that of its
    part); a set with the same name in the part and in the blocks of two instances stays
    stored per instance, under its first written name, with its own offset."""
    p = write_deck(tmp_path, "indep.inp", """
        *Part, name=P
        *Node
        1, 0., 0., 0.
        *Nset, nset=A
        1
        *End Part
        *Assembly, name=Assembly
        *Instance, name=I, part=P
        0., 0., 0.
        *Node
        2, 1., 0., 0.
        3, 1., 1., 0.
        *Element, type=S3
        1, 1, 2, 3
        *Nset, nset=A
        2, 3
        *Elset, elset=E
        1
        *End Instance
        *Instance, name=J, part=P
        0., 5., 0.
        *Nset, nset=A
        1
        *End Instance
        *End Assembly
        """)
    d = read_inp(p)
    assert ids(d.node_ids) == [1, 2, 3, 4]
    assert ids(d.node_sets["I.A"]) == [1, 2, 3] and ids(d.node_sets["J.A"]) == [4]
    assert ids(d.node_sets["I"]) == [1, 2, 3] and ids(d.node_sets["J"]) == [4]
    assert ids(d.element_sets["I.E"]) == [1] and ids(d.element_sets["I"]) == [1]
    assert ids(d.element_sets["J"]) == []
    assert d.instances["J"]["node_offset"] == 3 and d.instances["J"]["element_offset"] == 1
    assert xyz(d, 4) == [0.0, 5.0, 0.0]
    assert d.elements[0].connectivity.tolist() == [[1, 2, 3]]
    assert d.check() == []


def test_instance_rotation_inclined_axis(tmp_path):
    """A7: translation then rotation about an inclined axis (right hand, degrees): the
    rotation by 120 degrees about (1, 1, 1) permutes x, y and z; it applies after the
    translation."""
    p = write_deck(tmp_path, "rot.inp", """
        *Part, name=P
        *Node
        1, 1., 0., 0.
        *End Part
        *Assembly, name=A
        *Instance, name=I, part=P
        1., 0., 0.
        0., 0., 0., 1., 1., 1., 120.
        *End Instance
        *End Assembly
        """)
    d = read_inp(p)
    assert d.instances["I"]["translation"] == (1.0, 0.0, 0.0)
    assert d.instances["I"]["rotation"] == (0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 120.0)
    assert xyz(d, 1) == pytest.approx([0.0, 2.0, 0.0], abs=1e-12)
    assert d.check() == []


def test_c3d5_pyramid_and_its_faces(tmp_path):
    """A9: a C3D5 pyramid and its faces S1 to S5: each label is converted by FACE_LABELS;
    the nodes of the face are those of FACES and the normal points out of the element."""
    p = write_deck(tmp_path, "pyr.inp", """
        *Node
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 1., 1., 0.
        4, 0., 1., 0.
        5, 0.5, 0.5, 1.
        *Element, type=C3D5
        1, 1, 2, 3, 4, 5
        *Surface, name=PY
        1, S1
        1, S2
        1, S3
        1, S4
        1, S5
        """)
    d = read_inp(p)
    assert [(b.type, b.source_type) for b in d.elements] == [("pyramid5", "C3D5")]
    rows = d.surfaces["PY"].tolist()
    coords = d.coords
    center = coords.mean(0)
    for k, (eid, face) in enumerate(rows, start=1):
        assert eid == 1 and face == FACE_LABELS["pyramid5"][f"S{k}"]
        nodes = coords[list(FACES["pyramid5"][face])]
        normal = np.cross(nodes[1] - nodes[0], nodes[2] - nodes[0])
        assert float(normal @ (nodes.mean(0) - center)) > 0
    assert d.surfaces["PY"].dtype == np.int64 and d.check() == []


def test_c3d15_and_b32h(tmp_path):
    """A10: a C3D15 on one line (15 nodes in file order, faces of its linear parent); a
    B32H written end, middle, end and returned in the order of beam3 (ends, then middle),
    its formulation variant reported."""
    nodes = "\n".join(f"{i}, {i / 3.0!r}, {(i % 3) / 3.0!r}, 0." for i in range(1, 19))
    p = write_deck(tmp_path, "c3d15.inp", "*Node\n" + nodes + """
        *Element, type=C3D15
        1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        *Surface, name=W
        1, S5
        *Element, type=B32H
        2, 16, 17, 18
        """)
    d = read_inp(p)
    assert [(b.type, b.source_type, ids(b.ids)) for b in d.elements] == [
        ("wedge15", "C3D15", [1]), ("beam3", "B32H", [2])]
    assert d.elements[0].connectivity.tolist() == [list(range(1, 16))]
    assert d.elements[1].connectivity.tolist() == [[16, 18, 17]]
    assert d.surfaces["W"].tolist() == [[1, FACE_LABELS["wedge15"]["S5"]]]
    c = cards_of(d)
    assert c["B32H"].reason == "1 B32H: " + ELEMENT_NOTES["B32H"]
    assert "C3D15" not in c and d.check() == []


def test_surface_instance_tokens(tmp_path):
    """A9: a surface of the assembly cites an instance through its tokens ``I.n`` (local
    element) and ``I.name`` (element set of the part)."""
    p = write_deck(tmp_path, "surf.inp", """
        *Part, name=P
        *Node
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 1., 1., 0.
        4, 0., 1., 0.
        *Element, type=S4, elset=E
        1, 1, 2, 3, 4
        2, 1, 2, 3, 4
        *End Part
        *Assembly, name=A
        *Instance, name=I, part=P
        *End Instance
        *Instance, name=J, part=P
        *End Instance
        *Surface, type=ELEMENT, name=X
        J.2, SPOS
        *Surface, type=ELEMENT, name=Y
        I.E, SNEG
        *End Assembly
        """)
    d = read_inp(p)
    assert d.instances["J"]["element_offset"] == 2 and d.instances["J"]["node_offset"] == 4
    assert d.surfaces["X"].tolist() == [[4, -1]]
    assert d.surfaces["Y"].tolist() == [[1, -2], [2, -2]]
    assert d.check() == []


def test_unknown_type_in_the_assembly(tmp_path):
    """A11 (D-018 point 5): an unknown type anywhere in the deck (here in an *INSTANCE
    block) stops the reading, with the R5 message that gives its count and its first
    occurrence."""
    p = write_deck(tmp_path, "inc.inp", """
        *Part, name=P
        *Node
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 0., 1., 0.
        *End Part
        *Assembly, name=A
        *Instance, name=I, part=P
        *Element, type=M3D3
        1, 1, 2, 3
        *End Instance
        *End Assembly
        """)
    with pytest.raises(AbaqusInpError) as e:
        read_inp(p)
    assert "M3D3" in str(e.value) and "inc.inp:9" in str(e.value)
    r = read_inp(p, element_map={"M3D3": "tri3"})
    assert [(b.type, b.source_type) for b in r.elements] == [("tri3", "M3D3")]
    assert r.check() == []


def test_skip_elements_on_a_table_type(tmp_path):
    """A11: ``skip_elements`` on a type of the table: its blocks, its elements in sets and
    surfaces disappear silently, its card carries the shared text; the nodes and the
    numbering remain."""
    p = write_deck(tmp_path, "skip.inp", """
        *Node
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 0., 1., 0.
        4, 0., 0., 1.
        5, 1., 1., 1.
        6, 0., 1., 1.
        7, 1., 0., 1.
        8, 1., 1., 0.
        *Element, type=C3D8R, elset=E
        1, 1, 2, 3, 4, 5, 6, 7, 8
        *Element, type=S4, elset=E
        2, 1, 2, 3, 4
        *Elset, elset=G, generate
        1, 2, 1
        *Surface, name=S
        E, SPOS
        """)
    d = read_inp(p, skip_elements={"C3D8R"})
    assert [(b.type, b.source_type, ids(b.ids)) for b in d.elements] == [
        ("quad4", "S4", [2])]
    assert ids(d.element_sets["E"]) == [2] and ids(d.element_sets["G"]) == [2]
    assert d.surfaces["S"].tolist() == [[2, -1]]
    assert ids(d.node_ids) == list(range(1, 9))
    c = cards_of(d)["C3D8R"]
    assert c.count == 1 and c.location == "skip.inp:10"
    assert c.reason == ("1 element(s) C3D8R skipped by skip_elements: absent from the mesh "
                        "and from the sets")
    assert d.check() == []


# ----------------------------------------------------------------------------- *TRANSFORM (task T05.4)
TRIANGLE = """
    *Node
    1, 0., 0., 0.
    2, 1., 0., 0.
    3, 0., 1., 0.
    *Element, type=S3
    1, 1, 2, 3
    *Nset, nset=Ramp
    1, 2
    *Nset, nset=Other
    3,
    """


def flat(directory, extra: str) -> Path:
    return write_deck(directory, "flat.inp", textwrap.dedent(TRIANGLE) + textwrap.dedent(extra))


@pytest.mark.parametrize("line, axes", [
    ("0., 1., 0., -1., 0., 0.", ((0, 1, 0), (-1, 0, 0), (0, 0, 1))),                  # a quarter turn about z
    ("2., 0., 0., 0., 0., 5.", ((1, 0, 0), (0, 0, 1), (0, -1, 0))),                   # about x: y' = Z, z' = -Y
    ("1., 1., 0., 0., 1., 1.", (np.array([1, 1, 0]) / np.sqrt(2), np.array([-1, 1, 2]) / np.sqrt(6),
                                np.array([1, -1, 1]) / np.sqrt(3))),                  # b not at a right angle to a
    ("1., 0., 0., 0., 1.", ((1, 0, 0), (0, 1, 0), (0, 0, 1)))])                       # a missing field is 0
def test_a_transform_is_the_frame_of_its_two_points(tmp_path, line, axes):
    """``*TRANSFORM, TYPE=R`` (the default): X' along the first point, the second in the plane X'Y' on the side of Y',
    Z' = X' x Y'; the axes by hand, tolerance 1e-15, measured 1.1e-16. The frame is named after its set, its nodes are
    those of the set, and no card is left unread."""
    deck = read_inp(flat(tmp_path, f"""
        *Transform, nset=RAMP
        {line}
        """))
    assert list(deck.frames) == ["Ramp_FRAME"] and ids(deck.node_frames["Ramp_FRAME"]) == [1, 2]
    assert deck.frames["Ramp_FRAME"]["origin"] == (0.0, 0.0, 0.0)
    assert np.abs(deck.frames["Ramp_FRAME"]["axes"] - np.array(axes, float)).max() < 1e-15
    assert deck.check() == [] and not [u for u in deck.unsupported if "TRANSFORM" in u.card]


def test_the_transform_of_a_part_turns_with_each_instance(tmp_path):
    """The axes given in a part turn with the rotation of each instance, not with its translation (the rule of the
    format); those given in the assembly do not. Instance A as is, B turned by 90 degrees about z, C by 30 degrees about
    the axis x through (0, 5, 0). By hand, tolerance 1e-15, measured 1.1e-16."""
    deck = read_inp(write_deck(tmp_path, "parts.inp", """
        *Part, name=P
        *Node
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 0., 1., 0.
        *Element, type=S3
        1, 1, 2, 3
        *Nset, nset=EDGE
        1, 2
        *Transform, nset=EDGE, type=R
        0., 1., 0., 0., 0., 1.
        *End Part
        *Assembly, name=As
        *Instance, name=A, part=P
        *End Instance
        *Instance, name=B, part=P
        10., 0., 0.
        10., 0., 0., 10., 0., 1., 90.
        *End Instance
        *Instance, name=C, part=P
        0., 5., 0.
        0., 5., 0., 1., 5., 0., 30.
        *End Instance
        *Nset, nset=TIP, instance=B
        3,
        *Transform, nset=TIP
        1., 0., 0., 0., 1., 0.
        *End Assembly
        """))
    c, s = np.sqrt(3) / 2, 0.5
    expected = {"A.EDGE_FRAME": ([1, 2], ((0, 1, 0), (0, 0, 1), (1, 0, 0))),
                "B.EDGE_FRAME": ([4, 5], ((-1, 0, 0), (0, 0, 1), (0, 1, 0))),
                "C.EDGE_FRAME": ([7, 8], ((0, c, s), (0, -s, c), (1, 0, 0))),
                "TIP_FRAME": ([6], np.eye(3))}
    assert set(deck.frames) == set(expected) == set(deck.node_frames) and deck.check() == []
    for name, (nodes, axes) in expected.items():
        assert ids(deck.node_frames[name]) == nodes, name
        assert np.abs(deck.frames[name]["axes"] - np.array(axes, float)).max() < 1e-15, name


def test_the_transforms_not_read_and_refused(tmp_path):
    """A cylindrical and a spherical system are reported with what to declare; a set not defined, two points on one line
    through the origin, two systems of different axes on one node, a line of seven numbers are refused at file:line; the
    same axes twice on a node are taken."""
    deck = read_inp(flat(tmp_path, """
        *Transform, nset=Ramp, type=C
        0., 0., 0., 0., 0., 1.
        *Transform, nset=Other, type=S
        0., 0., 0., 0., 0., 1.
        """))
    card = cards_of(deck)["*TRANSFORM"]
    assert card.count == 2 and 'shape="cylindrical"' in card.reason and deck.frames == {}
    for extra, message in (
            ("*Transform, nset=Nowhere\n1., 0., 0., 0., 1., 0.\n", "unknown node set 'Nowhere'"),
            ("*Transform, nset=Ramp\n1., 2., 0., 2., 4., 0.\n", "on one line through the origin"),
            ("*Transform, nset=Ramp\n0., 0., 0., 2., 4., 0.\n", "on one line through the origin"),
            ("*Transform, nset=Ramp\n1., 0., 0., 0., 1., 0., 3.\n", "6 numbers"),
            ("*Transform\n1., 0., 0., 0., 1., 0.\n", "without NSET="),
            ("*Transform, nset=Ramp, type=Q\n1., 0., 0., 0., 1., 0.\n", "TYPE=Q"),
            ("*Transform, nset=Ramp\n1., 0., 0., 0., 1., 0.\n*Nset, nset=One\n1,\n*Transform, nset=One\n"
             "0., 1., 0., 1., 0., 0.\n", "the node 1 of 'One' has another system by the .TRANSFORM of 'Ramp'"),
            ("*Transform, nset=Ramp\n1., 0., 0., 0., 1., 0.\n*Transform, nset=Ramp, type=C\n"
             "0., 0., 0., 0., 0., 1.\n", "another system")):
        with pytest.raises(AbaqusInpError, match=message) as error:
            read_inp(flat(tmp_path, extra))
        assert "flat.inp:" in str(error.value)
    twice = read_inp(flat(tmp_path, "*Transform, nset=Ramp\n1., 0., 0., 0., 1., 0.\n*Nset, nset=One\n1,\n"
                                    "*Transform, nset=One\n5., 0., 0., 1., 3., 0.\n"))
    assert list(twice.frames) == ["Ramp_FRAME", "One_FRAME"]
