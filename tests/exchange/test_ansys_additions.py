"""Additional tests of WP36, Ansys ``.cdb`` part (batch X4; requirements A1 to A12).

Completes ``test_ansys_acceptance.py`` on the cases of the work package sheet (section 5):
CDB with CRLF line ends and lower-case commands, ``KEYOP``, ``/UNITS,BIN`` and unknown unit
system, SOLID186 without midside nodes (hexahedron, tetrahedron, pyramid), SHELL181 that
cannot be converted, MESH200 dropped, CMGRP of the same name in two commands, nested, unknown
member, ``element_map`` on a degenerate shape and the frames of the NBLOCK angles.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from helpers import same
from dyna_jax.exchange._ansys import ANSYS_UNIT_SYSTEMS, read_ansys_cdb

CUBE = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
        5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1), 9: (0.5, 0.5, 1.5)}


# ----------------------------------------------------------------------------- writing
def nblock(nodes, angles=None, format_=True):
    """NBLOCK lines; ``angles`` = {node: (THXY, THYZ, THZX)} written after the coordinates
    (six reals, as in files with rotated nodes)."""
    lines = [f"NBLOCK,6,SOLID,{max(nodes):10d},{len(nodes):10d}"]
    if format_:
        lines.append("(3i9,6e21.13e3)")
    for n, (x, y, z) in nodes.items():
        line = (f"{n:9d}{0:9d}{0:9d}{float(x):21.13E}{float(y):21.13E}{float(z):21.13E}")
        for a in (angles or {}).get(n, (0.0, 0.0, 0.0)):
            line += f"{float(a):21.13E}"
        lines.append(line)
    lines.append("N,R5.3,LOC,       -1,")
    return lines


def eblock(elements):
    """``elements``: (number, ET type, material, real constants, section, nodes)."""
    lines = [f"EBLOCK,19,SOLID,{max(e[0] for e in elements):10d},{len(elements):10d}",
             "(19i10)"]
    for num, itype, mat, real, sec, nodes in elements:
        values = [mat, itype, real, sec, 0, 0, 0, 0, len(nodes), 0, num] + list(nodes)
        for k in range(0, len(values), 19):
            lines.append("".join(f"{v:10d}" for v in values[k:k + 19]))
    lines.append("        -1")
    return lines


def cmblock(name, kind, ids):
    lines = [f"CMBLOCK,{name:<8},{kind},{len(ids):10d}", "(8i10)"]
    for k in range(0, len(ids), 8):
        lines.append("".join(f"{v:10d}" for v in ids[k:k + 8]))
    return lines


def write_cdb(folder: Path, name: str, *parts, crlf=False, lower_case=False) -> Path:
    lines = ["/COM,ANSYS RELEASE 2024 R1", "/PREP7", "/NOPR"]
    for m in parts:
        lines += [m] if isinstance(m, str) else list(m)
    lines.append("FINISH")
    if lower_case:
        lines = [l.lower() for l in lines]
    end = "\r\n" if crlf else "\n"
    path = folder / name
    path.write_text(end.join(lines) + end, encoding="latin-1")
    return path


def line_of(path: Path, start: str) -> str:
    for i, l in enumerate(path.read_text(encoding="latin-1").splitlines(), 1):
        if l.startswith(start):
            return f"{path.name}:{i}"
    raise AssertionError(f"{start} not found in {path}")


def card(deck, name):
    cards = [u for u in deck.unsupported if u.card == name]
    assert len(cards) == 1, f"expected one UnsupportedCard {name!r}, found {len(cards)}"
    return cards[0]


def xyz(deck, ids):
    rank = {int(n): i for i, n in enumerate(deck.node_ids)}
    return np.stack([deck.coords[rank[int(i)]] for i in ids])


def signed_volume(deck, b, k):
    rank = np.full((int(deck.node_ids.max()) + 1,), -1, dtype=np.int64)
    rank[deck.node_ids] = np.arange(deck.n_nodes)
    p = deck.coords[rank[b.connectivity[k]]]
    j, m = (3, 4) if b.type in ("hex8", "hex20", "pyramid5") else (2, 3)
    return float(np.dot(np.cross(p[1] - p[0], p[j] - p[0]), p[m] - p[0]))


# ----------------------------------------------------------------------------- tests
def test_crlf_lower_case_and_keyop(tmp_path):
    """A1, A4: a CDB with CRLF line ends and lower-case commands is read; ``KEYOP`` is the
    synonym of ``KEYOPT`` (KEYOPT(2) = 3 -> components (3, 3)); a useless KEYOPT(1) has no
    effect."""
    parts = ["et,1,14", "keyop,1,2,3", "keyop,1,1,1",
             nblock(CUBE), eblock([(1, 1, 1, 1, 0, [1, 2])])]
    path = write_cdb(tmp_path, "lower_case.cdb", *parts, crlf=True, lower_case=True)
    deck = read_ansys_cdb(path, units="mm")
    (spring,) = deck.elements
    assert spring.type == "spring"
    assert spring.data["components"].tolist() == [[3, 3]]
    assert same(deck, read_ansys_cdb(path, units="mm"))
    assert deck.check() == []


def test_units_bin_and_unknown_system(tmp_path):
    """A8: ``/UNITS,BIN`` gives the imperial units; a ``units=`` that differs raises a
    ValueError that quotes both; an unknown system is reported and leaves ``units``
    required."""
    base = ["ET,1,185", nblock(CUBE), eblock([(1, 1, 1, 1, 1, list(range(1, 9)))])]
    path = write_cdb(tmp_path, "bin.cdb", "/UNITS,BIN", *base)
    deck = read_ansys_cdb(path)
    assert deck.units == ANSYS_UNIT_SYSTEMS["BIN"]
    assert deck.units["length"] == "in"
    with pytest.raises(ValueError) as e:
        read_ansys_cdb(path, units="mm")
    assert "'in'" in str(e.value) and "'mm'" in str(e.value)
    unknown = write_cdb(tmp_path, "unknown.cdb", "/UNITS,BOGUS", *base)
    with pytest.raises(ValueError, match="units="):
        read_ansys_cdb(unknown)
    deck = read_ansys_cdb(unknown, units="mm")
    u = card(deck, "/UNITS")
    assert "BOGUS" in u.reason and u.location == line_of(unknown, "/UNITS")
    assert deck.units == {"length": "mm"}
    assert deck.check() == []


def test_solid186_without_midside_nodes(tmp_path):
    """A2: a SOLID186 whose 12 midside nodes are 0 is brought back to the SOLID185 shapes
    (hexahedron, tetrahedron K = L and M = N = O = P, pyramid M = N = O = P); nodes and
    volumes follow the DeckData convention."""
    zeros = [0] * 12
    parts = ["ET,1,186", nblock(CUBE),
             eblock([(1, 1, 1, 1, 1, list(range(1, 9)) + zeros),
                     (2, 1, 1, 1, 1, [1, 2, 4, 4, 5, 5, 5, 5] + zeros),
                     (3, 1, 1, 1, 1, [1, 2, 3, 4, 9, 9, 9, 9] + zeros)])]
    deck = read_ansys_cdb(write_cdb(tmp_path, "s186.cdb", *parts), units="mm")
    types = {int(i): b.type for b in deck.elements for i in b.ids}
    assert types == {1: "hex8", 2: "tet4", 3: "pyramid5"}
    for b in deck.elements:
        assert b.connectivity.shape[1] == {"hex8": 8, "tet4": 4, "pyramid5": 5}[b.type]
        for k in range(b.ids.shape[0]):
            assert signed_volume(deck, b, k) > 0, (b.type, k)
    assert deck.check() == []


def test_shell181_not_convertible_and_element_map(tmp_path):
    """A10: a SHELL181 shape that is neither a quadrilateral nor a triangle is an unknown type
    ``SHELL181/degenerate`` (R5); ``element_map`` on this exact key reads it as the given
    neutral type (nonzero nodes of the row, order of the file); ``skip_elements`` with the
    name alone takes precedence."""
    parts = ["ET,2,181", nblock(CUBE), eblock([(1, 2, 1, 1, 0, [1, 2, 2, 5])])]
    path = write_cdb(tmp_path, "shell.cdb", *parts)
    with pytest.raises(ValueError) as e:
        read_ansys_cdb(path, units="mm")
    assert "element type 'SHELL181/degenerate' unknown" in str(e.value)
    deck = read_ansys_cdb(path, units="mm", element_map={"SHELL181/degenerate": "quad4"})
    (shell,) = deck.elements
    assert shell.type == "quad4" and shell.source_type == "SHELL181/degenerate"
    assert shell.connectivity.tolist() == [[1, 2, 2, 5]]
    deck = read_ansys_cdb(path, units="mm", skip_elements={"SHELL181"})
    assert deck.n_elements == 0
    assert card(deck, "SHELL181").count == 1


def test_mesh200_dropped_and_counted(tmp_path):
    """A5: MESH200 is dropped without error and reported once per name, even when declared by
    several ET lines; its elements are neither blocks nor sets; a dropped type declared
    without elements gives no card."""
    parts = ["ET,1,185", "ET,5,200", "ET,6,200", nblock(CUBE),
             eblock([(1, 1, 1, 1, 0, list(range(1, 9))),
                     (2, 5, 1, 1, 0, [1, 2, 3, 4]),
                     (3, 6, 1, 1, 0, [1, 2, 3, 4])]),
             cmblock("CONSTRUCTION", "ELEM", [2, 3])]
    path = write_cdb(tmp_path, "mesh200.cdb", *parts)
    deck = read_ansys_cdb(path, units="mm")
    assert deck.n_elements == 1
    u = card(deck, "MESH200")
    assert u.count == 2 and u.location == line_of(path, "ET,5")
    assert "CONSTRUCTION" not in deck.element_sets
    assert card(deck, "CMBLOCK").count == 1
    assert deck.check() == []
    # declared but without elements: no card
    bare = write_cdb(tmp_path, "bare.cdb", "ET,1,185", "ET,5,200", nblock(CUBE),
                     eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]))
    assert not [u for u in read_ansys_cdb(bare, units="mm").unsupported if u.card == "MESH200"]


def test_cmgrp_same_name_nested_and_unknown_member(tmp_path):
    """A7: two CMGRP of the same name add their members without duplicates; a nested group is
    not a head group; an unknown member is dropped and counted; the root assembly has the
    name of the file, then the groups follow in the order of their first CMGRP."""
    parts = ["ET,1,185", nblock(CUBE),
             eblock([(1, 1, 1, 1, 1, list(range(1, 9))),
                     (2, 1, 1, 1, 1, list(range(1, 9)))]),
             cmblock("A", "ELEM", [1]), cmblock("B", "ELEM", [2]),
             cmblock("C", "ELEM", [1, 2]),
             "CMGRP,G1,A,B", "CMGRP,G1,C", "CMGRP,TOP,G1,ZZZ"]
    path = write_cdb(tmp_path, "bench2.cdb", *parts)
    deck = read_ansys_cdb(path, units="mm")
    assert deck.element_sets["A"].tolist() == [1] and deck.element_sets["B"].tolist() == [2]
    assert "G1" not in deck.element_sets
    assert card(deck, "CMGRP").count == 1
    assert deck.assemblies == {"bench2": ["TOP"], "G1": ["A", "B", "C"], "TOP": ["G1"]}
    assert deck.check() == []


def test_nblock_angles_are_frames_read_by_hand(tmp_path):
    """A2 (task T05.4; before it, an UnsupportedCard): the angles THXY, THYZ, THZX of the rotated nodes of an NBLOCK are
    frames, whose rows are the axes of the node. Each quarter turn by hand, exact (tolerance 0, measured 0): THXY turns
    x towards y about z; THYZ turns y towards z about the x so turned; THZX turns z towards x about the y so turned.
    (90, 90, 0) tells the two orders apart: x' = Y, then y' = Z and z' = X. One frame per distinct triple, in the order
    of the first node, the nodes written in any order; none for the nodes without angles."""
    angles = {2: (90.0, 0.0, 0.0), 3: (0.0, 90.0, 0.0), 4: (0.0, 0.0, 90.0), 5: (90.0, 90.0, 0.0),
              7: (90.0, 0.0, 0.0), 8: (-270.0, 0.0, 1e-14)}
    nodes = {n: CUBE[n] for n in (7, 8, 3, 2, 1, 5, 4, 6)}                     # not in the order of the numbers
    parts = ["ET,1,185", nblock(nodes, angles=angles), eblock([(1, 1, 1, 1, 0, list(range(1, 9)))]), "D,2,UX,0"]
    deck = read_ansys_cdb(write_cdb(tmp_path, "angles.cdb", *parts), units="mm")
    assert not [u for u in deck.unsupported if u.card == "NBLOCK"] and deck.check() == []
    X, Y, Z = np.eye(3)
    expected = {"ROTATED_1": ([2, 7], (Y, -X, Z)), "ROTATED_2": ([3], (X, Z, -Y)), "ROTATED_3": ([4], (-Z, Y, X)),
                "ROTATED_4": ([5], (Y, Z, X)), "ROTATED_5": ([8], (Y, -X, Z))}
    assert list(deck.frames) == list(expected) == list(deck.node_frames)
    for name, (ids, axes) in expected.items():
        assert deck.node_frames[name].tolist() == ids, name
        assert np.array_equal(deck.frames[name]["axes"], np.array(axes)), name
        assert deck.frames[name]["origin"] == (0.0, 0.0, 0.0)
    assert np.array_equal(xyz(deck, [2, 8]), [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])      # the coordinates stay global
    assert "along their own axes" in card(deck, "D").reason
    plain = read_ansys_cdb(write_cdb(tmp_path, "plain.cdb", "ET,1,185", nblock(CUBE), parts[2], "D,2,UX,0"), units="mm")
    assert plain.frames == {} == plain.node_frames and "own axes" not in card(plain, "D").reason


@pytest.mark.parametrize("angles", [(30.0, 40.0, 50.0), (-12.5, 71.0, -133.25), (200.0, -95.0, 359.0)])
def test_nblock_oblique_angles_are_three_turns_about_the_axes_of_the_node(tmp_path, angles):
    """The axes of three oblique angles against each turn made about the current axis of the node, one after the other
    (Rodrigues by scipy): z, then the x' it gives, then the y'' of both. Tolerance 1e-14, measured 4.4e-16; the same
    turns about the axes of the space are 0.67 away at least. The axes are orthonormal (tolerance 1e-15, measured
    2.2e-16) and right-handed."""
    parts = ["ET,1,185", nblock(CUBE, angles={6: angles}), eblock([(1, 1, 1, 1, 0, list(range(1, 9)))])]
    deck = read_ansys_cdb(write_cdb(tmp_path, "oblique.cdb", *parts), units="mm")
    axes = np.eye(3)
    for k, angle in zip((2, 0, 1), angles):                             # z by THXY, x by THYZ, y by THZX
        axes = Rotation.from_rotvec(np.deg2rad(angle) * axes[k]).apply(axes)
    read = deck.frames["ROTATED_1"]["axes"]
    assert deck.node_frames["ROTATED_1"].tolist() == [6]
    assert np.abs(read - axes).max() < 1e-14
    assert np.abs(read @ read.T - np.eye(3)).max() < 1e-15 and np.linalg.det(read) > 0.0
    fixed = Rotation.from_euler("zxy", angles, degrees=True).as_matrix().T
    assert np.abs(read - fixed).max() > 0.6


@pytest.mark.slow
def test_the_pin_disc_deck_has_no_rotated_node():
    """The real deck ``pin_disc/frein.cdb`` (HYTWIN_USECASES; skipped without it) has no rotated node: no frame."""
    root = os.environ.get("HYTWIN_USECASES")
    path = Path(root or "") / "pin_disc" / "frein.cdb"
    if root is None or not path.is_file():
        pytest.skip(f"real data absent: set HYTWIN_USECASES to the folder holding pin_disc/{path.name}")
    deck = read_ansys_cdb(path, units="m")
    assert deck.frames == {} == deck.node_frames


def etblock(types):
    """ETBLOCK lines as CDWRITE writes them since Ansys 2020 R1: ``types`` = {type: (element number,
    {k: KEYOPT(k)})}, then the closing -1."""
    lines = [f"ETBLOCK,{len(types):9d},{max(types):9d}", "(2i9,19a9)"]       # NUMTYPES, MAXTYPE
    for itype, (number, keyopts) in types.items():
        lines.append(f"{itype:9d}{number:9d}" + "".join(f"{keyopts.get(k, 0):9d}" for k in range(1, 20)))
    lines.append("       -1")
    return lines


def test_etblock_declares_the_element_types(tmp_path):
    """A1: the element types of an ETBLOCK are read as ET lines are, with their KEYOPT (KEYOPT(2) = 3 of
    a COMBIN14 -> components (3, 3)); neither ETBLOCK nor the end-of-block marker N,UNBL,LOC of Ansys 2023 is reported;
    a format line that cannot be read raises ValueError at file:line."""
    nodes = [line.replace("N,R5.3,LOC", "N,UNBL,LOC") for line in nblock(CUBE)]
    elements = eblock([(1, 2, 1, 1, 0, list(range(1, 9))), (2, 7, 1, 2, 0, [1, 2])])
    path = write_cdb(tmp_path, "cdwrite.cdb", etblock({2: (185, {}), 7: (14, {2: 3})}), nodes, elements)
    deck = read_ansys_cdb(path, units="mm")
    assert {b.source_type: b.type for b in deck.elements} == {"SOLID185": "hex8", "COMBIN14": "spring"}
    (spring,) = [b for b in deck.elements if b.type == "spring"]
    assert spring.data["components"].tolist() == [[3, 3]]
    assert [u.card for u in deck.unsupported] == ["COMBIN14"]        # its real constants, as with ET lines
    assert deck.check() == []
    bad = write_cdb(tmp_path, "bad_format.cdb", ["ETBLOCK,        1,        3", "(2f9.3)", "        2      185",
                                                  "       -1"], nodes, elements[:2] + ["        -1"])
    with pytest.raises(ValueError, match=f"ETBLOCK.*{line_of(bad, '(2f9.3)')}"):
        read_ansys_cdb(bad, units="mm")



def test_etblock_comments_count_and_first_declaration(tmp_path):
    """Review: a comment or a blank line inside an ETBLOCK is skipped; a block whose rows differ from the
    count of its header is refused at file:line; a type declared by an ET line keeps that declaration and
    its KEYOPT (an ETBLOCK row of the same type changes nothing)."""
    nodes = nblock(CUBE)
    elements = eblock([(1, 2, 1, 1, 0, list(range(1, 9))), (2, 7, 1, 2, 0, [1, 2])])
    block = etblock({2: (185, {}), 7: (14, {2: 1})})
    commented = block[:3] + ["! a comment", ""] + block[3:]
    deck = read_ansys_cdb(write_cdb(tmp_path, "commented.cdb", commented, nodes, elements), units="mm")
    assert {b.source_type for b in deck.elements} == {"SOLID185", "COMBIN14"}
    first = read_ansys_cdb(write_cdb(tmp_path, "first.cdb", "ET,7,14,,3", block, nodes, elements), units="mm")
    (spring,) = [b for b in first.elements if b.type == "spring"]
    assert spring.data["components"].tolist() == [[3, 3]]
    short = ["ETBLOCK,        3,        7"] + block[1:]
    path = write_cdb(tmp_path, "short.cdb", short, nodes, elements)
    with pytest.raises(ValueError,
                       match=f"ETBLOCK announces 3 element types, 2 rows read \\({line_of(path, 'ETBLOCK')}\\)"):
        read_ansys_cdb(path, units="mm")
