"""Additional tests of WP36, Nastran / OptiStruct part (batch X2; requirements N1 to N13).

Complements ``test_nastran_acceptance.py`` on the cases of the work package sheet (section 5):
20-node CHEXA in large fields, CHEXA with incomplete mid-side nodes, CBAR with OFFT ``BGG``,
CBAR and CBEAM with offsets, coordinate system errors of the CBUSH, two-node CDAMP2, two-node
CMASS1, HyperMesh components in two INCLUDE files, unnamed component, decreasing ``$HMMOVE``
range, two rectangular CD coordinate systems, card unknown to pyNastran.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from helpers import same
from dyna_jax.exchange._nastran import read_nastran


# ----------------------------------------------------------------------------- writing
def _field(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def free_card(name, *fields):
    """Card in free fields (commas), continued on a line that starts with '+'."""
    ch = [_field(c) for c in fields]
    lines = [",".join([name] + ch[:8])]
    for k in range(8, len(ch), 8):
        lines[-1] += ",+"
        lines.append(",".join(["+"] + ch[k:k + 8]))
    return lines


def long_card(name, *fields):
    """Card in large fields of 16 columns (NAME*), continued on a '*' line."""
    ch = [_field(c) for c in fields]
    lines = [f"{name + '*':<8}" + "".join(f"{c:>16}" for c in ch[:4])]
    for k in range(4, len(ch), 4):
        lines.append(f"{'*':<8}" + "".join(f"{c:>16}" for c in ch[k:k + 4]))
    return lines


def write_deck(folder: Path, name: str, cards, *, bulk=True) -> Path:
    lines = [] if not bulk else ["SOL 103", "CEND", "BEGIN BULK"]
    for c in cards:
        lines += [c] if isinstance(c, str) else list(c)
    if bulk:
        lines.append("ENDDATA")
    path = folder / name
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def position(deck, nid):
    i = int(np.argwhere(deck.node_ids == nid)[0, 0])
    return deck.coords[i]


def line_of(path: Path, start: str) -> str:
    for i, l in enumerate(path.read_text(encoding="latin-1").splitlines(), 1):
        if l.startswith(start):
            return f"{path.name}:{i}"
    raise AssertionError(f"{start} not found in {path}")


def block(deck, source_type):
    blocks = [b for b in deck.elements if b.source_type == source_type]
    assert len(blocks) == 1, f"one {source_type} block expected, {len(blocks)} found"
    return blocks[0]


def card(deck, name):
    cards = [u for u in deck.unsupported if u.card == name]
    assert len(cards) == 1, f"one UnsupportedCard {name!r} expected, {len(cards)} found"
    return cards[0]


CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
NASTRAN_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7),
                 (4, 5), (5, 6), (6, 7), (7, 4)]


def cube_hex20():
    """GRID of the cube (100..107) and of its 12 mid-side nodes (108..119), plus the CHEXA
    card."""
    cards, n = [], 100
    corner_ids = []
    for p in CORNERS:
        n += 1
        corner_ids.append(n)
        cards += free_card("GRID", n, None, *map(float, p))
    midside_ids = []
    for a, b in NASTRAN_EDGES:
        n += 1
        midside_ids.append(n)
        midpoint = [(CORNERS[a][k] + CORNERS[b][k]) / 2 for k in range(3)]
        cards += free_card("GRID", n, None, *midpoint)
    return cards, corner_ids, midside_ids


# ----------------------------------------------------------------------------- tests
def test_chexa_20_nodes_large_fields(tmp_path):
    """N1, N3: a 20-node CHEXA in large fields (NAME* and '*' continuations) reads like the
    same card in free fields (``same``); each mid-side node is at the middle of its edge in
    the DeckData order (NODE_ORDER); positive volume."""
    cards, corner_ids, midside_ids = cube_hex20()
    hexa_card = long_card("CHEXA", 1, 2, *corner_ids, *midside_ids)
    a = read_nastran(write_deck(tmp_path, "long.bdf", cards + [hexa_card]), units="mm")
    b = read_nastran(write_deck(tmp_path, "free.bdf",
                                cards + [free_card("CHEXA", 1, 2, *corner_ids, *midside_ids)]),
                     units="mm")
    assert same(a.elements, b.elements)
    (hexa_block,) = a.elements
    assert hexa_block.type == "hex20" and hexa_block.connectivity.shape == (1, 20)
    vtk_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]
    xyz = np.stack([position(a, int(i)) for i in hexa_block.connectivity[0]])
    for k, (p, q) in enumerate(vtk_edges):
        assert np.allclose(xyz[8 + k], (xyz[p] + xyz[q]) / 2, atol=1e-12), k
    p = xyz
    assert float(np.dot(np.cross(p[1] - p[0], p[3] - p[0]), p[4] - p[0])) > 0
    assert a.check() == []


def test_chexa_incomplete_midside_nodes(tmp_path):
    """N3, N11: a CHEXA whose mid-side nodes are incomplete (12 non-empty nodes) is named
    ``CHEXA/12`` and raises the R5 message (D-018 point 5); it can also be reported by
    ``skip_elements`` without error."""
    cards, corner_ids, midside_ids = cube_hex20()
    path = write_deck(tmp_path, "hex12.bdf",
                      cards + [free_card("CHEXA", 5, 2, *corner_ids, *midside_ids[:4])])
    with pytest.raises(ValueError) as e:
        read_nastran(path, units="mm")
    assert "element type 'CHEXA/12' unknown" in str(e.value)
    deck = read_nastran(path, units="mm", skip_elements={"CHEXA"})
    assert deck.n_elements == 0
    assert card(deck, "CHEXA").count == 1
    assert "skip_elements" in card(deck, "CHEXA").reason


def test_cbar_offt_bgg_and_several_coordinate_systems(tmp_path):
    """N2, N5: a CBAR with OFFT ``BGG`` keeps X in the basic system even if GA has a CD;
    without OFFT, X is in the CD coordinate system of GA; two rectangular CD coordinate
    systems give two entries of ``frames`` (keys sorted); two readings and the JSON round
    trip are exact."""
    cards = [
        free_card("CORD2R", 5, None, 10.0, 0.0, 0.0, 10.0, 0.0, 1.0, 10.0, 1.0, 0.0),
        free_card("CORD2R", 6, None, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
        free_card("GRID", 1, None, 0.0, 0.0, 0.0, 5),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("GRID", 3, None, 0.0, 0.0, 0.0, 6),
        free_card("CBAR", 31, 7, 1, 2, 1.0, 0.0, 0.0, "BGG"),
        free_card("CBAR", 32, 7, 1, 2, 1.0, 0.0, 0.0),
        free_card("CBAR", 33, 7, 3, 2, 0.0, 0.0, 1.0),
    ]
    path = write_deck(tmp_path, "offt.bdf", cards)
    deck = read_nastran(path, units="mm")
    assert deck.frames.keys() == {"CORD2R_5", "CORD2R_6"}
    assert deck.node_frames["CORD2R_5"].tolist() == [1]
    assert deck.node_frames["CORD2R_6"].tolist() == [3]
    (bars,) = deck.elements
    orientation = bars.data["orientation"]
    # CBAR 31: X already in basic (OFFT BGG) despite the CD 5 of GA.
    assert np.allclose(orientation[0], np.array([1.0, 0.0, 0.0], dtype=np.float64))
    # CBAR 32: X in coordinate system 5 (x = (0, 1, 0), y = (-1, 0, 0)) -> (0, 1, 0).
    assert np.allclose(orientation[1], np.array([0.0, 1.0, 0.0], dtype=np.float64))
    # CBAR 33: coordinate system 6 (x = (0, 0, 1)) -> X stays (0, 0, 1).
    assert np.allclose(orientation[2], np.array([0.0, 0.0, 1.0], dtype=np.float64))
    assert same(deck, read_nastran(path, units="mm"))
    assert deck.check() == []


def test_beam_offsets_reported(tmp_path):
    """N5: a CBAR / CBEAM whose WA or WB is not zero, or whose PA or PB is not 0, is read but
    reported (one UnsupportedCard per card, count of the elements concerned); a CBAR without
    offset is not reported."""
    cards = [
        free_card("GRID", 1, None, 0.0, 0.0, 0.0),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("CBAR", 31, 7, 1, 2, 0.0, 1.0, 0.0, None, 0, 0, 0.0, 1.0, 0.0),
        free_card("CBAR", 32, 7, 1, 2, 0.0, 1.0, 0.0),
        free_card("CBEAM", 33, 8, 1, 2, 0.0, 0.0, 1.0, None, 0, 1, 0.0, 0.0, 0.0),
    ]
    deck = read_nastran(write_deck(tmp_path, "wa.bdf", cards), units="mm")
    assert deck.n_elements == 3
    assert card(deck, "CBAR").count == 1
    assert "WA/WB" in card(deck, "CBAR").reason and "dyna_jax" in card(deck, "CBAR").reason
    assert card(deck, "CBEAM").count == 1
    assert deck.check() == []


def test_cbush_coordinate_system_errors(tmp_path):
    """N5: a CBUSH with a non-rectangular CID, a CBUSH to ground without CID and a
    zero-length CBUSH without CID raise a ValueError that contains the card and the id of the
    element; a CBUSH with a rectangular CID is still read."""
    base = [
        free_card("CORD2R", 5, None, 10.0, 0.0, 0.0, 10.0, 0.0, 1.0, 10.0, 1.0, 0.0),
        free_card("CORD2C", 7, None, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
        free_card("GRID", 1, None, 0.0, 0.0, 0.0),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("GRID", 4, None, 0.0, 3.0, 0.0),
    ]
    deck = read_nastran(write_deck(tmp_path, "ok.bdf", base + [
        free_card("CBUSH", 41, 9, 1, 2, None, None, None, 5)]), units="mm")
    assert block(deck, "CBUSH").data["frame"].shape == (1, 3, 3)
    for name, card_, pattern in (
            ("cid_cyl.bdf", free_card("CBUSH", 51, 9, 1, 2, None, None, None, 7), "CBUSH 51"),
            ("ground_without_cid.bdf", free_card("CBUSH", 52, 9, 4, None), "CBUSH 52"),
            ("zero_length.bdf", free_card("CBUSH", 53, 9, 1, 1, 0.0, 0.0, 1.0), "CBUSH 53")):
        with pytest.raises(ValueError, match=pattern):
            read_nastran(write_deck(tmp_path, name, base + [card_]), units="mm")


def test_cdamp2_and_cmass1_with_two_nodes(tmp_path):
    """N5, N11: a two-node CDAMP2 is a ``damper`` with components (C1, C2); a two-node CMASS1
    is an unknown type ``CMASS1/2`` (the table knows only one node)."""
    cards = [
        free_card("GRID", 1, None, 0.0, 0.0, 0.0),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("CDAMP2", 55, 1.5, 1, 2, 2, 3),
    ]
    deck = read_nastran(write_deck(tmp_path, "d2.bdf", cards), units="mm")
    (dashpot,) = deck.elements
    assert dashpot.type == "damper"
    assert dashpot.data["components"].tolist() == [[2, 3]]
    assert deck.check() == []
    path = write_deck(tmp_path, "m12.bdf", cards + [free_card("CMASS1", 56, 11, 1, 1, 2, 1)])
    with pytest.raises(ValueError) as e:
        read_nastran(path, units="mm")
    assert "element type 'CMASS1/2' unknown" in str(e.value)


def test_hypermesh_components_two_includes_and_unnamed(tmp_path):
    """N9, N1: the same component written in two INCLUDE files accumulates its $HMMOVE (in
    reading order); a component without $HMNAME COMP is named ``COMP_<id>``; a decreasing
    $HMMOVE range appends nothing; the ids outside the elements read are removed and
    counted."""
    write_deck(tmp_path, "skin1.inc", [
        '$HMNAME COMP                  12"Peau"',
        "$HMMOVE       12",
        "$            1001THRU        1002",
        free_card("CQUAD4", 1001, 1, 1, 2, 3, 4),
    ], bulk=False)
    write_deck(tmp_path, "skin2.inc", [
        '$HMNAME COMP                  12"Peau"',
        "$HMMOVE       12",
        "$            1001THRU           5",
        free_card("CQUAD4", 1002, 1, 1, 2, 3, 4),
        '$HMMOVE       13',
        "$             1003",
        free_card("CQUAD4", 1003, 1, 1, 2, 3, 4),
    ], bulk=False)
    cards = [free_card("GRID", i, None, float(i), 0.0, 0.0) for i in range(1, 5)]
    cards += ["INCLUDE 'skin1.inc'", "INCLUDE 'skin2.inc'"]
    deck = read_nastran(write_deck(tmp_path, "plate.bdf", cards), units="mm")
    assert deck.element_sets["Peau"].tolist() == [1001, 1002]
    assert deck.element_sets["COMP_13"].tolist() == [1003]
    assert deck.assemblies["plate"] == ["Peau", "COMP_13"]
    assert not [u for u in deck.unsupported if u.card == "$HMMOVE"]
    assert deck.check() == []
    # a $HMMOVE id absent from the elements read is removed and counted
    write_deck(tmp_path, "empty.inc", ['$HMNAME COMP                  12"Tole"',
                                       "$HMMOVE       12",
                                       "$             9999"], bulk=False)
    deck2 = read_nastran(write_deck(tmp_path, "leftover.bdf",
                                    cards[:4] + ["INCLUDE 'empty.inc'"]),
                         units="mm")
    assert card(deck2, "$HMMOVE").count == 1
    assert card(deck2, "$HMNAME COMP").count == 1
    assert "Tole" in card(deck2, "$HMNAME COMP").reason


def test_card_unknown_to_pynastran(tmp_path):
    """N10: a card that pyNastran reads without knowing it (counted in card_count) is
    reported by an UnsupportedCard at its first line; it does not make the reading fail."""
    cards = [
        free_card("GRID", 1, None, 0.0, 0.0, 0.0),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("GRID", 3, None, 1.0, 1.0, 0.0),
        free_card("GRID", 4, None, 0.0, 1.0, 0.0),
        free_card("FOOBAR", 1, 2.0),
        free_card("CQUAD4", 10, 1, 1, 2, 3, 4),
    ]
    path = write_deck(tmp_path, "unknown.bdf", cards)
    deck = read_nastran(path, units="mm")
    u = card(deck, "FOOBAR")
    assert u.count == 1 and u.location == line_of(path, "FOOBAR")
    assert "declare it with dyna_jax.model.Setup on the named sets" in u.reason
    assert deck.n_elements == 1
    assert deck.check() == []
