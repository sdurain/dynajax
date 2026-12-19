"""Acceptance tests of WP36, Nastran / OptiStruct part (mesh reader, D-018).

Each test quotes the requirement of the work package sheet (FICHE_WP36.md, section 6) it
checks: N1 to N13 (Nastran), C1 (shared options). All the decks are written by hand in
``tmp_path``; the coordinates and the ids are chosen so that the result can be computed by
hand.

Do not modify this file (protected): add new tests to ``test_nastran_additions.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData
from helpers import same
from dyna_jax.exchange._nastran import (NASTRAN_ELEMENTS, NODE_ORDER, VALUE_CARDS,
                                        hypermesh_components, read_nastran)

# ----------------------------------------------------------------------------- writing
#: Template of the unknown element message (D-018 point 5), the same for every reader.
R5_PATTERN = re.compile(
    r"^(?P<fmt>[^:]+): element type '(?P<key>[^']+)' unknown to dyna_jax \((?P<n>\d+) "
    r"element\(s\), first occurrence (?P<where>[^)]+)\); types read: (?P<read>.*); what to do: "
    r"convert it in the mesher \(example: C3D27 -> C3D20\), or element_map=\{'(?P=key)': "
    r"'<neutral type>'\} if its geometry is that of a neutral type \((?P<neutral>[^)]*)\), or "
    r"skip_elements=\{'(?P=key)'\} to skip it \(reported\)$")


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


def fixed_card(name, *fields):
    """Card in small fixed fields of 8 columns, continued on a line whose first field is
    empty."""
    ch = [_field(c) for c in fields]
    lines = [f"{name:<8}" + "".join(f"{c:>8}" for c in ch[:8])]
    for k in range(8, len(ch), 8):
        lines.append(" " * 8 + "".join(f"{c:>8}" for c in ch[k:k + 8]))
    return lines


def long_card(name, *fields):
    """Card in large fields of 16 columns (NAME*), continued on a '*' line."""
    ch = [_field(c) for c in fields]
    lines = [f"{name + '*':<8}" + "".join(f"{c:>16}" for c in ch[:4])]
    for k in range(4, len(ch), 4):
        lines.append(f"{'*':<8}" + "".join(f"{c:>16}" for c in ch[k:k + 4]))
    return lines


def write_deck(folder: Path, name: str, cards, *, bulk=True,
               header=("SOL 103", "CEND")) -> Path:
    """Write a deck (Executive and Case Control, BEGIN BULK, cards, ENDDATA) or, with
    ``bulk=False``, a file of cards only (without BEGIN BULK, like an INCLUDE)."""
    lines = []
    if bulk:
        lines += list(header) + ["BEGIN BULK"]
    for c in cards:
        lines += [c] if isinstance(c, str) else list(c)
    if bulk:
        lines.append("ENDDATA")
    path = folder / name
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def line_of(path: Path, start: str) -> str:
    """``name:line`` of the first line of the file that starts with ``start``."""
    for i, l in enumerate(path.read_text(encoding="latin-1").splitlines(), 1):
        if l.startswith(start):
            return f"{path.name}:{i}"
    raise AssertionError(f"{start} not found in {path}")


def cube(first=1):
    """GRID of a unit cube (corner order of Nastran and VTK), ids first..first+7."""
    xyz = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    return [free_card("GRID", first + i, None, *map(float, p)) for i, p in enumerate(xyz)]


def block(deck: DeckData, source_type: str):
    blocks = [b for b in deck.elements if b.source_type == source_type]
    assert len(blocks) == 1, f"one {source_type} block expected, {len(blocks)} found"
    return blocks[0]


def card(deck: DeckData, name: str):
    cards = [u for u in deck.unsupported if u.card == name]
    assert len(cards) == 1, f"one UnsupportedCard {name!r} expected, {len(cards)} found"
    return cards[0]


def position(deck: DeckData, nid: int) -> np.ndarray:
    i = int(np.argwhere(deck.node_ids == nid)[0, 0])
    return deck.coords[i]


def corner_volume(deck: DeckData, b, k: int) -> float:
    """Triple product at the first corner of element k of the block, positive in the DeckData
    convention (hexahedron, pyramid: base 0-1-2-3 facing up; wedge, tetrahedron: triangle
    0-1-2 whose normal points towards the other nodes)."""
    p = np.stack([position(deck, int(i)) for i in b.connectivity[k]])
    j, m = (3, 4) if b.type in ("hex8", "hex20", "pyramid5") else (2, 3)
    return float(np.dot(np.cross(p[1] - p[0], p[j] - p[0]), p[m] - p[0]))


# ----------------------------------------------------------------------------- tests
def test_nodes_and_coordinate_systems(tmp_path):
    """N2: coordinates in the basic system (rectangular and cylindrical CP converted), a
    rectangular output coordinate system CD in frames (name CORD2R_5, origin, axes as rows)
    and node_frames, a cylindrical CD reported in a GRID UnsupportedCard that names the
    coordinate system; a coordinate system defined in another one (nonzero RID) converted
    along the chain. Values computed by hand (CORD2R 5: origin (10, 0, 0), axes
    x = (0, 1, 0), y = (-1, 0, 0), z = (0, 0, 1); CORD2R 6 defined in 5: origin (10, 0, 1),
    same axes)."""
    path = write_deck(tmp_path, "frames.bdf", [
        free_card("CORD2R", 5, None, 10.0, 0.0, 0.0, 10.0, 0.0, 1.0, 10.0, 1.0, 0.0),
        free_card("CORD2C", 7, None, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
        free_card("GRID", 1, None, 0.0, 0.0, 0.0),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("GRID", 3, 5, 1.0, 2.0, 3.0, 5),
        free_card("GRID", 4, 7, 2.0, 90.0, 1.0, 7),
        free_card("GRID", 6, None, 0.0, 0.0, 4.0, 5),
        free_card("CORD2R", 6, 5, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0),
        free_card("GRID", 7, 6, 1.0, 2.0, 3.0),
        free_card("CBAR", 100, 1, 1, 2, 0.0, 0.0, 1.0),
    ])
    deck = read_nastran(path, units="mm")
    assert deck.node_ids.dtype == np.int64 and deck.node_ids.tolist() == [1, 2, 3, 4, 6, 7]
    assert deck.coords.dtype == np.float64
    assert np.allclose(position(deck, 3), np.array([8.0, 1.0, 3.0], dtype=np.float64),
                          atol=1e-12)
    assert np.allclose(position(deck, 4), np.array([0.0, 2.0, 1.0], dtype=np.float64),
                          atol=1e-12)
    assert np.allclose(position(deck, 7), np.array([8.0, 1.0, 4.0], dtype=np.float64),
                          atol=1e-12)
    assert list(deck.frames) == ["CORD2R_5"]
    f = deck.frames["CORD2R_5"]
    assert tuple(f["origin"]) == (10.0, 0.0, 0.0)
    assert np.allclose(f["axes"], np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
                                                   [0.0, 0.0, 1.0]], dtype=np.float64),
                          atol=1e-12)
    assert deck.node_frames["CORD2R_5"].tolist() == [3, 6]
    u = card(deck, "GRID")
    assert u.count == 1 and "CORD2C_7" in u.reason
    assert deck.check() == []


def test_solids_and_shells_vtk_order(tmp_path):
    """N3: neutral types by NASTRAN_ELEMENTS; mid-side nodes of the quadratic elements in the
    DeckData order (VTK, NODE_ORDER for hex20 and wedge15): each mid-side node is at the
    middle of its edge (geometric truth, independent of the implementation); ZOFFS of the
    shells in data['offset'] (0.0 if empty); card order kept for the linear elements:
    positive volume in the DeckData convention (hex8, wedge6, tet4, pyramid5)."""
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1),
               (0, 1, 1)]
    nastran_hexa_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7),
                          (4, 5), (5, 6), (6, 7), (7, 4)]
    grids, n = [], 100
    corner_ids = []
    for p in corners:
        n += 1
        corner_ids.append(n)
        grids.append(free_card("GRID", n, None, *map(float, p)))
    midside_ids = []
    for a, b in nastran_hexa_edges:
        n += 1
        midside_ids.append(n)
        m = [(corners[a][k] + corners[b][k]) / 2 for k in range(3)]
        grids.append(free_card("GRID", n, None, *m))
    hexa20 = free_card("CHEXA", 1, 2, *corner_ids, *midside_ids)
    # 15-node wedge on corners 1 2 4 / 5 6 8 of the cube (bottom triangle towards the top)
    c6 = [corner_ids[i] for i in (0, 1, 3, 4, 5, 7)]
    pts6 = [corners[i] for i in (0, 1, 3, 4, 5, 7)]
    nastran_penta_edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5),
                           (5, 3)]
    m15 = []
    for a, b in nastran_penta_edges:
        n += 1
        m15.append(n)
        grids.append(free_card("GRID", n, None,
                               *[(pts6[a][k] + pts6[b][k]) / 2 for k in range(3)]))
    penta15 = free_card("CPENTA", 2, 2, *c6, *m15)
    # 10-node tetrahedron (corners 1 2 4 5 of the cube)
    c4 = [corner_ids[i] for i in (0, 1, 3, 4)]
    pts4 = [corners[i] for i in (0, 1, 3, 4)]
    m10 = []
    for a, b in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]:
        n += 1
        m10.append(n)
        grids.append(free_card("GRID", n, None,
                               *[(pts4[a][k] + pts4[b][k]) / 2 for k in range(3)]))
    tetra10 = free_card("CTETRA", 3, 2, *c4, *m10)
    cards = grids + [hexa20, penta15, tetra10,
                     free_card("CHEXA", 4, 2, *corner_ids),
                     free_card("CPENTA", 5, 2, *c6),
                     free_card("CTETRA", 6, 2, *c4),
                     free_card("CPYRAM", 7, 2, *corner_ids[:5]),
                     free_card("CQUAD4", 8, 1, *corner_ids[:4], None, 0.5),
                     free_card("CTRIA3", 9, 1, *corner_ids[:3]),
                     free_card("CQUAD8", 10, 1, *corner_ids[:4], *midside_ids[:4]),
                     # CTRIA6: only its type is checked (its mid-side nodes are not at the middle)
                     free_card("CTRIA6", 11, 1, *corner_ids[:3], *midside_ids[:3])]
    deck = read_nastran(write_deck(tmp_path, "solids.bdf", cards), units="m")
    types = {b.source_type + "/" + str(b.connectivity.shape[1]): b.type for b in deck.elements}
    assert types == {"CHEXA/20": "hex20", "CPENTA/15": "wedge15", "CTETRA/10": "tet10",
                     "CHEXA/8": "hex8", "CPENTA/6": "wedge6", "CTETRA/4": "tet4",
                     "CPYRAM/5": "pyramid5", "CQUAD4/4": "quad4", "CTRIA3/3": "tri3",
                     "CQUAD8/8": "quad8", "CTRIA6/6": "tri6"}

    def midside_nodes_correct(b, edges, k0):
        xyz = np.stack([position(deck, int(i)) for i in b.connectivity[0]])
        for k, (a, c) in enumerate(edges):
            assert np.allclose(xyz[k0 + k], (xyz[a] + xyz[c]) / 2, atol=1e-12), (b.type, k)

    vtk_hexa = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7)]
    vtk_wedge = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
    vtk_tetra = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    blocks = {b.type: b for b in deck.elements}
    midside_nodes_correct(blocks["hex20"], vtk_hexa, 8)
    midside_nodes_correct(blocks["wedge15"], vtk_wedge, 6)
    midside_nodes_correct(blocks["tet10"], vtk_tetra, 4)
    assert blocks["hex8"].connectivity.tolist() == [corner_ids]
    assert blocks["wedge6"].connectivity.tolist() == [c6]
    assert blocks["quad4"].data["offset"].tolist() == [0.5]
    assert blocks["tri3"].data["offset"].tolist() == [0.0]
    assert blocks["quad4"].data["offset"].dtype == np.float64
    assert NODE_ORDER["hex20"][12:16] == (16, 17, 18, 19)
    for t in ("hex8", "wedge6", "tet4", "pyramid5"):
        assert corner_volume(deck, blocks[t], 0) > 0, t


def test_blocks_and_property_groups(tmp_path):
    """N4: one block per (neutral type, card, property group), in increasing id order;
    increasing ids within a block; property = PID_<pid>; element_sets[PID_<pid>] = all the
    elements of this PID; check() empty."""
    cards = cube() + [
        free_card("CQUAD4", 30, 2, 1, 2, 3, 4),
        free_card("CQUAD4", 10, 1, 1, 2, 3, 4),
        free_card("CTRIA3", 20, 1, 5, 6, 7),
        free_card("CQUAD4", 11, 1, 5, 6, 7, 8),
        free_card("CHEXA", 40, 1, 1, 2, 3, 4, 5, 6, 7, 8),
    ]
    deck = read_nastran(write_deck(tmp_path, "pid.bdf", cards), units="mm")
    seen = [(b.type, b.source_type, b.property, b.ids.tolist()) for b in deck.elements]
    assert seen == [("quad4", "CQUAD4", "PID_1", [10, 11]), ("tri3", "CTRIA3", "PID_1", [20]),
                    ("quad4", "CQUAD4", "PID_2", [30]), ("hex8", "CHEXA", "PID_1", [40])]
    assert deck.element_sets["PID_1"].tolist() == [10, 11, 20, 40]
    assert deck.element_sets["PID_2"].tolist() == [30]
    assert all(b.ids.dtype == np.int64 and b.connectivity.dtype == np.int64
               for b in deck.elements)
    assert deck.check() == []
    # provided tables: neutral types of ELEMENT_TYPES with the right number of nodes;
    # permutations
    for card_, table in NASTRAN_ELEMENTS.items():
        for n, t in table.items():
            assert t in ELEMENT_TYPES and ELEMENT_TYPES[t] == n, (card_, n, t)
    for t, perm in NODE_ORDER.items():
        assert sorted(perm) == list(range(ELEMENT_TYPES[t]))


def test_beams_and_bushes(tmp_path):
    """N5: orientation of the CBAR and CBEAM in the basic system (X in basic, X in the CD
    coordinate system of GA, G0); coordinate system of the CBUSH (rectangular CID, CID 0,
    vector X with distinct GA and GB: x = GA->GB, y = v orthogonalized, z = x ^ y); CBUSH to
    ground (GB empty) -> bush1 block; a coordinate system error (X of a CBAR in a cylindrical
    CD, CBUSH whose v is parallel to GA->GB) is a ValueError whose message contains the card
    and the id of the element."""
    cards = [
        free_card("CORD2R", 5, None, 10.0, 0.0, 0.0, 10.0, 0.0, 1.0, 10.0, 1.0, 0.0),
        free_card("GRID", 1, None, 0.0, 0.0, 0.0),
        free_card("GRID", 2, None, 1.0, 0.0, 0.0),
        free_card("GRID", 3, None, 0.0, 0.0, 2.0, 5),
        free_card("GRID", 4, None, 0.0, 3.0, 0.0),
        free_card("CBAR", 31, 7, 1, 2, 0.0, 1.0, 0.0),
        free_card("CBAR", 32, 7, 1, 2, 4),
        free_card("CBAR", 33, 7, 3, 2, 1.0, 0.0, 0.0),
        free_card("CBEAM", 34, 8, 1, 2, 0.0, 0.0, 1.0),
        free_card("CBUSH", 41, 9, 1, 2, None, None, None, 5),
        free_card("CBUSH", 42, 9, 1, 2, 0.0, 0.0, 1.0),
        free_card("CBUSH", 43, 9, 2, 1, None, None, None, 0),
        free_card("CBUSH", 44, 9, 4, None, None, None, None, 5),
    ]
    deck = read_nastran(write_deck(tmp_path, "bars.bdf", cards), units="mm")
    bars = block(deck, "CBAR")
    assert bars.type == "bar2" and bars.ids.tolist() == [31, 32, 33]
    expected = np.array([[0.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    assert bars.data["orientation"].shape == (3, 3)
    assert np.allclose(bars.data["orientation"], expected, atol=1e-12)
    beam = block(deck, "CBEAM")
    assert beam.type == "beam2"
    assert np.allclose(beam.data["orientation"], np.array([[0.0, 0.0, 1.0]],
                                                                 dtype=np.float64))
    bush = [b for b in deck.elements if b.type == "bush"][0]
    assert bush.ids.tolist() == [41, 42, 43]
    r5 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r42 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    assert bush.data["frame"].shape == (3, 3, 3)
    assert np.allclose(bush.data["frame"][0], r5, atol=1e-12)
    assert np.allclose(bush.data["frame"][1], r42, atol=1e-12)
    assert np.allclose(bush.data["frame"][2], np.eye(3, dtype=np.float64), atol=1e-12)
    ground = [b for b in deck.elements if b.type == "bush1"][0]
    assert ground.ids.tolist() == [44] and ground.connectivity.tolist() == [[4]]
    assert np.allclose(ground.data["frame"][0], r5, atol=1e-12)
    assert deck.element_sets["PID_9"].tolist() == [41, 42, 43, 44]
    assert deck.check() == []
    base = cards[:5]
    cyl = [free_card("CORD2C", 7, None, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
           free_card("GRID", 8, None, 0.0, 5.0, 0.0, 7)]
    for name, faulty, pattern in (
            ("cd_cyl.bdf", cyl + [free_card("CBAR", 35, 7, 8, 2, 1.0, 0.0, 0.0)], "CBAR 35"),
            ("parallel.bdf", free_card("CBUSH", 45, 9, 1, 2, 2.0, 0.0, 0.0), "CBUSH 45")):
        with pytest.raises(ValueError, match=pattern):
            read_nastran(write_deck(tmp_path, name,
                                    base + (faulty if isinstance(faulty[0], list) else [faulty])),
                         units="mm")


def test_springs_dashpots_masses(tmp_path):
    """N5, N6: CELAS1, CDAMP1, CMASS1 (PID property), CELAS2, CMASS2, CONM2 (value carried by
    the card); data['components'] = (C1, C2), 0 for the ground; 1 node -> spring1, damper1,
    mass; a value card has no property group, its elements are in element_sets[<card>] and
    an UnsupportedCard says so (count and name of the set); a scalar element on a SPOINT
    raises ValueError (card, element, SPOINT)."""
    cards = cube() + [
        free_card("CELAS1", 51, 9, 1, 3, 2, 3),
        free_card("CELAS1", 52, 9, 3, 1),
        free_card("CELAS2", 53, 100.0, 4, 1),
        free_card("CELAS2", 54, 200.0, 4, 2, 5, 2),
        free_card("CDAMP1", 55, 10, 6, 6),
        free_card("CMASS1", 56, 11, 7, 3),
        free_card("CMASS2", 57, 1.5, 8, 2),
        free_card("CONM2", 61, 4, None, 2.0),
        free_card("CONM2", 62, 5, None, 3.0, 0.5, 0.0, 0.0),
    ]
    path = write_deck(tmp_path, "springs.bdf", cards)
    deck = read_nastran(path, units="mm")
    seen = {(b.source_type, b.type): (b.ids.tolist(), b.property,
                                      b.data.get("components", np.zeros(0)).tolist())
            for b in deck.elements}
    assert seen[("CELAS1", "spring")] == ([51], "PID_9", [[3, 3]])
    assert seen[("CELAS1", "spring1")] == ([52], "PID_9", [[1, 0]])
    assert seen[("CELAS2", "spring1")] == ([53], None, [[1, 0]])
    assert seen[("CELAS2", "spring")] == ([54], None, [[2, 2]])
    assert seen[("CDAMP1", "damper1")] == ([55], "PID_10", [[6, 0]])
    assert seen[("CMASS1", "mass")] == ([56], "PID_11", [[3, 0]])
    assert seen[("CMASS2", "mass")] == ([57], None, [[2, 0]])
    conm2 = block(deck, "CONM2")
    assert conm2.type == "mass" and conm2.property is None and conm2.data == {}
    assert conm2.connectivity.tolist() == [[4], [5]]
    for name, ids in (("CELAS2", [53, 54]), ("CMASS2", [57]), ("CONM2", [61, 62])):
        assert deck.element_sets[name].tolist() == ids
        u = card(deck, name)
        assert u.count == len(ids) and f"set {name}" in u.reason
        assert u.location == line_of(path, name)
    assert set(VALUE_CARDS) == {"CONM2", "CELAS2", "CMASS2", "CDAMP2"}
    assert deck.check() == []
    spoint = write_deck(tmp_path, "spoint.bdf",
                        cube() + ["SPOINT,100", free_card("CELAS1", 59, 9, 1, 3, 100)])
    with pytest.raises(ValueError) as e:
        read_nastran(spoint, units="mm")
    assert "CELAS1 59" in str(e.value) and "100" in str(e.value) and "SPOINT" in str(e.value)


def test_rbe_and_set1(tmp_path):
    """N7, N8: RBE2 and RBE3 -> node_sets RBE2_<eid>_ind / _dep (nodes sorted, without
    duplicates), one UnsupportedCard per card (DOFs not read); SET1 of nodes -> node_sets
    SET1_<sid> (THRU expanded), SET1 of elements -> element_sets, SET1 that is neither ->
    UnsupportedCard."""
    cards = cube() + [
        free_card("CQUAD4", 1001, 1, 1, 2, 3, 4),
        free_card("CQUAD4", 1002, 1, 5, 6, 7, 8),
        free_card("RBE2", 71, 1, 123456, 3, 2, 2),
        free_card("RBE3", 72, None, 8, 123, 1.0, 123, 5, 6, 7),
        free_card("SET1", 81, 1, "THRU", 4),
        free_card("SET1", 82, 1001, 1002),
        free_card("SET1", 83, 1, 1001),
    ]
    deck = read_nastran(write_deck(tmp_path, "rbe.bdf", cards), units="mm")
    assert deck.node_sets["RBE2_71_ind"].tolist() == [1]
    assert deck.node_sets["RBE2_71_dep"].tolist() == [2, 3]
    assert deck.node_sets["RBE3_72_ind"].tolist() == [5, 6, 7]
    assert deck.node_sets["RBE3_72_dep"].tolist() == [8]
    for name in ("RBE2", "RBE3"):
        u = card(deck, name)
        assert u.count == 1 and "_ind" in u.reason and "_dep" in u.reason
    assert deck.node_sets["SET1_81"].tolist() == [1, 2, 3, 4]
    assert deck.element_sets["SET1_82"].tolist() == [1001, 1002]
    assert "SET1_83" not in deck.node_sets and "SET1_83" not in deck.element_sets
    assert card(deck, "SET1").count == 1
    assert all(b.type in ELEMENT_TYPES for b in deck.elements)
    assert not any(b.source_type.startswith("RBE") for b in deck.elements)
    assert deck.check() == []


def test_hypermesh_components_lines():
    """N9: pure reading of the HyperMesh comments: $HMNAME COMP (name, optional PID after
    the name), $HMMOVE and its continuations ('$' then integers and THRU, tokens stuck
    together '111THRU'), several blocks of the same component concatenated; any other line
    is ignored."""
    lines = [
        '$HMNAME COMP                  12"Peau sup"',
        '$HMNAME COMP                  13"Raidisseur"       4 "prop4" 4',
        "$HMMOVE       12",
        "$            111THRU         113    1001",
        "$             120",
        "GRID,1,,0.,0.,0.",
        "$HMMOVE       12",
        "$             130",
        "$HWCOLOR COMP 12 5",
        "$HMMOVE       14",
        "$                5THRU           3",
    ]
    info = hypermesh_components(lines)
    assert info.names == {12: "Peau sup", 13: "Raidisseur"}
    assert info.properties == {13: 4}
    assert info.moves[12] == [111, 112, 113, 1001, 120, 130]
    assert info.moves[14] == [5]


def test_hypermesh_components_and_assembly(tmp_path):
    """N9, N1: HyperMesh components read in the main file and in an INCLUDE; one element set
    per component, under its name; fallback on the PID of $HMNAME COMP when the component
    has no $HMMOVE; ids outside the elements read removed and counted; empty component
    reported; assemblies = {root: components by increasing id}, root = name of the file
    without extension; source['files'] = included files. The main file contains an accented
    name in latin-1 (pyNastran pitfall, work package sheet 3.7)."""
    included = write_deck(tmp_path, "skin.inc", [
        "$HMMOVE       12",
        "$           1001THRU        1002      71",
        free_card("CQUAD4", 1001, 1, 1, 2, 3, 4),
        free_card("CQUAD4", 1002, 1, 5, 6, 7, 8),
    ], bulk=False)
    path = write_deck(tmp_path, "plate.bdf", cube() + [
        '$HMNAME COMP                  12"Peau sup"',
        '$HMNAME COMP                  13"Raidisseur"       7',
        '$HMNAME COMP                  14"T\u00f4le vide"',
        free_card("CBAR", 31, 7, 1, 2, 0.0, 1.0, 0.0),
        free_card("CBAR", 32, 7, 2, 3, 0.0, 0.0, 1.0),
        free_card("RBE2", 71, 1, 123456, 3),
        "INCLUDE 'skin.inc'",
    ])
    deck = read_nastran(path, units="mm")
    assert deck.element_sets["Peau sup"].tolist() == [1001, 1002]
    assert deck.element_sets["Raidisseur"].tolist() == [31, 32]
    assert "T\u00f4le vide" not in deck.element_sets
    assert deck.assemblies == {"plate": ["Peau sup", "Raidisseur"]}
    assert card(deck, "$HMMOVE").count == 1
    assert "T\u00f4le vide" in card(deck, "$HMNAME COMP").reason   # accented name, latin-1
    assert [Path(f).name for f in deck.source["files"]] == [included.name]
    assert deck.check() == []
    # root that would carry the name of an element set: suffix _assembly
    other = write_deck(tmp_path, "Raidisseur.bdf", cube() + [
        '$HMNAME COMP                  13"Raidisseur"       7',
        free_card("CBAR", 31, 7, 1, 2, 0.0, 1.0, 0.0)])
    deck2 = read_nastran(other, units="mm")
    assert deck2.assemblies == {"Raidisseur_assembly": ["Raidisseur"]}
    assert deck2.check() == []
    bare = read_nastran(write_deck(tmp_path, "bare.bdf",
                                   cube() + [free_card("CBAR", 31, 7, 1, 2, 0.0, 1.0, 0.0)]),
                        units="mm")
    assert bare.assemblies == {}


def test_cards_not_read(tmp_path):
    """N10: one UnsupportedCard per keyword not read (count = number of cards, location =
    first occurrence file:line, line counted from 1, in the main file or in an INCLUDE);
    GRID, CORD2R, ENDDATA, the elements read and INCLUDE are not reported."""
    included = write_deck(tmp_path, "loads.inc",
                          [free_card("FORCE", 2, 3, None, 1.0, 0.0, 0.0, 1.0),
                           free_card("PLOAD4", 3, 1001, 1.0)], bulk=False)
    path = write_deck(tmp_path, "deck.bdf", cube() + [
        free_card("CQUAD4", 1001, 1, 1, 2, 3, 4),
        free_card("PSHELL", 1, 1, 0.1),
        free_card("MAT1", 1, 2.1e5, None, 0.3),
        free_card("SPC1", 1, 123, 1, 2),
        free_card("FORCE", 2, 1, None, 1.0, 0.0, 0.0, 1.0),
        free_card("FORCE", 2, 2, None, 1.0, 0.0, 0.0, 1.0),
        "INCLUDE 'loads.inc'",
    ])
    deck = read_nastran(path, units="mm")
    names = {u.card for u in deck.unsupported}
    assert {"PSHELL", "MAT1", "SPC1", "FORCE", "PLOAD4"} <= names
    assert not names & {"GRID", "ENDDATA", "CQUAD4", "INCLUDE"}
    force = card(deck, "FORCE")
    assert force.count == 3 and force.location == line_of(path, "FORCE")
    assert card(deck, "PLOAD4").location == line_of(included, "PLOAD4")
    assert card(deck, "MAT1").count == 1 and "DeckData.materials" in card(deck, "MAT1").reason


def test_unknown_element_r5_message(tmp_path):
    """N11, C1: a type that the reader does not map to ELEMENT_TYPES raises ValueError before
    any computation, with the message of D-018 point 5 (template R5_PATTERN: format, type,
    count, first occurrence file:line, types read, what to do); a known card with a number of
    nodes outside the table is named <card>/<n> (CPYRAM with 13 nodes: 'CPYRAM/13')."""
    grids = [free_card("GRID", i, None, float(i), 0.0, 0.0) for i in range(1, 14)]
    path = write_deck(tmp_path, "unknown.bdf", grids + [
        free_card("CQUAD4", 10, 1, 1, 2, 3, 4),
        free_card("CQUADR", 11, 1, 1, 2, 3, 4),
        free_card("CQUADR", 12, 1, 5, 6, 7, 8),
    ])
    with pytest.raises(ValueError) as e:
        read_nastran(path, units="mm")
    m = R5_PATTERN.match(str(e.value))
    assert m, str(e.value)
    assert m["fmt"] == "Nastran" and m["key"] == "CQUADR" and m["n"] == "2"
    assert m["where"] == line_of(path, "CQUADR")
    assert "CQUAD4" in m["read"]
    assert m["neutral"] == ", ".join(sorted(ELEMENT_TYPES))
    pyramid = write_deck(tmp_path, "pyram.bdf", grids + [free_card("CPYRAM", 20, 1, *range(1, 14))])
    with pytest.raises(ValueError) as e:
        read_nastran(pyramid, units="mm")
    assert R5_PATTERN.match(str(e.value))["key"] == "CPYRAM/13"


def test_element_map_and_skip_elements(tmp_path):
    """N4, N11, C1: element_map (only the exact key counts) reads an unknown type as the
    given neutral type: CQUADR as quad4 (source_type and PID kept, card order), CONROD as
    bar2 (no valid PID: property None, no PID set); skip_elements={'CQUADR'} skips it,
    reported (count, location), absent from the sets; the key <card> skips all the elements
    of the card (8-node CHEXA by {'CHEXA'}); wrong number of nodes, unknown neutral type,
    type in both options, single string: errors."""
    path = write_deck(tmp_path, "options.bdf", cube() + [
        free_card("CQUAD4", 10, 1, 1, 2, 3, 4),
        free_card("CQUADR", 11, 1, 5, 6, 7, 8),
        free_card("CONROD", 12, 2, 3, 7, 0.1),
        free_card("CHEXA", 13, 1, *range(1, 9)),
        free_card("SET1", 90, 10, 11),
    ])
    deck = read_nastran(path, units="mm", element_map={"CQUADR": "quad4", "CONROD": "bar2"})
    b = block(deck, "CQUADR")
    assert (b.type, b.property, b.connectivity.tolist()) == ("quad4", "PID_1", [[5, 6, 7, 8]])
    r = block(deck, "CONROD")
    assert (r.type, r.property, r.connectivity.tolist(), r.data) == ("bar2", None, [[2, 3]], {})
    assert deck.element_sets["PID_1"].tolist() == [10, 11, 13]
    assert [k for k in deck.element_sets if k.startswith("PID_")] == ["PID_1"]
    assert deck.check() == []
    deck = read_nastran(path, units="mm", element_map={"CONROD": "bar2"},
                        skip_elements={"CQUADR", "CHEXA"})
    assert sorted(b.source_type for b in deck.elements) == ["CONROD", "CQUAD4"]
    assert deck.element_sets["PID_1"].tolist() == [10]
    u = card(deck, "CQUADR")
    assert u.count == 1 and u.location == line_of(path, "CQUADR") and "skip_elements" in u.reason
    assert card(deck, "CHEXA").count == 1
    assert deck.check() == []
    with pytest.raises(ValueError):
        read_nastran(path, units="mm", element_map={"CQUADR": "tri3", "CONROD": "bar2"})
    with pytest.raises(ValueError):
        read_nastran(path, units="mm", element_map={"CQUADR": "quad5"})
    with pytest.raises(ValueError):
        read_nastran(path, units="mm", element_map={"CQUADR": "quad4"},
                     skip_elements={"CQUADR"})
    with pytest.raises(TypeError):
        read_nastran(path, units="mm", skip_elements="CQUADR")
    with pytest.raises(TypeError):
        read_nastran(path, units="mm", element_map=[("CQUADR", "quad4")])


def test_units(tmp_path):
    """N12: Nastran does not state the length unit: units is mandatory (ValueError that cites
    units=); string -> {'length': ...}; dict copied (keys sorted); key outside UNIT_KEYS ->
    ValueError; wrong type -> TypeError; coordinates never converted."""
    path = write_deck(tmp_path, "u.bdf", cube())
    with pytest.raises(ValueError, match="units="):
        read_nastran(path)
    deck = read_nastran(path, units="mm")
    assert deck.units == {"length": "mm"}
    deck = read_nastran(path, units={"mass": "t", "length": "mm", "time": "s"})
    assert list(deck.units.items()) == [("length", "mm"), ("mass", "t"), ("time", "s")]
    assert float(deck.coords.max()) == 1.0
    with pytest.raises(ValueError):
        read_nastran(path, units={"mass": "t"})
    with pytest.raises(ValueError):
        read_nastran(path, units={"length": "mm", "distance": "mm"})
    with pytest.raises(TypeError):
        read_nastran(path, units=1000)


def test_reader_contract(tmp_path, monkeypatch):
    """N1, N13: str or Path; missing file and missing INCLUDE -> FileNotFoundError;
    unreadable deck and duplicate GRID -> ValueError; file of cards only (without BEGIN BULK)
    read; file not modified; nothing left on disk (current directory, directory of the
    deck); two readings equal; source (format, path, files)."""
    monkeypatch.chdir(tmp_path)
    path = write_deck(tmp_path, "contract.bdf", cube() + [free_card("CHEXA", 1, 1, *range(1, 9))])
    before = path.read_bytes()
    a = read_nastran(path, units="mm")
    b = read_nastran(str(path), units="mm")
    assert same(a, b)
    assert path.read_bytes() == before
    assert a.source["format"] == "nastran-bdf" and a.source["path"] == str(path)
    assert a.source["files"] == []
    cards_only = write_deck(tmp_path, "cards.blk",
                            cube() + [free_card("CHEXA", 1, 1, *range(1, 9))], bulk=False)
    assert same(read_nastran(cards_only, units="mm").elements, a.elements)
    with pytest.raises(FileNotFoundError):
        read_nastran(tmp_path / "absent.bdf", units="mm")
    missing = write_deck(tmp_path, "missing.bdf", cube() + ["INCLUDE 'nowhere.inc'"])
    with pytest.raises(FileNotFoundError):
        read_nastran(missing, units="mm")
    double = write_deck(tmp_path, "double.bdf",
                        cube() + [free_card("GRID", 1, None, 5.0, 5.0, 5.0)])
    with pytest.raises(ValueError):
        read_nastran(double, units="mm")
    bad = write_deck(tmp_path, "bad.bdf", [free_card("GRID", 1, None, "abc", 0.0, 0.0)])
    with pytest.raises(ValueError):
        read_nastran(bad, units="mm")
    expected = {"contract.bdf", "cards.blk", "missing.bdf", "double.bdf", "bad.bdf"}
    assert {p.name for p in tmp_path.iterdir()} == expected


def test_read_deck(tmp_path):
    """N13: read_deck chooses this reader for the extensions .bdf .dat .nas .fem (case
    ignored) and reads the file."""
    from dyna_jax.exchange import EXTENSIONS, read_deck
    path = write_deck(tmp_path, "MODEL.FEM", cube() + [free_card("CHEXA", 1, 1, *range(1, 9))])
    assert read_deck(path, units="mm").n_elements == 1
    assert same(read_deck(path, units="mm"), read_nastran(path, units="mm"))
    assert all(EXTENSIONS[ext] == "nastran" for ext in (".bdf", ".dat", ".nas", ".fem"))


def test_card_formats_and_order_do_not_matter(tmp_path):
    """N1, N3, N4 (property): a mesh of hexahedra drawn at random (size, node and element
    numbers, coordinates in quarters of a unit), written twice with a format drawn at random
    for each card (free, small fixed, large) and a card order drawn at random, reads back
    identically (``same``), and its coordinates and connectivities are those built (to the
    bit: the values are quarters, exact in binary). Five seeds."""
    formats = (free_card, fixed_card, long_card)
    for seed in range(5):
        g = np.random.default_rng(seed)
        nx, ny, nz = (int(v) for v in g.integers(1, 4, (3,)))
        nn = (nx + 1) * (ny + 1) * (nz + 1)
        ids = (g.permutation(9000)[:nn] + 1).tolist()
        step = (g.integers(1, 9, (3,)).astype(np.float64) / 4).tolist()

        def nid(i, j, k):
            return ids[(k * (ny + 1) + j) * (nx + 1) + i]

        grids = {}
        for k in range(nz + 1):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    grids[nid(i, j, k)] = (i * step[0], j * step[1], k * step[2])
        hexas, eids = {}, (g.permutation(9000)[:nx * ny * nz] + 1).tolist()
        e = 0
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    hexas[eids[e]] = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                                      nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                                      nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                    e += 1

        def deck_text(name):
            cards = [("GRID", (n, None, *p)) for n, p in grids.items()]
            cards += [("CHEXA", (eid, 3, *c)) for eid, c in hexas.items()]
            order = g.permutation(len(cards)).tolist()
            choice = g.integers(0, 3, (len(cards),)).tolist()
            lines = [formats[choice[r]](cards[r][0], *cards[r][1]) for r in order]
            return write_deck(tmp_path, name, lines)

        d1 = read_nastran(deck_text(f"a{seed}.bdf"), units="mm")
        d2 = read_nastran(deck_text(f"b{seed}.bdf"), units="mm")
        assert same(d1.node_ids, d2.node_ids) and same(d1.coords, d2.coords)
        assert same(d1.elements, d2.elements) and same(d1.element_sets, d2.element_sets)
        assert d1.node_ids.tolist() == sorted(grids)
        for n, p in grids.items():
            assert position(d1, n).tolist() == list(p)
        (b,) = d1.elements
        assert b.ids.tolist() == sorted(hexas)
        assert b.connectivity.tolist() == [hexas[i] for i in sorted(hexas)]
        assert d1.check() == []
