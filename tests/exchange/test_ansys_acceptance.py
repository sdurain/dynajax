"""Acceptance tests of WP36, Ansys ``.cdb`` part (mesh reader, D-018).

Each test quotes the requirement of the work package sheet (FICHE_WP36.md, section 6) it
checks: A1 to A12 (Ansys), C1 (shared options). The toy CDBs are written by hand in
``tmp_path`` in the CDWRITE format (NBLOCK, EBLOCK in (19i10), CMBLOCK in (8i10)); the three
real CDBs are those shipped with ansys-mapdl-reader (examples of the library, MIT license).

Do not modify this file (protected): add new tests to ``test_ansys_additions.py``.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import same
from dyna_jax.exchange._ansys import (ANSYS_DROPPED, ANSYS_ELEMENTS, ANSYS_UNIT_SYSTEMS,
                                      element_nodes, read_ansys_cdb)

#: Template of the unknown element message (D-018 point 5), the same for every reader.
R5_PATTERN = re.compile(
    r"^(?P<fmt>[^:]+): element type '(?P<key>[^']+)' unknown to dyna_jax \((?P<n>\d+) "
    r"element\(s\), first occurrence (?P<where>[^)]+)\); types read: (?P<read>.*); what to do: "
    r"convert it in the mesher \(example: C3D27 -> C3D20\), or element_map=\{'(?P=key)': "
    r"'<neutral type>'\} if its geometry is that of a neutral type \((?P<neutral>[^)]*)\), or "
    r"skip_elements=\{'(?P=key)'\} to skip it \(reported\)$")

CUBE = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
        5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1), 9: (0.5, 0.5, 1.5)}


# ----------------------------------------------------------------------------- writing
def nblock(nodes):
    lines = [f"NBLOCK,6,SOLID,{max(nodes):10d},{len(nodes):10d}", "(3i9,6e21.13e3)"]
    for n, (x, y, z) in nodes.items():
        lines.append(f"{n:9d}{0:9d}{0:9d}{float(x):21.13E}{float(y):21.13E}{float(z):21.13E}")
    lines.append("N,R5.3,LOC,       -1,")
    return lines


def eblock(elements):
    """elements: (number, ET type, material, real constants, section, nodes)."""
    lines = [f"EBLOCK,19,SOLID,{max(e[0] for e in elements):10d},{len(elements):10d}", "(19i10)"]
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


def write_cdb(folder: Path, name: str, *parts) -> Path:
    lines = ["/COM,ANSYS RELEASE 2024 R1", "/PREP7", "/NOPR"]
    for m in parts:
        lines += [m] if isinstance(m, str) else list(m)
    lines.append("FINISH")
    path = folder / name
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def line_of(path: Path, start: str) -> str:
    for i, l in enumerate(path.read_text(encoding="latin-1").splitlines(), 1):
        if l.startswith(start):
            return f"{path.name}:{i}"
    raise AssertionError(f"{start} not found in {path}")


def block(deck, source_type, type_=None):
    blocks = [b for b in deck.elements if b.source_type == source_type
              and (type_ is None or b.type == type_)]
    assert len(blocks) == 1, f"expected one block {source_type}/{type_}, found {len(blocks)}"
    return blocks[0]


def card(deck, name):
    cards = [u for u in deck.unsupported if u.card == name]
    assert len(cards) == 1, f"expected one UnsupportedCard {name!r}, found {len(cards)}"
    return cards[0]


def xyz(deck, ids):
    rank = {int(n): i for i, n in enumerate(deck.node_ids)}
    return np.stack([deck.coords[rank[int(i)]] for i in ids])


def signed_volumes(deck, b):
    """Triple product at the first corner of each element of the block [n], positive in the
    DeckData convention (hexahedron and pyramid: base 0-1-2-3 facing up; wedge and
    tetrahedron: triangle 0-1-2 whose normal points to the other nodes)."""
    rank = np.full((int(deck.node_ids.max()) + 1,), -1, dtype=np.int64)
    rank[deck.node_ids] = np.arange(deck.n_nodes)
    p = deck.coords[rank[b.connectivity]]
    j, k = (3, 4) if b.type in ("hex8", "hex20", "pyramid5") else (2, 3)
    return (np.cross(p[:, 1] - p[:, 0], p[:, j] - p[:, 0], axis=1)
            * (p[:, k] - p[:, 0])).sum(axis=1)


def signed_volume(deck, b, k):
    return float(signed_volumes(deck, b)[k])


def solids():
    """Toy CDB of the shapes: SOLID185 (degenerate hexahedron, tetrahedron, wedge, pyramid),
    SHELL181 (quadrilateral, triangle), SOLID186 (20-node hexahedron and 15-node wedge),
    SOLID187 (10 nodes, 4 nodes)."""
    nodes = dict(CUBE)
    corners = [CUBE[i] for i in range(1, 9)]
    vtk_hex_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)]
    midsides = []
    for a, b in vtk_hex_edges:
        n = 100 + len(midsides) + 1
        nodes[n] = tuple((corners[a][k] + corners[b][k]) / 2 for k in range(3))
        midsides.append(n)
    # wedge I J K M N O: (0,0,0) (1,0,0) (0,1,0) below (0,0,1) (1,0,1) (0,1,1)
    ijk = {1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 8}
    p = {k: CUBE[v] for k, v in ijk.items()}

    def midpoint(a, b):
        n = 200 + len([x for x in nodes if x > 200]) + 1
        nodes[n] = tuple((p[a][k] + p[b][k]) / 2 for k in range(3))
        return n

    q, r, t = midpoint(1, 2), midpoint(2, 3), midpoint(3, 1)
    u, v, x = midpoint(4, 5), midpoint(5, 6), midpoint(6, 4)
    y, z, a = midpoint(1, 4), midpoint(2, 5), midpoint(3, 6)
    i_, j_, k_, m_, n_, o_ = (ijk[c] for c in range(1, 7))
    wedge186 = [i_, j_, k_, k_, m_, n_, o_, o_, q, r, k_, t, u, v, o_, x, y, z, a, a]
    tet = {1: CUBE[1], 2: CUBE[2], 4: CUBE[4], 5: CUBE[5]}
    tet_midsides = []
    for aa, bb in [(1, 2), (2, 4), (4, 1), (1, 5), (2, 5), (4, 5)]:
        n = 300 + len(tet_midsides) + 1
        nodes[n] = tuple((tet[aa][k] + tet[bb][k]) / 2 for k in range(3))
        tet_midsides.append(n)
    elements = [
        (1, 1, 1, 1, 1, [1, 2, 3, 4, 5, 6, 7, 8]),
        (2, 1, 1, 1, 1, [1, 2, 4, 4, 5, 5, 5, 5]),
        (3, 1, 1, 1, 1, [1, 2, 4, 4, 5, 6, 8, 8]),
        (4, 1, 1, 1, 1, [1, 2, 3, 4, 9, 9, 9, 9]),
        (5, 2, 2, 2, 2, [1, 2, 3, 4]),
        (6, 2, 2, 2, 2, [1, 2, 3, 3]),
        (7, 3, 1, 0, 3, [1, 2, 3, 4, 5, 6, 7, 8] + midsides),
        (8, 3, 1, 0, 3, wedge186),
        (9, 4, 1, 0, 0, [1, 2, 4, 5] + tet_midsides),
        (10, 4, 1, 0, 0, [1, 2, 4, 5]),
    ]
    return nodes, elements


# ----------------------------------------------------------------------------- tests
def test_element_nodes_degenerate_shapes():
    """A2: element_nodes recognizes the shapes of the table (repeated nodes of Ansys) and
    returns None for a shape that cannot be converted, partial midside nodes (SOLID186: the
    12 midside nodes all zero or all nonzero; SOLID187: the 6 all zero or all nonzero) or a
    name outside the table."""
    assert element_nodes("SOLID185", [11, 12, 13, 14, 15, 16, 17, 18]) == \
        ("hex8", [11, 12, 13, 14, 15, 16, 17, 18])
    assert element_nodes("SOLID185", [11, 12, 14, 14, 15, 15, 15, 15]) == ("tet4", [11, 12, 14, 15])
    assert element_nodes("SOLID185", [11, 12, 14, 14, 15, 16, 18, 18]) == \
        ("wedge6", [11, 12, 14, 15, 16, 18])
    assert element_nodes("SOLID185", [11, 12, 13, 14, 19, 19, 19, 19]) == \
        ("pyramid5", [11, 12, 13, 14, 19])
    assert element_nodes("SOLID185", [11, 12, 13, 14, 15, 16, 16, 16]) is None
    assert element_nodes("SHELL181", [1, 2, 3, 4]) == ("quad4", [1, 2, 3, 4])
    assert element_nodes("SHELL181", [1, 2, 3, 3]) == ("tri3", [1, 2, 3])
    assert element_nodes("SOLID187", [1, 2, 3, 4]) == ("tet4", [1, 2, 3, 4])
    assert element_nodes("SOLID187", list(range(1, 11))) == ("tet10", list(range(1, 11)))
    assert element_nodes("SOLID186", list(range(1, 21))) == ("hex20", list(range(1, 21)))
    assert element_nodes("SOLID186", list(range(1, 9)) + [0] * 12) == ("hex8", list(range(1, 9)))
    assert element_nodes("SOLID186", list(range(1, 20)) + [0]) is None
    assert element_nodes("SOLID187", [1, 2, 3, 4, 0, 0, 0, 0, 0, 0]) == ("tet4", [1, 2, 3, 4])
    assert element_nodes("SOLID187", [1, 2, 3, 4, 5, 6, 0, 0, 0, 0]) is None
    assert element_nodes("BEAM188", [4, 5, 6]) == ("beam2", [4, 5])
    assert element_nodes("COMBIN14", [4, 5]) == ("spring", [4, 5])
    assert element_nodes("MASS21", [4]) == ("mass", [4])
    assert element_nodes("PLANE182", [1, 2, 3, 4]) is None
    # provided tables: types read and dropped are distinct; units use the keys of UNIT_KEYS
    from dyna_jax.exchange.deck import UNIT_KEYS
    assert set(ANSYS_ELEMENTS.values()) == {"SOLID185", "SOLID186", "SOLID187", "SHELL181",
                                            "BEAM188", "COMBIN14", "MASS21"}
    assert not set(ANSYS_ELEMENTS) & set(ANSYS_DROPPED)
    assert ANSYS_UNIT_SYSTEMS["USER"] == {}
    assert all(set(v) <= UNIT_KEYS for v in ANSYS_UNIT_SYSTEMS.values())


def test_cdb_nodes_and_shapes(tmp_path):
    """A2: nodes (ids and coordinates of the file); degenerate shapes recognized; midside
    nodes of SOLID186 and SOLID187 in DeckData order (each midside node at the middle of its
    edge, geometric truth); each volume positive in the DeckData convention; 4-node
    SOLID187 -> tet4; check() empty."""
    nodes, elements = solids()
    path = write_cdb(tmp_path, "shapes.cdb", "ET,1,185", "ET,2,181", "ET,3,186", "ET,4,187",
                     "/UNITS,MPA", nblock(nodes), eblock(elements))
    deck = read_ansys_cdb(path)
    assert deck.node_ids.tolist() == sorted(nodes)
    assert np.allclose(xyz(deck, [9]), np.array([[0.5, 0.5, 1.5]], dtype=np.float64))
    types = {int(i): b.type for b in deck.elements for i in b.ids}
    assert types == {1: "hex8", 2: "tet4", 3: "wedge6", 4: "pyramid5", 5: "quad4", 6: "tri3",
                     7: "hex20", 8: "wedge15", 9: "tet10", 10: "tet4"}
    assert block(deck, "SOLID185", "wedge6").connectivity.tolist() == [[1, 2, 4, 5, 6, 8]]
    assert block(deck, "SHELL181", "tri3").connectivity.tolist() == [[1, 2, 3]]
    edges = {"hex20": [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                       (0, 4), (1, 5), (2, 6), (3, 7)],
             "wedge15": [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
             "tet10": [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]}
    for b in deck.elements:
        if b.type in edges:
            p = xyz(deck, b.connectivity[0])
            k0 = {"hex20": 8, "wedge15": 6, "tet10": 4}[b.type]
            for k, (a, c) in enumerate(edges[b.type]):
                assert np.allclose(p[k0 + k], (p[a] + p[c]) / 2, atol=1e-12), (b.type, k)
        if b.type not in ("quad4", "tri3"):
            for k in range(b.ids.shape[0]):
                assert signed_volume(deck, b, k) > 0, (b.type, k)
    assert deck.check() == []


def test_sets_by_attribute(tmp_path):
    """A3: element_sets MAT_<n>, REAL_<n>, TYPE_<n>, SECNUM_<n> (values > 0); property =
    SECNUM_<s> (None if the section is 0); one block per (neutral type, Ansys type, property),
    elements by increasing number."""
    nodes, elements = solids()
    path = write_cdb(tmp_path, "attributes.cdb", "ET,1,185", "ET,2,181", "ET,3,186", "ET,4,187",
                     nblock(nodes), eblock(elements))
    deck = read_ansys_cdb(path, units="mm")
    es = {k: v.tolist() for k, v in deck.element_sets.items()}
    assert es["MAT_1"] == [1, 2, 3, 4, 7, 8, 9, 10] and es["MAT_2"] == [5, 6]
    assert es["REAL_1"] == [1, 2, 3, 4] and es["REAL_2"] == [5, 6] and "REAL_0" not in es
    assert es["TYPE_1"] == [1, 2, 3, 4] and es["TYPE_4"] == [9, 10]
    assert es["SECNUM_1"] == [1, 2, 3, 4] and es["SECNUM_3"] == [7, 8] and "SECNUM_0" not in es
    assert block(deck, "SOLID185", "hex8").property == "SECNUM_1"
    assert block(deck, "SOLID187", "tet10").property is None
    assert block(deck, "SOLID185", "tet4").ids.dtype == np.int64
    assert deck.check() == []


def joints():
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 5: (0, 0, 1)}
    parts = ["ET,5,188", "ET,6,14,0,3", "ET,7,14", "KEYOPT,7,2,0", "ET,8,21",
             "ET,9,170", "ET,10,174", nblock(nodes),
             eblock([(1, 5, 1, 1, 1, [1, 2, 3]), (2, 5, 1, 1, 1, [2, 3]),
                     (3, 6, 1, 2, 0, [1, 4]), (4, 7, 1, 3, 0, [2, 4]),
                     (5, 8, 1, 4, 0, [5]), (6, 8, 1, 4, 0, [4]),
                     (7, 9, 1, 5, 0, [1, 2, 3]), (8, 10, 1, 5, 0, [1, 2, 3, 3])]),
             cmblock("CONTACT", "ELEM", [7, 8]), cmblock("SPRINGS", "ELEM", [3, 4, 7])]
    return parts


def test_beams_springs_masses_and_contact(tmp_path):
    """A4, A5, A6: BEAM188 -> beam2, data['k_node'] = node K (0 without K); COMBIN14 -> spring,
    data['components'] = (KEYOPT(2), KEYOPT(2)), KEYOPT read on the ET line or by KEYOPT, (0, 0)
    = spring along the segment; MASS21 -> mass; values (real constants) not read: sets
    COMBIN14 and MASS21 and UnsupportedCard; contact elements (TARGE170, CONTA174) dropped,
    reported; a component that contained only them: no set."""
    path = write_cdb(tmp_path, "joints.cdb", *joints())
    deck = read_ansys_cdb(path, units="mm")
    beam = block(deck, "BEAM188")
    assert beam.type == "beam2" and beam.connectivity.tolist() == [[1, 2], [2, 3]]
    assert beam.data["k_node"].tolist() == [3, 0] and beam.data["k_node"].dtype == np.int64
    spring = block(deck, "COMBIN14")
    assert spring.type == "spring" and spring.ids.tolist() == [3, 4]
    assert spring.data["components"].tolist() == [[3, 3], [0, 0]]
    mass = block(deck, "MASS21")
    assert mass.type == "mass" and mass.connectivity.tolist() == [[5], [4]]
    for name, ids in (("COMBIN14", [3, 4]), ("MASS21", [5, 6])):
        assert deck.element_sets[name].tolist() == ids
        u = card(deck, name)
        assert u.count == len(ids) and f"set {name}" in u.reason
    for name, et_line in (("TARGE170", "ET,9"), ("CONTA174", "ET,10")):
        u = card(deck, name)
        assert u.count == 1 and u.location == line_of(path, et_line)
    assert not any(b.source_type in ("TARGE170", "CONTA174") for b in deck.elements)
    assert "CONTACT" not in deck.element_sets
    assert deck.element_sets["SPRINGS"].tolist() == [3, 4]
    assert card(deck, "CMBLOCK").count == 2
    assert deck.check() == []


def test_components_and_groups(tmp_path):
    """A6, A7: CMBLOCK -> node_sets and element_sets (names in upper case); CMGRP -> assemblies
    (members in upper case; a node set is dropped and reported); root = name of the file
    (first key), members = head groups, then element components outside any group (sorted);
    root suffixed with _assembly if its name is taken."""
    nodes, elements = solids()
    parts = ["ET,1,185", "ET,2,181", "ET,3,186", "ET,4,187", nblock(nodes), eblock(elements),
             cmblock("body", "ELEM", [1, -4]), cmblock("SHELLS", "ELEM", [5, 6]),
             cmblock("QUAD", "ELEM", [7, 8, 9, 10]), cmblock("BASE", "NODE", [1, 2, 3, 4]),
             "cmgrp,asm,body,shells", "CMGRP,PRODUCT,ASM,BASE"]
    deck = read_ansys_cdb(write_cdb(tmp_path, "bench.cdb", *parts), units="mm")
    assert deck.element_sets["BODY"].tolist() == [1, 2, 3, 4]
    assert deck.element_sets["SHELLS"].tolist() == [5, 6]
    assert deck.node_sets["BASE"].tolist() == [1, 2, 3, 4]
    assert list(deck.assemblies)[0] == "bench"
    assert deck.assemblies == {"bench": ["PRODUCT", "QUAD"], "ASM": ["BODY", "SHELLS"],
                               "PRODUCT": ["ASM"]}
    assert card(deck, "CMGRP").count == 1
    assert deck.check() == []
    deck2 = read_ansys_cdb(write_cdb(tmp_path, "BODY.cdb", *parts), units="mm")
    assert list(deck2.assemblies)[0] == "BODY_assembly"
    assert deck2.check() == []
    bare = read_ansys_cdb(write_cdb(tmp_path, "bare.cdb", *parts[:6]), units="mm")
    assert bare.assemblies == {}


def test_units(tmp_path):
    """A8: /UNITS (the last one) -> units by ANSYS_UNIT_SYSTEMS; units= that agrees: accepted
    (and completes them); that differs: ValueError that quotes both; /UNITS,USER or none:
    units required; coordinates never converted."""
    nodes, elements = solids()
    base = ["ET,1,185", "ET,2,181", "ET,3,186", "ET,4,187", nblock(nodes), eblock(elements)]
    mpa = write_cdb(tmp_path, "mpa.cdb", "/UNITS,SI", "/UNITS,MPA", *base)
    deck = read_ansys_cdb(mpa)
    assert deck.units == ANSYS_UNIT_SYSTEMS["MPA"]
    assert list(deck.units) == sorted(deck.units)
    assert float(deck.coords.max()) == 1.5
    assert read_ansys_cdb(mpa, units={"length": "mm", "temperature": "C"}).units["temperature"] == "C"
    with pytest.raises(ValueError) as e:
        read_ansys_cdb(mpa, units="m")
    assert "'mm'" in str(e.value) and "'m'" in str(e.value)
    for name, head in (("user.cdb", ["/UNITS,USER"]), ("none.cdb", [])):
        path = write_cdb(tmp_path, name, *head, *base)
        with pytest.raises(ValueError, match="units="):
            read_ansys_cdb(path)
        assert read_ansys_cdb(path, units="m").units == {"length": "m"}


def test_commands_not_taken(tmp_path):
    """A9: one UnsupportedCard per command not taken (count, first occurrence file:line);
    the commands without content (IGNORED_COMMANDS: /COM, /PREP7, *SET, FINISH...) and those
    the reader reads (ET, NBLOCK, EBLOCK, CMBLOCK, CMGRP, /UNITS, KEYOPT) are not reported."""
    nodes, elements = solids()
    path = write_cdb(tmp_path, "cmd.cdb", "ET,1,185", "ET,2,181", "ET,3,186", "ET,4,187",
                     "KEYOPT,1,2,1", "*SET,PARAM,1", "/UNITS,MPA", "MP,EX,1,2.1E5", "MP,PRXY,1,0.3",
                     nblock(nodes), eblock(elements), cmblock("BASE", "NODE", [1, 2]),
                     "D,1,UX,0.0", "D,2,UX,0.0", "D,3,ALL,0.0", "SFE,5,1,PRES,,1.0")
    deck = read_ansys_cdb(path)
    names = {u.card for u in deck.unsupported}
    assert names == {"MP", "D", "SFE"}
    assert card(deck, "D").count == 3 and card(deck, "D").location == line_of(path, "D,1")
    assert card(deck, "MP").count == 2 and "DeckData.materials" in card(deck, "MP").reason
    assert deck.materials == {"MAT_1": {"card": "MP", "constants": {"EX": 2.1e5, "PRXY": 0.3},
                                        "element_sets": ["MAT_1"], "location": line_of(path, "MP,EX")}}


def test_et_without_type_does_not_crash(tmp_path):
    """A1: an ET command without an element type crashes ansys-mapdl-reader (segmentation
    fault, not an exception): the reader checks the commands before the library and raises
    ValueError at file:line. Run in a subprocess: a crash only stops this test."""
    nodes, elements = solids()
    healthy = write_cdb(tmp_path, "healthy.cdb", "ET,1,181", "ET,2,181", nblock(nodes),
                        eblock(elements[4:6]))
    assert read_ansys_cdb(healthy, units="mm").n_elements == 2   # first on a healthy file
    path = write_cdb(tmp_path, "et_empty.cdb", "ET,1", "ET,2,181", nblock(nodes),
                     eblock(elements[4:6]))
    code = ("import sys\n"
            "from dyna_jax.exchange._ansys import read_ansys_cdb\n"
            "try:\n"
            f"    read_ansys_cdb({str(path)!r}, units='mm')\n"
            "except ValueError as e:\n"
            "    print('VALUEERROR', e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"the process stopped (code {r.returncode}): {r.stderr[-500:]}"
    assert "VALUEERROR" in r.stdout and line_of(path, "ET,1") in r.stdout


def test_unknown_element_and_options(tmp_path):
    """A10, C1: Ansys type outside the table -> ValueError with the D-018 template (key =
    number of the type, first occurrence = ET line); shape that cannot be converted -> key
    '<NAME>/degenerate'; COMBIN14 with KEYOPT(2) > 6 -> 'COMBIN14/<k>'; COMBIN14 with
    KEYOPT(2) = 0 and KEYOPT(3) nonzero (read on the ET line or by KEYOPT) ->
    'COMBIN14/k3=<k3>'; element_map and skip_elements as for Nastran."""
    nodes = dict(CUBE)
    parts = ["ET,1,185", "ET,3,189", nblock(nodes),
             eblock([(1, 1, 1, 1, 1, [1, 2, 3, 4, 5, 6, 7, 8]), (2, 3, 1, 1, 2, [1, 2, 3]),
                     (3, 3, 1, 1, 2, [3, 4, 5])])]
    path = write_cdb(tmp_path, "b189.cdb", *parts)
    with pytest.raises(ValueError) as e:
        read_ansys_cdb(path, units="mm")
    m = R5_PATTERN.match(str(e.value))
    assert m, str(e.value)
    assert (m["fmt"], m["key"], m["n"]) == ("Ansys", "189", "2")
    assert m["where"] == line_of(path, "ET,3") and "SOLID185" in m["read"]
    deck = read_ansys_cdb(path, units="mm", element_map={"189": "beam3"})
    b = block(deck, "189")
    assert b.type == "beam3" and b.connectivity.tolist() == [[1, 2, 3], [3, 4, 5]]
    deck = read_ansys_cdb(path, units="mm", skip_elements={"189"})
    assert card(deck, "189").count == 2 and deck.n_elements == 1
    assert "SECNUM_2" not in deck.element_sets
    assert deck.check() == []
    with pytest.raises(ValueError):
        read_ansys_cdb(path, units="mm", element_map={"189": "beam2"})
    with pytest.raises(TypeError):
        read_ansys_cdb(path, units="mm", skip_elements="189")
    degenerate = write_cdb(tmp_path, "deg.cdb", "ET,1,185", nblock(nodes),
                           eblock([(1, 1, 1, 1, 1, [1, 2, 3, 4, 5, 6, 6, 6])]))
    with pytest.raises(ValueError) as e:
        read_ansys_cdb(degenerate, units="mm")
    assert R5_PATTERN.match(str(e.value))["key"] == "SOLID185/degenerate"
    pressure = write_cdb(tmp_path, "k8.cdb", "ET,1,14,0,8", nblock(nodes),
                         eblock([(1, 1, 1, 1, 0, [1, 2])]))
    with pytest.raises(ValueError) as e:
        read_ansys_cdb(pressure, units="mm")
    assert R5_PATTERN.match(str(e.value))["key"] == "COMBIN14/8"
    for name, et in (("k3_et.cdb", ["ET,1,14,0,0,1"]), ("k3_keyopt.cdb", ["ET,1,14", "KEYOPT,1,3,1"])):
        torsional = write_cdb(tmp_path, name, *et, nblock(nodes), eblock([(1, 1, 1, 1, 0, [1, 2])]))
        with pytest.raises(ValueError) as e:
            read_ansys_cdb(torsional, units="mm")
        assert R5_PATTERN.match(str(e.value))["key"] == "COMBIN14/k3=1"
    kept = write_cdb(tmp_path, "k2_k3.cdb", "ET,1,14,0,2,1", nblock(nodes),
                     eblock([(1, 1, 1, 1, 0, [1, 2])]))
    assert read_ansys_cdb(kept, units="mm").elements[0].data["components"].tolist() == [[2, 2]]


def test_reader_contract(tmp_path):
    """A1, A11: str or Path; missing file -> FileNotFoundError; unreadable file ->
    ValueError; file not modified; two equal reads; source;
    read_deck chooses this reader for the .cdb extension."""
    nodes, elements = solids()
    path = write_cdb(tmp_path, "contract.cdb", "ET,1,185", "ET,2,181", "ET,3,186", "ET,4,187",
                     nblock(nodes), eblock(elements), cmblock("BASE", "NODE", [1, 2]))
    before = path.read_bytes()
    a = read_ansys_cdb(path, units="mm")
    b = read_ansys_cdb(str(path), units="mm")
    assert same(a, b) and path.read_bytes() == before
    assert a.source == {"format": "ansys-cdb", "path": str(path), "files": [], "encoding": "latin-1",
                        "sha256": {str(path): hashlib.sha256(before).hexdigest()}}
    with pytest.raises(FileNotFoundError):
        read_ansys_cdb(tmp_path / "absent.cdb", units="mm")
    wrong = write_cdb(tmp_path, "wrong.cdb", "ET,1,185", nblock(nodes),
                      eblock([(1, 5, 1, 1, 1, [1, 2, 3, 4, 5, 6, 7, 8])]))
    with pytest.raises(ValueError, match="ET"):
        read_ansys_cdb(wrong, units="mm")
    with pytest.raises(ValueError, match=r"et_x\.cdb:\d+"):
        read_ansys_cdb(write_cdb(tmp_path, "et_x.cdb", "ET,x,185", nblock(nodes)), units="mm")
    from dyna_jax.exchange import read_deck
    assert same(read_deck(path, units="mm"), a)
    assert {p.name for p in tmp_path.iterdir()} == {"contract.cdb", "wrong.cdb", "et_x.cdb"}


def test_numbering_independence(tmp_path):
    """A2, A3 (property): renumbering at random the nodes and the elements of a CDB (numbers
    drawn without replacement, NBLOCK and EBLOCK rows shuffled) only changes the numbers:
    each element keeps its type, the position of each of its nodes in DeckData order and its
    sets; the volumes stay positive; node_ids is sorted by increasing number (coords follows
    the same permutation). Four seeds."""
    nodes, elements = solids()
    ref = read_ansys_cdb(write_cdb(tmp_path, "ref.cdb", "ET,1,185", "ET,2,181", "ET,3,186",
                                   "ET,4,187", nblock(nodes), eblock(elements)), units="mm")
    ref_geometry = {int(i): (b.type, xyz(ref, b.connectivity[k]))
                    for b in ref.elements for k, i in enumerate(b.ids)}
    for seed in range(4):
        g = np.random.default_rng(seed)
        new_ids = (g.permutation(5000)[:len(nodes)] + 1).tolist()
        node_renum = dict(zip(sorted(nodes), new_ids))
        elem_renum = dict(zip([e[0] for e in elements],
                              (g.permutation(5000)[:len(elements)] + 1).tolist()))
        node_order = g.permutation(len(nodes)).tolist()
        keys = sorted(nodes)
        n2 = {node_renum[keys[i]]: nodes[keys[i]] for i in node_order}
        elem_order = g.permutation(len(elements)).tolist()
        e2 = [(elem_renum[elements[i][0]], *elements[i][1:5],
               [node_renum[x] for x in elements[i][5]])
              for i in elem_order]
        deck = read_ansys_cdb(write_cdb(tmp_path, f"r{seed}.cdb", "ET,1,185", "ET,2,181",
                                        "ET,3,186", "ET,4,187", nblock(n2), eblock(e2)),
                              units="mm")
        for b in deck.elements:
            for k, i in enumerate(b.ids.tolist()):
                old = [a for a, nv in elem_renum.items() if nv == i][0]
                t, p = ref_geometry[old]
                assert b.type == t
                assert np.array_equal(xyz(deck, b.connectivity[k]), p)
                if b.type not in ("quad4", "tri3"):
                    assert signed_volume(deck, b, k) > 0
        assert [b.ids.tolist() for b in deck.elements] == \
            [sorted(b.ids.tolist()) for b in deck.elements]
        assert deck.node_ids.tolist() == sorted(n2)
        for n, p in n2.items():
            assert xyz(deck, [n])[0].tolist() == [float(c) for c in p]
        assert deck.check() == []


def test_real_cdbs_of_the_library():
    """A12 (R13): the three example CDBs shipped with ansys-mapdl-reader are read without an
    exception: HexBeam (321 nodes, 40 hex20, components ECOMP1 and ECOMP2, root HexBeam),
    TetBeam (1041 nodes, 3913 4-node SOLID187 -> tet4), sector (655 nodes, 105 SOLID185:
    degenerate hexahedra and wedges); positive volumes; check() empty."""
    from ansys.mapdl.reader import examples
    hex_deck = read_ansys_cdb(examples.hexarchivefile, units="mm")
    assert hex_deck.n_nodes == 321 and hex_deck.n_elements == 40
    assert {b.type for b in hex_deck.elements} == {"hex20"}
    assert set(hex_deck.element_sets) >= {"ECOMP1", "ECOMP2"}
    assert hex_deck.assemblies == {"HexBeam": ["ECOMP1", "ECOMP2"]}
    tet_deck = read_ansys_cdb(examples.tetarchivefile, units="mm")
    assert tet_deck.n_nodes == 1041 and tet_deck.n_elements == 3913
    assert {b.type for b in tet_deck.elements} == {"tet4"}
    sector = read_ansys_cdb(examples.sector_archive_file, units="mm")
    assert sector.n_nodes == 655 and sector.n_elements == 105
    assert {b.type for b in sector.elements} == {"hex8", "wedge6"}
    for deck in (hex_deck, tet_deck, sector):
        assert deck.check() == []
        for b in deck.elements:
            v = signed_volumes(deck, b)
            assert bool((v > 0).all()), (b.type, b.ids[v <= 0].tolist()[:5])
