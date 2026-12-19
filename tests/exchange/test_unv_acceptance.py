"""Acceptance tests of hytwin WP139: UNV mesh reader -> DeckData (D-018).

Each test cites the requirement of the work package sheet it checks (FICHE_WP139.md, section 6:
C1 to C3, U1 to U10). The UNV files are written here, with fixed widths, as I-DEAS, Salome and
gmsh write them. Quadratic elements are written **by roles** (corner, edge midside) in the
order of I-DEAS, and the test checks the geometry of the result: the permutation table of the
module is not copied here. The real file of EX2 (Orion beam, Teloli et al. 2021) is read if
HYTWIN_USECASES names the folder that contains structural_dynamic/p4fg6snh3r-1.zip; otherwise
the test is skipped.
"""
import hashlib
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData
from helpers import same
from dyna_jax.exchange._unv import (
    DEFAULT_REASON,
    UNV_NOTES,
    UNV_REASONS,
    UnvDataset,
    UnvError,
    element_options,
    merge_units,
    read_datasets,
    read_unv,
    unknown_element_message,
)

F64 = np.float64

#: Template of the unknown element message (D-018 point 5), the same for all readers (WP36).
R5_PATTERN = re.compile(
    r"^(?P<fmt>[^:]+): element type '(?P<key>[^']+)' unknown to dyna_jax \((?P<n>\d+) "
    r"element\(s\), first occurrence (?P<where>[^)]+)\); types read: (?P<read>.*); what to do: "
    r"convert it in the mesher \(example: C3D27 -> C3D20\), or element_map=\{'(?P=key)': "
    r"'<neutral type>'\} if its geometry is that of a neutral type \((?P<neutral>[^)]*)\), or "
    r"skip_elements=\{'(?P=key)'\} to skip it \(reported\)$")
BEAMS = {11, 21, 22, 23, 24, 31, 32}


# ----------------------------------------------------------------------------- writing
def dataset(number, lines):
    """Lines of a dataset: delimiter, number (I6), data, delimiter."""
    return ["    -1", f"{number:>6}", *lines, "    -1"]


def ds164(factor, d=False, force=1.0):
    """Dataset 164: code 1, description, mode 2; factors (length, force, temperature)."""
    l2 = f"{factor:25.16E}{force:25.16E}{1.0:25.16E}"
    l3 = f"{0.0:25.16E}"
    if d:
        l2, l3 = l2.replace("E", "D"), l3.replace("E", "D")
    return dataset(164, [f"{1:10d}{'METRIC_ABS_(SI)':<20}{2:10d}", l2, l3])


def ds2411(nodes, d=False, csys=1):
    """Dataset 2411: {label: (x, y, z)}, exponent D if d."""
    lines = []
    for i, (x, y, z) in nodes.items():
        lines.append(f"{i:10d}{csys:10d}{1:10d}{11:10d}")
        l2 = f"{x:25.16E}{y:25.16E}{z:25.16E}"
        lines.append(l2.replace("E", "D") if d else l2)
    return dataset(2411, lines)


def ds2412(elements):
    """Dataset 2412: list of (label, descriptor, pid, mid, [nodes]); an orientation line
    (node 0) for the beams; nodes 8 per line."""
    lines = []
    for lab, desc, pid, mid, nn in elements:
        lines.append(f"{lab:10d}{desc:10d}{pid:10d}{mid:10d}{7:10d}{len(nn):10d}")
        if desc in BEAMS:
            lines.append(f"{0:10d}{1:10d}{1:10d}")
        for k in range(0, len(nn), 8):
            lines.append("".join(f"{n:10d}" for n in nn[k:k + 8]))
    return dataset(2412, lines)


def ds2467(groups, number=2467):
    """Dataset 2467 (or 2477): list of (name, [(code, label)]); entities two per line."""
    lines = []
    for k, (name, ent) in enumerate(groups, start=1):
        lines.append("".join(f"{v:10d}" for v in (k, 0, 0, 0, 0, 0, 0, len(ent))))
        lines.append(name)
        for q in range(0, len(ent), 2):
            lines.append("".join(f"{c:10d}{t:10d}{0:10d}{0:10d}" for c, t in ent[q:q + 2]))
    return dataset(number, lines)


def write(folder, name, *datasets, end="\n"):
    p = Path(folder) / name
    p.write_text(end.join(l for s in datasets for l in s) + end, encoding="ascii")
    return p


def ids(t):
    return [int(x) for x in t.tolist()]


def cards(deck):
    out = {}
    for u in deck.unsupported:
        assert u.card not in out
        out[u.card] = u
    return out


def line_number(path, text):
    """Number (from 1) of the first line of the file equal to text."""
    lines = Path(path).read_text().split("\n")
    return 1 + lines.index(text)


# Nodes and elements of a plate: 7 nodes, 2 quadrilaterals (94) and 1 triangle (91).
PLATE = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (2.0, 0.0, 0.0), 4: (0.0, 1.0, 0.0),
         5: (1.0, 1.0, 0.0), 6: (2.0, 1.0, 0.0), 7: (1.0, 2.0, 0.0)}
ELEMS = [(10, 94, 1, 3, [1, 2, 5, 4]), (11, 94, 1, 3, [2, 3, 6, 5]), (12, 91, 2, 3, [4, 5, 7])]


# ----------------------------------------------------------------------------- datasets
def test_split_into_datasets(tmp_path):
    """U1: read_datasets: "    -1" delimiters, blank lines between datasets, CRLF line
    endings, number of the number line, data lines kept (blanks included), binary dataset
    (58b) flagged; errors with exact messages (text outside a dataset; unreadable dataset
    number, opening delimiter at the end of the file included; dataset without end delimiter):
    UnvError that names the number line."""
    p = write(tmp_path, "j.unv", dataset(151, ["title", "  "]), [""], dataset(2411, ["a", "b"]),
              ["    -1", "    58b     2     1", "\x00\x01binary", "    -1"], end="\r\n")
    datasets = read_datasets(p)
    assert datasets == [UnvDataset(151, 2, ["title", "  "], False),
                        UnvDataset(2411, 8, ["a", "b"], False),
                        UnvDataset(58, 13, ["\x00\x01binary"], True)]
    with pytest.raises(UnvError) as e:
        read_datasets(write(tmp_path, "h.unv", dataset(151, ["x"]), ["text"]))
    assert "h.unv:5" in str(e.value)
    with pytest.raises(UnvError) as e:
        read_datasets(write(tmp_path, "t.unv", ["    -1", "  2411", "1 2 3"]))
    assert str(e.value) == "t.unv:2: dataset 2411 truncated (no end delimiter)"
    with pytest.raises(UnvError) as e:
        read_datasets(write(tmp_path, "n.unv", dataset(151, ["x"]),
                            ["    -1", "  24x1", "1", "    -1"]))
    assert str(e.value) == "n.unv:6: unreadable dataset number"
    with pytest.raises(UnvError) as e:
        read_datasets(write(tmp_path, "f.unv", dataset(151, ["x"]), ["    -1"]))
    assert str(e.value) == "f.unv:6: unreadable dataset number"
    with pytest.raises(FileNotFoundError):
        read_datasets(tmp_path / "missing.unv")


def test_nodes_and_units(tmp_path):
    """U2 (D-018 point 3): 2411 in double precision (exponent D or E), labels of the file
    kept, coordinates in the units of the file; 164 gives the keys it can state (length,
    force): mm and mN (factors 1000); units= completes them (merge, sorted keys), a
    contradicting value stops the reading (message of C1); without 164, "length" required;
    unknown force factor: reported, no force key; unknown length factor and non-global
    coordinate system: UnvError."""
    p = write(tmp_path, "mm.unv", ds164(1000.0, d=True, force=1000.0), ds2411(PLATE, d=True),
              ds2412(ELEMS))
    d = read_unv(p)
    assert ids(d.node_ids) == list(PLATE) and d.units == {"force": "mN", "length": "mm"}
    assert np.array_equal(d.coords, np.asarray(list(PLATE.values()), dtype=F64))
    assert list(read_unv(p, units={"time": "s", "length": "mm"}).units.items()) == [
        ("force", "mN"), ("length", "mm"), ("time", "s")]
    with pytest.raises(ValueError) as e:
        read_unv(p, units="m")
    assert str(e.value) == ("UNV: unit length of the file mm.unv = 'mm', units= gives 'm': the "
                            "two differ; remove units= or fix the file (DeckData stays in the "
                            "units of the file)")
    no164 = write(tmp_path, "no164.unv", ds2411(PLATE), ds2412(ELEMS))
    with pytest.raises(ValueError) as e:
        read_unv(no164)
    assert str(e.value) == ("UNV: the file no164.unv does not state the length unit; pass "
                            'units="mm" (or "m"...), the unit of the coordinates in the file')
    assert read_unv(no164, units="in").units == {"length": "in"}
    si = read_unv(write(tmp_path, "si.unv", ds164(1.0), ds2411(PLATE), ds2412(ELEMS)))
    assert si.units == {"force": "N", "length": "m"} and si.unsupported == []
    fx = read_unv(write(tmp_path, "fx.unv", ds164(1.0, force=3.0), ds2411(PLATE), ds2412(ELEMS)))
    assert fx.units == {"length": "m"}
    assert cards(fx)["164"].location == "fx.unv:2" and cards(fx)["164"].count == 1
    with pytest.raises(UnvError) as e:
        read_unv(write(tmp_path, "f.unv", ds164(2.5), ds2411(PLATE), ds2412(ELEMS)))
    assert "length factor" in str(e.value) and "f.unv:2" in str(e.value)
    with pytest.raises(UnvError) as e:
        read_unv(write(tmp_path, "r.unv", ds164(1.0), ds2411(PLATE, csys=4), ds2412(ELEMS)))
    assert "coordinate system" in str(e.value)


def test_elements_and_sets_by_attribute(tmp_path):
    """U3 (D-018 point 1): 2412 -> one block per (descriptor, property table), in the order
    of first appearance; source_type = descriptor; property = PID_<n>; element_sets PID_<n>
    and MAT_<n>; elements with more than 8 nodes on several lines; wrong number of nodes,
    unknown node, duplicate label: UnvError."""
    p = write(tmp_path, "e.unv", ds164(1.0), ds2411(PLATE),
              ds2412(ELEMS + [(13, 94, 0, 0, [4, 5, 6, 7])]))
    d = read_unv(p)
    assert [(b.type, b.source_type, b.property, ids(b.ids)) for b in d.elements] == [
        ("quad4", "94", "PID_1", [10, 11]), ("tri3", "91", "PID_2", [12]),
        ("quad4", "94", None, [13])]
    assert d.elements[0].connectivity.tolist() == [[1, 2, 5, 4], [2, 3, 6, 5]]
    assert {k: ids(v) for k, v in d.element_sets.items()} == {"PID_1": [10, 11], "PID_2": [12],
                                                             "MAT_3": [10, 11, 12]}
    assert d.check() == [] and d.unsupported == []
    for name, elems in (("n", [(1, 94, 1, 1, [1, 2, 5])]), ("i", [(1, 94, 1, 1, [1, 2, 5, 99])]),
                        ("dbl", [(1, 94, 1, 1, [1, 2, 5, 4]), (1, 91, 1, 1, [4, 5, 7])])):
        with pytest.raises(UnvError):
            read_unv(write(tmp_path, f"{name}.unv", ds164(1.0), ds2411(PLATE), ds2412(elems)))


# Order of I-DEAS by roles (corners c, midsides m) and edges of DeckData (order of VTK).
IDEAS = {
    92: ("tri6", ["c1", "m12", "c2", "m23", "c3", "m31"]),
    95: ("quad8", ["c1", "m12", "c2", "m23", "c3", "m34", "c4", "m41"]),
    118: ("tet10", ["c1", "m12", "c2", "m23", "c3", "m31", "m14", "m24", "m34", "c4"]),
    116: ("hex20", ["c1", "m12", "c2", "m23", "c3", "m34", "c4", "m41", "m15", "m26", "m37", "m48",
                    "c5", "m56", "c6", "m67", "c7", "m78", "c8", "m85"]),
    113: ("wedge15", ["c1", "m12", "c2", "m23", "c3", "m31", "m14", "m25", "m36", "c4", "m45",
                      "c5", "m56", "c6", "m64"]),
}
VTK_EDGES = {
    "tri6": [(0, 1), (1, 2), (2, 0)],
    "quad8": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "tet10": [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)],
    "hex20": [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5),
              (2, 6), (3, 7)],
    "wedge15": [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
}


def _quadratics(g, base):
    """One element of each quadratic type, random corners, midsides at the middle of the
    edges, written in the order of I-DEAS. Returns (nodes, elements, corners per element)."""
    nodes, elements, corners = {}, [], {}
    lab = base
    for k, (desc, (_t, roles)) in enumerate(IDEAS.items()):
        n_c = sum(r.startswith("c") for r in roles)
        c = (g.random((n_c, 3)) * 10 - 5).tolist()
        labels = {}
        for r in roles:
            lab += 1
            if r.startswith("c"):
                nodes[lab] = tuple(c[int(r[1]) - 1])
            else:
                a, b = int(r[1]) - 1, int(r[2]) - 1
                nodes[lab] = tuple((c[a][q] + c[b][q]) / 2 for q in range(3))
            labels[r] = lab
        elements.append((base + 100 + k, desc, 1, 1, [labels[r] for r in roles]))
        corners[base + 100 + k] = [labels[f"c{q}"] for q in range(1, n_c + 1)]
    return nodes, elements, corners


def test_quadratic_node_order(tmp_path):
    """U9 (property, on random draws: 4 seeds): a quadratic element written in the order of
    I-DEAS (corner, midside, corner...) is returned in the order of DeckData: the corners
    first, in the order of the file, then the midside of each VTK edge, checked by the
    coordinates (the exact middle of its two corners). Exponent D or E at random."""
    for seed in range(4):
        g = np.random.default_rng(seed)
        nodes, elements, corners = _quadratics(g, 1000 * (seed + 1))
        p = write(tmp_path, f"q{seed}.unv", ds164(1.0), ds2411(nodes, d=bool(seed % 2)),
                  ds2412(elements))
        d = read_unv(p)
        pos = {int(n): k for k, n in enumerate(d.node_ids.tolist())}
        types = {}
        for b in d.elements:
            for k, e in enumerate(b.ids.tolist()):
                types[e] = (b.type, b.connectivity[k].tolist())
        for lab, desc, *_ in elements:
            t, cn = types[lab]
            assert t == IDEAS[desc][0]
            n_c = len(corners[lab])
            assert cn[:n_c] == corners[lab], (desc, seed)
            for k, (a, b) in enumerate(VTK_EDGES[t]):
                m = d.coords[pos[cn[n_c + k]]]
                expected = (d.coords[pos[cn[a]]] + d.coords[pos[cn[b]]]) / 2
                assert np.allclose(m, expected, atol=1e-12), (desc, k, seed)
        assert d.check() == []


def test_permanent_groups(tmp_path):
    """U4: 2467 and 2477 (gmsh): entities of code 7 -> node_sets, code 8 -> element_sets,
    under the name of the group; a group without elements does not create an element set;
    another kind of entity is reported; unknown label or name already taken: UnvError."""
    groups = [("Edge", [(7, 1), (7, 4), (8, 10), (8, 12), (3, 1)]),
              ("Corners", [(7, 3), (7, 7)])]
    p = write(tmp_path, "g.unv", ds164(1.0), ds2411(PLATE), ds2412(ELEMS), ds2467(groups),
              ds2467([("  Top  ", [(7, 7), (7, 6), (8, 11)])], number=2477))
    d = read_unv(p)
    assert ids(d.node_sets["Edge"]) == [1, 4] and ids(d.element_sets["Edge"]) == [10, 12]
    assert ids(d.node_sets["Corners"]) == [3, 7] and "Corners" not in d.element_sets
    assert ids(d.node_sets["Top"]) == [6, 7] and ids(d.element_sets["Top"]) == [11]
    c = cards(d)
    assert c["2467"].count == 1 and c["2467"].reason == (
        "1 2467: entities other than nodes (7) and elements (8) not read")
    assert d.check() == []
    for name, grp in (("unk", [("X", [(7, 99)])]), ("taken", [("PID_1", [(7, 1)])]),
                      ("two", [("X", [(7, 1)]), ("X", [(7, 2)])])):
        with pytest.raises(UnvError):
            read_unv(write(tmp_path, f"{name}.unv", ds164(1.0), ds2411(PLATE), ds2412(ELEMS),
                           ds2467(grp)))


def test_beams_springs_masses(tmp_path):
    """U5 (D-018 point 1): beams (21 -> beam2, 11 -> bar2) with their orientation line;
    orientation node not read and reported (UNV_NOTES); springs (136 -> spring, 138 ->
    spring1) and mass (161 -> mass): blocks, connectivity read, property set."""
    elems = [(1, 21, 5, 1, [1, 2]), (2, 21, 5, 1, [2, 3]), (3, 11, 6, 1, [4, 5]),
             (4, 136, 7, 0, [5, 6]), (5, 138, 8, 0, [7]), (6, 161, 9, 0, [7])]
    d = read_unv(write(tmp_path, "p.unv", ds164(1.0), ds2411(PLATE), ds2412(elems)))
    assert [(b.type, b.source_type, b.property, b.connectivity.tolist()) for b in d.elements] == [
        ("beam2", "21", "PID_5", [[1, 2], [2, 3]]), ("bar2", "11", "PID_6", [[4, 5]]),
        ("spring", "136", "PID_7", [[5, 6]]), ("spring1", "138", "PID_8", [[7]]),
        ("mass", "161", "PID_9", [[7]])]
    c = cards(d)
    assert set(c) == {"21"} and c["21"].reason == "2 21: " + UNV_NOTES["21"]
    assert c["21"].count == 2 and d.check() == []


def test_unknown_type_and_options(tmp_path):
    """U6 (D-018 point 5): an unknown descriptor (122, rigid element) stops the reading:
    message of C3 (format "UNV", key "122", count, first occurrence file:line of its
    element, types read); element_map={"122": ...} reads it (without reporting it; wrong
    number of nodes: error; no effect on a descriptor of the table); skip_elements={"122"}
    removes it from the blocks and from the sets, and reports it (shared text)."""
    elems = ELEMS + [(20, 122, 0, 0, [1, 7]), (21, 122, 0, 0, [3, 7])]
    p = write(tmp_path, "r.unv", ds164(1.0), ds2411(PLATE), ds2412(elems),
              ds2467([("G", [(8, 10), (8, 20)])]))
    line = line_number(p, f"{20:10d}{122:10d}{0:10d}{0:10d}{7:10d}{2:10d}")
    with pytest.raises(ValueError) as e:
        read_unv(p)
    assert isinstance(e.value, UnvError)
    assert str(e.value) == unknown_element_message("UNV", {"122": (2, f"r.unv:{line}")},
                                                   ["91", "94"])
    r = R5_PATTERN.match(str(e.value))
    assert r and (r["fmt"], r["key"], r["n"], r["where"], r["read"]) == (
        "UNV", "122", "2", f"r.unv:{line}", "91, 94")
    m = read_unv(p, element_map={"122": "bar2", "94": "tri3"})
    assert [(b.type, b.source_type, ids(b.ids)) for b in m.elements] == [
        ("quad4", "94", [10, 11]), ("tri3", "91", [12]), ("bar2", "122", [20, 21])]
    assert m.unsupported == [] and ids(m.element_sets["G"]) == [10, 20]
    with pytest.raises(UnvError):
        read_unv(p, element_map={"122": "tri3"})
    with pytest.raises(TypeError):
        read_unv(p, element_map={122: "bar2"})
    s = read_unv(p, skip_elements=["122"])
    assert {b.source_type for b in s.elements} == {"94", "91"} and ids(s.element_sets["G"]) == [10]
    assert cards(s)["122"].reason == ("2 element(s) 122 skipped by skip_elements: absent from "
                                      "the mesh and from the sets")
    assert cards(s)["122"].count == 2
    assert cards(s)["122"].location == f"r.unv:{line}" and s.check() == []


def test_datasets_not_read(tmp_path):
    """U7 (D-018 point 4): nothing silent: one UnsupportedCard per dataset not read (151, 58,
    2420, binary 58b), first occurrence (number line), count, reason
    "<n> <dataset>: <text>" (UNV_REASONS, otherwise DEFAULT_REASON)."""
    p = write(tmp_path, "m.unv", dataset(151, ["t"]), ds164(1.0), ds2411(PLATE), ds2412(ELEMS),
              dataset(58, ["a"]), dataset(2420, ["r"]), dataset(58, ["b"]), dataset(9999, ["z"]),
              ["    -1", "    58b", "\x07", "    -1"])
    c = cards(read_unv(p))
    assert set(c) == {"151", "58", "2420", "9999"}
    assert c["151"].location == "m.unv:2" and c["151"].reason == "1 151: " + UNV_REASONS[151]
    assert c["58"].count == 3 and c["58"].reason == "3 58: " + UNV_REASONS[58]
    assert c["58"].location == f"m.unv:{line_number(p, '    58')}"
    assert c["9999"].reason == "1 9999: " + DEFAULT_REASON


def test_contract_and_registry(tmp_path):
    """U8: DeckData contract (schema 3): empty check(), two equal reads, file not modified,
    source (format "unv", path, empty files); read_deck picks this reader for the .unv
    extension; errors: UnvError is a ValueError."""
    p = write(tmp_path, "c.unv", ds164(1000.0), ds2411(PLATE), ds2412(ELEMS),
              ds2467([("Edge", [(7, 1), (8, 10)])]))
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    d = read_unv(p)
    assert isinstance(d, DeckData) and d.check() == []
    assert d.node_ids.dtype == np.int64 and d.coords.dtype == F64
    assert same(d, read_unv(p))
    assert d.source == {"format": "unv", "path": str(p), "files": []}
    assert d.instances == {} and d.assemblies == {} and d.surfaces == {}
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before
    from dyna_jax.exchange import read_deck
    assert same(read_deck(p), d)
    assert issubclass(UnvError, ValueError)


def test_shared_units():
    """C1 (D-018 point 3, shared text 3.10): merge_units of unv.py: None, string or dict;
    sorted merge with the units of the file; exact messages for the contradicting unit and
    for the missing length; wrong type, empty value: TypeError; unknown key: ValueError."""
    u = merge_units({"length": "m", "force": "N"}, {"length": "m", "time": "s"}, fmt="UNV",
                    name="m.unv")
    assert list(u.items()) == [("force", "N"), ("length", "m"), ("time", "s")]
    assert merge_units({}, "mm", fmt="UNV", name="m.unv") == {"length": "mm"}
    assert merge_units({"length": "mm"}, None, fmt="UNV", name="m.unv") == {"length": "mm"}
    with pytest.raises(ValueError) as e:
        merge_units({"length": "m"}, "mm", fmt="UNV", name="m.unv")
    assert str(e.value) == ("UNV: unit length of the file m.unv = 'm', units= gives 'mm': the "
                            "two differ; remove units= or fix the file (DeckData stays in the "
                            "units of the file)")
    with pytest.raises(ValueError) as e:
        merge_units({"force": "N"}, {"mass": "t"}, fmt="UNV", name="m.unv")
    assert str(e.value) == ("UNV: the file m.unv does not state the length unit; pass "
                            'units="mm" (or "m"...), the unit of the coordinates in the file')
    with pytest.raises(ValueError):
        merge_units({}, {"length": "mm", "len": "mm"}, fmt="UNV", name="m.unv")
    for bad in (1000, ("mm", "N"), {"length": ""}, {"length": 1.0}):
        with pytest.raises(TypeError):
            merge_units({}, bad, fmt="UNV", name="m.unv")


def test_shared_options_and_message():
    """C2, C3 (D-018 point 5, shared text 3.10): element_options of unv.py (non-empty string
    keys, no change of case; single string, non-iterable object, non-string key:
    TypeError; unknown neutral type, key in both: ValueError) and unknown_element_message
    (R5_PATTERN template to the character, one sentence per type, sorted, 'none' without a
    type read)."""
    assert element_options({"122": "bar2"}, ["120"]) == ({"122": "bar2"}, frozenset({"120"}))
    assert element_options() == ({}, frozenset())
    with pytest.raises(ValueError) as e:
        element_options({"122": "bar"})
    assert ", ".join(sorted(ELEMENT_TYPES)) in str(e.value)
    for args in (({122: "bar2"}, None), ({"": "bar2"}, None), ([("122", "bar2")], None),
                 (None, "122"), (None, 122), (None, {122})):
        with pytest.raises(TypeError):
            element_options(*args)
    with pytest.raises(ValueError):
        element_options({"122": "bar2"}, {"122"})
    neutral = ", ".join(sorted(ELEMENT_TYPES))
    m = unknown_element_message("UNV", {"122": (3, "a.unv:9"), "120": (1, "a.unv:4")},
                                ["94", "91", "94"])
    sentences = m.split("\n")
    assert sentences[0] == (
        "UNV: element type '120' unknown to dyna_jax (1 element(s), first occurrence a.unv:4); "
        "types read: 91, 94; what to do: convert it in the mesher (example: C3D27 -> C3D20), "
        "or element_map={'120': '<neutral type>'} if its geometry is that of a neutral type "
        f"({neutral}), or skip_elements={{'120'}} to skip it (reported)")
    assert len(sentences) == 2
    r = R5_PATTERN.match(sentences[1])
    assert r and (r["key"], r["n"], r["where"], r["read"], r["neutral"]) == (
        "122", "3", "a.unv:9", "91, 94", neutral)
    assert R5_PATTERN.match(
        unknown_element_message("UNV", {"9": (1, "b.unv:2")}, []))["read"] == "none"


# ----------------------------------------------------------------------------- EX2 (real)
def usecase(subdir):
    """Folder of the real data, or skip of the test."""
    here = Path(__file__).resolve()
    candidates = [Path(os.environ["HYTWIN_USECASES"])] if os.environ.get("HYTWIN_USECASES") else []
    candidates += [here.parents[4] / "usecase_exemple"]
    for c in candidates:
        if (c / subdir).is_dir():
            return c / subdir
    pytest.skip("real data missing (HYTWIN_USECASES)")


def test_ex2_real_unv(tmp_path):
    """U10 (R13): the measurement UNV of EX2 (16 MB, CRLF, 195 datasets 58): 195 nodes, 152
    quadrilaterals (descriptor 94) in one block PID_1, sets PID_1 and MAT_1, units m and N
    (SI 164); 151 and 58 reported; empty check(); node 1 at the coordinates of the file."""
    zip_ = usecase("structural_dynamic") / "p4fg6snh3r-1.zip"
    name = "DATASET #1/Complete Scan 3D/Scan_BB_50mV_glue80cNm_10Hz-2000Hz_H1Ref1Force.unv"
    with zipfile.ZipFile(zip_) as z:
        z.extract(name, tmp_path)
    d = read_unv(tmp_path / name)
    assert d.n_nodes == 195 and d.units == {"force": "N", "length": "m"}
    assert [(b.type, b.source_type, b.property, int(b.ids.size)) for b in d.elements] == [
        ("quad4", "94", "PID_1", 152)]
    assert sorted(d.element_sets) == ["MAT_1", "PID_1"]
    c = cards(d)
    assert set(c) == {"151", "58"} and c["58"].count == 195 and c["151"].location.endswith(":2")
    assert ids(d.node_ids)[0] == 1
    assert d.coords[0].tolist() == [3.1912896037101746e-01, 1.6545749967917800e-03,
                                    3.2518506050109863e-03]
    assert d.check() == []
