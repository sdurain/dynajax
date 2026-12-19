"""Tests added to the WP139 work package (UNV mesh reader): cases little covered by acceptance.

Each test cites the requirement of the work package sheet (FICHE_WP139.md, section 6: C1 to
C3, U1 to U10). The files are written with fixed widths, as I-DEAS, Salome and gmsh write
them; the I-DEAS order of the quadratic elements is respected (corner, midside, corner,
midside...).
"""
from pathlib import Path

import pytest

from dyna_jax.exchange._unv import UnvError, read_datasets, read_unv

PLATE = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (2.0, 0.0, 0.0), 4: (0.0, 1.0, 0.0),
         5: (1.0, 1.0, 0.0), 6: (2.0, 1.0, 0.0), 7: (1.0, 2.0, 0.0)}
ELEMS = [(10, 94, 1, 1, [1, 2, 5, 4]), (11, 91, 1, 1, [4, 5, 7])]
BEAMS = {11, 21, 22, 23, 24, 31, 32}


def dataset(number, lines):
    """Delimiter, number (I6), data, delimiter."""
    return ["    -1", f"{number:>6}", *lines, "    -1"]


def ds164(factor, force=1.0):
    l2 = f"{factor:25.16E}{force:25.16E}{1.0:25.16E}"
    return dataset(164, [f"{1:10d}{'METRIC_ABS_(SI)':<20}{2:10d}", l2, f"{0.0:25.16E}"])


def ds2411(nodes, csys=1):
    lines = []
    for i, (x, y, z) in nodes.items():
        lines.append(f"{i:10d}{csys:10d}{1:10d}{11:10d}")
        lines.append(f"{x:25.16E}{y:25.16E}{z:25.16E}")
    return dataset(2411, lines)


def ds2412(elements):
    lines = []
    for lab, desc, pid, mid, nn in elements:
        lines.append(f"{lab:10d}{desc:10d}{pid:10d}{mid:10d}{7:10d}{len(nn):10d}")
        if desc in BEAMS:
            lines.append(f"{0:10d}{1:10d}{1:10d}")
        for k in range(0, len(nn), 8):
            lines.append("".join(f"{n:10d}" for n in nn[k:k + 8]))
    return dataset(2412, lines)


def ds2467(groups, number=2467):
    lines = []
    for k, (name, ent) in enumerate(groups, start=1):
        lines.append("".join(f"{v:10d}" for v in (k, 0, 0, 0, 0, 0, 0, len(ent))))
        lines.append(name)
        for q in range(0, len(ent), 2):
            lines.append("".join(f"{c:10d}{t:10d}{0:10d}{0:10d}" for c, t in ent[q:q + 2]))
    return dataset(number, lines)


def write(folder, name, *datasets):
    p = Path(folder) / name
    p.write_text("".join(l + "\n" for s in datasets for l in s), encoding="ascii")
    return p


def ids(t):
    return [int(x) for x in t.tolist()]


def cards(deck):
    return {u.card: u for u in deck.unsupported}


def line_number(path, text):
    """Number (from 1) of the first line of the file equal to text."""
    return 1 + Path(path).read_text().split("\n").index(text)


def labels_of(roles):
    """{role: label}, labels 1, 2, ... in the given order."""
    return {r: i for i, r in enumerate(roles, start=1)}


# --------------------------------------------------------------------- U3, U9
def test_hex20_nodes_on_three_lines(tmp_path):
    """U3, U9: a 20-node hexahedron (116) has its nodes on three lines (8, 8, 4); the I-DEAS
    order (rings) is returned in the order of DeckData: corners, then midsides of the VTK
    edges."""
    roles = ["c1", "m12", "c2", "m23", "c3", "m34", "c4", "m41", "m15", "m26", "m37", "m48",
             "c5", "m56", "c6", "m67", "c7", "m78", "c8", "m85"]
    expected = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "m12", "m23", "m34", "m41",
                "m56", "m67", "m78", "m85", "m15", "m26", "m37", "m48"]
    lb = labels_of(roles)
    nodes = {lb[r]: (float(i), 0.0, 0.0) for i, r in enumerate(roles, start=1)}
    p = write(tmp_path, "hex20.unv", ds164(1.0), ds2411(nodes),
              ds2412([(7, 116, 1, 1, [lb[r] for r in roles])]))
    d = read_unv(p)
    b = d.elements[0]
    assert (b.type, b.source_type, int(b.ids.size)) == ("hex20", "116", 1)
    assert b.connectivity.tolist() == [[lb[r] for r in expected]]
    assert d.check() == []


def test_wedge15_nodes_on_two_lines(tmp_path):
    """U3, U9: a 15-node wedge (113) has its nodes on two lines (8 + 7); the I-DEAS order is
    returned in the order of DeckData (wedge included)."""
    roles = ["c1", "m12", "c2", "m23", "c3", "m31", "m14", "m25", "m36", "c4", "m45", "c5",
             "m56", "c6", "m64"]
    expected = ["c1", "c2", "c3", "c4", "c5", "c6", "m12", "m23", "m31", "m45", "m56", "m64",
                "m14", "m25", "m36"]
    lb = labels_of(roles)
    nodes = {lb[r]: (float(i), 0.0, 0.0) for i, r in enumerate(roles, start=1)}
    p = write(tmp_path, "wedge15.unv", ds164(1.0), ds2411(nodes),
              ds2412([(7, 113, 1, 1, [lb[r] for r in roles])]))
    d = read_unv(p)
    b = d.elements[0]
    assert (b.type, b.source_type) == ("wedge15", "113")
    assert b.connectivity.tolist() == [[lb[r] for r in expected]]
    assert d.check() == []


def test_dataset_2412_cut_or_badly_split(tmp_path):
    """U3: a dataset 2412 that closes before the node lines of its element raises a UnvError
    that names file:line of the element; so does a node line with the wrong number of tokens
    (even if the total would be right)."""
    header = f"{20:10d}{94:10d}{1:10d}{1:10d}{7:10d}{4:10d}"
    p = write(tmp_path, "cut.unv", ds164(1.0), ds2411(PLATE),
              ["    -1", "    2412", header, "    -1"])
    with pytest.raises(UnvError) as e:
        read_unv(p)
    assert f"cut.unv:{line_number(p, header)}" in str(e.value)
    # a 10-node tetrahedron written on a single line (10 tokens instead of 8)
    bad = f"{21:10d}{118:10d}{1:10d}{1:10d}{7:10d}{10:10d}"
    p = write(tmp_path, "tokens.unv", ds164(1.0), ds2411(PLATE),
              ["    -1", "    2412", bad,
               "".join(f"{n:10d}" for n in [1, 2, 3, 4, 5, 6, 7, 4, 5, 6]),
               "    -1"])
    line = line_number(p, bad)
    with pytest.raises(UnvError) as e:
        read_unv(p)
    assert f"tokens.unv:{line}" in str(e.value)


# --------------------------------------------------------------------- U4, U6
def test_group_cites_a_skipped_element(tmp_path):
    """U4, U6: a group 2467 that cites an element of skip_elements loses it without error
    (the other entities remain); the skipped descriptor is reported with its count and the
    line 1 of its first element."""
    header = f"{20:10d}{122:10d}{0:10d}{0:10d}{7:10d}{2:10d}"
    p = write(tmp_path, "g.unv", ds164(1.0), ds2411(PLATE),
              ds2412(ELEMS + [(20, 122, 0, 0, [1, 7])]),
              ds2467([("G", [(7, 1), (7, 6), (8, 10), (8, 20)])]))
    d = read_unv(p, skip_elements={"122"})
    assert ids(d.node_sets["G"]) == [1, 6] and ids(d.element_sets["G"]) == [10]
    assert [b.source_type for b in d.elements] == ["94", "91"]
    c = cards(d)
    assert c["122"].count == 1 and c["122"].location == f"g.unv:{line_number(p, header)}"
    assert d.check() == []


def test_skip_counts_over_two_datasets_2412(tmp_path):
    """U6: skip_elements counts the elements written in all the datasets 2412 of the file
    (first occurrence = first line) and keeps their nodes."""
    header = f"{10:10d}{94:10d}{1:10d}{1:10d}{7:10d}{4:10d}"
    p = write(tmp_path, "s.unv", ds164(1.0), ds2411(PLATE), ds2412(ELEMS),
              ds2412([(20, 94, 1, 1, [2, 3, 6, 5])]),
              ds2467([("G", [(8, 10), (8, 20)])]))
    d = read_unv(p, skip_elements={"94"})
    assert ids(d.node_ids) == list(PLATE)
    assert [b.source_type for b in d.elements] == ["91"]
    assert "G" not in d.element_sets and "G" not in d.node_sets
    c = cards(d)
    assert set(c) == {"94"} and c["94"].count == 2
    assert c["94"].location == f"s.unv:{line_number(p, header)}"
    assert c["94"].reason == ("2 element(s) 94 skipped by skip_elements: absent from the "
                              "mesh and from the sets")
    assert d.check() == []


# --------------------------------------------------------------------- U2
def test_164_inches_and_pound_force(tmp_path):
    """U2 (D-018 point 3): 164 names its units by their factors (file units per SI unit):
    1/0.0254 -> in, 1/4.4482216152605 -> lbf."""
    p = write(tmp_path, "us.unv", ds164(1 / 0.0254, force=1 / 4.4482216152605),
              ds2411(PLATE), ds2412(ELEMS))
    assert read_unv(p).units == {"force": "lbf", "length": "in"}


def test_two_datasets_2411(tmp_path):
    """U2: the datasets 2411 follow one another in the order of the file (labels kept) and
    an element can cite a node of the second one; a label duplicated from one dataset to the
    other raises a UnvError."""
    p = write(tmp_path, "n2.unv", ds164(1.0), ds2411({1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0)}),
              ds2411({3: (2.0, 0.0, 0.0), 4: (0.0, 1.0, 0.0), 5: (1.0, 1.0, 0.0)}),
              ds2412([(10, 94, 1, 1, [1, 3, 5, 4])]))
    d = read_unv(p)
    assert ids(d.node_ids) == [1, 2, 3, 4, 5]
    assert d.elements[0].connectivity.tolist() == [[1, 3, 5, 4]]
    p = write(tmp_path, "dup.unv", ds164(1.0), ds2411({1: (0.0, 0.0, 0.0)}),
              ds2411({1: (1.0, 0.0, 0.0)}))
    with pytest.raises(UnvError) as e:
        read_unv(p)
    assert "dup.unv:" in str(e.value) and "duplicate" in str(e.value)


def test_dataset_order_does_not_matter(tmp_path):
    """U2, U3, U4: the reading goes by kind of dataset: a 2412 and a 2467 placed before the
    2411 are still read (nodes and elements known before they are checked)."""
    p = write(tmp_path, "order.unv", ds164(1.0), ds2412(ELEMS),
              ds2467([("G", [(7, 1), (8, 10)])]), ds2411(PLATE))
    d = read_unv(p)
    assert ids(d.node_ids) == list(PLATE)
    assert ids(d.node_sets["G"]) == [1] and ids(d.element_sets["G"]) == [10]
    assert d.check() == []


# --------------------------------------------------------------------- U1, U7
def test_opening_delimiter_without_number(tmp_path):
    """U1: an opening delimiter at the end of the file, with or without a final newline, is
    an 'unreadable dataset number' at the missing line; two delimiters in a row do not make
    a dataset (the first -1 is not a number)."""
    p = tmp_path / "no_newline.unv"
    p.write_text("    -1", encoding="ascii")
    with pytest.raises(UnvError) as e:
        read_datasets(p)
    assert str(e.value) == "no_newline.unv:2: unreadable dataset number"
    p = tmp_path / "two.unv"
    p.write_text("    -1\n    -1\n", encoding="ascii")
    with pytest.raises(UnvError) as e:
        read_datasets(p)
    assert str(e.value) == "two.unv:2: unreadable dataset number"


def test_binary_dataset_reported(tmp_path):
    """U7: a binary dataset (2411b) is reported as a dataset not read of its number, even if
    this number is read as text in another dataset; its lines are not interpreted."""
    p = write(tmp_path, "b.unv", ds164(1.0), ds2411(PLATE),
              ["    -1", "   2411b", "\x01\x02binary", "    -1"])
    d = read_unv(p)
    assert ids(d.node_ids) == list(PLATE) and d.elements == []
    c = cards(d)
    assert set(c) == {"2411"} and c["2411"].count == 1
