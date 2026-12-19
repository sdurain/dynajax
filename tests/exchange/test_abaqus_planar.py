"""Planar continuum cards of an Abaqus deck: CPE, CPS and CAX with 3, 4, 6 and 8 nodes (step E of the
the app plan ``docs/plans/2026-11-20-contact-hertz.md``).

They are read as the planar cells tri3, quad4, tri6, quad8 (node order of Abaqus kept), their hypothesis is
reported in ``unsupported`` and declared in code (``Setup.elements(..., formulation=...)``), and their face
labels S1..S4 are edges. The expectations are written by hand: the element list from the Abaqus element
library ("Two-dimensional solid element library"), the edge nodes from its face table (face k = corners k,
k + 1), the matrices from the same mesh built without the file.
"""
import textwrap
from pathlib import Path

import numpy as np
import pytest

from box import rectangle
from dyna_jax.elements import reference_element, segment
from dyna_jax.exchange import FACES, read_deck
from dyna_jax.exchange._abaqus import (
    ABAQUS_ELEMENTS,
    EDGE_LABELS,
    ELEMENT_NOTES,
    FACE_LABELS,
    PLANAR_HYPOTHESES,
    _FORMULATION,
    AbaqusInpError,
    read_abaqus_inp,
)
from dyna_jax.model import Mesh, Setup
from helpers import STEEL

#: The planar continuum stress elements of the Abaqus library with 3, 4, 6 and 8 nodes (Standard and
#: Explicit): plane strain, plane stress (no hybrid form), axisymmetric.
LIBRARY = {
    "plane_strain": ["CPE3", "CPE3H", "CPE4", "CPE4H", "CPE4I", "CPE4IH", "CPE4R", "CPE4RH", "CPE6", "CPE6H",
                     "CPE6M", "CPE6MH", "CPE8", "CPE8H", "CPE8R", "CPE8RH"],
    "plane_stress": ["CPS3", "CPS4", "CPS4I", "CPS4R", "CPS6", "CPS6M", "CPS8", "CPS8R"],
    "axisymmetric": ["CAX3", "CAX3H", "CAX4", "CAX4H", "CAX4I", "CAX4IH", "CAX4R", "CAX4RH", "CAX6", "CAX6H",
                     "CAX6M", "CAX6MH", "CAX8", "CAX8H", "CAX8R", "CAX8RH"],
}
NEUTRAL = {"3": "tri3", "4": "quad4", "6": "tri6", "8": "quad8"}
CORNERS = {"tri3": 3, "tri6": 3, "quad4": 4, "quad8": 4}
#: Abaqus card of each planar cell, per hypothesis, for the decks written from a mesh.
CARDS = {"plane_strain": {"quad4": "CPE4R", "tri3": "CPE3", "quad8": "CPE8R", "tri6": "CPE6M"},
         "plane_stress": {"quad4": "CPS4", "tri3": "CPS3", "quad8": "CPS8", "tri6": "CPS6"},
         "axisymmetric": {"quad4": "CAX4I", "tri3": "CAX3H", "quad8": "CAX8", "tri6": "CAX6"}}


def write_deck(directory, name, text):
    """Write a deck (dedented text) and return its path."""
    p = Path(directory) / name
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="ascii")
    return p


def cards_of(deck):
    return {u.card: u for u in deck.unsupported}


def deck_of_mesh(path, mesh, cards, surfaces=None):
    """Write ``mesh`` as a flat Abaqus deck: nodes 1..n with two coordinates (repr: exact), one *ELEMENT per
    cell type (card of ``cards``), cells numbered 1..n_cells in the order of ``mesh.cells``, its node sets,
    and ``surfaces = {name: (cell indices, label)}``."""
    lines = ["*Heading", "planar deck written by the test", "*Node"]
    lines += [f"{k + 1}, {float(x)!r}, {float(y)!r}" for k, (x, y, _) in enumerate(mesh.nodes)]
    first = 1
    for cell_type, conn in mesh.cells.items():
        lines.append(f"*Element, type={cards[cell_type]}, elset=PLATE")
        lines += [f"{first + k}, " + ", ".join(str(n + 1) for n in cell) for k, cell in enumerate(conn)]
        first += conn.shape[0]
    for name, ids in mesh.node_sets.items():
        lines.append(f"*Nset, nset={name}")
        lines += [", ".join(str(n + 1) for n in ids[k:k + 16]) for k in range(0, len(ids), 16)]
    for name, (cells, label) in (surfaces or {}).items():
        lines.append(f"*Elset, elset={name}-CELLS")
        lines += [", ".join(str(c + 1) for c in cells[k:k + 16]) for k in range(0, len(cells), 16)]
        lines += [f"*Surface, name={name}", f"{name}-CELLS, {label}"]
    lines += ["*Solid Section, elset=PLATE, material=STEEL", "0.01,"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


# ----------------------------------------------------------------------------- the tables
def test_planar_types_and_notes():
    """Every planar continuum element of the library is read as the planar cell of its node count, its
    hypothesis is that of its family, and its note names that hypothesis (with the thickness in plane); a
    variant (R, H, I, M) also says that the formulation is that of dyna_jax; no 3D or shell type is planar."""
    expected = {t: h for h, types in LIBRARY.items() for t in types}
    assert PLANAR_HYPOTHESES == expected
    for t, h in expected.items():
        assert ABAQUS_ELEMENTS[t] == NEUTRAL[t[3]], t
        note = ELEMENT_NOTES[t]
        assert f'formulation="{h}"' in note and "Setup.elements" in note, t
        assert ("thickness=" in note) == (h != "axisymmetric"), t
        assert note.startswith(_FORMULATION + "; ") == (len(t) > 4), t
    for t in ("C3D8", "S4", "S4R", "STRI65", "R3D4", "S8R"):
        assert t not in PLANAR_HYPOTHESES


def test_edge_labels_are_the_abaqus_faces():
    """Abaqus face k of a planar element is the edge from corner k to the next one (the last back to corner
    1); EDGE_LABELS sends it to the edge of FACES with these corners. The shell labels stay as they were."""
    for t, n in CORNERS.items():
        assert sorted(EDGE_LABELS[t]) == [f"S{k}" for k in range(1, n + 1)]
        for k in range(1, n + 1):
            assert FACES[t][EDGE_LABELS[t][f"S{k}"]] == (k - 1, k % n), (t, k)
        assert FACE_LABELS[t] == {"SPOS": -1, "SNEG": -2}


# ----------------------------------------------------------------------------- reading
def test_flat_planar_deck(tmp_path):
    """Nodes written with two coordinates (z = 0); one block per card, neutral type by node count, node
    order kept (no permutation), source_type kept; one card per type in unsupported, counted per element,
    with its note; the section is reported as before; check() is empty."""
    p = write_deck(tmp_path, "planar.inp", """
        *Node
        1, 0., 0.
        2, 2., 0.
        3, 2., 1.
        4, 0., 1.
        5, 1., 0.
        6, 2., 0.5
        7, 1., 1.
        8, 0., 0.5
        9, 3., 0.
        *Element, type=CPE3, elset=TRI
        1, 2, 9, 3
        *Element, type=CPE4R, elset=QUAD
        2, 1, 2, 3, 4
        3, 1, 2, 3, 4
        *Element, type=CAX8RH
        4, 1, 2, 3, 4, 5, 6, 7, 8
        *Element, type=CPS6M
        5, 1, 2, 4, 5, 7, 8
        *Solid Section, elset=QUAD, material=STEEL
        1.,
        """)
    d = read_abaqus_inp(p, units="mm")
    assert [(b.type, b.source_type, b.ids.tolist()) for b in d.elements] == [
        ("tri3", "CPE3", [1]), ("quad4", "CPE4R", [2, 3]), ("quad8", "CAX8RH", [4]), ("tri6", "CPS6M", [5])]
    assert d.elements[2].connectivity.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert d.elements[3].connectivity.tolist() == [[1, 2, 4, 5, 7, 8]]
    assert np.array_equal(d.coords[:, 2], np.zeros(9)) and d.coords[8].tolist() == [3.0, 0.0, 0.0]
    c = cards_of(d)
    for t, count, line in (("CPE3", 1, 11), ("CPE4R", 2, 13), ("CAX8RH", 1, 16), ("CPS6M", 1, 18)):
        assert c[t].count == count and c[t].location == f"planar.inp:{line}", t
        assert c[t].reason == f"{count} {t}: {ELEMENT_NOTES[t]}"
    assert c["CPE3"].reason == ('1 CPE3: plane strain: declare formulation="plane_strain" in Setup.elements, '
                                "and thickness= that of its *SOLID SECTION (1 by default)")
    assert "*SOLID SECTION" in c and d.element_sets["QUAD"].tolist() == [2, 3]
    assert d.check() == []


def test_planar_surfaces(tmp_path):
    """S1..S4 of a planar element are its edges: the rows give the edge of FACES whose corners are those
    of the Abaqus face, its outward normal (the tangent turned clockwise) leaves the cell. In the same deck a
    shell S4 keeps SPOS -> -1: the labels follow the Abaqus type, not the neutral one."""
    p = write_deck(tmp_path, "faces.inp", """
        *Node
        1, 0., 0.
        2, 2., 0.
        3, 2.5, 1.
        4, 0., 1.5
        5, 1., 0.
        6, 2.25, 0.5
        7, 1.25, 1.25
        8, 0., 0.75
        9, 1., 0.75
        *Element, type=CPE4, elset=Q4
        1, 1, 2, 3, 4
        *Element, type=CPS3, elset=T3
        2, 1, 2, 3
        *Element, type=CAX8R, elset=Q8
        3, 1, 2, 3, 4, 5, 6, 7, 8
        *Element, type=CPE6H, elset=T6
        4, 1, 2, 4, 5, 9, 8
        *Element, type=S4, elset=SHELL
        5, 1, 2, 3, 4
        *Surface, name=SQ4
        Q4, S1
        Q4, S2
        Q4, S3
        Q4, S4
        *Surface, name=ST3
        T3, S1
        T3, S2
        T3, S3
        *Surface, name=SQ8
        Q8, S1
        Q8, S2
        Q8, S3
        Q8, S4
        *Surface, name=ST6
        T6, S1
        T6, S2
        T6, S3
        *Surface, name=MIXED
        SHELL, SPOS
        Q4, S2
        """)
    d = read_abaqus_inp(p, units="mm")
    conn = {int(e): (b.type, b.connectivity[k].tolist()) for b in d.elements for k, e in enumerate(b.ids.tolist())}
    xy = {int(n): d.coords[k, :2] for k, n in enumerate(d.node_ids.tolist())}
    for name, eid in (("SQ4", 1), ("ST3", 2), ("SQ8", 3), ("ST6", 4)):
        t, c = conn[eid]
        n = CORNERS[t]
        rows = d.surfaces[name].tolist()
        assert rows == [[eid, k] for k in range(n)], name
        center = np.mean([xy[i] for i in c[:n]], axis=0)
        for k, (_, f) in enumerate(rows):
            a, b = (c[j] for j in FACES[t][f])
            assert (a, b) == (c[k], c[(k + 1) % n]), (name, k)          # Abaqus face k + 1: corners k + 1, k + 2
            tangent = xy[b] - xy[a]
            normal = np.array([tangent[1], -tangent[0]])
            assert float(normal @ ((xy[a] + xy[b]) / 2 - center)) > 0, (name, k)
    assert d.surfaces["MIXED"].tolist() == [[5, -1], [1, 1]]
    assert d.check() == []


@pytest.mark.parametrize("card, nodes, label", [
    ("CPE4", "1, 2, 3, 4", "SPOS"), ("CPE3", "1, 2, 3", "S4"), ("CAX6", "1, 2, 4, 5, 9, 8", "S4"),
    ("CPS8R", "1, 2, 3, 4, 5, 6, 7, 8", "S5")])
def test_impossible_planar_faces(tmp_path, card, nodes, label):
    """A shell label on a planar element, S4 on a triangle, S5 on a quadrilateral: AbaqusInpError that names
    the Abaqus type and the cell it is read as."""
    p = write_deck(tmp_path, "bad.inp", f"""
        *Node
        1, 0., 0.
        2, 1., 0.
        3, 1., 1.
        4, 0., 1.
        5, 0.5, 0.
        6, 1., 0.5
        7, 0.5, 1.
        8, 0., 0.5
        9, 0.5, 0.5
        *Element, type={card}
        1, {nodes}
        *Surface, name=X
        1, {label}
        """)
    with pytest.raises(AbaqusInpError, match=rf"face {label} impossible for element 1 \({card}, read as "
                                             rf"{ABAQUS_ELEMENTS[card]}\)"):
        read_abaqus_inp(p, units="mm")


def test_planar_family_read_through_element_map(tmp_path):
    """A planar card outside the table (coupled temperature-displacement CPE4T) read through element_map
    as quad4 takes the edge labels of its family: S3 is the edge 3-4, SPOS is refused; it is not in
    PLANAR_HYPOTHESES (no note: element_map types are not reported)."""
    text = """
        *Node
        1, 0., 0.
        2, 1., 0.
        3, 1., 1.
        4, 0., 1.
        *Element, type=CPE4T
        1, 1, 2, 3, 4
        *Surface, name=X
        1, {label}
        """
    d = read_abaqus_inp(write_deck(tmp_path, "s3.inp", text.format(label="S3")), units="mm",
                        element_map={"CPE4T": "quad4"})
    assert d.surfaces["X"].tolist() == [[1, 2]] and FACES["quad4"][2] == (2, 3)
    assert "CPE4T" not in PLANAR_HYPOTHESES and "CPE4T" not in cards_of(d) and d.check() == []
    with pytest.raises(AbaqusInpError, match=r"face SPOS impossible for element 1 \(CPE4T, read as quad4\)"):
        read_abaqus_inp(write_deck(tmp_path, "spos.inp", text.format(label="SPOS")), units="mm",
                        element_map={"CPE4T": "quad4"})


def test_planar_surfaces_of_instances(tmp_path):
    """Deck with parts: a CAX4 part instantiated twice (the second translated along the axis); a surface of
    the part (one per instance, ids offset) and one of the assembly through ``I.set`` tokens take the edge
    labels; the coordinates are placed as in 3D, z stays 0."""
    p = write_deck(tmp_path, "parts.inp", """
        *Part, name=Ring
        *Node
        1, 1., 0.
        2, 2., 0.
        3, 2., 1.
        4, 1., 1.
        *Element, type=CAX4
        1, 1, 2, 3, 4
        *Elset, elset=ALL
        1
        *Surface, name=OUTER
        ALL, S2
        *End Part
        *Assembly, name=A
        *Instance, name=R-1, part=Ring
        *End Instance
        *Instance, name=R-2, part=Ring
        0., 1., 0.
        *End Instance
        *Surface, name=CONTACT
        R-1.ALL, S3
        R-2.ALL, S1
        *End Assembly
        """)
    d = read_abaqus_inp(p, units="mm")
    assert d.surfaces["R-1.OUTER"].tolist() == [[1, 1]] and d.surfaces["R-2.OUTER"].tolist() == [[2, 1]]
    assert d.surfaces["CONTACT"].tolist() == [[1, 2], [2, 0]]
    assert d.coords[4:].tolist() == [[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 2.0, 0.0], [1.0, 2.0, 0.0]]
    assert cards_of(d)["CAX4"].count == 1 and d.check() == []


# ----------------------------------------------------------------------------- to the computation
@pytest.mark.parametrize("hypothesis", sorted(LIBRARY))
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_deck_gives_the_structure_of_its_mesh(tmp_path, hypothesis, order):
    """A mixed quad + tri mesh written as a deck of CPE, CPS or CAX cards, read by read_deck: Mesh.from_deck
    gives the same nodes, cells and sets, and a Setup with the hypothesis declared in code the same K and M as
    the mesh built directly (to round-off). Without the hypothesis the section refuses the planar cells: the
    card did not set it."""
    mesh = rectangle(4, 3, 2.0, 1.5, origin=(0.5, -0.5), tri_from_x=1.6)
    mesh = mesh.with_degree(2) if order == "quadratic" else mesh
    cards = CARDS[hypothesis]
    deck = read_deck(deck_of_mesh(tmp_path / "plate.inp", mesh, cards), units="m")
    read = Mesh.from_deck(deck)
    assert np.array_equal(read.nodes, mesh.nodes)
    assert list(read.cells) == list(mesh.cells)
    for t in mesh.cells:
        assert np.array_equal(read.cells[t], mesh.cells[t]), t
    for name in mesh.node_sets:
        assert np.array_equal(read.node_sets[name], mesh.node_sets[name]), name
    assert {PLANAR_HYPOTHESES[b.source_type] for b in deck.elements} == {hypothesis}
    assert {u.card for u in deck.unsupported} == set(cards[t] for t in mesh.cells) | {"*HEADING", "*SOLID SECTION"}
    thickness = {} if hypothesis == "axisymmetric" else {"thickness": 0.01}

    def built(mesh):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("plate", formulation=hypothesis, **thickness)
        setup.displacement("held", nodes="y0", y=0.0)
        return setup.build()

    direct, from_file = built(mesh), built(read)
    for matrix in ("stiffness", "mass"):
        expected = np.asarray(getattr(direct, matrix)().todense())
        got = np.asarray(getattr(from_file, matrix)().todense())
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13 * np.abs(expected).max(), err_msg=matrix)
    bare = Setup(read)
    bare.material("steel", **STEEL)
    with pytest.raises(ValueError, match="planar cells need a formulation"):
        bare.build()


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_surface_gives_the_facets(tmp_path, order):
    """An Abaqus surface S3 on the top row of quadrilaterals (corners 3-4 at y = ly) becomes, through FACES
    and the facets of the skin (`Mesh.boundary`), the facets of the top edge: outward normal (0, 1) at every
    point and total measure lx (per unit thickness: the thickness is a value of the section)."""
    lx, ly = 2.0, 1.0
    mesh = rectangle(5, 2, lx, ly)
    mesh = mesh.with_degree(2) if order == "quadratic" else mesh
    (cell_type, conn), = mesh.cells.items()
    top = np.flatnonzero(mesh.nodes[conn[:, :4], 1].max(axis=1) == ly)
    assert top.size == 5
    deck = read_deck(deck_of_mesh(tmp_path / "top.inp", mesh, CARDS["plane_stress"], {"TOP": (top, "S3")}),
                     units="m")
    read = Mesh.from_deck(deck)
    rows = deck.surfaces["TOP"]
    assert rows[:, 1].tolist() == [2] * top.size
    skin = read.boundary()
    (facet_type, facets), = skin.facets.items()
    ref = reference_element(facet_type)
    total = 0.0
    for eid, face in rows.tolist():
        cell = np.flatnonzero(read.cell_ids == eid)[0]
        x_e = read.nodes[facets[(skin.cell == cell) & (skin.side == face)][0], :2]
        assert np.allclose(x_e[:, 1], ly, rtol=0, atol=1e-15)
        dS, normal = segment.geometry(ref, x_e, "plane_stress")
        np.testing.assert_allclose(np.asarray(normal), np.tile([0.0, 1.0], (ref.weights.shape[0], 1)), atol=1e-15)
        total += float(np.sum(dS))
    assert total == pytest.approx(lx, rel=1e-13)
