"""Additional tests of WP140 (not supplied): the cases that the spec sheet asks for in section 5.

Spec sheet WP140, section 5: binary MSH 2.2 with groups; 20-node MED hexahedron (order of
``MED_ORDER``); interface between two volumes of different groups (facet stored under the
smallest id); ``skip_elements`` on a facet; MED with node families only; two physical groups
with the same name and different dimensions. The public tests stay in
``test_meshio_acceptance.py`` (protected, not modified).
"""
from pathlib import Path

import meshio
import numpy as np

from dyna_jax.exchange.deck import FACES
from dyna_jax.exchange._meshio import read_meshio

#: gmsh MSH 2.2 type codes, for the files written by hand.
GMSH_TYPES = {"line": 1, "triangle": 2, "quad": 3, "tetra": 4, "hexahedron": 5, "vertex": 15}

#: MED node order, recorded with gmsh 4.15.2 (the test does not import the table of the
#: module: it writes the cells in the order of the MED file and checks what is read back).
MED = {"tetra": (0, 2, 1, 3), "hexahedron": (0, 3, 2, 1, 4, 7, 6, 5),
       "hexahedron20": (0, 3, 2, 1, 4, 7, 6, 5, 11, 10, 9, 8, 15, 14, 13, 12, 16, 19, 18, 17)}

#: Two hexahedra that share their face x = 1 (nodes 2, 3, 6, 7), plus its quadrilateral.
INTERFACE_NODES = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
                   5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1),
                   9: (2, 0, 0), 10: (2, 1, 0), 11: (2, 1, 1), 12: (2, 0, 1)}
INTERFACE_CELLS = [("hexahedron", 1, [1, 2, 3, 4, 5, 6, 7, 8]),
                   ("hexahedron", 2, [2, 9, 10, 3, 6, 12, 11, 7]),
                   ("quad", 3, [2, 6, 7, 3])]
INTERFACE_NAMES = [(3, 1, "Block1"), (3, 2, "Block2"), (2, 3, "Interface")]


def msh22(folder, name, nodes, cells, names=()):
    """MSH 2.2 ASCII written by hand: nodes {id: (x, y, z)}, cells [(meshio type,
    physical tag, [nodes])] (geometric tag 1), names [(dim, tag, name)]."""
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    if names:
        lines += ["$PhysicalNames", str(len(names))]
        lines += [f'{d} {t} "{n}"' for d, t, n in names] + ["$EndPhysicalNames"]
    lines += ["$Nodes", str(len(nodes))]
    lines += [f"{i} {x!r} {y!r} {z!r}" for i, (x, y, z) in nodes.items()]
    lines += ["$EndNodes", "$Elements", str(len(cells))]
    for k, (t, phys, nn) in enumerate(cells, start=1):
        lines.append(" ".join(str(v) for v in (k, GMSH_TYPES[t], 2, phys, 1, *nn)))
    lines += ["$EndElements"]
    p = Path(folder) / name
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return p


def ids(t):
    return [int(v) for v in t.tolist()]


def test_gmsh22_binary_groups(tmp_path):
    """Section 5: binary MSH 2.2 written by meshio, with physical groups: blocks, groups of
    each cell, node and element sets, surface; the binary file gives the same DeckData as the
    ASCII one (M1)."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0]], float)
    m = meshio.Mesh(
        pts, [("tetra", np.array([[0, 1, 2, 3]])), ("triangle", np.array([[0, 2, 1]])),
              ("line", np.array([[4, 5]]))],
        cell_data={"gmsh:physical": [np.array([7]), np.array([9]), np.array([11])]},
        field_data={"Solid": np.array([7, 3]), "Face": np.array([9, 2]),
                    "Edge": np.array([11, 1])})
    p = tmp_path / "bin.msh"
    meshio.write(p, m, file_format="gmsh22", binary=True)
    d = read_meshio(p, units="mm")
    assert [(b.type, b.source_type, ids(b.ids)) for b in d.elements] == [
        ("tet4", "tetra", [1]), ("bar2", "line", [3])]
    assert d.surfaces["Face"].tolist() == [[1, 3]]
    assert {k: ids(v) for k, v in d.element_sets.items()} == {"Edge": [3], "Solid": [1]}
    assert {k: ids(v) for k, v in d.node_sets.items()} == {
        "Edge": [5, 6], "Face": [1, 2, 3], "Solid": [1, 2, 3, 4]}
    assert d.units == {"length": "mm"} and d.check() == []


def test_med_hex20_order(tmp_path):
    """Section 5: 20-node hexahedron written in the MED order (file = MED_ORDER of the
    DeckData order): read back permuted (MED_ORDER), original connectivity and positive
    volume on its eight corners."""
    ref = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
        [0, 1, 1], [0.5, 0, 0], [1, 0.5, 0], [0.5, 1, 0], [0, 0.5, 0], [0.5, 0, 1],
        [1, 0.5, 1], [0.5, 1, 1], [0, 0.5, 1], [0, 0, 0.5], [1, 0, 0.5], [1, 1, 0.5],
        [0, 1, 0.5]], float)
    vtk = list(range(20))
    file_order = [vtk[r] for r in MED["hexahedron20"]]
    p = tmp_path / "h20.med"
    meshio.write(p, meshio.Mesh(ref, [("hexahedron20", np.array([file_order]))]))
    d = read_meshio(p, units="m")
    (block,) = d.elements
    assert block.type == "hex20" and block.source_type == "hexahedron20"
    conn = block.connectivity[0].tolist()
    assert conn == list(range(1, 21))
    assert np.array_equal(d.coords, np.asarray(ref, dtype=np.float64))
    corners = d.coords[np.array(conn[:8]) - 1]
    assert float(np.dot(np.cross(corners[1] - corners[0], corners[3] - corners[0]),
                        corners[4] - corners[0])) > 0
    assert d.check() == []


def test_interface_between_two_volumes(tmp_path):
    """Section 5: quadrilateral lying on the shared face of two hexahedra of different groups
    (Block1, Block2): the surface is stored under the element with the smallest id, on the
    face of FACES that carries its nodes."""
    p = msh22(tmp_path, "interface.msh", INTERFACE_NODES, INTERFACE_CELLS, INTERFACE_NAMES)
    d = read_meshio(p, units="m")
    (block,) = d.elements
    assert block.type == "hex8" and ids(block.ids) == [1, 2]
    e, f = d.surfaces["Interface"].tolist()[0]
    assert (e, f) == (1, 1)
    assert {int(block.connectivity[0, q]) for q in FACES["hex8"][f]} == {2, 3, 6, 7}
    assert {k: ids(v) for k, v in d.element_sets.items()} == {"Block1": [1], "Block2": [2]}
    assert {k: ids(v) for k, v in d.node_sets.items()} == {
        "Block1": [1, 2, 3, 4, 5, 6, 7, 8], "Block2": [2, 3, 6, 7, 9, 10, 11, 12],
        "Interface": [2, 3, 6, 7]}
    assert d.check() == []


def test_skip_elements_on_a_facet(tmp_path):
    """Section 5: ``skip_elements={"quad"}`` skips the quadrilateral of the interface (neither
    element nor surface), keeps its nodes in the sets and reports it (shared text)."""
    p = msh22(tmp_path, "interface.msh", INTERFACE_NODES, INTERFACE_CELLS, INTERFACE_NAMES)
    d = read_meshio(p, units="m", skip_elements={"quad"})
    assert d.surfaces == {} and [b.source_type for b in d.elements] == ["hexahedron"]
    assert ids(d.node_sets["Interface"]) == [2, 3, 6, 7]
    assert "Interface" not in d.element_sets
    c = {u.card: u for u in d.unsupported}["quad"]
    assert c.count == 1 and c.location == "interface.msh:cell 3"
    assert c.reason == ("1 element(s) quad skipped by skip_elements: absent from the mesh "
                        "and from the sets")
    assert d.check() == []


def test_med_node_families_only(tmp_path):
    """Section 5: MED without cell families, with node families only (a family can carry
    several groups): node sets, ``point_tags`` not reported."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    m = meshio.Mesh(pts, [("triangle", np.array([[0, 1, 2]]))],
                    point_data={"point_tags": np.array([5, 0, 5])})
    m.point_tags = {5: ["Support", "Boundary"]}
    p = tmp_path / "nodes.med"
    meshio.write(p, m)
    d = read_meshio(p, units="m")
    assert {k: ids(v) for k, v in d.node_sets.items()} == {"Support": [1, 3], "Boundary": [1, 3]}
    assert d.element_sets == {} and d.surfaces == {}
    assert [(b.type, ids(b.ids)) for b in d.elements] == [("tri3", [1])]
    assert not any(u.card == "point_data:point_tags" for u in d.unsupported)
    assert d.check() == []


def test_physical_groups_with_the_same_name(tmp_path):
    """Section 5 (pitfall 3.9): two physical groups with the same name and different
    dimensions: meshio keeps in ``field_data`` only the last one declared (the volume); the
    volume keeps the bare name (M), the surface takes ``PHYSICAL_<dim>_<tag>``."""
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
             5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1)}
    cells = [("quad", 1, [1, 4, 3, 2]), ("hexahedron", 2, [1, 2, 3, 4, 5, 6, 7, 8])]
    p = msh22(tmp_path, "m.msh", nodes, cells, [(2, 1, "M"), (3, 2, "M")])
    d = read_meshio(p, units="m")
    assert [(b.type, ids(b.ids)) for b in d.elements] == [("hex8", [2])]
    assert d.surfaces["PHYSICAL_2_1"].tolist() == [[2, 4]]
    assert ids(d.element_sets["M"]) == [2] and "PHYSICAL_2_1" not in d.element_sets
    assert ids(d.node_sets["M"]) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert ids(d.node_sets["PHYSICAL_2_1"]) == [1, 2, 3, 4]
    assert d.check() == []


def test_renamed_homonym_is_reported(tmp_path):
    """G4 (nothing silent): the renamed group ``PHYSICAL_2_1`` produces an
    ``UnsupportedCard`` that gives the original name (M), the dimension, the tag and the new
    name; a tag without a name (``PHYSICAL_1_7``) produces none."""
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0),
             5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1)}
    cells = [("quad", 1, [1, 4, 3, 2]), ("hexahedron", 2, [1, 2, 3, 4, 5, 6, 7, 8]),
             ("line", 7, [1, 2])]
    p = msh22(tmp_path, "m.msh", nodes, cells, [(2, 1, "M"), (3, 2, "M")])
    d = read_meshio(p, units="m")
    cards = {u.card: u for u in d.unsupported if u.card.startswith("gmsh:homonym")}
    assert list(cards) == ["gmsh:homonym:PHYSICAL_2_1"]
    c = cards["gmsh:homonym:PHYSICAL_2_1"]
    assert c.count == 1 and c.location == "m.msh"
    for piece in ("'M'", "dimension 2", "tag 1", "'PHYSICAL_2_1'"):
        assert piece in c.reason
    assert "PHYSICAL_1_7" in d.node_sets and d.check() == []


def test_interface_facet_on_the_smallest_id_whatever_the_order(tmp_path):
    """G4: the matching with array operations attaches the shared facet to the element with
    the smallest id, even if the volume with the smallest id is written after the other one in
    the file (hexahedra 2 and 1 swapped: the facet goes to rank 1, face 1 of its
    hexahedron)."""
    cells = [INTERFACE_CELLS[1], INTERFACE_CELLS[0], INTERFACE_CELLS[2]]
    p = msh22(tmp_path, "reversed.msh", INTERFACE_NODES, cells, INTERFACE_NAMES)
    d = read_meshio(p, units="m")
    e, f = d.surfaces["Interface"].tolist()[0]
    assert e == 1
    block = d.elements[0]
    assert {int(block.connectivity[0, q]) for q in FACES["hex8"][f]} == {2, 3, 6, 7}
