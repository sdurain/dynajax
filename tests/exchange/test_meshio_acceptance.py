"""Acceptance tests of hytwin WP140: mesh reader through meshio -> DeckData (D-018).

Each test cites the requirement of the spec sheet that it checks (FICHE_WP140.md, section 6:
C1 to C3, M1 to M16). The files are written here: gmsh MSH 2.2 and 4.1 by hand (text), the
others by meshio.write. The property tests draw their meshes at random (numpy.random.Generator).
The real mesh is that of the 3D bench, versioned in the hytwin repository (gmsh_3d/model.msh,
MSH 2.2), found through the HYTWIN_REPO variable (clone of hytwin); if it is missing, the test is
skipped.
"""
import hashlib
import importlib.util
import re
from pathlib import Path

import meshio
import numpy as np
import pytest

from dyna_jax.exchange.deck import ELEMENT_TYPES, FACES, DeckData
from helpers import same
from dyna_jax.exchange._meshio import (
    DATA_REASONS,
    DEFAULT_REASON,
    EMPTY_GROUP_REASON,
    FACET_REASON,
    MeshError,
    cell_groups,
    element_options,
    merge_units,
    node_groups,
    read_meshio,
    unknown_element_message,
    volume_faces,
)

F64 = np.float64
I64 = np.int64

#: Template of the unknown element message (D-018 point 5), the same for all the readers (WP36).
R5_PATTERN = re.compile(
    r"^(?P<fmt>[^:]+): element type '(?P<key>[^']+)' unknown to dyna_jax \((?P<n>\d+) "
    r"element\(s\), first occurrence (?P<where>[^)]+)\); types read: (?P<read>.*); what to do: "
    r"convert it in the mesher \(example: C3D27 -> C3D20\), or element_map=\{'(?P=key)': "
    r"'<neutral type>'\} if its geometry is that of a neutral type \((?P<neutral>[^)]*)\), or "
    r"skip_elements=\{'(?P=key)'\} to skip it \(reported\)$")

#: MED node order, by roles, recorded with gmsh 4.15.2 (MED writing): position i of the MED
#: file = node MED_ROLES[type][i] of the meshio order (VTK). The test does not read the table
#: of the module: it writes the cells in the MED order and checks the geometry.
MED_ROLES = {"tetra": (0, 2, 1, 3), "hexahedron": (0, 3, 2, 1, 4, 7, 6, 5),
             "wedge": (0, 2, 1, 3, 5, 4), "pyramid": (0, 3, 2, 1, 4),
             "tetra10": (0, 2, 1, 3, 6, 5, 4, 7, 9, 8)}


# ----------------------------------------------------------------------------- writing
GMSH_TYPES = {"line": 1, "triangle": 2, "quad": 3, "tetra": 4, "hexahedron": 5, "wedge": 6,
              "pyramid": 7, "vertex": 15, "tetra10": 11, "quad9": 10}


def msh22(folder, name, nodes, cells, names):
    """MSH 2.2 ASCII: nodes {id: (x, y, z)}, cells [(meshio type, physical, [nodes])]
    (geometric tag 1), names [(dim, tag, name)]."""
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    if names:
        lines += ["$PhysicalNames", str(len(names))]
        lines += [f'{d} {t} "{n}"' for d, t, n in names] + ["$EndPhysicalNames"]
    lines += ["$Nodes", str(len(nodes))]
    lines += [f"{i} {x!r} {y!r} {z!r}" for i, (x, y, z) in nodes.items()] + ["$EndNodes"]
    lines += ["$Elements", str(len(cells))]
    for k, (t, phys, nn) in enumerate(cells, start=1):
        lines.append(" ".join(str(v) for v in (k, GMSH_TYPES[t], 2, phys, 1, *nn)))
    lines += ["$EndElements"]
    p = Path(folder) / name
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return p


def msh41(folder, name, nodes, blocks, names):
    """MSH 4.1 ASCII: nodes {id: (x, y, z)} (a single node block); blocks [(dim, entity,
    meshio type, [physical tags of the entity], [(id, [nodes])])]; names [(dim, tag,
    name)]. One entity per block, without boundary entities."""
    lines = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat"]
    if names:
        lines += ["$PhysicalNames", str(len(names))]
        lines += [f'{d} {t} "{n}"' for d, t, n in names] + ["$EndPhysicalNames"]
    entities = {d: [] for d in range(4)}
    for d, e, _t, phys, _m in blocks:
        if (e, phys) not in entities[d]:
            entities[d].append((e, phys))
    entities[3].append((99, []))                   # entity of the nodes
    lines += ["$Entities", " ".join(str(len(entities[d])) for d in range(4))]
    for d in range(4):
        for e, phys in entities[d]:
            box = "0 0 0" if d == 0 else "0 0 0 1 1 1"
            tail = "" if d == 0 else " 0"
            lines.append(f"{e} {box} {len(phys)} {' '.join(map(str, phys))}".rstrip() + tail)
    lines += ["$EndEntities"]
    node_ids = list(nodes)
    lines += ["$Nodes", f"1 {len(node_ids)} {min(node_ids)} {max(node_ids)}",
              f"3 99 0 {len(node_ids)}"]
    lines += [str(i) for i in node_ids] + [f"{x!r} {y!r} {z!r}" for x, y, z in nodes.values()]
    lines += ["$EndNodes"]
    n = sum(len(b[4]) for b in blocks)
    all_ids = [i for b in blocks for i, _ in b[4]]
    lines += ["$Elements", f"{len(blocks)} {n} {min(all_ids)} {max(all_ids)}"]
    for d, e, t, _phys, cells in blocks:
        lines.append(f"{d} {e} {GMSH_TYPES[t]} {len(cells)}")
        lines += [" ".join(str(v) for v in (i, *nn)) for i, nn in cells]
    lines += ["$EndElements"]
    p = Path(folder) / name
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return p


def ids(t):
    return [int(x) for x in t.tolist()]


def cards(deck):
    out = {}
    for u in deck.unsupported:
        assert u.card not in out
        out[u.card] = u
    return out


def connectivity(deck):
    """{element id: (neutral type, source_type, [nodes])}."""
    out = {}
    for b in deck.elements:
        for e, c in zip(b.ids.tolist(), b.connectivity.tolist()):
            out[e] = (b.type, b.source_type, c)
    return out


def signed_volume(points, conn):
    """Triple product of the edges 0-1, 0-2 (0-3 for a hexahedron, 0-4 for a pyramid...) at
    corner 0: > 0 in the VTK order (normal of the first face pointing inward)."""
    p = points[conn]
    base = len(conn) in (5, 8)                     # pyramid, hexahedron: quadrilateral base
    a, b, c = p[1] - p[0], p[3 if base else 2] - p[0], p[4 if base else 3] - p[0]
    return float(np.dot(np.cross(a, b), c))


# Unit cube (hexahedron 1-8, VTK order), plus a fin (nodes 9, 10) outside the volume.
CUBE = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (1.0, 1.0, 0.0), 4: (0.0, 1.0, 0.0),
        5: (0.0, 0.0, 1.0), 6: (1.0, 0.0, 1.0), 7: (1.0, 1.0, 1.0), 8: (0.0, 1.0, 1.0),
        9: (2.0, 0.0, 0.0), 10: (2.0, 1.0, 0.0)}
NAMES = [(3, 1, "Block"), (2, 2, "Bottom"), (2, 3, "Skin"), (2, 4, "Fin"), (1, 5, "Edge"),
         (0, 6, "Corner")]
# MSH 2.2: the bottom quadrilateral is in Bottom and Skin: gmsh writes it twice.
CELLS22 = [("vertex", 6, [10]), ("line", 5, [9, 10]), ("line", 5, [1, 2]), ("line", 7, [2, 9]),
           ("quad", 2, [1, 4, 3, 2]), ("quad", 3, [1, 4, 3, 2]), ("quad", 3, [5, 6, 7, 8]),
           ("quad", 0, [1, 2, 6, 5]), ("triangle", 4, [2, 9, 10]),
           ("hexahedron", 1, [1, 2, 3, 4, 5, 6, 7, 8])]


def cube22(folder, name="cube.msh"):
    return msh22(folder, name, CUBE, CELLS22, NAMES)


# ----------------------------------------------------------------------------- gmsh
def test_gmsh22_physical_groups(tmp_path):
    """M1 (D-018 point 1): gmsh MSH 2.2: physical groups (gmsh:physical and field_data);
    ids = ranks of the cells from 1; cell written twice (two groups) merged, groups
    merged; tag without a name -> PHYSICAL_<dim>_<tag>; point cell -> node set only; boundary
    lines -> bar2 (D-018 to the letter); quadrilateral lying on a face of the hexahedron ->
    surfaces (element, face) and node_sets, not an element; triangle outside the volume ->
    element; facet without a group reported; units mandatory."""
    p = cube22(tmp_path)
    d = read_meshio(p, units="mm")
    assert ids(d.node_ids) == list(range(1, 11)) and d.units == {"length": "mm"}
    assert np.array_equal(d.coords, np.asarray(list(CUBE.values()), dtype=F64))
    assert [(b.type, b.source_type, b.property, ids(b.ids), b.connectivity.tolist()) for b in d.elements] == [
        ("bar2", "line", None, [2, 3, 4], [[9, 10], [1, 2], [2, 9]]),
        ("tri3", "triangle", None, [9], [[2, 9, 10]]),
        ("hex8", "hexahedron", None, [10], [[1, 2, 3, 4, 5, 6, 7, 8]])]
    assert {k: ids(v) for k, v in d.element_sets.items()} == {
        "Fin": [9], "Edge": [2, 3], "Block": [10], "PHYSICAL_1_7": [4]}
    assert {k: v.tolist() for k, v in d.surfaces.items()} == {"Bottom": [[10, 4]], "Skin": [[10, 4], [10, 5]]}
    assert {k: ids(v) for k, v in d.node_sets.items()} == {
        "Fin": [2, 9, 10], "Edge": [1, 2, 9, 10], "Bottom": [1, 2, 3, 4], "Block": list(range(1, 9)),
        "Corner": [10], "PHYSICAL_1_7": [2, 9], "Skin": list(range(1, 9))}
    c = cards(d)
    assert set(c) == {"quad", "cell_data:gmsh:geometrical"}
    assert c["quad"].count == 1 and c["quad"].location == "cube.msh:cell 8"
    assert c["quad"].reason == "1 quad: " + FACET_REASON
    assert c["cell_data:gmsh:geometrical"].reason == (
        "1 cell_data:gmsh:geometrical: " + DATA_REASONS["gmsh:geometrical"])
    assert c["cell_data:gmsh:geometrical"].location == "cube.msh"
    assert d.source == {"format": "gmsh", "path": str(p), "files": []} and d.check() == []


def test_gmsh41_cell_sets(tmp_path):
    """M2: gmsh MSH 4.1: groups through cell_sets (an entity in two physical groups:
    gmsh:physical keeps only one, cell_sets both); same sets as the MSH 2.2 of the same mesh;
    gmsh structure data reported (gmsh:dim_tags). (An entity without a physical group makes
    the file unreadable by meshio 5.3.5: see the spec sheet.)"""
    blocks = [(0, 1, "vertex", [6], [(1, [10])]),
              (1, 1, "line", [5], [(2, [9, 10]), (3, [1, 2])]),
              (2, 1, "quad", [2, 3], [(4, [1, 4, 3, 2])]), (2, 2, "quad", [3], [(5, [5, 6, 7, 8])]),
              (2, 3, "triangle", [4], [(6, [2, 9, 10])]),
              (3, 1, "hexahedron", [1], [(7, [1, 2, 3, 4, 5, 6, 7, 8])])]
    p = msh41(tmp_path, "cube41.msh", CUBE, blocks, NAMES)
    d = read_meshio(p, units={"length": "m", "time": "s"})
    assert d.units == {"length": "m", "time": "s"}
    assert [(b.type, ids(b.ids)) for b in d.elements] == [("bar2", [2, 3]), ("tri3", [6]), ("hex8", [7])]
    assert {k: v.tolist() for k, v in d.surfaces.items()} == {"Bottom": [[7, 4]], "Skin": [[7, 4], [7, 5]]}
    assert {k: ids(v) for k, v in d.element_sets.items()} == {"Fin": [6], "Edge": [2, 3], "Block": [7]}
    assert ids(d.node_sets["Corner"]) == [10] and ids(d.node_sets["Skin"]) == list(range(1, 9))
    c = cards(d)
    assert "point_data:gmsh:dim_tags" in c and "cell_data:gmsh:geometrical" in c
    assert not any(k.startswith(("field_data", "cell_data:gmsh:physical")) for k in c)
    assert d.check() == []


def test_boundary_lines_and_skip(tmp_path):
    """M3 (choice of the spec sheet, D-018 to the letter): the lines stay bar2 elements;
    skip_elements={"line"} removes them from the blocks and from the element sets, keeps their
    node sets (Edge, PHYSICAL_1_7) and reports them (shared text); a skipped type is not in
    the types read."""
    p = cube22(tmp_path)
    d = read_meshio(p, units="mm", skip_elements={"line"})
    assert [b.source_type for b in d.elements] == ["triangle", "hexahedron"]
    assert "Edge" not in d.element_sets and ids(d.node_sets["Edge"]) == [1, 2, 9, 10]
    assert ids(d.node_sets["PHYSICAL_1_7"]) == [2, 9]
    c = cards(d)["line"]
    assert c.count == 3 and c.location == "cube.msh:cell 2"
    assert c.reason == "3 element(s) line skipped by skip_elements: absent from the mesh and from the sets"
    d2 = read_meshio(p, units="mm", skip_elements=("vertex", "quad"))
    assert {k for k in cards(d2)} == {"vertex", "quad", "cell_data:gmsh:geometrical"}
    assert d2.surfaces == {} and ids(d2.node_sets["Bottom"]) == [1, 2, 3, 4] and d2.check() == []


def test_empty_physical_group(tmp_path):
    """M4 (nothing silent): a physical group name that no cell carries (gmsh Mesh.SaveAll:
    physical tags at 0) is reported (field_data:<name>, EMPTY_GROUP_REASON); the cells without
    a group stay: elements, points and facets reported; gmsh data ($NodeData) reported."""
    cells = [(t, 0, nn) for t, _p, nn in CELLS22]
    p = msh22(tmp_path, "all.msh", CUBE, cells, NAMES)
    with open(p, "a", encoding="ascii") as f:
        f.write("$NodeData\n1\n\"Temperature\"\n1\n0.0\n3\n0\n1\n10\n")
        f.write("".join(f"{i} {20.0 + i}\n" for i in range(1, 11)) + "$EndNodeData\n")
    d = read_meshio(p, units="mm")
    c = cards(d)
    assert {k for k in c if k.startswith("field_data:")} == {f"field_data:{n}" for _d, _t, n in NAMES}
    assert c["field_data:Block"].reason == "1 field_data:Block: " + EMPTY_GROUP_REASON
    assert c["point_data:Temperature"].reason == "1 point_data:Temperature: " + DEFAULT_REASON
    assert c["vertex"].count == 1 and c["quad"].count == 3
    assert d.element_sets == {} and d.node_sets == {} and d.surfaces == {}
    assert [b.source_type for b in d.elements] == ["line", "triangle", "hexahedron"]


def test_groups_of_a_meshio_mesh():
    """M5: cell_groups and node_groups on meshio.Mesh objects built here: cell_sets (any
    format, gmsh:* names excluded), gmsh:physical named by (tag, dimension) of field_data,
    otherwise PHYSICAL_<dim>_<tag>; MED families (several groups per family, family 0 without
    a group, missing family: MeshError); point_sets and MED node families, sorted."""
    pts = np.zeros((5, 3))
    cells = [("line", np.array([[0, 1], [1, 2]])), ("triangle", np.array([[0, 1, 2]]))]
    m = meshio.Mesh(pts, cells, cell_data={"gmsh:physical": [np.array([3, 0]), np.array([3])]},
                    field_data={"A": np.array([3, 2]), "B": np.array([3, 1])},
                    cell_sets={"S": [np.array([1], dtype=np.uint64), None],
                               "gmsh:bounding_entities": [np.array([1]), np.array([1])]})
    assert cell_groups(m, "gmsh") == [[["B"], ["S"]], [["A"]]]
    assert cell_groups(m, "vtu") == [[[], ["S"]], [[]]]
    m2 = meshio.Mesh(pts, cells, cell_data={"gmsh:physical": [np.array([4, 4]), np.array([0])]})
    assert cell_groups(m2, "gmsh") == [[["PHYSICAL_1_4"], ["PHYSICAL_1_4"]], [[]]]
    med = meshio.Mesh(pts, cells, cell_data={"cell_tags": [np.array([-1, 0]), np.array([-2])]},
                      point_data={"point_tags": np.array([0, 2, 2, 3, 0])},
                      point_sets={"P": np.array([4, 0, 4])})
    med.cell_tags = {-1: ["Boundary", "All"], -2: ["All"]}
    med.point_tags = {2: ["N"], 3: ["N", "M"]}
    assert cell_groups(med, "med") == [[["Boundary", "All"], []], [["All"]]]
    assert node_groups(med, "med") == {"M": [3], "N": [1, 2, 3], "P": [0, 4]}
    assert list(node_groups(med, "med")) == ["M", "N", "P"]
    assert node_groups(med, "vtu") == {"P": [0, 4]}
    med.cell_tags = {-1: ["Boundary"]}
    with pytest.raises(MeshError):
        cell_groups(med, "med")
    med.point_tags = {2: ["N"]}
    with pytest.raises(MeshError):
        node_groups(med, "med")


# ----------------------------------------------------------------------------- faces
def tetra_mesh(g, n):
    """Grid n x n x n of perturbed cubes, each cube cut into 6 tetrahedra (Kuhn), VTK order
    (positive volume). Returns (points [N, 3], tetrahedra [m, 4], indices from 0)."""
    k = n + 1
    grid = np.stack(np.meshgrid(*[np.arange(k, dtype=F64)] * 3, indexing="ij"), -1)
    pts = (grid.reshape(-1, 3) + 0.2 * (g.random((k ** 3, 3)) - 0.5))
    num = np.arange(k ** 3).reshape(k, k, k)
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for i in range(n):
        for j in range(n):
            for l in range(n):
                for ch in paths:
                    c = [i, j, l]
                    vertices = [num[tuple(c)]]
                    for ax in ch:
                        c[ax] += 1
                        vertices.append(num[tuple(c)])
                    if signed_volume(pts, vertices) < 0:
                        vertices[1], vertices[2] = vertices[2], vertices[1]
                    tets.append(vertices)
    return pts, np.array(tets)


def test_volume_faces_property():
    """M6 (property, 4 seeds, two blocks): volume_faces: each face of each tetrahedron is a
    key; its value (id, face) designates the element with the smallest id that carries it, and
    FACES[type][face] gives exactly these nodes; an inner face (two tetrahedra) keeps the
    smallest id; the blocks that are not volumes are ignored."""
    from dyna_jax.exchange.deck import ElementBlock
    for seed in range(4):
        g = np.random.default_rng(seed)
        pts, tets = tetra_mesh(g, 1 + seed % 2)
        m = len(tets)
        perm = g.permutation(m)
        labels = (perm + 1) * 3                    # non-contiguous ids, shuffled
        half = m // 2
        blocks = [ElementBlock("tet4", np.asarray(labels[:half], dtype=I64),
                               np.asarray(tets[:half] + 1, dtype=I64)),
                  ElementBlock("tri3", np.asarray([10 ** 6], dtype=I64),
                               np.asarray([[1, 2, 3]], dtype=I64)),
                  ElementBlock("tet4", np.asarray(labels[half:], dtype=I64),
                               np.asarray(tets[half:] + 1, dtype=I64))]
        faces = volume_faces(blocks)
        owners = {}
        for e, conn in zip(labels.tolist(), (tets + 1).tolist()):
            for loc in FACES["tet4"]:
                owners.setdefault(frozenset(conn[q] for q in loc), []).append((e, conn))
        assert set(faces) == set(owners)
        for key, (e, f) in faces.items():
            e_min, conn = min(owners[key])
            assert e == e_min
            assert frozenset(conn[q] for q in FACES["tet4"][f]) == key
        assert sum(len(v) == 2 for v in owners.values()) > 0


def test_quadratic_volume_face(tmp_path):
    """M7 (D-018 point 1): 6-node triangle lying on a face of a 10-node tetrahedron:
    recognized by its 3 corners, goes into surfaces with the face of FACES; a 3-node triangle
    on the same corners too; a triangle that touches the volume through an edge only stays an
    element (tri3). MSH 2.2 file written by meshio (gmsh order of the quadratic cells)."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0, 0], [0.5, 0.5, 0],
                    [0, 0.5, 0], [0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5], [1, 1, 1]], float)
    cells = [("tetra10", np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])),
             ("triangle6", np.array([[0, 2, 1, 6, 5, 4]])), ("triangle", np.array([[1, 3, 0], [1, 2, 10]]))]
    m = meshio.Mesh(pts, cells, cell_data={"gmsh:physical": [np.array([1]), np.array([2]), np.array([2, 3])],
                                           "gmsh:geometrical": [np.array([1]), np.array([1]), np.array([1, 2])]},
                    field_data={"V": np.array([1, 3]), "Base": np.array([2, 2]), "Roof": np.array([3, 2])})
    p = tmp_path / "t10.msh"
    meshio.write(p, m, file_format="gmsh22", binary=False)
    d = read_meshio(p, units="m")
    assert [(b.type, ids(b.ids)) for b in d.elements] == [("tet10", [1]), ("tri3", [4])]
    assert d.surfaces["Base"].tolist() == [[1, 0], [1, 3]]
    assert ids(d.element_sets["Roof"]) == [4] and ids(d.node_sets["Base"]) == [1, 2, 3, 4, 5, 6, 7]
    assert d.check() == []


# ----------------------------------------------------------------------------- MED
def test_med_families_and_order(tmp_path):
    """M8 (D-018 point 1): MED through h5py: cell and node groups (families, several groups
    per family); MED connectivity brought back to the DeckData order (positive volume);
    triangle of a group lying on a face -> surfaces; fields reported (point_data, field_data
    med:nom); families and cell_tags not reported."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    vtk = [0, 1, 2, 3]
    file_order = [vtk[r] for r in MED_ROLES["tetra"]]
    m = meshio.Mesh(pts, [("tetra", np.array([file_order])), ("triangle", np.array([[0, 2, 1], [1, 2, 4]]))],
                    point_data={"point_tags": np.array([0, 3, 3, 4, 0]), "U": np.zeros((5, 3))},
                    cell_data={"cell_tags": [np.array([-1]), np.array([-2, -3])]})
    m.cell_tags = {-1: ["Solid"], -2: ["Bottom", "Boundary"], -3: ["Fin"]}
    m.point_tags = {3: ["Line"], 4: ["Apex", "Line"]}
    p = tmp_path / "t.med"
    meshio.write(p, m)
    d = read_meshio(p, units="mm")
    k = connectivity(d)
    tet = [e for e, v in k.items() if v[0] == "tet4"]
    assert len(tet) == 1 and k[tet[0]][2] == [1, 2, 3, 4]
    assert signed_volume(d.coords, np.array(k[tet[0]][2]) - 1) > 0
    assert [v[0:2] for v in k.values()] == [("tet4", "tetra"), ("tri3", "triangle")]
    assert d.surfaces["Bottom"].tolist() == [[tet[0], 3]] and d.surfaces["Boundary"].tolist() == [[tet[0], 3]]
    assert {n: ids(v) for n, v in d.node_sets.items()} == {
        "Fin": [2, 3, 5], "Bottom": [1, 2, 3], "Boundary": [1, 2, 3], "Line": [2, 3, 4], "Solid": [1, 2, 3, 4],
        "Apex": [4]}
    assert set(d.element_sets) == {"Solid", "Fin"}
    c = cards(d)
    assert set(c) == {"point_data:U", "field_data:med:nom"}
    assert c["point_data:U"].location == "t.med" and c["point_data:U"].count == 1
    assert d.source["format"] == "med" and d.check() == []


def _element(g, t):
    """An element of type t (meshio), corners drawn at random around the reference, VTK order."""
    ref = {"tetra": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
           "hexahedron": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
           "wedge": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
           "pyramid": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]]}[t]
    p = np.asarray(ref, dtype=F64) + 0.15 * (g.random((len(ref), 3)) - 0.5)
    return (p * (0.5 + g.random()) + 10 * g.random((3)))


def test_med_order_property(tmp_path):
    """M9 (property, 3 seeds): a tetrahedron, a hexahedron, a wedge, a pyramid drawn at
    random, written in the MED order (MED_ROLES, recorded with gmsh 4.15.2): read back in the
    DeckData order (VTK), the connectivity is the one before writing and the volume is
    positive; the bottom face (group Bottom, a MED quadrilateral) is recognized on the
    hexahedron."""
    for seed in range(3):
        g = np.random.default_rng(100 + seed)
        pts, cells, expected, base = [], [], {}, 0
        for t in ("tetra", "hexahedron", "wedge", "pyramid"):
            p = _element(g, t)
            vtk = list(range(base, base + len(p)))
            cells.append((t, np.array([[vtk[r] for r in MED_ROLES[t]]])))
            expected[t] = [v + 1 for v in vtk]
            pts.append(p)
            base += len(p)
        hexa = expected["hexahedron"]
        cells.append(("quad", np.array([[hexa[0] - 1, hexa[1] - 1, hexa[2] - 1, hexa[3] - 1]])))
        m = meshio.Mesh(np.vstack(pts), cells, cell_data={"cell_tags": [np.array([0])] * 4 + [np.array([-1])]})
        m.cell_tags = {-1: ["Bottom"]}
        p = tmp_path / f"o{seed}.med"
        meshio.write(p, m)
        d = read_meshio(p, units="m")
        k = connectivity(d)
        by_type = {v[1]: (e, v[2]) for e, v in k.items()}
        assert set(by_type) == {"tetra", "hexahedron", "wedge", "pyramid"}
        for t, (_e, conn) in by_type.items():
            assert conn == expected[t], (t, seed)
            assert signed_volume(d.coords, np.array(conn) - 1) > 0, (t, seed)
        assert d.surfaces["Bottom"].tolist() == [[by_type["hexahedron"][0], 4]]


# ----------------------------------------------------------------------------- VTK, VTU, XDMF
def test_vtk_vtu_xdmf(tmp_path):
    """M10: VTK (binary, big-endian reals), VTU, XDMF (h5py): nodes to the bit, ids = ranks,
    connectivity, blocks per type; no group; each data item (point_data, cell_data,
    field_data) reported once (card "<kind>:<name>", count 1, location = file);
    source["format"]; points with 2 columns (planar MED): z = 0."""
    g = np.random.default_rng(7)
    pts = g.random((6, 3))
    cells = [("tetra", np.array([[0, 1, 2, 3]])), ("triangle", np.array([[3, 4, 5], [0, 4, 5]])),
             ("line", np.array([[4, 5]]))]
    m = meshio.Mesh(pts, cells, point_data={"T": np.arange(6.0)}, cell_data={"E": [np.ones(1), np.ones(2), np.ones(1)]})
    for ext, fmt in ((".vtk", "vtk"), (".vtu", "vtu"), (".xdmf", "xdmf")):
        p = tmp_path / f"m{ext}"
        meshio.write(p, m)
        d = read_meshio(p, units="m")
        assert np.array_equal(d.coords, np.asarray(pts, dtype=F64)), ext
        assert [(b.type, ids(b.ids), b.connectivity.tolist()) for b in d.elements] == [
            ("tet4", [1], [[1, 2, 3, 4]]), ("tri3", [2, 3], [[4, 5, 6], [1, 5, 6]]), ("bar2", [4], [[5, 6]])], ext
        assert d.node_sets == {} and d.element_sets == {} and d.surfaces == {}
        c = cards(d)
        assert {"point_data:T", "cell_data:E"} <= set(c), ext
        assert all(u.count == 1 and u.location == f"m{ext}" for u in c.values())
        assert c["point_data:T"].reason == "1 point_data:T: " + DEFAULT_REASON
        assert d.source["format"] == fmt and d.check() == []
    planar = meshio.Mesh(pts[:, :2], [("triangle", np.array([[0, 1, 2]]))])
    meshio.write(tmp_path / "planar.med", planar)
    d = read_meshio(tmp_path / "planar.med", units="m")
    assert d.coords.shape == (6, 3) and np.array_equal(d.coords[:, 2], np.zeros(6, dtype=F64))


def _random_mesh(g):
    """Mesh drawn at random: Kuhn tetrahedra, boundary triangles, lines; groups."""
    pts, tets = tetra_mesh(g, 1 + int(g.integers(0, 2)))
    n_v = int(g.integers(2, len(tets)))
    tris = np.array([[0, 1, 2]]) + int(g.integers(0, len(pts) - 3))
    lines = np.array([[0, len(pts) - 1], [1, len(pts) - 2]])
    phys_t = np.where(np.arange(len(tets)) < n_v, 1, 2)
    return pts, [("line", lines), ("triangle", tris), ("tetra", tets)], [np.array([3, 3]), np.array([4]), phys_t]


def test_round_trip_property(tmp_path):
    """M11 (property: write through meshio then read back, 3 seeds, 5 formats): nodes to the
    bit, connectivity of each cell (MED order applied for MED), and, for gmsh (physical
    groups) and MED (families), the groups of each cell."""
    for seed in range(3):
        g = np.random.default_rng(200 + seed)
        pts, cells, phys = _random_mesh(g)
        names = {1: "One", 2: "Two", 3: "L", 4: "T"}
        dims = {1: 3, 2: 3, 3: 1, 4: 2}
        expected = {}
        for (t, c), ph in zip(cells, phys):
            for row, tag in zip(c.tolist(), ph.tolist()):
                expected[(t, tuple(v + 1 for v in row))] = names[int(tag)]
        mg = meshio.Mesh(pts, cells, cell_data={"gmsh:physical": phys, "gmsh:geometrical": phys},
                         field_data={names[k]: np.array([k, dims[k]]) for k in names})
        families = [-p for p in phys]
        cells_med = [(t, c[:, list(MED_ROLES[t])] if t in MED_ROLES else c) for t, c in cells]
        mm = meshio.Mesh(pts, cells_med, cell_data={"cell_tags": families})
        mm.cell_tags = {-k: [names[k]] for k in names}
        mm.point_tags = {}
        files = []
        for name, mesh, opts in (("a.msh", mg, {"file_format": "gmsh22", "binary": bool(seed % 2)}),
                                 ("a.med", mm, {}), ("a.vtu", mg, {}), ("a.vtk", mg, {}), ("a.xdmf", mg, {})):
            p = tmp_path / f"{seed}_{name}"
            meshio.write(p, mesh, **opts)
            files.append(p)
        for p in files:
            d = read_meshio(p, units="m")
            assert np.array_equal(d.coords, np.asarray(pts, dtype=F64)), p.name
            k = connectivity(d)
            read = {(v[1], tuple(v[2])) for v in k.values()}
            tri = ("triangle", tuple(int(v) + 1 for v in cells[1][1][0]))
            assert read | {tri} == set(expected) and len(k) + (tri not in read) == len(expected), p.name
            if p.suffix in (".msh", ".med"):
                for e, (_n, t, conn) in k.items():
                    assert e in ids(d.element_sets[expected[(t, tuple(conn))]]), (p.name, e)
            assert d.check() == [], p.name


# ----------------------------------------------------------------------------- shared rules
def test_unknown_type_and_options(tmp_path):
    """M12 (D-018 point 5): a meshio type without a neutral type (quad9) stops the reading:
    MeshError, message of C3 (format "VTU", key, number, first cell "<file>:cell <id>", types
    read); element_map reads an unknown type of the right size (polygon with 4 nodes ->
    quad4, source_type "polygon", not reported) and refuses a wrong number of nodes;
    skip_elements skips it and reports it (shared text)."""
    pts = np.random.default_rng(0).random((13, 3))
    cells = [("triangle", np.array([[0, 1, 2]])), ("quad9", np.arange(9).reshape(1, 9) + 2),
             ("quad9", np.arange(9).reshape(1, 9) + 4), ("polygon", np.array([[0, 1, 11, 12]]))]
    p = tmp_path / "q.vtu"
    meshio.write(p, meshio.Mesh(pts, cells))
    with pytest.raises(ValueError) as e:
        read_meshio(p, units="m", element_map={"polygon": "quad4"})
    assert isinstance(e.value, MeshError)
    assert str(e.value) == unknown_element_message("VTU", {"quad9": (2, "q.vtu:cell 2")}, ["polygon", "triangle"])
    r = R5_PATTERN.match(str(e.value))
    assert r and (r["fmt"], r["key"], r["n"], r["where"], r["read"]) == ("VTU", "quad9", "2", "q.vtu:cell 2",
                                                                         "polygon, triangle")
    with pytest.raises(MeshError) as e:
        read_meshio(p, units="m")
    assert str(e.value).split("\n")[0].startswith("VTU: element type 'polygon'")
    d = read_meshio(p, units="m", element_map={"polygon": "quad4", "triangle": "bar2"},
                    skip_elements={"quad9"})
    assert [(b.type, b.source_type, ids(b.ids)) for b in d.elements] == [("tri3", "triangle", [1]),
                                                                         ("quad4", "polygon", [4])]
    c = cards(d)
    assert set(c) == {"quad9"} and c["quad9"].count == 2 and c["quad9"].location == "q.vtu:cell 2"
    with pytest.raises(MeshError) as e:
        read_meshio(p, units="m", element_map={"polygon": "tri3"}, skip_elements={"quad9"})
    assert "element_map" in str(e.value) and "q.vtu:cell 4" in str(e.value)
    with pytest.raises(TypeError):
        read_meshio(p, units="m", skip_elements="quad9")


def test_units_and_file_errors(tmp_path):
    """C1 and M13 (D-018 point 3, R5): none of these formats states the unit: without units
    (or without "length"), exact shared message, even before looking for the file; units as a
    string or a dict; extension not read; missing file; unreadable file (meshio writes to
    stderr and calls sys.exit): MeshError that names the format, the file and what to do;
    MeshError is a ValueError."""
    with pytest.raises(ValueError) as e:
        read_meshio(tmp_path / "missing.msh")
    assert str(e.value) == ("gmsh: the file missing.msh does not state the length unit; pass "
                            'units="mm" (or "m"...), the unit of the coordinates in the file')
    with pytest.raises(ValueError) as e:
        read_meshio(tmp_path / "missing.med", units={"time": "s"})
    assert str(e.value).startswith("MED: the file missing.med does not state")
    with pytest.raises(FileNotFoundError):
        read_meshio(tmp_path / "missing.msh", units="mm")
    with pytest.raises(MeshError) as e:
        read_meshio(tmp_path / "m.stl", units="mm")
    assert str(e.value).startswith("meshio: extension '.stl' of m.stl not read; extensions read: ")
    for name, fmt in (("x.msh", "gmsh"), ("x.vtu", "VTU"), ("x.med", "MED"), ("x.xdmf", "XDMF")):
        (tmp_path / name).write_text("nothing\n")
        with pytest.raises(MeshError) as e:
            read_meshio(tmp_path / name, units="mm")
        assert str(e.value).startswith(f"{fmt}: {name} unreadable by meshio {meshio.__version__} (")
        assert "what to do: re-export it" in str(e.value)
    assert issubclass(MeshError, ValueError)


@pytest.mark.skipif(importlib.util.find_spec("netCDF4") is not None, reason="netCDF4 installed")
def test_exodus_without_netcdf4(tmp_path):
    """M14 (R5): Exodus without netCDF4: MeshError with the exact message, which says what
    to do."""
    p = tmp_path / "m.exo"
    p.write_bytes(b"CDF\x01")
    with pytest.raises(MeshError) as e:
        read_meshio(p, units="m")
    assert str(e.value) == ("Exodus: m.exo: meshio reads Exodus through netCDF4, absent from the environment; "
                            "what to do: install netCDF4 (pip install netCDF4), or export the mesh "
                            "to gmsh (.msh) or to MED (.med)")


@pytest.mark.skipif(importlib.util.find_spec("netCDF4") is None, reason="netCDF4 missing")
def test_exodus_node_sets(tmp_path):
    """M14 (D-018 point 1): Exodus with netCDF4: node sets (point_sets) read; element
    blocks; data reported."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    m = meshio.Mesh(pts, [("tetra", np.array([[0, 1, 2, 3], [1, 2, 3, 4]]))],
                    point_data={"T": np.arange(5.0)}, point_sets={"Support": np.array([0, 1])})
    p = tmp_path / "m.e"
    meshio.write(p, m)
    d = read_meshio(p, units="m")
    assert [(b.type, ids(b.ids)) for b in d.elements] == [("tet4", [1, 2])]
    assert {k: ids(v) for k, v in d.node_sets.items()} == {"Support": [1, 2]}
    assert "point_data:T" in cards(d) and d.source["format"] == "exodus" and d.check() == []


def test_shared_units():
    """C1 (D-018 point 3, shared text 3.6 of WP36): merge_units of meshes.py: None, string
    or dictionary; merge sorted with the units of the file; exact messages for the conflicting
    unit and the missing length; wrong type, empty value: TypeError; unknown key:
    ValueError."""
    u = merge_units({"length": "m", "force": "N"}, {"length": "m", "time": "s"}, fmt="MED",
                    name="m.med")
    assert list(u.items()) == [("force", "N"), ("length", "m"), ("time", "s")]
    assert merge_units({}, "mm", fmt="gmsh", name="m.msh") == {"length": "mm"}
    assert merge_units({"length": "mm"}, None, fmt="gmsh", name="m.msh") == {"length": "mm"}
    with pytest.raises(ValueError) as e:
        merge_units({"length": "m"}, "mm", fmt="gmsh", name="m.msh")
    assert str(e.value) == ("gmsh: unit length of the file m.msh = 'm', units= gives 'mm': the "
                            "two differ; remove units= or fix the file (DeckData stays in the "
                            "units of the file)")
    with pytest.raises(ValueError) as e:
        merge_units({"force": "N"}, {"mass": "t"}, fmt="VTU", name="m.vtu")
    assert str(e.value) == ("VTU: the file m.vtu does not state the length unit; pass "
                            'units="mm" (or "m"...), the unit of the coordinates in the file')
    with pytest.raises(ValueError):
        merge_units({}, {"length": "mm", "longueur": "mm"}, fmt="gmsh", name="m.msh")
    for wrong in (1000, ("mm", "N"), {"length": ""}, {"length": 1.0}):
        with pytest.raises(TypeError):
            merge_units({}, wrong, fmt="gmsh", name="m.msh")


def test_shared_options_and_message():
    """C2, C3 (D-018 point 5, shared text 3.6 of WP36): element_options of meshes.py (keys
    are non-empty strings, without case change; a single string, a non-iterable object, a
    non-string key: TypeError; unknown neutral type, key in both: ValueError) and
    unknown_element_message (R5_PATTERN template to the character, one sentence per type,
    sorted, 'none' without a type read)."""
    assert element_options({"quad9": "quad8"}, ["line"]) == ({"quad9": "quad8"}, frozenset({"line"}))
    assert element_options() == ({}, frozenset())
    with pytest.raises(ValueError) as e:
        element_options({"quad9": "bar"})
    assert ", ".join(sorted(ELEMENT_TYPES)) in str(e.value)
    for args in (({9: "bar2"}, None), ({"": "bar2"}, None), ([("quad9", "bar2")], None),
                 (None, "line"), (None, 9), (None, {9})):
        with pytest.raises(TypeError):
            element_options(*args)
    with pytest.raises(ValueError):
        element_options({"line": "bar2"}, {"line"})
    neutral = ", ".join(sorted(ELEMENT_TYPES))
    m = unknown_element_message("gmsh", {"quad9": (3, "a.msh:cell 9"), "line4": (1, "a.msh:cell 4")},
                                ["tetra", "line", "tetra"])
    sentences = m.split("\n")
    assert sentences[0] == (
        "gmsh: element type 'line4' unknown to dyna_jax (1 element(s), first occurrence a.msh:cell 4); "
        "types read: line, tetra; what to do: convert it in the mesher (example: C3D27 -> C3D20), "
        "or element_map={'line4': '<neutral type>'} if its geometry is that of a neutral type "
        f"({neutral}), or skip_elements={{'line4'}} to skip it (reported)")
    assert len(sentences) == 2
    r = R5_PATTERN.match(sentences[1])
    assert r and (r["key"], r["n"], r["where"], r["read"], r["neutral"]) == (
        "quad9", "3", "a.msh:cell 9", "line, tetra", neutral)
    assert R5_PATTERN.match(unknown_element_message("MED", {"P13": (1, "b.med:cell 2")}, []))["read"] == "none"


def test_contract_and_registry(tmp_path):
    """M15 (contract): DeckData schema 3: check() empty, two reads equal, file not modified,
    source; read_deck chooses this reader for each extension: .msh, .med, .vtk, .vtu, .xdmf,
    .xmf, .e, .exo, .ex2."""
    p = cube22(tmp_path)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    d = read_meshio(p, units="mm")
    assert isinstance(d, DeckData) and d.check() == []
    assert d.node_ids.dtype == I64 and d.coords.dtype == F64
    assert same(d, read_meshio(p, units="mm"))
    assert d.instances == {} and d.assemblies == {} and d.frames == {}
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before
    from dyna_jax.exchange import EXTENSIONS, read_deck
    for ext in (".msh", ".med", ".vtk", ".vtu", ".xdmf", ".xmf", ".e", ".exo", ".ex2"):
        assert EXTENSIONS[ext] == "meshio"
    assert same(read_deck(p, units="mm"), d)


# ----------------------------------------------------------------------------- real data
@pytest.mark.slow
def test_real_bench3d():
    """M16 (R13, real data of the repository): gmsh_3d/model.msh (MSH 2.2, Ansys export,
    10 MB): 119 186 nodes, 97 872 hexahedra in one block, four volume physical groups (DISC,
    LAME, MASS, PATIN: 30 960, 56 480, 4 032, 6 400 elements) as element_sets and node_sets;
    gmsh:geometrical reported; check() empty; node 1 at the coordinates of the file."""
    import os
    p = Path(os.environ.get("HYTWIN_REPO", "<HYTWIN_REPO unset>")) / "gmsh_3d" / "model.msh"
    if not p.is_file():
        pytest.skip(f"real data absent: set HYTWIN_REPO to the clone of hytwin holding gmsh_3d/model.msh ({p})")
    d = read_meshio(p, units="m")
    assert d.n_nodes == 119186 and d.coords[0].tolist() == [-0.06, 0.09, 0.0462]
    assert [(b.type, b.source_type, int(b.ids.size)) for b in d.elements] == [("hex8", "hexahedron", 97872)]
    assert {k: int(v.size) for k, v in d.element_sets.items()} == {
        "DISC": 30960, "LAME": 56480, "MASS": 4032, "PATIN": 6400}
    assert sorted(d.node_sets) == ["DISC", "LAME", "MASS", "PATIN"]
    assert set(cards(d)) == {"cell_data:gmsh:geometrical"} and d.surfaces == {}
    assert d.check() == []
