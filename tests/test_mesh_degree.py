"""The degree of a mesh, `Mesh.with_degree`: linear cells made quadratic (one node at the middle of every edge, shared,
the middle nodes of the quadratic cells already there reused) and quadratic cells made linear (their corners, the
middle nodes left unused removed); the sets and the ids of the file follow. The refusal of a mesh of mixed degrees
(`mesh._refuse_mixed_degrees`, the last check of the mesh by `Setup(mesh)`). Patch tests on converted meshes."""
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from bracket import bracket
from disc import block, combine, disc
from dyna_jax.model.mesh import _refuse_mixed_degrees
from dyna_jax.elements import hex20, quad8, tet10, tri6

Mesh = dj.model.Mesh
EDGES = {"hex20": hex20.EDGES, "tet10": tet10.EDGES, "quad8": quad8.EDGES, "tri6": tri6.EDGES}
CORNERS = {"hex20": 8, "tet10": 4, "quad8": 4, "tri6": 3}

#: The meshes of the generators of meshes/ (box, rectangle, disc, block, combine, bracket), linear.
GENERATED = {
    "box hex8 1x1x1": lambda: box(1, 1, 1),
    "box hex8 3x2x2": lambda: box(3, 2, 2, 2.0, 1.0, 0.5, origin=(1.0, -1.0, 0.25)),
    "box tet4 2x2x1": lambda: box(2, 2, 1, cell_type="tet4"),
    "box tet4 3x1x2": lambda: box(3, 1, 2, 0.6, 0.2, 0.4, cell_type="tet4"),
    "rectangle quad4": lambda: rectangle(4, 3, 2.0, 1.0, origin=(0.2, 0.0)),
    "rectangle tri3": lambda: rectangle(5, 2, cell_type="tri3"),
    "rectangle quad4 + tri3": lambda: rectangle(4, 2, 1.0, 0.5, tri_from_x=0.5),
    "disc quad4": lambda: disc(1.0, 0.1),
    "disc tri3": lambda: disc(2.0, 0.05, fine=0.2, growth=1.3, cell_type="tri3"),
    "block quad4": lambda: block(2.0, 1.0, 0.1),
    "block tri3, extruded": lambda: block(3.0, 1.0, 0.1, fine=0.3, top=-1.0, cell_type="tri3"),
    "combine": lambda: combine({"cylinder": disc(1.0, 0.1), "floor": block(2.0, 1.0, 0.1, top=-1.0)}),
    "bracket": lambda: bracket().with_degree(1),
}


def same_mesh(a, b):
    """Two meshes equal bit for bit: nodes, cells (types in their order), sets and ids."""
    assert a.nodes.tobytes() == b.nodes.tobytes()
    assert list(a.cells) == list(b.cells)
    for cell_type in a.cells:
        np.testing.assert_array_equal(a.cells[cell_type], b.cells[cell_type])
    for kind in ("node_sets", "element_sets", "facet_sets"):
        assert list(getattr(a, kind)) == list(getattr(b, kind)), kind
        for name in getattr(a, kind):
            np.testing.assert_array_equal(getattr(a, kind)[name], getattr(b, kind)[name])
    for ids in ("node_ids", "cell_ids"):
        assert (getattr(a, ids) is None) == (getattr(b, ids) is None)
        if getattr(a, ids) is not None:
            np.testing.assert_array_equal(getattr(a, ids), getattr(b, ids))


def deck_like():
    """A hex8 mesh numbered as a file: shuffled node ids, cell ids, node, element and facet sets, a node of no cell."""
    mesh = box(3, 2, 1, 0.6, 0.4, 0.2)
    nodes = np.vstack([mesh.nodes, [[5.0, 5.0, 5.0]]])                      # the last node belongs to no cell
    rng = np.random.default_rng(3)
    node_ids = rng.permutation(np.arange(100, 100 + 3 * nodes.shape[0], 3))
    cell_ids = 1000 + rng.permutation(mesh.n_cells)
    facets = np.array([[0, 0], [3, 0], [5, 3], [4, 5]])
    return Mesh(nodes, mesh.cells, {**mesh.node_sets, "LONE": [nodes.shape[0] - 1, 0]},
                {"LEFT": [0, 3], "TOP": [1, 2, 4, 5]}, node_ids, cell_ids, facet_sets={"WALL": facets})


# ---------------------------------------------------------------------------------------- degree 2
@pytest.mark.parametrize("name", GENERATED)
def test_new_middle_nodes_follow_in_the_order_of_their_edges_at_the_mean_of_the_corners(name):
    """The new nodes come after the others, one per edge (pair of corners), the pairs in lexicographic order (the
    smaller index first), each at the mean of its two corners, and every cell around an edge takes it: the mesh of the
    former ``meshes/box.py quadratic``, which with_degree(2) gave bit for bit on these meshes before it was removed
    (nodes, cells and node sets; step 0 of the plan of 22/11/2026), so that the results of its callers did not
    change."""
    mesh = GENERATED[name]()
    converted = mesh.with_degree(2)
    pairs = []
    for cell_type, conn in converted.cells.items():
        ends = np.sort(conn[:, np.array(EDGES[cell_type])], axis=-1)                     # [c, e, 2]
        middle = conn[:, CORNERS[cell_type]:]
        pairs.append(np.concatenate([ends, middle[..., None]], axis=-1).reshape(-1, 3))
    pairs = np.unique(np.concatenate(pairs), axis=0)                                     # (i, j, middle)
    assert np.unique(pairs[:, :2], axis=0).shape[0] == pairs.shape[0]                    # one middle per edge
    np.testing.assert_array_equal(pairs[:, 2], mesh.n_nodes + np.arange(pairs.shape[0]))  # lexicographic order
    np.testing.assert_array_equal(converted.nodes[:mesh.n_nodes], mesh.nodes)
    assert converted.nodes[mesh.n_nodes:].tobytes() == mesh.nodes[pairs[:, :2]].mean(axis=1).tobytes()
    for set_name, ids in mesh.node_sets.items():                           # the middles of the edges of a set
        inside = np.isin(pairs[:, :2], ids).all(axis=1)
        np.testing.assert_array_equal(converted.node_sets[set_name], np.concatenate([ids, pairs[inside, 2]]))


@pytest.mark.parametrize("name", GENERATED)
def test_round_trips_give_the_same_mesh(name):
    """linear -> 2 -> 1 and quadratic -> 1 -> 2 give the mesh back bit for bit, sets included; a mesh of the degree
    asked is returned as it is."""
    linear = GENERATED[name]()
    quadratic_mesh = linear.with_degree(2)
    same_mesh(quadratic_mesh.with_degree(1), linear)
    same_mesh(quadratic_mesh.with_degree(1).with_degree(2), quadratic_mesh)
    assert linear.with_degree(1) is linear
    assert quadratic_mesh.with_degree(2) is quadratic_mesh


def test_quadratic_meshes_of_the_generators_come_back_and_curved_edges_become_straight():
    """The bracket (hex20, its sets made on the quadratic mesh) to degree 1 and back is itself; the quarter disc of
    quad8 to degree 1 is the disc of quad4 (its corners on the arc to round-off: the disc puts every node of the arc
    back on the circle), its middle nodes on the arc lost: back to degree 2 they are on the chords."""
    same_mesh(bracket().with_degree(1).with_degree(2), bracket())
    for linear_type, quadratic_type in (("quad4", "quad8"), ("tri3", "tri6")):
        curved = disc(1.0, 0.1, cell_type=quadratic_type)
        linear = disc(1.0, 0.1, cell_type=linear_type)
        np.testing.assert_allclose(curved.with_degree(1).nodes, linear.nodes, rtol=0.0, atol=1e-15)
        same_mesh(Mesh(linear.nodes, curved.with_degree(1).cells, curved.with_degree(1).node_sets), linear)
        straight = curved.with_degree(1).with_degree(2)
        np.testing.assert_array_equal(straight.cells[quadratic_type], curved.cells[quadratic_type])
        arc = curved.node_sets["ARC"]
        radius = np.hypot(*straight.nodes[arc, :2].T)
        corners = np.isin(arc, curved.cells[quadratic_type][:, :CORNERS[quadratic_type]])
        np.testing.assert_allclose(np.hypot(*curved.nodes[arc, :2].T), 1.0, rtol=1e-15)
        np.testing.assert_allclose(radius[corners], 1.0, rtol=1e-15)
        assert (radius[~corners] < 1.0 - 1e-6).all()


def test_sets_and_ids_of_the_file_are_kept():
    """Degree 2: the cell order, the element sets, the facet sets and the cell ids kept; the node sets gain the middles
    of their edges, the node ids continue from the largest. Degree 1 gives them back; a node of no cell stays."""
    mesh = deck_like()
    converted = mesh.with_degree(2)
    assert list(converted.cells) == ["hex20"]
    np.testing.assert_array_equal(converted.cells["hex20"][:, :8], mesh.cells["hex8"])
    for name in mesh.element_sets:
        np.testing.assert_array_equal(converted.element_sets[name], mesh.element_sets[name])
    np.testing.assert_array_equal(converted.facet_sets["WALL"], mesh.facet_sets["WALL"])
    np.testing.assert_array_equal(converted.cell_ids, mesh.cell_ids)
    n_new = converted.n_nodes - mesh.n_nodes
    np.testing.assert_array_equal(converted.node_ids, np.concatenate([mesh.node_ids,
                                                                      mesh.node_ids.max() + 1 + np.arange(n_new)]))
    np.testing.assert_array_equal(converted.node_sets["LONE"], mesh.node_sets["LONE"])    # no edge has both ends
    x0 = converted.node_sets["x0"]                                         # the face x = 0: corners and middles
    np.testing.assert_array_equal(x0, converted.nodes_where(lambda x, y, z: x == 0.0))
    assert x0.size == mesh.node_sets["x0"].size + 7                        # 2 x 1 faces: 7 edges
    same_mesh(converted.with_degree(1), mesh)


def test_degree_1_removes_only_the_middle_nodes_left_unused():
    """Degree 1 removes the middle nodes of no cell, and only them: a node of no cell before stays, a middle node that
    a linear cell uses stays; the nodes keep their order, the node sets and ids follow (a set may become empty)."""
    quadratic_mesh = deck_like().with_degree(2)
    conn = quadratic_mesh.cells["hex20"]
    middle = conn[0, 8]                                                    # a middle node, a corner of a quad4 too
    lone = deck_like().n_nodes - 1                                         # the node of no cell
    assert conn[1, 9] != middle
    mesh = Mesh(quadratic_mesh.nodes, {"hex20": conn, "quad4": np.array([[middle, conn[0, 1], conn[0, 2], 0]])},
                {"MIDDLES": conn[:, 8:].ravel(), "ONE": [conn[1, 9]], "LONE": [lone]},
                node_ids=quadratic_mesh.node_ids)
    linear = mesh.with_degree(1)
    kept = np.setdiff1d(np.arange(mesh.n_nodes), np.setdiff1d(conn[:, 8:], [middle]))
    assert kept.size == deck_like().n_nodes + 1
    np.testing.assert_array_equal(linear.nodes, mesh.nodes[kept])
    np.testing.assert_array_equal(linear.node_ids, mesh.node_ids[kept])
    index = np.full(mesh.n_nodes, -1)
    index[kept] = np.arange(kept.size)
    np.testing.assert_array_equal(linear.cells["hex8"], index[conn[:, :8]])
    np.testing.assert_array_equal(linear.cells["quad4"], index[mesh.cells["quad4"]])
    np.testing.assert_array_equal(linear.node_sets["MIDDLES"], [index[middle]])
    assert linear.node_sets["ONE"].size == 0
    np.testing.assert_array_equal(linear.node_sets["LONE"], [index[lone]])


def test_blocks_that_become_one_type_are_merged_their_sets_and_ids_following():
    """quad4, tri6, quad8 to degree 2: the quad8 block comes from the quad4 and the quad8 cells, so the quad8 cells move
    up before the tri6; the element sets, the facet sets and the cell ids follow the cells. Degree 1 the same way."""
    reference = rectangle(4, 2, 1.0, 0.5, tri_from_x=0.5).with_degree(2)              # quad8, then tri6
    quads, tris = reference.cells["quad8"], reference.cells["tri6"]
    cells = {"quad4": quads[:1, :4], "tri6": tris, "quad8": quads[1:]}
    n_quads, n_tris = quads.shape[0], tris.shape[0]
    mixed = Mesh(reference.nodes, cells, element_sets={"TRIS": 1 + np.arange(n_tris), "LAST": [1 + n_tris]},
                 cell_ids=10 + np.arange(n_quads + n_tris), facet_sets={"F": [[0, 0], [1, 2], [1 + n_tris, 1]]})
    converted = mixed.with_degree(2)
    assert list(converted.cells) == ["quad8", "tri6"]
    np.testing.assert_array_equal(converted.cells["quad8"][1:], quads[1:])
    np.testing.assert_array_equal(converted.cells["tri6"], tris)
    assert converted.n_nodes == reference.n_nodes + 2              # the middles of the two edges of the quad4 alone
    np.testing.assert_array_equal(converted.nodes[converted.cells["quad8"]], reference.nodes[quads])
    np.testing.assert_array_equal(converted.element_sets["TRIS"], n_quads + np.arange(n_tris))
    np.testing.assert_array_equal(converted.element_sets["LAST"], [1])
    np.testing.assert_array_equal(converted.cell_ids, 10 + np.r_[0, 1 + n_tris + np.arange(n_quads - 1),
                                                                 1 + np.arange(n_tris)])
    np.testing.assert_array_equal(converted.facet_sets["F"], [[0, 0], [1, 1], [n_quads, 2]])
    linear = Mesh(reference.nodes, {"quad8": quads[:1], "tri3": tris[:, :3], "quad4": quads[1:, :4]},
                  element_sets={"TRIS": 1 + np.arange(n_tris)}).with_degree(1)
    assert list(linear.cells) == ["quad4", "tri3"]
    np.testing.assert_array_equal(linear.element_sets["TRIS"], n_quads + np.arange(n_tris))
    assert linear.n_nodes == reference.n_nodes - 4      # the middles of the quad8 only: those of no cell before stay


# --------------------------------------------------------------------------------- mixed degrees
def compact(nodes, cells):
    """The mesh of ``cells`` on the nodes that they use only, renumbered in their order."""
    used = np.unique(np.concatenate([c.ravel() for c in cells.values()]))
    renumber = np.full(nodes.shape[0], -1)
    renumber[used] = np.arange(used.size)
    return Mesh(nodes[used], {t: renumber[c] for t, c in cells.items()})


def two_cubes(offset=(1.0, 0.0, 0.0), first="hex20", second="hex8"):
    """Two unit cubes, the second moved by ``offset`` (a shared face, an edge alone, a vertex alone), their nodes
    merged; ``first`` and ``second`` the degree of each (hex8: the corners of the hex20), no node outside a cell."""
    cube = box(1, 1, 1).with_degree(2)
    nodes = np.vstack([cube.nodes, cube.nodes + np.asarray(offset)])
    merged, index = np.unique(nodes, axis=0, return_inverse=True)       # coordinates in halves: exact
    index = index.reshape(-1)
    conn = [index[cube.cells["hex20"]], index[cube.n_nodes + cube.cells["hex20"]]]
    cells = {}
    for cell_type, c in ((first, conn[0]), (second, conn[1])):
        cells.setdefault(cell_type, []).append(c if cell_type == "hex20" else c[:, :8])
    return compact(merged, {t: np.concatenate(c) for t, c in cells.items()})


@pytest.mark.parametrize("offset,shared", [((1.0, 0.0, 0.0), "4 edges"), ((1.0, 1.0, 0.0), "1 edge")])
def test_mixed_degrees_sharing_a_face_or_an_edge_are_refused(offset, shared):
    """A hex8 beside a hex20, sharing a face (its 4 edges) or an edge alone: refused, the recipe in the message."""
    for first, second in (("hex20", "hex8"), ("hex8", "hex20")):
        mesh = two_cubes(offset, first, second)
        with pytest.raises(ValueError, match=rf"^linear cells \(hex8\) and quadratic cells \(hex20\) share {shared}, "
                                             r"e\.g\..* free there\. Make every cell quadratic: "
                                             r"mesh = mesh\.with_degree\(2\)$"):
            _refuse_mixed_degrees(mesh)


def test_mixed_degrees_name_the_file_ids_and_planar_cells_are_checked_too():
    mesh = rectangle(2, 1).with_degree(2)
    conn = mesh.cells["quad8"]
    mixed = Mesh(mesh.nodes, {"quad8": conn[:1], "quad4": conn[1:, :4]}, node_ids=100 + np.arange(mesh.n_nodes))
    with pytest.raises(ValueError, match=r"share 1 edge, e\.g\. the edge of the nodes 1 and 4 \(ids 101 and 104\)"):
        _refuse_mixed_degrees(mixed)


def test_one_degree_or_a_vertex_alone_is_accepted():
    for mesh in (box(2, 1, 1), box(2, 1, 1).with_degree(2), two_cubes((1.0, 1.0, 1.0)),
                 rectangle(3, 2, tri_from_x=0.4).with_degree(2), deck_like()):
        _refuse_mixed_degrees(mesh)


@pytest.mark.parametrize("offset", [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
@pytest.mark.parametrize("first,second", [("hex20", "hex8"), ("hex8", "hex20")])
def test_degree_2_repairs_a_mesh_of_mixed_degrees(offset, first, second):
    """The linear cell takes the middle nodes that the quadratic cell has on their shared edges: no middle node is left
    free (one middle node per edge, every node in a cell, the mesh accepted), and the mesh is the conforming one."""
    mixed = two_cubes(offset, first, second)
    repaired = mixed.with_degree(2)
    _refuse_mixed_degrees(repaired)
    assert list(repaired.cells) == ["hex20"]
    np.testing.assert_array_equal(repaired.cells["hex20"][int(first == "hex8")], mixed.cells["hex20"][0])
    conforming = two_cubes(offset, "hex20", "hex20")
    assert repaired.n_nodes == conforming.n_nodes == repaired.used_nodes().size
    np.testing.assert_array_equal(repaired.nodes[repaired.cells["hex20"]],             # the cubes in their order
                                  conforming.nodes[conforming.cells["hex20"]])


# ------------------------------------------------------------------------------------------- refusals
def test_refusals():
    """An edge on the diagonal of a quadrilateral face (hex8 + tet4 glued, hex20 + tet4, hex8 + tet10, a tri3 on a
    hex8 face) is refused; hexahedra and tetrahedra apart, or a quad4 on a hex8 face, are accepted. The cell types
    other than the eight, the degrees other than 1 and 2."""
    diagonal = (r"^with_degree\(2\) refuses a mesh where an edge of a cell is the diagonal of a quadrilateral face of "
                r"another \(\d+ edges?, e\.g\. the edge of the nodes \d+ and \d+\), as tetrahedra beside a hexahedron "
                r"or a triangle on its face: a hex20 or quad8 face has no node at the middle of its diagonal$")
    glued = box(2, 1, 1, cell_type="hex8", tet_from_x=0.5)          # a hex8, 6 tet4 on its face x = 1/2: 1 diagonal
    hex20 = Mesh(glued.nodes, {"hex8": glued.cells["hex8"]}).with_degree(2)
    tet10 = Mesh(glued.nodes, {"tet4": glued.cells["tet4"]}).with_degree(2)
    for mesh in (glued, Mesh(hex20.nodes, {"hex20": hex20.cells["hex20"], "tet4": glued.cells["tet4"]}),
                 Mesh(tet10.nodes, {"hex8": glued.cells["hex8"], "tet10": tet10.cells["tet10"]}),
                 Mesh(glued.nodes, {"hex8": glued.cells["hex8"], "tri3": glued.cells["hex8"][:, [0, 1, 2]]})):
        with pytest.raises(ValueError, match=diagonal.replace(r"\d+ edges?", "1 edge")):
            mesh.with_degree(2)
        mesh.with_degree(1)                                 # degree 1 places no middle node
    hexes = box(1, 1, 1).with_degree(2)
    tets = box(1, 1, 1, origin=(1.0, 0.0, 0.0), cell_type="tet4")
    apart = Mesh(np.vstack([hexes.nodes, tets.nodes]),       # the nodes of x = 1 not merged: the bodies do not touch
                 {"hex20": hexes.cells["hex20"], "tet4": hexes.n_nodes + tets.cells["tet4"]})
    assert list(apart.with_degree(2).cells) == ["hex20", "tet10"]
    assert list(apart.with_degree(1).cells) == ["hex8", "tet4"]
    tet10 = tets.with_degree(2)                       # hex20, tet10 and a tri3: no hexahedron or tetrahedron to convert
    quadratic_solids = Mesh(np.vstack([hexes.nodes, tet10.nodes]), {"hex20": hexes.cells["hex20"],
                                                                   "tet10": hexes.n_nodes + tet10.cells["tet10"],
                                                                   "tri3": [[0, 1, hexes.n_nodes]]})
    assert list(quadratic_solids.with_degree(2).cells) == ["hex20", "tet10", "tri6"]
    cube = box(1, 1, 1)
    skin = Mesh(cube.nodes, {"hex8": cube.cells["hex8"], "quad4": cube.cells["hex8"][:, [0, 3, 2, 1]]})
    converted = skin.with_degree(2)                         # a quad4 on a hex8 face: the quad8 takes its middle nodes
    assert converted.n_nodes == 20
    np.testing.assert_array_equal(np.sort(converted.cells["quad8"][0, 4:]),
                                  np.sort(converted.cells["hex20"][0, 8:12]))
    wedge = Mesh(np.eye(3).tolist() + [[0.0, 0.0, 0.0]] + (np.eye(3) + [0, 0, 1]).tolist() + [[0.0, 0.0, 1.0]],
                 {"hex8": np.arange(8)[None], "wedge6": np.array([[0, 1, 2, 4, 5, 6]])})
    for degree in (1, 2):
        with pytest.raises(ValueError, match=r"this mesh also has \['wedge6'\]"):
            wedge.with_degree(degree)
    for degree in (0, 3, 2.0, True, "2", None):
        with pytest.raises(ValueError, match="degree is 1 .linear cells. or 2 .quadratic cells., got"):
            box(1, 1, 1).with_degree(degree)


# ------------------------------------------------------------------------------------------ patch tests
def free_stiffness(mesh):
    """K on every dof of ``mesh`` (nothing held), E = 1, nu = 0.25."""
    setup = dj.model.Setup(mesh)
    setup.material("unit", E=1.0, nu=0.25)
    return setup.build().stiffness()


def interior_forces(mesh, u):
    """The largest force of K u at the nodes inside the unit cube, over the largest force."""
    forces = np.asarray(free_stiffness(mesh) @ jnp.asarray(u.reshape(-1))).reshape(-1, 3)
    inside = np.all((mesh.nodes > 1e-9) & (mesh.nodes < 1 - 1e-9), axis=1)
    return np.abs(forces[inside]).max() / np.abs(forces).max()


@pytest.mark.parametrize("cell_type,degree", [("hex8", 2), ("tet4", 2), ("hex20", 1), ("tet10", 1)])
def test_patch_test_on_converted_meshes(cell_type, degree):
    """A linear displacement on a mesh of ``cell_type`` converted to ``degree``, its interior nodes moved first
    (distorted linear cells made quadratic, or quadratic cells with curved edges made linear): K u vanishes at the
    interior nodes."""
    linear_type = {"hex20": "hex8", "tet10": "tet4"}.get(cell_type, cell_type)
    linear = box(3, 3, 3, cell_type=linear_type)
    expected = linear.with_degree(degree)                                  # the same cells, undistorted
    mesh = linear if degree == 2 else linear.with_degree(2)
    rng = np.random.default_rng(7)
    nodes = mesh.nodes.copy()
    inside = np.flatnonzero(np.all((nodes > 1e-9) & (nodes < 1 - 1e-9), axis=1))
    nodes[inside] += (0.04 if degree == 2 else 0.02) * rng.uniform(-1, 1, (inside.size, 3))   # curved when quadratic
    mesh = Mesh(nodes, mesh.cells).with_degree(degree)
    assert list(mesh.cells) == list(expected.cells) and mesh.n_nodes == expected.n_nodes
    assert interior_forces(mesh, mesh.nodes @ rng.standard_normal((3, 3)).T) < 1e-12


def test_pure_bending_is_exact_on_a_repaired_mesh():
    """A quadratic field (pure bending, no body force) on the unit cube of 2 x 2 x 2 hex20, half of them hex8 first and
    repaired by with_degree(2): K u vanishes at the interior nodes, as on the conforming mesh. A free middle node
    would break it."""
    conforming = box(2, 2, 2).with_degree(2)
    conn = conforming.cells["hex20"]
    linear = conforming.cell_centers()[:, 0] > 0.5
    mixed = compact(conforming.nodes, {"hex20": conn[~linear], "hex8": conn[linear, :8]})
    with pytest.raises(ValueError, match=r"^linear cells \(hex8\) and quadratic cells \(hex20\) share \d+ edges"):
        _refuse_mixed_degrees(mixed)
    repaired = mixed.with_degree(2)
    assert repaired.n_nodes == conforming.n_nodes
    x, y, z = repaired.nodes.T
    nu = 0.25
    u = np.stack([x * z, -nu * y * z, -0.5 * (x ** 2 + nu * (z ** 2 - y ** 2))], axis=1)   # pure bending about y
    assert interior_forces(repaired, u) < 1e-12
