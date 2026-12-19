"""`Mesh.boundary`: the skin of a mesh (decision ``docs/decisions/2026-11-20-mesh-boundary.md``).

The tests of the app's skin (the app ``study/skin.py``) ported to the facets: closed and outward for each
part, the volume of each part, a split by an element set, for hex8, tet4, hex20 and tet10; in 2D, the
perimeter and the signed area (curved facets of the quarter disc included); outward normals for the eight
cell types; interface facets kept on both sides; the numbering (cell, side, mid-side nodes, the edges of the planar
cells); wedges, pyramids, cells without facets, collapsed cells, shells in a solid mesh, a non-manifold facet; and, with
``--slow`` and ``HYTWIN_USECASES``, the skins of two real meshes (the parts of the pin-disc model, the hole surface of
an EX3 deck). The regions of facets of `Setup` (contacts, pressures) are facets of this skin (`test_contact.py`,
`test_hertz.py`).
"""
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from box import box, rectangle
from disc import combine, disc
from dyna_jax.elements import reference_element
from dyna_jax.exchange import FACES, read_deck
from dyna_jax.model import Boundary, Mesh, ProductTree
from helpers import local_edges

SOLID = ["hex8", "tet4", "hex20", "tet10"]
PLANAR = ["quad4", "tri3", "quad8", "tri6"]
LINEAR = {"hex20": "hex8", "tet10": "tet4", "quad8": "quad4", "tri6": "tri3"}
#: Corners of each facet type.
CORNERS = {"line2": 2, "line3": 2, "tri3": 3, "tri6": 3, "quad4": 4, "quad8": 4}
#: Facet types of each cell type.
FACET_TYPES = {"hex8": {"quad4"}, "tet4": {"tri3"}, "hex20": {"quad8"}, "tet10": {"tri6"},
               "quad4": {"line2"}, "tri3": {"line2"}, "quad8": {"line3"}, "tri6": {"line3"}}


def solid(cell_type, n=(3, 2, 2), size=(0.6, 0.4, 0.4), jitter=0.0):
    """A box of ``cell_type`` cells, its inner nodes moved at random by ``jitter`` times the cell size (the
    quadratic cells keep their mid-side nodes in the middle of straight edges)."""
    linear = box(*n, *size, cell_type=LINEAR.get(cell_type, cell_type))
    if jitter:
        linear = _jittered(linear, np.array(size) / np.array(n), jitter)
    return linear.with_degree(2) if cell_type in LINEAR else linear


def planar(cell_type, n=(3, 2), size=(0.6, 0.4), jitter=0.0):
    linear = rectangle(*n, *size, cell_type=LINEAR.get(cell_type, cell_type))
    if jitter:
        linear = _jittered(linear, np.array(size + (1.0,)) / np.array(n + (1,)), jitter, planar=True)
    return linear.with_degree(2) if cell_type in LINEAR else linear


def _jittered(mesh, step, jitter, planar=False):
    rng = np.random.default_rng(7)
    nodes = mesh.nodes.copy()
    low, high = nodes.min(axis=0), nodes.max(axis=0)
    inner = np.all((nodes > low + 1e-12) | (high - low < 1e-12), axis=1) & np.all((nodes < high - 1e-12)
                                                                                 | (high - low < 1e-12), axis=1)
    move = rng.uniform(-jitter, jitter, nodes.shape) * step
    if planar:
        move[:, 2] = 0.0
    nodes[inner] += move[inner]
    return Mesh(nodes, mesh.cells, mesh.node_sets)


def blocks(boundary):
    """(facet type, nodes [f, n], cell [f], side [f]) of each facet type, in the numbering of the facets."""
    start = 0
    for facet_type, nodes in boundary.facets.items():
        stop = start + nodes.shape[0]
        yield facet_type, nodes, boundary.cell[start:stop], boundary.side[start:stop]
        start = stop


def chosen(boundary, cells):
    """The facets of ``boundary`` owned by ``cells``: {facet type: nodes}."""
    return {t: nodes[np.isin(cell, cells)] for t, nodes, cell, _ in blocks(boundary)}


def outline(facets):
    """Directed segments [m, 2] of the outline of the facets: from each corner to the next through the
    mid-side node (a line2 or line3 facet is its own outline)."""
    segments = []
    for facet_type, nodes in facets.items():
        k = CORNERS[facet_type]
        quadratic = nodes.shape[1] > k
        for i in range(1 if k == 2 else k):
            j = (i + 1) % k
            segments += [nodes[:, [i, k + i]], nodes[:, [k + i, j]]] if quadratic else [nodes[:, [i, j]]]
    return np.concatenate(segments) if segments else np.zeros((0, 2), dtype=np.int64)


def closed_and_oriented(facets, dim):
    """3D: every segment of the outlines is run once in each direction (closed, coherently oriented); 2D:
    every node of the outlines starts one segment and ends one (closed loops)."""
    segments = outline(facets)
    if segments.size == 0:
        return False
    if dim == 2:
        starts, starts_count = np.unique(segments[:, 0], return_counts=True)
        ends, ends_count = np.unique(segments[:, 1], return_counts=True)
        return np.array_equal(starts, ends) and (starts_count == 1).all() and (ends_count == 1).all()
    directed, count = np.unique(segments, axis=0, return_counts=True)
    reverse = np.unique(segments[:, ::-1], axis=0)
    return (count == 1).all() and np.array_equal(directed, reverse)


def enclosed_volume(x, facets):
    """1/3 of the integral of x . n dS over the facets, on their corners (flat triangles, bilinear quads by
    a 2 x 2 Gauss rule, exact): the volume they enclose, positive for outward facets."""
    total = 0.0
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    for facet_type, nodes in facets.items():
        corners = x[nodes[:, :CORNERS[facet_type]]]
        if corners.shape[1] == 3:
            total += np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0
            continue
        for s in g:
            for t in g:
                N = np.array([(1 - s) * (1 - t), (1 + s) * (1 - t), (1 + s) * (1 + t), (1 - s) * (1 + t)]) / 4
                dNs = np.array([-(1 - t), 1 - t, 1 + t, -(1 + t)]) / 4
                dNt = np.array([-(1 - s), -(1 + s), 1 + s, 1 - s]) / 4
                p, a, b = (np.einsum("a,fai->fi", w, corners) for w in (N, dNs, dNt))
                total += np.einsum("ij,ij->i", p, np.cross(a, b)).sum() / 3.0
    return total


def cell_volume(mesh, cells=None, corners=True):
    """Volume (area in 2D) of the cells: the integral of det J by the rule of the cell, on the corners of its
    linear parent with ``corners`` (exact, the 2 x 2 x 2 Gauss rule of a trilinear hex too), else of the cell
    itself (exact for the planar cells)."""
    total, offset = 0.0, 0
    for cell_type, conn in mesh.cells.items():
        ref = reference_element(LINEAR.get(cell_type, cell_type) if corners else cell_type)
        pick = np.arange(conn.shape[0]) if cells is None else np.intersect1d(cells - offset, np.arange(conn.shape[0]))
        x = mesh.nodes[conn[pick][:, :ref.n_nodes]][..., :ref.dim]
        det = np.linalg.det(np.einsum("cai,qaj->cqij", x, ref.dN))
        total += (det * ref.weights).sum()
        offset += conn.shape[0]
    return total


def enclosed_area(x, facets):
    """1/2 of the integral of x dy - y dx over the facets (curved line3 by the Gauss rule of line3, exact for
    the parabola), positive for outward facets of a counter-clockwise boundary."""
    total = 0.0
    for facet_type, nodes in facets.items():
        ref = reference_element(facet_type)
        p = np.einsum("qa,fai->fqi", ref.N, x[nodes][..., :2])
        tangent = np.einsum("qa,fai->fqi", ref.dN[..., 0], x[nodes][..., :2])
        total += 0.5 * (ref.weights * (p[..., 0] * tangent[..., 1] - p[..., 1] * tangent[..., 0])).sum()
    return total


def two_parts(mesh, x=0.2):
    """Label 0 for the cells whose centre is before ``x``, 1 after."""
    return (mesh.cell_centers()[:, 0] > x).astype(np.int64)


# ---------------------------------------------------------------------------------------- solid skins
@pytest.mark.parametrize("cell_type", SOLID)
def test_skin_is_closed_and_outward_for_each_part(cell_type):
    """The app's test: with the parts as groups, the facets of each part are a closed outward surface
    enclosing its volume; without groups, the skin of the box, closed, with no facet inside."""
    mesh = solid(cell_type)
    labels = two_parts(mesh)
    boundary = mesh.boundary(groups=labels)
    assert isinstance(boundary, Boundary) and set(boundary.facets) == FACET_TYPES[cell_type]
    for k, volume in enumerate((0.2 * 0.4 * 0.4, 0.4 * 0.4 * 0.4)):
        facets = chosen(boundary, np.flatnonzero(labels == k))
        assert closed_and_oriented(facets, 3)
        assert enclosed_volume(mesh.nodes, facets) == pytest.approx(volume, rel=1e-12)
    skin = mesh.boundary()
    assert closed_and_oriented(skin.facets, 3)
    assert enclosed_volume(mesh.nodes, skin.facets) == pytest.approx(0.6 * 0.4 * 0.4, rel=1e-12)
    for nodes in skin.facets.values():                 # every facet on a face of the box
        x = mesh.nodes[nodes]
        on = [(np.abs(x[..., i] - v) < 1e-12).all(axis=1) for i, top in enumerate((0.6, 0.4, 0.4)) for v in (0, top)]
        assert np.any(on, axis=0).all()


@pytest.mark.parametrize("cell_type", SOLID)
def test_skin_split_along_an_element_set_closes_the_set(cell_type):
    """The app's test: an element set cut inside a part, or across two parts, given its own label, is a
    closed outward surface of its own volume; with the parts alone, its facets are not closed (no facet on
    the cut); a set that is a whole part, given its own label, changes nothing."""
    mesh = solid(cell_type)
    centers, parts = mesh.cell_centers(), two_parts(mesh)
    for cells, volume in ((np.flatnonzero(centers[:, 1] < 0.2), 0.6 * 0.2 * 0.4),              # across a and b
                          (np.flatnonzero((centers[:, 0] > 0.2) & (centers[:, 2] < 0.2)), 0.4 * 0.4 * 0.2)):
        labels = parts.copy()
        labels[cells] = 2
        whole, split = mesh.boundary(groups=parts), mesh.boundary(groups=labels)
        assert not closed_and_oriented(chosen(whole, cells), 3)
        assert closed_and_oriented(chosen(split, cells), 3)
        assert enclosed_volume(mesh.nodes, chosen(split, cells)) == pytest.approx(volume, rel=1e-12)
        mask = mesh.boundary(groups=np.isin(np.arange(mesh.n_cells), cells))           # a boolean mask: two labels
        assert closed_and_oriented(chosen(mask, cells), 3)
    labels = parts.copy()
    labels[parts == 1] = 2
    same, whole = mesh.boundary(groups=labels), mesh.boundary(groups=parts)
    for key in ("cell", "side"):
        np.testing.assert_array_equal(getattr(same, key), getattr(whole, key))
    assert list(same.facets) == list(whole.facets)
    for facet_type in same.facets:
        np.testing.assert_array_equal(same.facets[facet_type], whole.facets[facet_type])


@pytest.mark.parametrize("cell_type", SOLID)
def test_interface_facets_are_kept_once_on_each_side(cell_type):
    """With two labels, the facets on the interface x = 0.2 are kept twice: once by a cell of each label,
    with the same nodes in reverse orientation; one label everywhere gives the skin without groups; one label
    per cell keeps every face of every cell."""
    mesh = solid(cell_type)
    labels = two_parts(mesh)
    skin, boundary = mesh.boundary(), mesh.boundary(groups=labels)
    per_cell = {"hex8": 6, "hex20": 6, "tet4": 4, "tet10": 4}[cell_type]
    triangles = cell_type in ("tet4", "tet10")
    interface = 2 * 2 * (2 if triangles else 1)                     # facets of one side of the 0.4 x 0.4 cut
    assert boundary.n_facets == skin.n_facets + 2 * interface
    for facet_type, nodes, cell, side in blocks(boundary):
        x = mesh.nodes[nodes]
        on = (np.abs(x[..., 0] - 0.2) < 1e-12).all(axis=1)
        assert on.sum() == 2 * interface
        corners = nodes[on][:, :CORNERS[facet_type]]
        key = np.sort(corners, axis=1)
        order = np.lexsort(key.T[::-1])
        first, second = order[0::2], order[1::2]
        np.testing.assert_array_equal(key[first], key[second])                 # the same facet twice
        assert (labels[cell[on][first]] != labels[cell[on][second]]).all()     # from both sides
        a, b = corners[first], corners[second]                                 # reverse orientation
        for i in range(a.shape[0]):
            assert any(np.array_equal(np.roll(a[i][::-1], s), b[i]) for s in range(a.shape[1]))
    one = mesh.boundary(groups=np.zeros(mesh.n_cells, dtype=np.int64))
    np.testing.assert_array_equal(one.cell, skin.cell)
    every = mesh.boundary(groups=np.arange(mesh.n_cells))
    assert every.n_facets == per_cell * mesh.n_cells
    np.testing.assert_array_equal(every.cell, np.repeat(np.arange(mesh.n_cells), per_cell))
    np.testing.assert_array_equal(every.side, np.tile(np.arange(per_cell), mesh.n_cells))


# --------------------------------------------------------------------------------------- planar skins
@pytest.mark.parametrize("cell_type", PLANAR)
def test_planar_skin_has_the_perimeter_and_the_signed_area(cell_type):
    """A rectangle: the skin is a closed loop of perimeter 2 (a + b) enclosing the area a b, positive (outward
    facets, counter-clockwise); with two labels each part encloses its own area; the quarter disc with curved
    facets (quad8, tri6) and the disc beside a block: the area of each body equals that of its cells."""
    mesh = planar(cell_type)
    skin = mesh.boundary()
    assert set(skin.facets) == FACET_TYPES[cell_type]
    assert closed_and_oriented(skin.facets, 2)
    segments = outline(skin.facets)
    assert np.linalg.norm(np.diff(mesh.nodes[segments], axis=1), axis=-1).sum() == pytest.approx(2.0, rel=1e-12)
    assert enclosed_area(mesh.nodes, skin.facets) == pytest.approx(0.6 * 0.4, rel=1e-12)
    labels = two_parts(mesh)
    boundary = mesh.boundary(groups=labels)
    for k, area in enumerate((0.2 * 0.4, 0.4 * 0.4)):
        facets = chosen(boundary, np.flatnonzero(labels == k))
        assert closed_and_oriented(facets, 2)
        assert enclosed_area(mesh.nodes, facets) == pytest.approx(area, rel=1e-12)
    bodies = combine({"D": disc(2.0, 0.25, cell_type=cell_type), "B": planar(cell_type, (4, 2), (3.0, 1.0))})
    skin = bodies.boundary()
    assert closed_and_oriented(skin.facets, 2)
    for name in ("D", "B"):
        cells = bodies.element_sets[name]
        facets = chosen(skin, cells)
        assert closed_and_oriented(facets, 2)
        assert enclosed_area(bodies.nodes, facets) == pytest.approx(cell_volume(bodies, cells, corners=False),
                                                                    rel=1e-12)
    curved = disc(2.0, 0.25, cell_type=cell_type)
    if cell_type in ("quad8", "tri6"):             # the arc is curved: its area is not that of the corners
        assert abs(enclosed_area(curved.nodes, curved.boundary().facets) - np.pi) < 2e-3


# --------------------------------------------------------------------------------------- orientation
@pytest.mark.parametrize("cell_type", SOLID + PLANAR)
def test_facet_normals_point_out_of_their_cell(cell_type):
    """On a distorted mesh, the normal of every facet (right-hand rule on its corners in 3D, the tangent
    turned clockwise in 2D), interface facets included, points away from the centre of its cell."""
    mesh = solid(cell_type, (4, 3, 3), jitter=0.08) if cell_type in SOLID else planar(cell_type, (5, 4), jitter=0.2)
    boundary = mesh.boundary(groups=np.arange(mesh.n_cells))          # every face of every cell
    centers = mesh.cell_centers()
    for facet_type, nodes, cell, _ in blocks(boundary):
        x = mesh.nodes[nodes[:, :CORNERS[facet_type]]]
        if facet_type.startswith("line"):
            t = x[:, 1] - x[:, 0]
            normal = np.stack([t[:, 1], -t[:, 0], np.zeros(len(t))], 1)
        elif CORNERS[facet_type] == 3:
            normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        else:
            normal = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
        assert (np.einsum("ij,ij->i", normal, x.mean(axis=1) - centers[cell]) > 0).all()


# ----------------------------------------------------------------------------------------- numbering
@pytest.mark.parametrize("cell_type", SOLID + PLANAR)
def test_facets_are_numbered_by_cell_and_side_with_their_middles(cell_type):
    """The facets of a type follow the cells, then the sides; their corners are the face ``side`` of
    ``exchange.FACES`` in the cell ``cell``; a mid-side node is a node of that cell in the middle of its two
    corners (straight edges); the edges of a planar cell are those of its element module (``helpers.local_edges``),
    in the same order."""
    mesh = solid(cell_type, jitter=0.1) if cell_type in SOLID else planar(cell_type, jitter=0.1)
    boundary = mesh.boundary(groups=np.arange(mesh.n_cells))
    conn = mesh.cells[cell_type]
    assert boundary.cell.dtype == np.int64 and boundary.side.dtype == np.int64
    for facet_type, nodes, cell, side in blocks(boundary):
        assert nodes.dtype == np.int64
        assert (np.diff(cell * 10 + side) > 0).all()                               # by cell, then side
        k = CORNERS[facet_type]
        for f in range(nodes.shape[0]):
            np.testing.assert_array_equal(nodes[f, :k], conn[cell[f], list(FACES[cell_type][side[f]])])
            assert np.isin(nodes[f], conn[cell[f]]).all()
        if nodes.shape[1] > k:
            x = mesh.nodes[nodes]
            ends = [(i, (i + 1) % k) for i in range(1 if k == 2 else k)]
            for m, (i, j) in enumerate(ends):
                np.testing.assert_allclose(x[:, k + m], (x[:, i] + x[:, j]) / 2, atol=1e-14)
        if cell_type in PLANAR:
            assert facet_type == ("line3" if cell_type in ("quad8", "tri6") else "line2")
            np.testing.assert_array_equal(nodes, conn[cell[:, None], local_edges(cell_type)[side]])


def test_wedges_pyramids_and_cells_without_facets():
    """A wedge6 and a pyramid5 alone: closed outward skins of tri3 and quad4 facets, enclosing their volumes;
    a wedge15 gives its corners only; masses and beams give no facet; a mesh of beams an empty boundary."""
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
    wedge = Mesh(nodes, {"wedge6": np.arange(6)[None], "mass": np.array([[0]]), "bar2": np.array([[0, 5]])})
    boundary = wedge.boundary()
    assert list(boundary.facets) == ["tri3", "quad4"]
    assert boundary.facets["tri3"].shape == (2, 3) and boundary.facets["quad4"].shape == (3, 4)
    np.testing.assert_array_equal(boundary.cell, np.zeros(5))
    np.testing.assert_array_equal(boundary.side, [0, 1, 2, 3, 4])
    assert closed_and_oriented(boundary.facets, 3)
    assert enclosed_volume(nodes, boundary.facets) == pytest.approx(0.5, rel=1e-14)
    middles = np.array([[0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0], [0.5, 0, 1], [0.5, 0.5, 1], [0, 0.5, 1],
                        [0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]])
    quadratic_wedge = Mesh(np.vstack([nodes, middles]), {"wedge15": np.arange(15)[None]}).boundary()
    assert {t: f.shape for t, f in quadratic_wedge.facets.items()} == {"tri3": (2, 3), "quad4": (3, 4)}
    for facet_type in boundary.facets:
        np.testing.assert_array_equal(quadratic_wedge.facets[facet_type], boundary.facets[facet_type])
    base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], dtype=float)
    pyramid = Mesh(base, {"pyramid5": np.arange(5)[None]}).boundary()
    assert {t: f.shape for t, f in pyramid.facets.items()} == {"quad4": (1, 4), "tri3": (4, 3)}
    assert closed_and_oriented(pyramid.facets, 3)
    assert enclosed_volume(base, pyramid.facets) == pytest.approx(1 / 3, rel=1e-14)
    beams = Mesh(nodes, {"bar2": np.array([[0, 1], [1, 2]])}).boundary()
    assert beams.facets == {} and beams.n_facets == 0 and beams.cell.shape == beams.side.shape == (0,)


def test_collapsed_cells_match_by_their_distinct_corners():
    """A hex8 collapsed into a wedge (nodes 2 and 5 repeated) on a tet4: its bottom quad [0, 2, 2, 1] meets the
    triangle of the tet and is dropped with it, its collapsed side [2, 5, 5, 2] has no area and is dropped; the
    skin is closed and encloses the wedge and the tet; a quad4 written as a triangle drops its collapsed edge."""
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [0.2, 0.2, -1]])
    mesh = Mesh(nodes, {"hex8": np.array([[0, 1, 2, 2, 3, 4, 5, 5]]), "tet4": np.array([[0, 2, 1, 6]])})
    for groups in (None, np.array([0, 1])):
        boundary = mesh.boundary(groups=groups)
        hex_faces = {(c, s) for c, s in zip(boundary.cell.tolist(), boundary.side.tolist()) if c == 0}
        if groups is None:
            assert hex_faces == {(0, 0), (0, 1), (0, 2), (0, 5)} and boundary.n_facets == 7
            assert closed_and_oriented(boundary.facets, 3)
            assert enclosed_volume(nodes, boundary.facets) == pytest.approx(0.5 + 1 / 6, rel=1e-14)
        else:                                       # the interface kept on both sides, not the collapsed side
            assert hex_faces == {(0, 0), (0, 1), (0, 2), (0, 4), (0, 5)} and boundary.n_facets == 9
            for k, volume in enumerate((0.5, 1 / 6)):
                facets = chosen(boundary, [k])
                assert closed_and_oriented(facets, 3)
                assert enclosed_volume(nodes, facets) == pytest.approx(volume, rel=1e-14)
    triangle = Mesh(nodes[:3, :2], {"quad4": np.array([[0, 1, 2, 2]])}).boundary()
    np.testing.assert_array_equal(triangle.facets["line2"], [[0, 1], [1, 2], [2, 0]])
    np.testing.assert_array_equal(triangle.side, [0, 1, 3])


def test_planar_cells_of_a_solid_mesh_give_no_facet():
    """Shells on a face of a hex8 box (the quad4 of a 3D deck): the skin is that of the box alone, the cells
    and sides unchanged; their edges are not facets."""
    box_mesh = solid("hex8")
    skin = box_mesh.boundary()
    bottom = skin.facets["quad4"][(np.abs(box_mesh.nodes[skin.facets["quad4"]][..., 2]) < 1e-12).all(axis=1)]
    shells = Mesh(box_mesh.nodes, {"hex8": box_mesh.cells["hex8"], "quad4": bottom[:, ::-1]})
    boundary = shells.boundary(groups=np.arange(shells.n_cells) >= box_mesh.n_cells)
    assert list(boundary.facets) == ["quad4"]
    np.testing.assert_array_equal(boundary.facets["quad4"], skin.facets["quad4"])
    np.testing.assert_array_equal(boundary.cell, skin.cell)
    np.testing.assert_array_equal(boundary.side, skin.side)


def test_a_facet_of_more_than_two_cells_is_dropped():
    """Three quads on one edge (a non-manifold mesh): that edge is dropped from all three, with or without
    groups; their other edges stay."""
    nodes = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, -1], [1, -1], [2, 0], [2, 1]], dtype=float)
    quads = np.array([[0, 1, 2, 3], [1, 0, 4, 5], [0, 1, 7, 6]])
    mesh = Mesh(nodes, {"quad4": quads})
    for groups in (None, np.arange(3)):
        edges = mesh.boundary(groups=groups).facets["line2"]
        assert edges.shape == (9, 2)
        assert not (np.sort(edges, axis=1) == [0, 1]).all(axis=1).any()


def test_groups_are_checked():
    mesh = solid("hex8")
    with pytest.raises(ValueError, match=r"one integer label per cell \[12\]"):
        mesh.boundary(groups=np.zeros(11, dtype=np.int64))
    with pytest.raises(ValueError, match="one integer label per cell"):
        mesh.boundary(groups=np.zeros(mesh.n_cells))
    labels = mesh.boundary(groups=[0] * 6 + [1] * 6)                  # a list of integers
    assert labels.n_facets > mesh.boundary().n_facets


# ----------------------------------------------------------------------------------- real meshes
def _usecases(relative):
    root = os.environ.get("HYTWIN_USECASES")
    if not root or not (Path(root) / relative).is_file():
        pytest.skip(f"real data absent: set HYTWIN_USECASES to the folder holding {relative}")
    return Path(root) / relative


@pytest.mark.slow
def test_pin_disc_parts_are_closed_skins_of_their_volumes():
    """The blade-pin-disc model (97,872 hex8, four parts): with the parts as groups, every part is a closed
    outward surface whose bilinear facets enclose the volume of its cells (both exact on the corners, 1e-10);
    the interfaces are kept on both sides."""
    deck = read_deck(_usecases("pin_disc/frein.cdb"), units="m")
    mesh, tree = Mesh.from_deck(deck), ProductTree.from_deck(deck)
    labels = np.full(mesh.n_cells, -1)
    for k, path in enumerate(tree.paths("part")):
        labels[tree.cells(path, mesh)] = k
    assert (labels >= 0).all()
    skin, boundary = mesh.boundary(), mesh.boundary(groups=labels)
    assert closed_and_oriented(skin.facets, 3)
    assert enclosed_volume(mesh.nodes, skin.facets) == pytest.approx(cell_volume(mesh), rel=1e-10)
    assert boundary.n_facets > skin.n_facets
    for k in range(labels.max() + 1):
        cells = np.flatnonzero(labels == k)
        facets = chosen(boundary, cells)
        assert closed_and_oriented(facets, 3), tree.paths("part")[k]
        assert enclosed_volume(mesh.nodes, facets) == pytest.approx(cell_volume(mesh, cells), rel=1e-10)


@pytest.mark.slow
def test_ex3_skin_holds_the_hole_surface_of_the_deck(tmp_path):
    """An EX3 specimen (5,288 tet10, Abaqus): the skin is closed and outward, its corner triangles enclose
    the volume of the corner tetrahedra (1e-12); every face of the surface S_Hole of the deck (element,
    face number) is a facet of the skin with that cell and that side."""
    name = "04_Abaqus_INPUTS/Hole_Bearing_SB_S355M_10_15.inp"
    with zipfile.ZipFile(_usecases("static_bolt/04_Abaqus_INPUTS.zip")) as archive:
        archive.extract(name, tmp_path)
    deck = read_deck(tmp_path / name, units="mm", skip_elements={"R3D4"})
    mesh = Mesh.from_deck(deck)
    skin = mesh.boundary()
    assert list(skin.facets) == ["tri6"]
    assert closed_and_oriented(skin.facets, 3)
    assert enclosed_volume(mesh.nodes, skin.facets) == pytest.approx(cell_volume(mesh), rel=1e-12)
    surface = deck.surfaces["S_Hole"]
    assert surface.shape[0] == 318
    order = np.argsort(mesh.cell_ids)
    cells = order[np.searchsorted(mesh.cell_ids[order], surface[:, 0])]
    pairs = set(zip(skin.cell.tolist(), skin.side.tolist()))
    assert all((c, s) in pairs for c, s in zip(cells.tolist(), surface[:, 1].tolist()))
