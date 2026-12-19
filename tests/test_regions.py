"""The one rule of the regions (``model/_regions.py``, step 0 of the plan of the app
``docs/plans/2026-11-21-mise-en-donnees.md``; decision ``docs/decisions/2026-11-21-setup-api.md``).

A region is a name (a part path, exact or an assembly by its prefix; an element set; a node set; a facet set), an
explicit form ``(kind, name)``, a list of them (their union) or numbers; what it gives depends on the argument
(cells, nodes, facets, or the region as it is for the viewer). Checked here: the table of the module on two bodies
of a product tree, the ambiguity rule (refused only when the meanings differ, with the explicit forms to give), the
refusals with the close names, the facet sets of a mesh (`Mesh.facet_sets`, `with_sets(facet_sets=)`, the surfaces
of a deck: those of notebook 08 give the slave nodes it computes by hand), the face zones of the tree resolved on
them, ``ProductTree.part_index`` (one label per cell, the first part of the tree on an overlap, the colour by part
of a scene), and ``on=`` of the viewer on the same rule.
"""
import logging
import re
from pathlib import Path

import numpy as np
import pytest

import dyna_jax as dj
from box import box, rectangle
from disc import block, combine, disc
from dyna_jax.exchange import DeckData, ElementBlock
from dyna_jax.model import Assembly, Mesh, Part, ProductTree, Zone
from dyna_jax.model._regions import KINDS, Regions, regions_of
from dyna_jax.view._look import _look
from helpers import local_edges

R, H = 10.0, 1.0


def bench():
    """A quad8 cylinder on a quad8 block, one mesh (``combine``: the sets ``CYL.ARC``, ``BLOCK.TOP``, ``CYL`` both a
    node set and an element set...), a tree ``bench`` of two parts, and the regions of both."""
    mesh = combine({"CYL": disc(R, H, fine=1.5, cell_type="quad8"),
                    "BLOCK": block(R, R, H, fine=1.5, top=-R, cell_type="quad8")})
    tree = ProductTree(Assembly("bench", [Part("cylinder", zone=Zone(elements="CYL"), material="polymer"),
                                          Part("block", zone=Zone(elements="BLOCK"), material="steel")]))
    return mesh, tree, regions_of(mesh, tree)


def skin_rows(mesh, within=None, cells=None):
    """The rows (cell, side) of the skin, those whose nodes all lie in ``within``, or those of ``cells``: by hand."""
    skin = mesh.boundary()
    rows, start, kept = np.stack([skin.cell, skin.side], axis=1), 0, []
    for nodes in skin.facets.values():
        part = rows[start:start + nodes.shape[0]]
        start += nodes.shape[0]
        keep = np.ones(len(part), bool) if within is None else np.isin(nodes, within).all(axis=1)
        if cells is not None:
            keep &= np.isin(part[:, 0], cells)
        kept.append(part[keep])
    return np.unique(np.concatenate(kept), axis=0)


# ------------------------------------------------------------------------------------------------ the table
def test_a_region_gives_cells_nodes_or_facets_by_the_table():
    """Parts (an assembly by its prefix), element sets, node sets, facet sets, explicit forms, lists and numbers, each
    to cells, nodes and facets as the table of the module says."""
    mesh, tree, regions = bench()
    cyl, blk = mesh.element_sets["CYL"], mesh.element_sets["BLOCK"]
    arc = skin_rows(mesh, within=mesh.node_sets["CYL.ARC"])
    mesh = mesh.with_sets(facet_sets={"CONTACT": arc})
    regions = regions_of(mesh, tree)
    # cells: a part, an assembly (its parts), an element set, a list, numbers; refused for node and facet sets
    assert np.array_equal(regions.cells("bench/cylinder"), cyl)
    assert np.array_equal(regions.cells("bench"), np.arange(mesh.n_cells))
    assert np.array_equal(regions.cells(["BLOCK", ("part", "bench/cylinder")]), np.arange(mesh.n_cells))
    assert np.array_equal(regions.cells([3, 1, 3]), [1, 3]) and regions.cells(np.array([], int)).size == 0
    # nodes: of the cells, the set, of the facets
    assert np.array_equal(regions.nodes("bench/block"), mesh.nodes_of(blk))
    assert np.array_equal(regions.nodes("CYL.TOP"), mesh.node_sets["CYL.TOP"])
    assert np.array_equal(regions.nodes("CONTACT"), mesh.node_sets["CYL.ARC"])
    assert np.array_equal(regions.nodes(np.array([5, 2])), [2, 5])
    # facets: the skin of cells, the skin within a node set, the set, numbers (cell, side)
    assert np.array_equal(regions.facets("CYL.ARC"), arc) and np.array_equal(regions.facets("CONTACT"), arc)
    assert np.array_equal(regions.facets("bench/cylinder"), skin_rows(mesh, cells=cyl))
    assert np.array_equal(regions.facets(("cell", "BLOCK")), skin_rows(mesh, cells=blk))
    assert np.array_equal(regions.facets([[4, 1], [0, 2], [4, 1]]), [[0, 2], [4, 1]])
    # the region as it is (the viewer): the cells of a part, the nodes of a node set
    assert regions.items(["bench", "CYL.TOP"]) == (("part", "bench"), ("node", "CYL.TOP"))
    assert np.array_equal(regions.give(("node", "CYL.TOP"), "items"), mesh.node_sets["CYL.TOP"])
    assert KINDS == ("part", "cell", "node", "facet")


def test_a_name_in_several_kinds_is_refused_only_when_their_meanings_differ():
    """``CYL`` is a node set and an element set of the same body (an instance of a deck): the same nodes and the same
    facets, so the name is taken; ``cells`` takes only the element set. A node set and an element set of the same name
    but other items are refused with the explicit forms; the viewer (the region as it is) tells cells from nodes."""
    mesh, tree, regions = bench()
    assert regions.items("CYL", "nodes") == (("cell", "CYL"),)
    assert np.array_equal(regions.nodes("CYL"), mesh.node_sets["CYL"])
    assert np.array_equal(regions.facets("CYL"), regions.facets(("node", "CYL")))
    assert np.array_equal(regions.cells("CYL"), mesh.element_sets["CYL"])
    message = ("nodes: 'CYL' names an element set and a node set that do not give the same items; give ('cell', "
               "'CYL') or ('node', 'CYL') (or a list of them for the union)")
    other = regions_of(mesh.with_sets(node_sets={"CYL": mesh.node_sets["CYL.TOP"]}), tree)
    with pytest.raises(ValueError, match=re.escape(message)):
        other.nodes("CYL")
    assert np.array_equal(other.nodes(("node", "CYL")), mesh.node_sets["CYL.TOP"])
    with pytest.raises(ValueError, match="names an element set and a node set"):
        regions.items("CYL", "items", "view: on")


def test_the_refusals_name_what_to_give_and_the_close_names():
    """An unknown name (the close names, else the names of the kinds), a kind the argument does not take, an unknown
    explicit form, a tuple of two names, an empty list, a boolean mask, numbers out of range or of the wrong shape, a
    side that the cell does not have, numbers for the viewer, anything else."""
    mesh, tree, regions = bench()
    refusals = [
        (ValueError, "nodes: no part, element set or node set 'CYL.TOPP'; close names: 'CYL.TOP'",
         lambda: regions.nodes("CYL.TOPP")),
        (ValueError, "nodes: no part, element set or node set 'nothing'; parts ['bench', 'bench/cylinder', "
         "'bench/block']; element sets ['CYL', 'BLOCK']", lambda: regions.nodes("nothing")),
        (ValueError, "cells: no part or element set 'bench/cylindre'; close names: 'bench/cylinder'",
         lambda: regions.cells("bench/cylindre")),
        (ValueError, "cells takes a part or an element set; 'CYL.TOP' is a node set",
         lambda: regions.cells("CYL.TOP")),
        (ValueError, "cells takes a part or an element set; ('node', 'CYL') is a node set",
         lambda: regions.cells(("node", "CYL"))),
        (ValueError, "nodes: no node set 'CYL.ARK'; close names: 'CYL.ARC'",
         lambda: regions.nodes(("node", "CYL.ARK"))),
        (ValueError, "nodes: ('CYL.TOP', 'CYL.ARC') is no explicit form: its kind is one of ('part', 'cell', 'node', "
         "'facet'); a list of names gives their union", lambda: regions.nodes(("CYL.TOP", "CYL.ARC"))),
        (ValueError, "nodes: an empty list names no region", lambda: regions.nodes([])),
        (ValueError, "a boolean mask was given; give indices (np.flatnonzero(mask))",
         lambda: regions.nodes(np.ones(mesh.n_nodes, bool))),
        (ValueError, f"nodes: node numbers outside [0, {mesh.n_nodes})", lambda: regions.nodes([mesh.n_nodes])),
        (ValueError, "cells: cell numbers are a 1-d array, got shape [1, 2]", lambda: regions.cells([[1, 2]])),
        (ValueError, "facets: 1 rows name a side that the cell does not have, e.g. (cell, side) [0, 4] of a quad8 "
         "cell, which has 4 faces", lambda: regions.facets([[0, 4]])),
        (TypeError, "view: on: numbers are no region here", lambda: regions.items([1, 2], "items", "view: on")),
        (TypeError, "nodes: a region is a name, (kind, name) with the kind among", lambda: regions.nodes({"a": 1})),
        (TypeError, "nodes: a region is a name, (kind, name) with the kind among", lambda: regions.nodes(["A", 3])),
    ]
    for error, text, call in refusals:
        with pytest.raises(error, match=re.escape(text)):
            call()


# ------------------------------------------------------------------------------------------------ facet sets
def test_the_facet_sets_of_a_mesh_are_checked_sorted_and_added():
    """Rows (cell, side) kept sorted and unique; a mask, a wrong shape, a cell outside the mesh and a side that the
    cell does not have are refused; ``with_sets(facet_sets=)`` adds or replaces them, keeps the other sets; a mesh
    without them has none; a 3D mesh takes the faces of its cells (6 per hex8)."""
    mesh = rectangle(2, 1)
    assert mesh.facet_sets == {}
    named = mesh.with_sets(facet_sets={"LOW": [[1, 0], [0, 0], [1, 0]]}, node_sets={"A": [0]})
    assert named.facet_sets["LOW"].tolist() == [[0, 0], [1, 0]] and named.facet_sets["LOW"].dtype == np.int64
    assert named.node_sets["A"].tolist() == [0] and mesh.facet_sets == {}
    replaced = named.with_sets(facet_sets={"LOW": [[1, 2]]}, element_sets={"E": [1]})
    assert replaced.facet_sets["LOW"].tolist() == [[1, 2]] and "A" in replaced.node_sets
    assert Mesh(mesh.nodes, mesh.cells, facet_sets={"NONE": np.zeros((0, 2), int)}).facet_sets["NONE"].shape == (0, 2)
    for rows, text in [(np.ones((2, 2), bool), "a boolean mask was given"),
                       ([0, 1], "rows (cell, side) of shape [n, 2] expected, got shape [2]"),
                       ([[2, 0]], "cell indices outside [0, 2)"),
                       ([[0, 4]], "(cell, side) [0, 4] of a quad4 cell, which has 4 faces"),
                       ([[0, -3]], "of a quad4 cell, which has 4 faces")]:
        with pytest.raises(ValueError, match=re.escape(text)):
            mesh.with_sets(facet_sets={"BAD": rows})
    assert mesh.with_sets(facet_sets={"UP": [[0, -1]]}).facet_sets["UP"].tolist() == [[0, -1]]    # a face of a shell
    with pytest.raises(ValueError, match=re.escape("(cell, side) [0, -1] of a hex8 cell, which has 6 faces")):
        box(1, 1, 1).with_sets(facet_sets={"BAD": [[0, -1]]})
    solid = box(1, 1, 1).with_sets(facet_sets={"TOP": [[0, 5]]})
    assert np.array_equal(regions_of(solid).nodes("TOP"), np.sort(solid.cells["hex8"][0, 4:]))


def write_abaqus(path, mesh, card, surface_set):
    """The deck of notebook 08: a flat Abaqus deck of a one-type planar mesh, its node sets, and the facets of its skin
    whose nodes all lie in ``surface_set`` as an element-based surface ``<surface_set>_SURFACE`` (the notebook's
    function)."""
    (cell_type, conn), = mesh.cells.items()
    skin = mesh.boundary()                                   # the facets, and the cell and side of each
    (facets,) = skin.facets.values()
    inside = np.isin(facets, mesh.node_sets[surface_set]).all(axis=1)
    lines = ["*Heading", "quarter of a cylinder on a rigid plane (notebook 08)", "*Node"]
    lines += [f"{k + 1}, {x!r}, {y!r}" for k, (x, y, _) in enumerate(mesh.nodes.tolist())]
    lines += [f"*Element, type={card}, elset=DISC"]
    lines += [f"{k + 1}, " + ", ".join(str(n + 1) for n in cell) for k, cell in enumerate(conn.tolist())]
    for name, ids in mesh.node_sets.items():
        lines += [f"*Nset, nset={name}"] + [", ".join(str(n + 1) for n in ids[k:k + 16])
                                            for k in range(0, len(ids), 16)]
    lines += [f"*Surface, type=ELEMENT, name={surface_set}_SURFACE"]
    lines += [f"{cell + 1}, S{side + 1}" for cell, side in zip(skin.cell[inside], skin.side[inside])]
    lines += ["*Solid Section, elset=DISC, material=POLYMER", "1.,"]
    Path(path).write_text("\n".join(lines) + "\n")


def test_the_surfaces_of_the_deck_of_notebook_08_give_its_slave_nodes(tmp_path):
    """``Mesh.from_deck`` keeps the surfaces of the deck as facet sets: the surface of the arc of notebook 08 gives the
    slave nodes the notebook computes by hand from the deck (those of the node set ARC), and the facets of the skin
    within ARC; a setup takes it as the slave of a contact."""
    original = disc(R, 0.05, fine=0.75, cell_type="quad8")
    write_abaqus(tmp_path / "cylinder.inp", original, "CPE8R", "ARC")
    deck = dj.exchange.read_deck(tmp_path / "cylinder.inp", units="mm")
    read = Mesh.from_deck(deck)
    (cell_type, conn), = read.cells.items()
    edges = local_edges(cell_type)                                             # by hand, from the deck
    faces = deck.surfaces["ARC_SURFACE"]
    cells = np.searchsorted(read.cell_ids, faces[:, 0])
    slave = np.unique(conn[cells[:, None], edges[faces[:, 1]]])
    rows = read.facet_sets["ARC_SURFACE"]
    assert rows.shape == (faces.shape[0], 2) and np.array_equal(np.unique(rows[:, 0]), np.unique(cells))
    regions = regions_of(read)
    assert np.array_equal(regions.nodes("ARC_SURFACE"), slave)
    assert np.array_equal(slave, read.node_sets["ARC"]) and np.array_equal(slave, original.node_sets["ARC"])
    assert np.array_equal(regions.facets("ARC_SURFACE"), regions.facets("ARC"))
    setup = dj.model.Setup(read)
    setup.rigid("floor", point=(0.0, -R), normal=(0.0, 1.0))
    setup.contact("touch", slave="ARC_SURFACE", master="floor", penalty=100.0)
    assert np.array_equal(setup._declarations["touch"].found["slave"], rows)


def test_the_faces_that_are_no_face_of_a_cell_are_left_out_of_the_facet_sets(caplog):
    """A surface of a deck keeps its faces of cells, the sides -1 and -2 of a surface element (a shell, T04.4) among
    them; the faces of an element absent from the mesh and a side that the element does not have are left out, at INFO
    level."""
    coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    deck = DeckData(np.arange(1, 9), coords,
                    elements=[ElementBlock("hex8", np.array([1]), np.arange(1, 9)[None]),
                              ElementBlock("quad4", np.array([2]), np.array([[5, 6, 7, 8]]))],
                    surfaces={"S": np.array([[1, 5], [2, -1], [2, -2], [9, 0], [1, 6], [2, 1]])})
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.mesh"):
        mesh = Mesh.from_deck(deck)
    assert mesh.facet_sets["S"].tolist() == [[0, 5], [1, -2], [1, -1], [1, 1]]
    assert ("surface 'S': 1 faces of elements absent from the mesh, 1 sides that the element does not have left out "
            "of the facet set: no face of a cell") in caplog.text


# ------------------------------------------------------------------------------------------------ the tree
def test_the_face_zones_of_the_tree_name_facet_sets(caplog):
    """A face zone names facet sets of the mesh (unknown: reported, as an unknown element set, without hiding the
    other checks) or gives file ids (element id, face), resolved on the cell ids of the mesh as the surfaces of a
    deck: a face that the cell does not have, of an element absent from the mesh, left out at INFO level."""
    mesh = rectangle(2, 1)
    mesh = Mesh(mesh.nodes, mesh.cells, element_sets={"ALL": [0, 1]}, cell_ids=np.array([10, 20]),
                facet_sets={"LOW": [[0, 0], [1, 0]]})
    tree = ProductTree(Part("plate", zone=Zone(elements="ALL", faces="LOW")))
    assert tree.check(mesh) == []
    assert ProductTree(Part("plate", zone=Zone(elements="ALL", faces="HIGH"))).check(mesh) == \
        ["'plate': facet set 'HIGH' is unknown to the mesh"]
    assert ProductTree(Part("plate", zone=Zone(elements="ALL", faces=[[20, 2], [10, 0]]))).check(mesh) == []
    unknown = ProductTree(Assembly("a", [Part("p", zone=Zone(elements="ALL", faces="HIGH")),
                                         Part("q", zone=Zone(elements="ALL"))])).check(mesh)
    assert "'a/p': facet set 'HIGH' is unknown to the mesh" in unknown and any("several parts" in p for p in unknown)
    from dyna_jax.model.product import _zone_indices
    zone = Zone(elements="ALL", faces=[[20, 2], [10, 0], [20, 7], [30, 0]])
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.mesh"):
        assert ProductTree(Part("plate", zone=zone)).check(mesh) == []
        assert _zone_indices(zone, "faces", mesh, "plate").tolist() == [[0, 0], [1, 2]]
    assert ("plate (faces): 1 faces of elements absent from the mesh, 1 sides that the element does not have left "
            "out of the facet set") in caplog.text
    assert _zone_indices(Zone(faces=["LOW"]), "faces", mesh, "plate").tolist() == [[0, 0], [1, 0]]


def test_part_index_labels_every_cell_with_one_part():
    """``part_index``: the part paths in the order of the tree and the position of the part of every cell, -1 for a
    cell in no part; a cell in two parts takes the first of the tree. The scene colours by it; the regions read it."""
    mesh = rectangle(4, 1).with_sets(element_sets={"A": [0, 1, 2], "B": [2, 3], "C": [1]})
    tree = ProductTree(Assembly("top", [Part("b", zone=Zone(elements="B")),
                                        Assembly("sub", [Part("a", zone=Zone(elements="A")), Part("c")])]))
    paths, index = tree.part_index(mesh)
    assert paths == ["top/b", "top/sub/a", "top/sub/c"]
    assert index.tolist() == [1, 1, 0, 0] and index.dtype == np.int64
    alone = ProductTree(Part("p", zone=Zone(elements="C")))
    assert alone.part_index(mesh)[1].tolist() == [-1, 0, -1, -1]
    scene = dj.view.scene(mesh, tree=tree)
    assert list(scene.fields["part"].categories) == paths
    assert np.asarray(scene.fields["part"].values).tolist() == index.tolist()
    regions = regions_of(mesh, tree)
    assert regions.cells("top/sub").tolist() == [0, 1] and regions.cells("top/b").tolist() == [2, 3]
    with pytest.raises(ValueError, match=re.escape("cells: no part or element set 'top/sub/d'; close names: ")) as e:
        regions.cells("top/sub/d")
    assert "'top/sub/a'" in str(e.value) and "'top/sub/c'" in str(e.value)


def test_on_of_the_viewer_follows_the_rule_of_the_regions():
    """``on=`` reads the regions of the scene (its sets and its part field) by the same rule: the parts of the tree,
    an element set alone, a name that is an element set and a node set refused with the explicit forms, the close
    names of a typo; a categorical field keeps its own form."""
    mesh, tree, _ = bench()
    scene = dj.view.scene(mesh, tree=tree)
    assert _look(scene, {"on": "bench/cylinder"}).on == (("part", "bench/cylinder"),)
    assert _look(scene, {"on": ["CYL.TOP", ("cell", "CYL")]}).on == (("node", "CYL.TOP"), ("cell", "CYL"))
    assert _look(scene, {"on": ("material", "steel")}).on == (("material", "steel"),)
    for on, text in [("CYL", "view: on: 'CYL' names an element set and a node set that do not give the same items; "
                             "give ('cell', 'CYL') or ('node', 'CYL')"),
                     ("bench/cyl", "view: on: no part, element set or node set 'bench/cyl'; close names: "
                                   "'bench/cylinder'"),
                     (("facet", "X"), "view: on: no facet set 'X'"),
                     (("node", "CYL.TOPP"), "view: on: no node set 'CYL.TOPP'; close names: 'CYL.TOP'")]:
        with pytest.raises(ValueError, match=re.escape(text)):
            _look(scene, {"on": on})


def test_regions_without_mesh_nor_tree():
    """``Regions`` reads plain sets and part labels (a scene read from a file): no skin, so facets of cells are
    refused; the labels must cover every cell."""
    cells = {"quad4": np.array([[0, 1, 2, 3], [1, 4, 5, 2]])}
    regions = Regions(cells, n_nodes=6, node_sets={"L": [0, 3]}, cell_sets={"E": [1]}, parts=("a/p", "a/q"),
                      part=np.array([0, 1]))
    assert regions.cells("a").tolist() == [0, 1] and regions.nodes("a/q").tolist() == [1, 2, 4, 5]
    assert regions.names("part") == ("a", "a/p", "a/q")
    with pytest.raises(ValueError, match="need the skin of the mesh"):
        regions.facets("E")
    with pytest.raises(ValueError, match=re.escape("one part label per cell [2], got shape [3]")):
        Regions(cells, n_nodes=6, parts=("a",), part=np.zeros(3, int))
