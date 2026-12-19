"""Product tree (dyna_jax.model.product): construction rules, queries, mapping, reading from a deck.

The hand-written decks come from hytwin's reader tests (WP83), ported to NumPy: a small EX3 (one
specimen and four bolt instances of one *Part, two of them rotated), Nastran with HyperMesh components
and property groups, Ansys with nested CMGRP, and a flat gmsh-like deck with named sets only.
"""
import json
import os
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import dyna_jax as dj
from box import box
from dyna_jax.exchange import DeckData, ElementBlock, read_deck
from dyna_jax.model import Mesh
from dyna_jax.model.product import Assembly, Part, PartDefinition, ProductTree, Zone, node_name


def ids(*values):
    return np.asarray(values, dtype=np.int64)


def square(k, z=0.0):
    return [[k, 0.0, z], [k + 1.0, 0.0, z], [k + 1.0, 1.0, z], [k, 1.0, z]]


BOLTS = ("Bolt-1", "Bolt-2", "Bolt-3", "Bolt-4")


def deck_ex3():
    """Specimen-1 (nodes 1-12, hex8 1-2), Bolt-k (8 nodes, 4 R3D4 each), two reference points."""
    coords = [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)]
    for k in range(4):
        coords += [[0.5 + k, 0.5, z] for z in (-1.0, 1.0) for _ in range(4)]
    coords += [[0.5, 0.5, 1.0], [1.5, 0.5, 1.0]]
    quads = [[n + 12 + 8 * k for n in q]
             for k in range(4) for q in ([1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8])]
    instances = {"Specimen-1": {"part": "Specimen", "node_offset": 0, "element_offset": 0}}
    for k, name in enumerate(BOLTS):
        instances[name] = {"part": "Bolt1", "node_offset": 12 + 8 * k, "element_offset": 2 + 4 * k,
                           "translation": (0.5 + k, 0.5, 0.0)}
    instances["Bolt-2"]["rotation"] = (1.5, 0.5, 0.0, 1.5, 0.5, 1.0, 90.0)
    node_sets = {"Specimen-1": ids(*range(1, 13)), "RP": ids(45, 46), "Bottom": ids(1, 2, 3)}
    element_sets = {"Specimen-1": ids(1, 2), "Specimen-1.ALL": ids(1, 2)}
    for k, name in enumerate(BOLTS):
        node_sets[name] = ids(*range(13 + 8 * k, 21 + 8 * k))
        element_sets[name] = ids(*range(3 + 4 * k, 7 + 4 * k))
    deck = DeckData(ids(*range(1, 47)), np.asarray(coords, dtype=np.float64),
                    elements=[ElementBlock("hex8", ids(1, 2),
                                           ids(1, 2, 5, 4, 7, 8, 11, 10, 2, 3, 6, 5, 8, 9, 12, 11).reshape(2, 8),
                                           source_type="C3D8R"),
                              ElementBlock("quad4", ids(*range(3, 19)), np.asarray(quads, np.int64),
                                           source_type="R3D4")],
                    node_sets=node_sets, element_sets=element_sets, instances=instances,
                    assemblies={"Assembly": ["Specimen-1", *BOLTS]}, source={"path": "/data/mini_ex3.inp"})
    assert deck.check() == []
    return deck


def deck_nastran(components=True):
    """Three shells of two quads (PID_1..3), link elements CBUSH 50, CVISC 80, CELAS1 60 62, CBUSH 70, CELAS2 61."""
    grid = [[x, y] for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)]
    coords = [[x, y, z] for z in (0.0, 0.5, 1.0) for x, y in grid] + [[1.0, 0.5, -0.5], [1.0, 0.5, 1.5]]

    def quad(o):
        return [1 + o, 2 + o, 5 + o, 4 + o, 2 + o, 3 + o, 6 + o, 5 + o]

    blocks = [ElementBlock("quad4", ids(1, 2), ids(*quad(0)).reshape(2, 4), property="PID_1", source_type="CQUAD4"),
              ElementBlock("quad4", ids(3, 4), ids(*quad(6)).reshape(2, 4), property="PID_2", source_type="CQUAD4"),
              ElementBlock("quad4", ids(5, 6), ids(*quad(12)).reshape(2, 4), property="PID_3", source_type="CQUAD4"),
              ElementBlock("bush", ids(50), ids(12, 13).reshape(1, 2), property="PID_7", source_type="CBUSH"),
              ElementBlock("damper", ids(80), ids(6, 7).reshape(1, 2), property="PID_10", source_type="CVISC"),
              ElementBlock("spring1", ids(60, 62), ids(18, 101).reshape(2, 1), property="PID_8", source_type="CELAS1"),
              ElementBlock("bush1", ids(70), ids(3).reshape(1, 1), property="PID_9", source_type="CBUSH"),
              ElementBlock("spring", ids(61), ids(1, 2).reshape(1, 2), source_type="CELAS2")]
    element_sets = {"PID_1": ids(1, 2), "PID_2": ids(3, 4), "PID_3": ids(5, 6), "PID_7": ids(50), "PID_10": ids(80),
                    "PID_8": ids(60, 62), "PID_9": ids(70), "CELAS2": ids(61)}
    assemblies = {}
    if components:
        element_sets.update({"Peau sup": ids(1, 2), "Raidisseur": ids(3, 4), "Tole": ids(5, 6),
                             "Connecteurs": ids(50, 80)})
        assemblies = {"plaque": ["Peau sup", "Raidisseur", "Tole", "Connecteurs"]}
    return DeckData(ids(*range(1, 19), 100, 101), np.asarray(coords, dtype=np.float64), elements=blocks,
                    element_sets=element_sets, node_sets={"SET1_9": ids(1, 7)}, assemblies=assemblies,
                    source={"path": "/data/plaque.bdf"})


def deck_ansys(assemblies=None):
    """Five shells: SKIN (1, 2), RIB1 (3), RIB2 (4), SPAR (5); two COMBIN14 links."""
    coords = sum((square(k, 0.1 * k) for k in range(5)), [])
    return DeckData(ids(*range(1, 21)), np.asarray(coords, dtype=np.float64),
                    elements=[ElementBlock("quad4", ids(1, 2, 3, 4, 5), ids(*range(1, 21)).reshape(5, 4),
                                           property="SECNUM_1", source_type="SHELL181"),
                              ElementBlock("spring", ids(40, 41), ids(9, 13, 1, 17).reshape(2, 2), property="REAL_2",
                                           source_type="COMBIN14")],
                    node_sets={"NFIX": ids(1, 2)},
                    element_sets={"SKIN": ids(1, 2), "RIB1": ids(3), "RIB2": ids(4), "SPAR": ids(5),
                                  "SECNUM_1": ids(1, 2, 3, 4, 5), "MAT_1": ids(1, 2, 3, 4, 5), "REAL_2": ids(40, 41)},
                    assemblies=(assemblies if assemblies is not None
                                else {"wing": ["FRAME", "SKIN"], "FRAME": ["RIB1", "RIB2", "SPAR"]}),
                    source={"path": "/data/wing.cdb"})


def deck_flat(sets=None, path="/data/panneau.msh"):
    """Six quads (elements 1-6, no property) and named sets."""
    sets = ({"Rib1": [1], "Rib2": [2], "Skin": [3, 4], "Empty": [99], "ALL": [1, 2, 3, 4, 5, 6]}
            if sets is None else sets)
    coords = sum((square(k) for k in range(6)), [])
    return DeckData(ids(*range(1, 25)), np.asarray(coords, dtype=np.float64),
                    elements=[ElementBlock("quad4", ids(*range(1, 7)), ids(*range(1, 25)).reshape(6, 4))],
                    element_sets={k: ids(*v) for k, v in sets.items()},
                    source={} if path is None else {"path": path})


# --------------------------------------------------------------------------------------------- names
def test_node_name_makes_a_permitted_free_name():
    assert node_name("Bolt-1") == "Bolt-1" and node_name("Wing/Rib") == "Wing_Rib" and node_name(" x ") == "x"
    assert node_name("..") == "__" and node_name(".") == "_" and node_name("") == "_"
    taken = {"a", "a_1"}
    assert node_name("a", taken) == "a_2" and taken == {"a", "a_1"}
    rng = np.random.default_rng(0)
    for _ in range(200):
        raw = "".join(rng.choice(list("ab/ .")) for _ in range(rng.integers(0, 6)))
        out = node_name(raw, {"a", "_"})
        assert node_name(out) == out and out not in {"a", "_"}
    with pytest.raises(TypeError):
        node_name(3)


# ---------------------------------------------------------------------------------- reading a deck
def test_ex3_root_instances_definitions_and_zones_by_name():
    deck = deck_ex3()
    tree = ProductTree.from_deck(deck)
    assert tree.root.name == "Assembly" and tree.metadata["by"] == "assemblies"
    assert tree.paths("part") == ["Assembly/Specimen-1", *[f"Assembly/{b}" for b in BOLTS]]
    assert list(tree.definitions) == ["Specimen", "Bolt1"]
    assert tree.instances("Bolt1") == [f"Assembly/{b}" for b in BOLTS]
    bolt = tree.node("Assembly/Bolt-2")
    assert bolt.zone.names() == [("elements", "Bolt-2"), ("nodes", "Bolt-2")]
    assert bolt.metadata["instance"] == {"translation": [1.5, 0.5, 0.0],
                                         "rotation": [1.5, 0.5, 0.0, 1.5, 0.5, 1.0, 90.0]}
    assert tree.metadata["unassigned_elements"] == {"count": 0, "first": []} and tree.metadata["ignored_sets"] == {}
    mesh = Mesh.from_deck(deck)
    assert tree.check(mesh) == []
    assert np.array_equal(mesh.cell_ids[tree.cells("Assembly/Bolt-3", mesh)], np.arange(11, 15))
    assert np.array_equal(mesh.cell_ids[tree.cells("Assembly", mesh)], np.arange(1, 19))


def test_given_root_and_instances_mode():
    deck = deck_ex3()
    tree = ProductTree.from_deck(deck, root="bench")
    assert (tree.paths("assembly") == ["bench", "bench/Assembly"]
            and tree.parent("bench/Assembly/Bolt-1") == "bench/Assembly")
    flat = ProductTree.from_deck(deck, by="instances")
    assert flat.root.name == "mini_ex3" and flat.children("mini_ex3") == [f"mini_ex3/{n}" for n in deck.instances]


def test_nastran_components_link_elements_and_property_groups():
    tree = ProductTree.from_deck(deck_nastran())
    assert tree.root.name == "plaque"
    assert tree.paths("part") == ["plaque/Peau sup", "plaque/Raidisseur", "plaque/Tole"]
    assert tree.metadata["ignored_sets"] == {"Connecteurs": "link_elements"}
    assert [tree.properties(p)["property"] for p in tree.paths("part")] == ["PID_1", "PID_2", "PID_3"]
    assert tree.metadata["link_elements"]["count"] == 6
    by_property = ProductTree.from_deck(deck_nastran(components=False))
    assert by_property.metadata["by"] == "properties"
    assert by_property.paths("part") == ["plaque/PID_1", "plaque/PID_2", "plaque/PID_3"]


def test_ansys_nested_groups_make_sub_assemblies():
    tree = ProductTree.from_deck(deck_ansys())
    assert tree.paths() == ["wing", "wing/FRAME", "wing/FRAME/RIB1", "wing/FRAME/RIB2", "wing/FRAME/SPAR", "wing/SKIN"]
    assert tree.children("wing/FRAME") == ["wing/FRAME/RIB1", "wing/FRAME/RIB2", "wing/FRAME/SPAR"]
    assert tree.paths("part", "wing/FRAME") == ["wing/FRAME/RIB1", "wing/FRAME/RIB2", "wing/FRAME/SPAR"]
    assert tree.parent("wing") is None


@pytest.mark.parametrize("assemblies,match", [
    ({"wing": ["FRAME", "NOPE"], "FRAME": ["RIB1"]}, "NOPE"),
    ({"wing": ["FRAME", "RIB1"], "FRAME": ["RIB1"]}, "RIB1"),
    ({"wing": ["SKIN"], "A": ["B"], "B": ["A"]}, "cycle"),
    ({"wing": ["SKIN"], "SPAR": ["RIB1"]}, "named like an instance or an element set"),
])
def test_ansys_unknown_doubled_or_cyclic_members_are_named(assemblies, match):
    with pytest.raises(ValueError, match=match):
        ProductTree.from_deck(deck_ansys(assemblies))


def test_flat_sets_one_part_per_set_empty_and_aggregate_sets_ignored():
    """One part per element set; an empty set and a set holding two others (ALL) make no part."""
    tree = ProductTree.from_deck(deck_flat())
    assert tree.metadata["by"] == "sets" and tree.root.name == "panneau"
    assert tree.paths("part") == ["panneau/Rib1", "panneau/Rib2", "panneau/Skin"]
    assert tree.metadata["ignored_sets"] == {"Empty": "empty", "ALL": "aggregate"}
    assert tree.metadata["unassigned_elements"] == {"count": 2, "first": [5, 6]}
    sets = {"Rib1": [1], "Rib2": [2], "Skin": [3, 4], "ALL": [1, 2, 3, 4, 5, 6]}   # "Empty" cites id 99
    assert tree.check(Mesh.from_deck(deck_flat(sets))) == ["2 cells belong to no part, e.g. cells [4, 5]"]
    pair = ProductTree.from_deck(deck_flat({"A": [1, 2], "B": [2, 3]}))           # overlap, not an aggregate
    assert pair.paths("part") == ["panneau/A", "panneau/B"]
    assert any("1 cells belong to several parts" in p
               for p in pair.check(Mesh.from_deck(deck_flat({"A": [1, 2], "B": [2, 3]}))))


def test_sets_inside_another_part_are_ignored_as_subsets():
    """A set strictly inside another kept set (a contact zone inside its body) makes no part, in "sets"
    mode and among the element sets of one assembly; an aggregate is set aside first."""
    tree = ProductTree.from_deck(deck_flat({"ALL": [1, 2, 3, 4, 5, 6], "Body": [1, 2, 3], "Contact": [2],
                                            "Disc": [4, 5, 6], "Target": [5, 6]}))
    assert tree.paths("part") == ["panneau/Body", "panneau/Disc"]
    assert tree.metadata["ignored_sets"] == {"ALL": "aggregate", "Contact": "subset", "Target": "subset"}
    assert tree.check(Mesh.from_deck(deck_flat({"Body": [1, 2, 3], "Contact": [2], "Disc": [4, 5, 6]}))) == []
    bench = deck_ansys({"wing": ["SKIN", "RIB1", "RIB2", "SPAR", "SECNUM_1"]})
    bench.element_sets["PATCH"] = np.asarray([2], dtype=np.int64)
    bench.assemblies["wing"].append("PATCH")
    tree = ProductTree.from_deck(bench)
    assert tree.paths("part") == ["wing/SKIN", "wing/RIB1", "wing/RIB2", "wing/SPAR"]
    assert tree.metadata["ignored_sets"] == {"SECNUM_1": "aggregate", "PATCH": "subset"}


def test_a_body_with_contact_faces_stays_a_part_and_overlaps_are_found_across_assemblies():
    """Review: a disc holding two small friction faces is a body, not an aggregate; a chain of zones keeps
    its outer set; in "assemblies" mode a set inside a body of another assembly is a subset too."""
    disc = ProductTree.from_deck(deck_flat({"Disc": [1, 2, 3, 4, 5], "FaceL": [1], "FaceR": [5], "Pad": [6]}))
    assert disc.paths("part") == ["panneau/Disc", "panneau/Pad"]
    assert disc.metadata["ignored_sets"] == {"FaceL": "subset", "FaceR": "subset"}
    alone = ProductTree.from_deck(deck_flat({"Disc": [1, 2, 3, 4, 5, 6], "FaceL": [1], "FaceR": [6]}))
    assert alone.paths("part") == ["panneau/Disc"]                      # the whole deck, still a body
    chain = ProductTree.from_deck(deck_flat({"Body": [1, 2, 3, 4], "Contact": [1, 2], "Corner": [1], "Pad": [5, 6]}))
    assert chain.paths("part") == ["panneau/Body", "panneau/Pad"]
    assert chain.metadata["ignored_sets"] == {"Contact": "subset", "Corner": "subset"}
    bench = deck_ansys({"wing": ["BODIES", "ZONES"], "BODIES": ["SKIN", "RIB1"], "ZONES": ["PATCH", "SPAR"]})
    bench.element_sets["PATCH"] = np.asarray([2], dtype=np.int64)
    tree = ProductTree.from_deck(bench)
    assert tree.paths("part") == ["wing/BODIES/SKIN", "wing/BODIES/RIB1", "wing/ZONES/SPAR"]
    assert tree.metadata["ignored_sets"] == {"PATCH": "subset"}


def test_root_renamed_against_set_names_and_default_name():
    assert ProductTree.from_deck(deck_flat({"panneau": [1, 2]})).root.name == "panneau_1"
    assert ProductTree.from_deck(deck_flat({"panneau": [1, 2]})).root.metadata == {"deck_name": "panneau"}
    assert ProductTree.from_deck(deck_flat({"A": [1]}, path=None)).root.name == "model"


def test_file_names_made_permitted_and_kept():
    tree = ProductTree.from_deck(deck_flat({"Wing/Rib": [1], "Wing_Rib": [2]}))
    assert tree.paths("part") == ["panneau/Wing_Rib", "panneau/Wing_Rib_1"]
    first, second = (tree.node(p) for p in tree.paths("part"))
    assert first.metadata == {"deck_name": "Wing/Rib"} and first.zone.elements == "Wing/Rib"
    assert second.metadata == {"deck_name": "Wing_Rib"} and second.zone.elements == "Wing_Rib"


def test_arguments_refused():
    with pytest.raises(TypeError):
        ProductTree.from_deck({"not": "a deck"})
    with pytest.raises(ValueError, match="by="):
        ProductTree.from_deck(deck_flat(), by="parts")
    with pytest.raises(ValueError, match="instance"):
        ProductTree.from_deck(deck_flat(), by="instances")
    with pytest.raises(ValueError, match="root="):
        ProductTree.from_deck(deck_flat(), root="a/b")


def test_permuting_set_ids_changes_nothing():
    reference = json.dumps(ProductTree.from_deck(deck_ex3()).to_mapping())
    deck = deck_ex3()
    rng = np.random.default_rng(1)
    deck.element_sets = {k: rng.permutation(v) for k, v in deck.element_sets.items()}
    assert json.dumps(ProductTree.from_deck(deck).to_mapping()) == reference


# ------------------------------------------------------------------------------------ construction
def test_construction_checks():
    with pytest.raises(ValueError, match="duplicate child names"):
        Assembly("a", [Part("p"), Part("p")])
    shared = Part("p")
    with pytest.raises(ValueError, match="same Part object"):
        ProductTree(Assembly("a", [Assembly("b", [shared]), Assembly("c", [shared])]))
    with pytest.raises(ValueError, match="unknown definition"):
        ProductTree(Assembly("a", [Part("p", definition="M8")]))
    with pytest.raises(ValueError, match="never a tree node"):
        ProductTree(Assembly("a", [Part("p", zone=Zone(elements="a/p"))]))
    with pytest.raises(ValueError, match="permitted name"):
        Part("a/b")
    with pytest.raises(ValueError, match="empty Zone"):
        Zone()


def test_queries_material_inheritance_and_with_material():
    tree = ProductTree(Assembly("bracket", [
        Part("plate", zone=Zone(elements="PLATE"), material="Steel", properties={"t": 2.0}),
        Assembly("bolts", [Part("b1", "M8", zone=Zone(elements="B1")), Part("b2", "M8", zone=Zone(elements="B2"),
                                                                                material="Ti")]),
    ]), definitions={"M8": PartDefinition("M8", material="Steel 8.8", properties={"d": 8.0, "t": 1.0})})
    assert tree.walk("bracket/bolts")[0][0] == "bracket/bolts" and "bracket/bolts/b1" in tree
    assert tree.material("bracket/bolts/b1") == "Steel 8.8" and tree.material("bracket/bolts/b2") == "Ti"
    assert tree.properties("bracket/bolts/b1") == {"d": 8.0, "t": 1.0}
    changed = tree.with_material("M8", "Steel 10.9").with_material("bracket/plate", "Al")
    assert changed.material("bracket/bolts/b1") == "Steel 10.9" and changed.material("bracket/plate") == "Al"
    assert tree.material("bracket/plate") == "Steel" and tree.material("bracket/bolts/b1") == "Steel 8.8"
    with pytest.raises(KeyError, match="children of 'bracket'"):
        tree.node("bracket/nope")


def test_material_index_and_check_on_a_mesh():
    mesh = box(4, 1, 1)                                       # 4 hex8, cells 0..3
    mesh = Mesh(mesh.nodes, mesh.cells, mesh.node_sets, {"LEFT": [0, 1], "RIGHT": [2, 3], "MID": [1, 2]})
    tree = ProductTree(Assembly("beam", [Part("left", zone=Zone(elements="LEFT"), material="Steel"),
                                          Part("right", zone=Zone(elements="RIGHT"), material="Al")]))
    names, index = tree.material_index(mesh)
    assert names == ["Steel", "Al"] and index.tolist() == [0, 0, 1, 1] and tree.check(mesh) == []
    clash = ProductTree(Assembly("beam", [Part("left", zone=Zone(elements="LEFT"), material="Steel"),
                                           Part("mid", zone=Zone(elements="MID"), material="Al")]))
    with pytest.raises(ValueError, match="shares 1 cells"):
        clash.material_index(mesh)
    assert any("several parts" in p for p in clash.check(mesh)) and any("no part" in p for p in clash.check(mesh))
    unknown = ProductTree(Assembly("beam", [Part("x", zone=Zone(elements="NOPE"))]))
    assert unknown.check(mesh) == ["'beam/x': element set 'NOPE' is unknown to the mesh"]


def test_mapping_round_trip_through_json_and_refusals():
    for deck in (deck_ex3(), deck_ansys(), deck_nastran()):
        tree = ProductTree.from_deck(deck).with_material("plaque/Tole" if "plaque" in deck.assemblies else
                                                         ("Bolt1" if deck.instances else "wing/SKIN"), "Steel")
        text = json.dumps(tree.to_mapping())
        again = ProductTree.from_mapping(json.loads(text))
        assert json.dumps(again.to_mapping()) == text
    ids_zone = ProductTree(Part("p", zone=Zone(elements=[3, 1, 2], faces=[[1, 0], [1, 0]])))
    back = ProductTree.from_mapping(json.loads(json.dumps(ids_zone.to_mapping())))
    assert back.root.zone.elements.tolist() == [1, 2, 3] and back.root.zone.faces.tolist() == [[1, 0]]
    with pytest.raises(ValueError, match="not read by this version"):
        ProductTree.from_mapping({"root": {"name": "a", "children": [], "joints": [{"name": "j"}]}})


def test_review_findings():
    """Link cells are not 'cells in no part'; bad id zones are reported, not raised; an ambiguous
    with_material target is refused; with_material shares nothing; a face zone names a facet set of the mesh, and
    hides no other check."""
    deck = deck_nastran()
    tree = ProductTree.from_deck(deck)
    assert tree.check(Mesh.from_deck(deck)) == []                          # 6 link cells, all fine
    mesh = Mesh.from_deck(deck_flat({"A": [1, 2]}))
    ids_tree = ProductTree(Assembly("a", [Part("p", zone=Zone(elements=[1, 99]))]))
    assert any("99" in p for p in ids_tree.check(mesh))
    one = ProductTree(Part("M8", "M8"), {"M8": PartDefinition("M8")})
    with pytest.raises(ValueError, match="both a node path and a definition"):
        one.with_material("M8", "Ti")
    base = ProductTree(Assembly("a", [Part("p", zone=Zone(elements="A"), properties={"t": 1.0})]), metadata={"k": 1})
    changed = base.with_material("a/p", "Al")
    changed.node("a/p").properties["t"] = 3.0
    changed.metadata["k"] = 2
    assert base.node("a/p").properties == {"t": 1.0} and base.metadata == {"k": 1} and base.material("a/p") is None
    faces = ProductTree(Assembly("a", [Part("p", zone=Zone(elements="A", faces="S")),
                                       Part("q", zone=Zone(elements="A"))]))
    problems = faces.check(mesh)
    assert "'a/p': facet set 'S' is unknown to the mesh" in problems and any("several parts" in p for p in problems)
    problems = faces.check(mesh.with_sets(facet_sets={"S": [[0, 0]]}))
    assert not any("facet" in p for p in problems) and any("several parts" in p for p in problems)


# --------------------------------------------------------------------------------------------- EX3
def test_ex3_real_deck_keeps_the_rigid_bolt_as_a_part_without_cells(tmp_path):
    root = os.environ.get("HYTWIN_USECASES")
    archive = Path(root or "") / "static_bolt" / "04_Abaqus_INPUTS.zip"
    if not root or not archive.is_file():
        pytest.skip("real data absent: set HYTWIN_USECASES to the folder holding static_bolt/")
    name = "04_Abaqus_INPUTS/Hole_Bearing_SB_S355M_10_15.inp"            # one specimen, one rigid bolt
    with zipfile.ZipFile(archive) as z:
        z.extract(name, tmp_path)
    deck = read_deck(tmp_path / name, units="mm", skip_elements={"R3D4"})
    tree = ProductTree.from_deck(deck).with_material("Specimen", "Steel")
    mesh = Mesh.from_deck(deck)
    assert tree.paths("part") == ["Assembly/Specimen-1", "Assembly/Bolt-1"]
    assert tree.check(mesh) == ["part 'Assembly/Bolt-1' has no cell in the mesh (nothing to compute)"]
    names, index = tree.material_index(mesh)
    assert names == ["Steel"] and (index == 0).all() and tree.cells("Assembly/Specimen-1", mesh).size == 5288
    assert replace(tree.root).name == "Assembly"
    assert dj.model.product.SEPARATOR == "/"


@pytest.mark.slow
def test_pin_disc_cdwrite_deck_reads_with_its_four_bodies():
    """The blade-pin-disc model of the author's thesis (Ansys 2023 R2 CDWRITE: ETBLOCK, N,UNBL,LOC): 97,872
    SOLID185 hex8 on 119,186 nodes; the contact sets inside the pad and the disc are subsets."""
    root = os.environ.get("HYTWIN_USECASES")
    path = Path(root or "") / "pin_disc" / "frein.cdb"
    if not root or not path.is_file():
        pytest.skip("real data absent: set HYTWIN_USECASES to the folder holding pin_disc/frein.cdb")
    deck = read_deck(path, units="m")
    assert deck.n_nodes == 119186 and deck.n_elements == 97872
    assert {(b.type, b.source_type) for b in deck.elements} == {("hex8", "SOLID185")}
    assert "N" not in {u.card for u in deck.unsupported} and "ETBLOCK" not in {u.card for u in deck.unsupported}
    tree = ProductTree.from_deck(deck)
    assert tree.paths("part") == ["frein/DISC", "frein/LAME", "frein/MASS", "frein/PATIN"]
    assert tree.metadata["ignored_sets"] == {"CONTACTELEM": "subset", "TARGETELEM": "subset"}
    mesh = Mesh.from_deck(deck)
    assert tree.check(mesh) == []
    assert [mesh.node_sets[s].size for s in ("CL_DISC", "BC_ENTRE", "BC_SORTI")] == [6660, 84, 84]


# ------------------------------------------------------------- tree edited in code (15/11/2026)
def test_parts_and_assemblies_added_grouped_and_removed_in_code():
    """with_node adds a part on a set made by Mesh.with_sets; with_group moves existing parts into a new
    assembly; without removes a node; every result is a checked copy, and the mapping round-trips."""
    deck = deck_flat({"Rib1": [1], "Rib2": [2], "Skin": [3, 4]})
    mesh = Mesh.from_deck(deck)
    tree = ProductTree.from_deck(deck)
    mesh = mesh.with_sets(element_sets={"Tail": mesh.cells_where(lambda x, y, z: x >= 4.0)})
    assert mesh.element_sets["Tail"].tolist() == [4, 5]                    # cells 5 and 6 of the file
    added = tree.with_node("panneau", Part("Tail", zone=Zone(elements="Tail"), material="Al"))
    assert added.paths("part") == ["panneau/Rib1", "panneau/Rib2", "panneau/Skin", "panneau/Tail"]
    assert "panneau/Tail" not in tree and added.check(mesh) == []         # every cell in one part now
    grouped = added.with_group("panneau", "Frame", ["panneau/Rib2", "panneau/Rib1"])
    assert grouped.paths() == ["panneau", "panneau/Frame", "panneau/Frame/Rib2", "panneau/Frame/Rib1",
                               "panneau/Skin", "panneau/Tail"]
    assert grouped.cells("panneau/Frame", mesh).tolist() == [0, 1]
    assert grouped.material("panneau/Tail") == "Al"
    again = ProductTree.from_mapping(json.loads(json.dumps(grouped.to_mapping())))
    assert again.paths() == grouped.paths()
    smaller = grouped.without("panneau/Frame")
    assert smaller.paths() == ["panneau", "panneau/Skin", "panneau/Tail"]
    assert grouped.paths("part")[0] == "panneau/Frame/Rib2"                # unchanged by without
    overlap = added.with_node("panneau", Part("Half", zone=Zone(elements="Skin")))
    assert any("several parts" in p for p in overlap.check(mesh))


@pytest.mark.parametrize("edit, match", [
    (lambda t: t.with_node("panneau/Skin", Part("x", zone=Zone(elements="Skin"))), "is a part"),
    (lambda t: t.with_node("panneau", Part("Skin", zone=Zone(elements="Skin"))), "already has a child named 'Skin'"),
    (lambda t: t.with_node("panneau", "Skin"), "a Part or an Assembly"),
    (lambda t: t.with_group("panneau", "G", ["panneau/Nope"]), "not children"),
    (lambda t: t.with_group("panneau", "Skin", ["panneau/Rib1"]), "already has a child named 'Skin'"),
    (lambda t: t.with_group("panneau", "G", []), "at least one member"),
    (lambda t: t.without("panneau"), "is the root"),
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements="panneau"))), "a path of the tree"),
])
def test_tree_edits_that_would_break_the_tree_are_refused(edit, match):
    tree = ProductTree.from_deck(deck_flat({"Rib1": [1], "Rib2": [2], "Skin": [3, 4]}))
    with pytest.raises((ValueError, TypeError), match=match):
        edit(tree)


def test_review_the_rebuild_refuses_hidden_duplicates_and_foreign_children():
    """Review: a tree whose children lists were changed after construction keeps no hidden duplicate."""
    twins = Assembly("r", [Part("p", zone=Zone(elements="A"))])
    twins.children.append(Part("p", zone=Zone(elements="B")))
    with pytest.raises(ValueError, match="two nodes at 'r/p'"):
        ProductTree(twins)
    junk = Assembly("g", [Part("q", zone=Zone(elements="A"))])
    junk.children.append("junk")
    tree = ProductTree(Assembly("r", [Part("p", zone=Zone(elements="A"))]))
    with pytest.raises(TypeError, match="children are Assembly or Part"):
        tree.with_node("r", junk)


# ------------------------------------------------------- partition: a part takes its cells (15/11/2026)
def test_a_part_added_with_take_from_partitions_its_givers_and_without_gives_the_cells_back():
    """the author's decision (step 4 of the plan): a part made from an element set takes its cells from the
    parts that held them; removing it gives them back, and a part taken from a taken part chains."""
    deck = deck_flat({"Rib1": [1], "Rib2": [2], "Skin": [3, 4, 5, 6]})
    mesh = Mesh.from_deck(deck)
    tree = ProductTree.from_deck(deck)
    assert tree.check(mesh) == [] and tree.cells("panneau/Skin", mesh).tolist() == [2, 3, 4, 5]
    mesh = mesh.with_sets(element_sets={"Cut": np.array([3, 4]), "Tip": np.array([4])})
    cut = tree.with_node("panneau", Part("Cut", zone=Zone(elements="Cut"), material="Al"),
                         take_from=["panneau/Skin"])
    assert cut.node("panneau/Skin").zone.excluded == ["Cut"] and tree.node("panneau/Skin").zone.excluded is None
    assert cut.cells("panneau/Skin", mesh).tolist() == [2, 5] and cut.check(mesh) == []
    names, index = cut.material_index(mesh)
    assert names == ["Al"] and index.tolist() == [-1, -1, -1, 0, 0, -1]
    tip = cut.with_node("panneau", Part("Tip", zone=Zone(elements="Tip")), take_from="panneau/Cut")
    assert tip.cells("panneau/Cut", mesh).tolist() == [3] and tip.check(mesh) == []
    again = ProductTree.from_mapping(json.loads(json.dumps(tip.to_mapping())))
    assert again.node("panneau/Cut").zone.excluded == ["Tip"] and again.check(mesh) == []
    grouped = tip.with_group("panneau", "Root", ["panneau/Cut", "panneau/Tip"])
    assert grouped.cells("panneau/Root/Cut", mesh).tolist() == [3]          # zones do not name paths
    # removing Cut: Skin gets back what Cut held (cell 3), not what Tip took from Cut (cell 4)
    no_cut = tip.without("panneau/Cut")
    assert no_cut.node("panneau/Skin").zone.excluded == ["Tip"]
    assert no_cut.cells("panneau/Skin", mesh).tolist() == [2, 3, 5] and no_cut.check(mesh) == []
    # removing Tip: Cut gets cell 4 back; removing both, in one subtree: Skin whole again
    assert tip.without("panneau/Tip").cells("panneau/Cut", mesh).tolist() == [3, 4]
    assert grouped.without("panneau/Root").node("panneau/Skin").zone.excluded is None
    assert grouped.without("panneau/Root").check(mesh) == []
    # a holder left out of take_from: the cells are in two parts, check says so
    forgot = tree.with_node("panneau", Part("Cut", zone=Zone(elements="Cut")))
    assert any("several parts" in p for p in forgot.check(mesh))
    unknown = ProductTree(Assembly("r", [Part("p", zone=Zone(elements="Skin", excluded="Nope"))]))
    assert any("'Nope' is unknown" in p for p in unknown.check(mesh))


@pytest.mark.parametrize("make, match", [
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements=ids(3))), take_from=["panneau/Skin"]),
     "name element sets"),
    (lambda t: t.with_node("panneau", Part("x"), take_from=["panneau/Skin"]), "name element sets"),
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements="Cut")), take_from=["panneau/Nope"]),
     "unknown"),
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements="Cut")),
                           take_from=["panneau/Skin", "panneau/Skin"]), "duplicates"),
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements="Cut")), take_from=["panneau"]),
     "no element zone"),
    (lambda t: Zone(nodes="N", excluded="Cut"), "give elements"),
    (lambda t: Zone(elements="Skin", excluded=ids(1, 2)), "element set names"),
    (lambda t: ProductTree(Assembly("r", [Part("p", zone=Zone(elements="A", excluded="r"))])), "a path of the tree"),
    # review: a set that is already a zone (the giver's own, or another taker's) cannot be taken
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements="Skin")), take_from="panneau/Skin"),
     "already the zones"),
    (lambda t: t.with_node("panneau", Part("x", zone=Zone(elements=["Cut", "Rib1"])), take_from="panneau/Skin"),
     "already the zones"),
    (lambda t: Zone(elements=["A", "B"], excluded="B"), "also its elements"),
    (lambda t: t.without("panneau/Skin", keep_children=True), "is a part"),
])
def test_partition_refusals(make, match):
    tree = ProductTree.from_deck(deck_flat({"Rib1": [1], "Rib2": [2], "Skin": [3, 4, 5, 6]}))
    with pytest.raises((ValueError, TypeError, KeyError), match=match):
        make(tree)


def test_review_excluded_empty_is_none_and_an_assembly_dissolves_with_keep_children():
    """Review of the partition: ``excluded=[]`` reads as None (a hand-written mapping); `without` with
    ``keep_children`` puts the members of a group back in its place, and their partition stays."""
    assert Zone(elements="A", excluded=[]).excluded is None
    mapping = {"root": {"name": "r", "children": [{"name": "p", "zone": {"elements": "A", "excluded": []}}]}}
    assert ProductTree.from_mapping(mapping).node("r/p").zone.excluded is None
    deck = deck_flat({"Rib1": [1], "Rib2": [2], "Skin": [3, 4, 5, 6]})
    mesh = Mesh.from_deck(deck).with_sets(element_sets={"Cut": np.array([3, 4])})
    tree = ProductTree.from_deck(deck).with_node("panneau", Part("Cut", zone=Zone(elements="Cut")),
                                                 take_from="panneau/Skin")
    grouped = tree.with_group("panneau", "G", ["panneau/Skin", "panneau/Cut"])
    back = grouped.without("panneau/G", keep_children=True)
    assert back.paths() == ["panneau", "panneau/Rib1", "panneau/Rib2", "panneau/Skin", "panneau/Cut"]
    assert back.node("panneau/Skin").zone.excluded == ["Cut"] and back.check(mesh) == []
    clash = grouped.with_node("panneau", Part("Skin", zone=Zone(elements="Rib1")))
    with pytest.raises(ValueError, match="already has children named"):
        clash.without("panneau/G", keep_children=True)
