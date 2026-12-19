"""The declarations of a model, ``model.Setup`` (step 0 of the plan of the app
``docs/plans/2026-11-21-mise-en-donnees.md``, decision ``docs/decisions/2026-11-21-setup-api.md``; the elements and
the materials by region of step A of the plan ``docs/plans/2026-11-22-elements-et-degre.md``, decision
``docs/decisions/2026-11-22-elements-and-degree.md``).

Checked here: the examples of the plans declare as written (Hertz in 2D, two bodies of a product tree, a 3D
assembly with a pressure, a gravity and a total force, without an elements line), every number is a named value
``"<declaration>.<keyword>"`` and only a keyword, the descriptors are strings; one test per rule of error, each
naming what to give and the close names; the checks of the mesh by ``Setup(mesh)``, in their order; the formulation
that planar cells need and the solid default of 3D; the resolution of the materials (the tree, then ``cells=``, then
the one material without ``cells=``) and its INFO messages; a declaration declared again (replaced at its place,
said at INFO level; a failed one keeps the former; another kind refused); `copy` and its independence;
`to_mapping` / `from_mapping` through JSON (schema ``/3``; ``/1`` refused), on the same mesh and on another one; the
checks of the whole model that the build runs (`Setup._checked`).
"""
import json
import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from box import box, rectangle
from disc import block, combine, disc
from dyna_jax.model import Assembly, Mesh, Part, PartDefinition, ProductTree, Setup, Zone
from dyna_jax.model.setup import SCHEMA

R = 10.0


def hertz(size=0.5):
    """Example 1 of the plan: Hertz in 2D, on a quad8 quarter disc (node sets ARC, AXIS, TOP)."""
    mesh = disc(R, size, fine=0.75, cell_type="quad8")
    setup = Setup(mesh)
    setup.material("polymer", E=3000.0, nu=0.3)
    setup.elements("disc", formulation="plane_strain")
    setup.displacement("symmetry", nodes="AXIS", x=0.0)
    setup.displacement("press", nodes="TOP", y=-0.05)
    setup.rigid("floor", point=(0.0, -R), normal=(0.0, 1.0))
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    return mesh, setup


def bench():
    """The example of §2 of the plan: a cylinder on a block, two parts of two materials."""
    pair = combine({"CYL": disc(R, 1.0, fine=1.5, cell_type="quad8"),
                    "BLOCK": block(R, R, 1.0, fine=1.5, top=-R, cell_type="quad8")})
    cylinder = Part("cylinder", zone=Zone(elements="CYL"), material="polymer")
    base = Part("block", zone=Zone(elements="BLOCK"), material="steel")
    tree = ProductTree(Assembly("bench", children=[cylinder, base]))
    setup = Setup(pair, tree)
    setup.material("polymer", E=3000.0, nu=0.3)
    setup.material("steel", E=210000.0, nu=0.3)
    setup.elements("bench", formulation="plane_strain")
    setup.displacement("symmetry", nodes=["CYL.AXIS", "BLOCK.AXIS"], x=0.0)
    setup.displacement("base", nodes="BLOCK.BOTTOM", y=0.0)
    setup.displacement("press", nodes="CYL.TOP", y=-0.05)
    setup.pressure("confine", facets="BLOCK.SIDE", p=20.0)
    setup.contact("interface", slave="bench/cylinder", master="bench/block", penalty=100.0)
    return pair, tree, setup


def bracket():
    """A 3D assembly in the manner of example 2: a plate and four screws of one definition, two materials, and no
    elements line (solid cells are solids)."""
    mesh = box(4, 2, 2, lx=4.0, ly=2.0, lz=1.0)
    x = mesh.cell_centers()
    screws = {f"SCREW_{k}": np.flatnonzero((x[:, 0] > k) & (x[:, 0] < k + 1) & (x[:, 2] > 0.5)) for k in range(4)}
    plate = np.flatnonzero(x[:, 2] < 0.5)
    top = np.stack([plate, np.full(plate.size, 5)], axis=1)              # the face z = 0.5 of the plate (a joint)
    mesh = mesh.with_sets(element_sets={"PLATE": plate, **screws},
                          node_sets={"BASE": mesh.nodes_where(lambda x, y, z: z == 0.0),
                                     "SCREW_HEADS": mesh.nodes_where(lambda x, y, z: z == 1.0)},
                          facet_sets={"FACE_JOINT": top})
    tree = ProductTree(Assembly("bracket", [Part("plate", zone=Zone(elements="PLATE"), material="alu")] +
                                [Part(f"screw_{k}", "M8", zone=Zone(elements=f"SCREW_{k}")) for k in range(4)]),
                       definitions={"M8": PartDefinition("M8", material="steel")})
    setup = Setup(mesh, tree)
    setup.material("alu", E=70e3, nu=0.33, rho=2.7e-9)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.displacement("clamp", nodes="BASE", x=0.0, y=0.0, z=0.0)
    setup.pressure("joint", facets="FACE_JOINT", p=2.0)
    setup.force("screws", nodes="SCREW_HEADS", z=-500.0, total=True)
    setup.gravity("weight", z=-9810.0)
    return mesh, tree, setup


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


# --------------------------------------------------------------------------------------------- the examples
def test_the_examples_of_the_plan_declare_as_written():
    """The three examples: their declarations in their order, their regions found, their named values."""
    mesh, setup = hertz()
    d = setup._declarations
    assert list(d) == ["polymer", "disc", "symmetry", "press", "floor", "touch"]
    assert np.array_equal(d["symmetry"].found["nodes"], mesh.node_sets["AXIS"])
    assert np.array_equal(d["disc"].found["cells"], np.arange(mesh.n_cells))
    assert d["touch"].found["rigid"] == "floor" and d["touch"].found["master"] is None
    assert float(d["press"].values["y"]) == -0.05 and d["floor"].values["point"].tolist() == [0.0, -R]
    assert float(d["disc"].values["thickness"]) == 1.0                       # the default of a plane formulation
    assert d["disc"].given == {"cells": None, "formulation": "plane_strain", "integration": "full"}
    assert setup.mesh is mesh and setup.tree is None
    assert "contact 'touch' (slave='ARC', master='floor'): touch.penalty" in repr(setup)

    pair, tree, setup = bench()
    d = setup._declarations
    assert np.array_equal(d["symmetry"].found["nodes"],
                          np.union1d(pair.node_sets["CYL.AXIS"], pair.node_sets["BLOCK.AXIS"]))
    slave, master = d["interface"].found["slave"], d["interface"].found["master"]
    assert set(slave[:, 0]) <= set(pair.element_sets["CYL"]) and set(master[:, 0]) <= set(pair.element_sets["BLOCK"])
    checked = setup._checked()
    assert checked.materials == ["polymer", "steel"]
    assert np.array_equal(np.flatnonzero(checked.material == 1), pair.element_sets["BLOCK"])

    mesh, tree, setup = bracket()
    d = setup._declarations
    assert d["joint"].found["facets"].shape == (8, 2) and d["screws"].given["total"] is True
    assert d["screws"].values["z"].shape == () and d["weight"].values["z"].shape == ()
    checked = setup._checked()
    assert checked.materials == ["alu", "steel"] and (checked.material >= 0).all()
    assert (checked.prescribed[mesh.node_sets["BASE"]] == 0).all()
    default, = checked.groups                                               # no elements line: solids
    assert default.name is None and default.formulation == "solid" and default.thickness is None
    assert np.array_equal(default.cells, np.arange(mesh.n_cells)) and (checked.group == 0).all()


def test_every_number_is_a_keyword_and_a_named_value():
    """A number passed by position is refused by the signatures; the descriptors are strings (an unknown law or
    formulation, the old keywords of the elements); a value is a number or a field of the size of the mesh."""
    mesh, setup = hertz()
    with pytest.raises(TypeError):
        setup.material("polymer", 3000.0, 0.3)
    with pytest.raises(TypeError):
        setup.displacement("press", "TOP", 0.0, -0.05)
    with raises(ValueError, "material 'polymer': law='neo' unknown; the laws are ['isotropic_elastic', "
                            "'orthotropic_elastic']"):
        setup.material("polymer", law="neo", E=1.0, nu=0.3)
    with raises(ValueError, "elements 'disc': planar cells ['quad8'] need formulation= one of ('plane_strain', "
                            "'plane_stress', 'axisymmetric'), got 'plane'"):
        setup.elements("disc", formulation="plane")
    with raises(ValueError, "elements 'disc': planar cells ['quad8'] need formulation= one of"):
        setup.elements("disc", formulation=["plane_strain"])
    with raises(TypeError, "elements 'disc': the elements take no material= nor hypothesis=; the material of "
                           "cells is declared by setup.assign(name, cells=...), and what they compute by "
                           "formulation="):
        setup.elements("disc", material="polymer", formulation="plane_strain")
    with pytest.raises(TypeError):
        setup.elements("disc", None, "plane_strain")                          # a formulation is a keyword
    field = np.linspace(2000.0, 4000.0, mesh.n_cells)
    setup.material("polymer", E=field, nu=0.3, rho=1.2e-9)                  # a field of E, one per cell
    assert setup._declarations["polymer"].values["E"].shape == (mesh.n_cells,)
    names = [f"{d.name}.{k}" for d in setup._declarations.values() for k in d.values]
    assert names == ["polymer.E", "polymer.nu", "polymer.rho", "disc.thickness", "symmetry.x", "press.y",
                     "floor.point", "floor.normal", "touch.penalty"]
    setup.material("Steel 8.8", E=210e3, nu=0.3)                           # a name may hold dots and blanks
    assert "Steel 8.8" in setup._declarations


def test_the_rules_of_the_declarations_each_refuse_with_what_to_give():
    """One check per rule of the declarations, at the line that declares: the name, the region (unknown, with the
    close names; refused for the argument; empty), the components, the values, the formulations, the overlaps, the
    rigid named like a region, the contact on shared nodes (two faces of a hex20: two corners and the middle node of
    their edge), a total force as a field."""
    mesh, setup = hertz()
    refusals = [
        (ValueError, "material: the name is a non-empty str without '/', '\\' or a leading '.'",
         lambda: setup.material("a/b", E=1.0, nu=0.3)),
        (ValueError, "force: the name is a non-empty str", lambda: setup.force(".x", nodes="TOP", y=1.0)),
        (ValueError, "displacement 'press': nodes: no node set 'AXES'; close names: 'AXIS'",
         lambda: setup.displacement("press", nodes="AXES", y=0.0)),
        (ValueError, "gravity 'weight': cells takes a part or an element set; 'TOP' is a node set",
         lambda: setup.gravity("weight", cells="TOP", y=-9810.0)),
        (ValueError, "displacement 'none': nodes=[] gives no node",
         lambda: setup.displacement("none", nodes=np.array([], int), x=0.0)),
        (ValueError, "displacement 'press': nodes: an empty list names no region",
         lambda: setup.displacement("press", nodes=[], x=0.0)),
        (TypeError, "displacement 'press': give at least one of x=, y=, z=",
         lambda: setup.displacement("press", nodes="TOP")),
        (ValueError, "displacement 'press': z= in a planar model, whose components are x and y",
         lambda: setup.displacement("press", nodes="TOP", z=0.0)),
        (ValueError, f"displacement 'press': y= is a number or one value per node [{mesh.n_nodes}], got shape [3]",
         lambda: setup.displacement("press", nodes="TOP", y=[0.0, 1.0, 2.0])),
        (ValueError, "displacement 'press': y= has values that are not finite",
         lambda: setup.displacement("press", nodes="TOP", y=np.nan)),
        (TypeError, "displacement 'press': y= is a number or an array of numbers, got True",
         lambda: setup.displacement("press", nodes="TOP", y=True)),
        (TypeError, "material 'polymer': E= is a number or an array of numbers, got 'high'",
         lambda: setup.material("polymer", E="high", nu=0.3)),
        (TypeError, "material 'polymer': the law 'isotropic_elastic' needs ['E', 'nu']; missing ['nu']",
         lambda: setup.material("polymer", E=1.0)),
        (TypeError, "material 'polymer': the law 'isotropic_elastic' takes ['E', 'nu'], rho, damping_mass and "
         "damping_stiffness, not ['Nu']; close names: 'nu'", lambda: setup.material("polymer", E=1.0, Nu=0.3)),
        (ValueError, "material 'polymer': rho= is >= 0, got -1", lambda: setup.material("polymer", E=1.0, nu=0.3,
                                                                                          rho=-1.0)),
        (ValueError, "assign 'polymer@cells': cells takes a part or an element set; 'TOP' is a node set",
         lambda: (setup.material("polymer", E=1.0, nu=0.3), setup.assign("polymer", cells="TOP"))),
        (ValueError, "assign 'polymer@cells': cells=[] gives no cell",
         lambda: (setup.material("polymer", E=1.0, nu=0.3), setup.assign("polymer", cells=np.array([], int)))),
        (ValueError, "assign('steel', ...): no material of this name; define it first, setup.material('steel', ...); "
         "defined: ['polymer']", lambda: (setup.material("polymer", E=1.0, nu=0.3), setup.assign("steel", "TOP"))),
        (ValueError, "elements 'disc': thickness= is positive, got 0",
         lambda: setup.elements("disc", formulation="plane_stress", thickness=0.0)),
        (TypeError, "elements 'disc': the formulation 'axisymmetric' takes no parameter, not ['thickness']",
         lambda: setup.elements("disc", formulation="axisymmetric", thickness=1.0)),
        (TypeError, "elements 'disc': the formulation 'plane_strain' takes ['thickness'], not ['depth']",
         lambda: setup.elements("disc", formulation="plane_strain", depth=1.0)),
        (ValueError, "elements 'core': 116 of its cells are in the elements 'disc', e.g. [0, 1, 2, 3, 4]; the "
         "elements declarations do not overlap", lambda: setup.elements("core", formulation="plane_strain")),
        (ValueError, "rigid 'TOP': a region of the mesh has this name",
         lambda: setup.rigid("TOP", point=(0.0, 0.0), normal=(0.0, 1.0))),
        (ValueError, "rigid 'wall': normal is a nonzero vector, got [0.0, 0.0]",
         lambda: setup.rigid("wall", point=(0.0, 0.0), normal=(0.0, 0.0))),
        (ValueError, "rigid 'wall': point= is a vector [2], got shape [3]",
         lambda: setup.rigid("wall", point=(0.0, 0.0, 0.0), normal=(0.0, 1.0))),
        (ValueError, "contact 'touch': the slave and master facets share 1 nodes",
         lambda: setup.contact("touch", slave="ARC", master="AXIS")),
        (ValueError, "contact 'touch': penalty= is positive, got -1",
         lambda: setup.contact("touch", slave="ARC", master="floor", penalty=-1.0)),
        (ValueError, "force 'push': y= is a number (total=True splits it over the nodes), got shape",
         lambda: setup.force("push", nodes="TOP", y=np.ones(mesh.n_nodes), total=True)),
        (TypeError, "force 'push': total is True or False, got 'yes'",
         lambda: setup.force("push", nodes="TOP", y=1.0, total="yes")),
        (ValueError, "displacement 'touch': the name is already that of the contact 'touch'; names are unique",
         lambda: setup.displacement("touch", nodes="TOP", y=0.0)),
    ]
    for error, text, call in refusals:
        with raises(error, text):
            call()
    assert list(setup._declarations) == ["polymer", "disc", "symmetry", "press", "floor", "touch"]
    with raises(TypeError, "material 'polymer': E= is a number or an array of numbers, got DynamicJaxprTracer"):
        jax.jit(lambda E: setup.material("polymer", E=E, nu=0.3))(jnp.float64(1.0))
    solid, = [box(1, 1, 1)]
    other = Setup(solid)
    with raises(ValueError, "elements 'cube': solid cells ['hex8'] take formulation='solid' (their default), got "
                            "'plane_strain'"):
        other.elements("cube", formulation="plane_strain")
    with raises(TypeError, "elements 'cube': the formulation 'solid' takes no parameter, not ['thickness']"):
        other.elements("cube", thickness=1.0)
    with raises(ValueError, "contact 'touch': the slave and master facets share 3 nodes, e.g. [0, 4, 10]"):
        Setup(solid.with_degree(2)).contact("touch", slave=[[0, 0]], master=[[0, 2]])
    with raises(ValueError, "contact 'touch': master 'polymer' is the material 'polymer'; a master is a rigid or a "
                            "region of facets"):
        setup.contact("touch", slave="ARC", master="polymer")


def test_the_mesh_is_checked_by_setup_in_their_order():
    """Every cell enters the model, so ``Setup(mesh)`` checks the mesh, in this order: a cell type without element,
    no linear cell sharing an edge with a quadratic one (the recipe ``mesh.with_degree(2)``); a mesh that breaks two
    rules gets the message of the first. Planar cells beside solids, or out of z = 0 (the nodes of the cells only), are
    the shells of a 3D model: refused by the build when no elements declares them, with the line to write (T04.4). An
    axisymmetric elements declaration with nodes of negative x is refused at its line."""
    wedge = Mesh(np.eye(3).tolist() + [[0, 0, 0], [1, 0, 1], [0, 1, 1]], {"wedge6": np.array([[3, 0, 1, 3, 4, 5]])})
    with raises(ValueError, "Setup: the wedge6 cells have no element in dyna_jax (hex8, tet4, hex20, tet10, quad4, "
                            "tri3, quad8, tri6); every cell of the mesh enters the model: drop them at reading, "
                            "read_deck(..., skip_elements=...)"):
        Setup(wedge)
    cube = box(1, 1, 1)
    shell = Mesh(cube.nodes, {"hex8": cube.cells["hex8"], "quad4": cube.cells["hex8"][:, 4:]})
    setup = Setup(shell)
    setup.material("m", E=1.0, nu=0.3)
    with raises(ValueError, "Setup: 1 quad4 cells of a 3D model (the mesh has the solid cells ['hex8']) are in no "
                            "elements declaration, e.g. [1]: they are shells, setup.elements(name, cells=..., "
                            "formulation='shell', thickness=...); surfaces that are no part of the structure"):
        setup.build()
    tilted = Mesh([[0, 0, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0]], {"quad4": np.array([[0, 1, 2, 3]])})
    setup = Setup(tilted)
    setup.material("m", E=1.0, nu=0.3)
    with raises(ValueError, "Setup: 1 quad4 cells of a 3D model (its planar cells are not in z = 0: their nodes have "
                            "|z| up to 1)"):
        setup.build()
    plate = rectangle(2, 1)
    off = Setup(Mesh(np.vstack([plate.nodes, [[0.0, 0.0, 3.0]]]), plate.cells))      # a node of no cell may be off
    off.elements("plate", formulation="plane_strain")
    quadratic = rectangle(2, 1).with_degree(2)
    conn = quadratic.cells["quad8"]
    mixed = Mesh(quadratic.nodes, {"quad8": conn[:1], "quad4": conn[1:, :4]},
                 node_ids=100 + np.arange(quadratic.n_nodes))
    with raises(ValueError, "Setup: linear cells (quad4) and quadratic cells (quad8) share 1 edge, e.g. the edge of "
                            "the nodes 1 and 4 (ids 101 and 104): the middle node of the quadratic cells is free "
                            "there. Make every cell quadratic: mesh = mesh.with_degree(2)"):
        Setup(mixed)
    with raises(ValueError, "Setup: the line2 cells have no element"):               # rule 1 before rule 2
        Setup(Mesh(mixed.nodes, {**mixed.cells, "line2": [[0, 1]]}))
    Setup(mixed.with_degree(2))
    left = rectangle(2, 1, origin=(-1.0, 0.0))
    with raises(ValueError, "elements 'ring': axisymmetric: x is the radius, >= 0; 4 nodes of its cells have x < 0"):
        Setup(left).elements("ring", formulation="axisymmetric")
    Setup(left).elements("plate", formulation="plane_stress", thickness=0.1)


def test_planar_cells_need_a_formulation_and_solid_cells_are_solids():
    """A planar cell that no elements declaration covers is refused by the build, with the line to write; a solid
    cell is a solid, in full integration, and ``formulation="solid"`` or None says the same (written ``"solid"``).
    An elements declaration on part of a 3D mesh makes a block of its own; the other cells are the default block."""
    mesh, _ = hertz()
    bare = Setup(mesh)
    bare.material("polymer", E=3000.0, nu=0.3)
    with raises(ValueError, "Setup: planar cells need a formulation, and no elements declares one: "
                            "setup.elements(name, formulation=...) with one of ('plane_strain', 'plane_stress', "
                            "'axisymmetric')"):
        bare.build()
    bare.elements("disc", np.arange(10), formulation="plane_strain")
    with raises(ValueError, "Setup: 106 planar cells are in no elements declaration, e.g. [10, 11, 12, 13, 14]; give "
                            "them a formulation: setup.elements(name, cells=..., formulation=...) with one of"):
        bare.build()
    bare.elements("rest", np.arange(10, mesh.n_cells), formulation="plane_strain")
    assert [g.name for g in bare._checked().groups] == ["disc", "rest"]

    mesh, tree, setup = bracket()
    plain = setup.build()
    assert plain.topology.hypotheses == (None,) and plain.topology.thickness_keys == (None,)
    for formulation in (None, "solid"):
        plate = setup.copy()
        plate.elements("plate", cells="bracket/plate", formulation=formulation)
        assert plate._declarations["plate"].given["formulation"] == "solid"
        assert {"kind": "elements", "name": "plate", "cells": "bracket/plate", "formulation": "solid",
                "integration": "full", "values": {}} in plate.to_mapping()["declarations"]
        checked = plate._checked()
        assert [(g.name, g.formulation) for g in checked.groups] == [("plate", "solid"), (None, "solid")]
        screws = np.setdiff1d(np.arange(mesh.n_cells), mesh.element_sets["PLATE"])
        assert np.array_equal(checked.groups[1].cells, screws)
        split = plate.build()
        assert [c.tolist() for c in split.topology.cells] == [mesh.element_sets["PLATE"].tolist(), screws.tolist()]
        for matrix in ("stiffness", "mass"):
            a, b = (getattr(s, matrix)().to_scipy().toarray() for s in (split, plain))
            assert np.abs(a - b).max() <= 1e-14 * np.abs(b).max()


def test_the_materials_come_from_the_tree_then_the_assignments_then_the_one_unassigned(caplog):
    """The material of a cell: that of its part in the tree; an ``assign`` wins over it (said at INFO level) and the
    assignments do not overlap (the error names both); else, for the cells that remain, the one material assigned to
    nothing whose name the tree does not give (on any part, one without cells too: a shell skipped at reading).
    Otherwise the cells without material are listed by part. Said at INFO level: the material that takes the cells
    that remain when a tree or another material is there; at WARNING level, a material that no cell takes. Exact
    (integer cell indices and names compared)."""
    pair, tree, _ = bench()
    setup = Setup(pair, tree)
    setup.material("rubber", E=1.0, nu=0.4)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.assign("rubber", cells="bench")
    assert f"assign 'rubber@cells': {pair.n_cells} of its cells are in parts of the tree that give them the " \
        "material ['polymer', 'steel']; the assignment wins" in caplog.text
    setup.elements("bench", formulation="plane_strain")
    checked = setup._checked()
    assert checked.materials == ["polymer", "steel", "rubber"] and (checked.material == 2).all()
    block = pair.element_sets["BLOCK"]
    bare = ProductTree(Assembly("bench", [Part("cylinder", zone=Zone(elements="CYL"), material="polymer"),
                                          Part("block", zone=Zone(elements="BLOCK"))]))
    for cells in ("bench/block", None):                       # an assign, or the one material the tree does not give
        setup = Setup(pair, bare)
        setup.material("polymer", E=3000.0, nu=0.3)
        setup.material("steel", E=210000.0, nu=0.3)
        if cells is not None:
            setup.assign("steel", cells=cells)
        setup.elements("bench", formulation="plane_strain")
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
            checked = setup._checked()
        assert checked.materials == ["polymer", "steel"]
        assert np.array_equal(np.flatnonzero(checked.material == 1), block)
        said = f"material 'steel': assigned to nothing, it takes the {block.size} cells that have no material " \
            "from the tree or an assignment"
        assert (said in caplog.text) == (cells is None)
    with raises(ValueError, f"Setup: {block.size} cells have no material (by part: 'bench/block' {block.size}; their "
                            "part in the tree has none); give them one: setup.assign(name, cells=...), or define a "
                            "single material, setup.material(name, ...), for every cell that remains"):
        lone = Setup(pair, bare)
        lone.material("polymer", E=3000.0, nu=0.3)                      # the tree's: it takes no other cell
        lone.elements("bench", formulation="plane_strain")
        lone._checked()

    deck = ProductTree(Assembly("bench", [Part("cylinder", zone=Zone(elements="CYL")),
                                          Part("block", zone=Zone(elements="BLOCK"))]))   # a tree without material
    setup = Setup(pair, deck)
    setup.material("steel", E=210000.0, nu=0.3)
    setup.elements("bench", formulation="plane_strain")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        assert setup._checked().materials == ["steel"]
    assert f"material 'steel': assigned to nothing, it takes the {pair.n_cells} cells that have no material from " \
        "the tree or an assignment" in caplog.text
    setup.material("glass", E=60000.0, nu=0.2)
    with raises(ValueError, f"Setup: {pair.n_cells} cells have no material (by part: 'bench/cylinder' "
                            f"{pair.element_sets['CYL'].size}, 'bench/block' {block.size}; their part in the tree has "
                            "none), and the materials ['steel', 'glass'] are assigned to nothing: one of them only "
                            "takes the cells that remain; assign each of them cells, setup.assign(name, cells=...)"):
        setup._checked()

    mesh, setup = hertz()                                      # without tree: one material, no message
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        checked = setup._checked()
    assert checked.materials == ["polymer"] and not caplog.text
    setup.material("steel", E=210000.0, nu=0.3)
    setup.assign("steel", cells=np.arange(10), name="head")
    with raises(ValueError, "Setup: 106 cells have no material (e.g. [10, 11, 12, 13, 14]; there is no tree); give "
                            "them one: setup.assign(name, cells=...); the materials ['polymer'] are defined and "
                            "assigned to nothing"):
        setup._checked()                                           # once there is an assign, no material takes the rest
    setup.assign("polymer", cells=np.arange(10, mesh.n_cells), name="body")
    checked = setup._checked()
    assert checked.materials == ["steel", "polymer"] and (checked.material[:10] == 0).all()
    assert (checked.material[10:] == 1).all()
    setup.material("glass", E=60000.0, nu=0.2)
    with raises(ValueError, "assign 'tail': 5 of its cells are in the assignment 'head' (material 'steel'), e.g. "
                            "[5, 6, 7, 8, 9]; a cell has one material: assign each cell once"):
        setup.assign("glass", cells=np.arange(5, 15), name="tail")
    setup.assign("steel", cells=np.arange(10), name="head")         # declared again: itself, at its place
    with raises(ValueError, "Setup: 116 cells have no material (e.g. [0, 1, 2, 3, 4]; there is no tree)"):
        nothing = Setup(mesh)
        nothing.elements("disc", formulation="plane_strain")
        nothing._checked()

    pair, tree, setup = bench()                                # every cell from the tree: glass takes none
    setup.material("glass", E=60000.0, nu=0.2)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        assert setup._checked().materials == ["polymer", "steel"]
    said = "material 'glass' is defined and assigned to no cell (setup.assign('glass', cells=...)): its values " \
        "change nothing, their derivatives are zero"
    assert said in caplog.text and caplog.records[-1].levelno == logging.WARNING
    skin = pair.with_sets(element_sets={"SKIN": np.array([], dtype=np.int64)})    # a part without cells (skipped)
    shell = ProductTree(Assembly("bench", [Part("cylinder", zone=Zone(elements="CYL")),
                                           Part("block", zone=Zone(elements="BLOCK")),
                                           Part("skin", zone=Zone(elements="SKIN"), material="rubber")]))
    setup = Setup(skin, shell)
    setup.material("rubber", E=1.0, nu=0.45)                   # the tree's, though its part has no cell
    setup.material("steel", E=210000.0, nu=0.3)                # so steel is the one for the cells that remain
    setup.elements("bench", formulation="plane_strain")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        assert setup._checked().materials == ["steel"]
    assert "material 'rubber' is given to no cell (the parts of the tree that name it have no cell in the mesh): " \
        "its values change nothing, their derivatives are zero" in caplog.text
    typo = ProductTree(Assembly("bench", [Part("cylinder", zone=Zone(elements="CYL"), material="polymr"),
                                          Part("block", zone=Zone(elements="BLOCK"), material="steel")]))
    setup = Setup(pair, typo)
    setup.material("polymer", E=3000.0, nu=0.3)
    setup.material("steel", E=210000.0, nu=0.3)
    setup.elements("bench", formulation="plane_strain")
    with raises(ValueError, "Setup: the materials ['polymr'] are used and not declared (setup.material(name, ...)); "
                            "close names: 'polymer'"):
        setup._checked()


def test_a_declaration_declared_again_replaces_the_former_at_its_place(caplog):
    """A notebook cell that runs again: the declaration is replaced, keeps its place in the order, and the log says it
    at INFO level; a declaration that fails leaves the former one."""
    mesh, setup = hertz()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.displacement("symmetry", nodes="AXIS", x=0.0)
        setup.displacement("press", nodes="TOP", y=-0.1)
    assert caplog.text.count("declared again: the new declaration replaces the former one, at its place") == 2
    assert "displacement 'press' declared again" in caplog.text
    assert list(setup._declarations) == ["polymer", "disc", "symmetry", "press", "floor", "touch"]
    assert float(setup._declarations["press"].values["y"]) == -0.1
    with raises(ValueError, "displacement 'press': nodes: no node set 'TOPP'; close names: 'TOP'"):
        setup.displacement("press", nodes="TOPP", y=-0.2)
    assert float(setup._declarations["press"].values["y"]) == -0.1
    with pytest.raises(ValueError, match="read-only"):
        setup._declarations["press"].values["y"][...] = 1.0


def test_a_copy_is_independent():
    """``copy`` shares the mesh and the tree and copies the declarations: declaring in the copy or in the original
    changes nothing in the other; arrays given by the caller are copied."""
    mesh, setup = hertz()
    field = np.full(mesh.n_nodes, -0.05)
    setup.displacement("press", nodes="TOP", y=field)
    variant = setup.copy()
    variant.displacement("press", nodes="TOP", y=-0.2)
    variant.force("push", nodes="ARC", x=1.0)
    setup.material("polymer", E=1000.0, nu=0.25)
    field[:] = 7.0
    assert setup._declarations["press"].values["y"].shape == (mesh.n_nodes,)
    assert (setup._declarations["press"].values["y"] == -0.05).all() and "push" not in setup._declarations
    assert float(variant._declarations["press"].values["y"]) == -0.2
    assert float(variant._declarations["polymer"].values["E"]) == 3000.0
    assert variant.mesh is setup.mesh and isinstance(variant, Setup)


def test_to_mapping_and_from_mapping_through_json():
    """The mapping is plain data: through JSON it gives the same setup (descriptors, regions as given: names, explicit
    forms, lists, numbers; values: numbers and fields), on the same mesh; on a finer mesh the regions are found again
    by name; the formulation is written, the assignments of the materials too; an unknown key or kind is refused."""
    mesh, setup = hertz()
    setup.force("push", nodes=[("node", "TOP"), "AXIS"], y=np.linspace(0.0, 1.0, mesh.n_nodes))
    setup.gravity("weight", cells=np.arange(10), y=-9810.0)
    setup.pressure("rim", facets=[[0, 0], [1, 1]], p=2.0)
    setup.material("polymer", law="isotropic_elastic", E=3000.0, nu=0.3, rho=1.2e-9)
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.assign("steel", cells=np.arange(10))
    setup.assign("polymer", cells=np.arange(10, mesh.n_cells))
    mapping = setup.to_mapping()
    text = json.dumps(mapping)
    back = Setup.from_mapping(json.loads(text), mesh)
    assert back.to_mapping() == mapping and json.dumps(back.to_mapping()) == text
    assert mapping["schema"] == SCHEMA
    push, = [b for b in mapping["declarations"] if b["name"] == "push"]
    assert push["nodes"] == [{"kind": "node", "name": "TOP"}, "AXIS"] and len(push["values"]["y"]) == mesh.n_nodes
    disc_, steel = ([b for b in mapping["declarations"] if b["name"] == name][0] for name in ("disc", "steel"))
    assert disc_ == {"kind": "elements", "name": "disc", "formulation": "plane_strain", "integration": "full",
                     "values": {"thickness": 1.0}}
    assert "cells" not in steel and "law" not in steel               # a material gives its cells to no one
    head, _ = [b for b in mapping["declarations"] if b["kind"] == "assign"]
    assert head["material"] == "steel" and head["cells"] == list(range(10)) and head["values"] == {}
    assert np.array_equal(back._checked().material, setup._checked().material)
    for name, d in setup._declarations.items():
        other = back._declarations[name]
        assert other.kind == d.kind and list(other.values) == list(d.values)
        for key in d.found:
            assert (d.found[key] is None and other.found[key] is None) or \
                np.array_equal(d.found[key], other.found[key])
    fine, _ = hertz(size=0.25)
    plain = hertz()[1].to_mapping()
    moved = Setup.from_mapping(plain, fine)
    assert fine.n_nodes != mesh.n_nodes
    assert np.array_equal(moved._declarations["press"].found["nodes"], fine.node_sets["TOP"])
    assert moved.to_mapping() == plain
    with raises(ValueError, "Setup.from_mapping: unknown keys ['mesh']"):
        Setup.from_mapping({**plain, "mesh": "m.inp"}, mesh)
    with raises(ValueError, f"Setup.from_mapping: a declaration of the schema {SCHEMA!r} is {{'kind': one of"):
        Setup.from_mapping({**plain, "declarations": [{"kind": "spring", "name": "k"}]}, mesh)


def test_the_modal_damping_ratio_and_its_mapping():
    """``damping(..., ratio=)`` (task T02.7): the named value ``"damping.ratio"`` of the damping of the structure, 0
    when not given (a damped material has none); ``to_mapping`` writes it only when it is not 0 and ``from_mapping``
    reads it back through JSON; refused below 0."""
    mesh = rectangle(4, 2, 0.04, 0.02)
    setup = Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0, damping_mass=10.0)
    setup.elements("plate", formulation="plane_stress")
    setup.damping(stiffness=1e-6, ratio=0.02)
    structure = setup.build()
    assert float(structure.values["damping.ratio"]) == 0.02 and "steel.ratio" not in structure.values
    mapping = setup.to_mapping()
    assert mapping["schema"] == SCHEMA
    modal, steel = ([b for b in mapping["declarations"] if b["name"] == name][0] for name in ("damping", "steel"))
    assert modal["values"]["ratio"] == 0.02 and "ratio" not in steel["values"]
    back = Setup.from_mapping(json.loads(json.dumps(mapping)), mesh)
    assert back.to_mapping() == mapping and float(back.build().values["damping.ratio"]) == 0.02
    setup.damping(stiffness=1e-6)
    plain, = [b for b in setup.to_mapping()["declarations"] if b["name"] == "damping"]
    assert "ratio" not in plain["values"] and float(setup.build().values["damping.ratio"]) == 0.0
    with raises(ValueError, "damping 'damping': ratio= is >= 0, got -0.1"):
        setup.damping(ratio=-0.1)


# ------------------------------------------------------------------------------------- the checks of the build
def test_the_checks_of_the_whole_model(caplog):
    """`Setup._checked`, which the build runs (the elements and the materials have their own tests): gravity without
    rho, a rigid master declared after its contact or not at all, a force on prescribed dofs only, an axisymmetric
    formulation beside another; the dofs of two displacements (the first holds them) and the nodes in no cell, at
    INFO level."""
    mesh, setup = hertz()
    assert setup._checked().materials == ["polymer"]
    heavy = setup.copy()
    heavy.gravity("weight", y=-9810.0)
    with raises(ValueError, "gravity 'weight': the materials ['polymer'] of its cells have no rho"):
        heavy._checked()
    later = Setup(mesh)
    later.contact("touch", slave="ARC", master="ground", penalty=100.0)       # the rigid comes after
    later.material("polymer", E=3000.0, nu=0.3)
    later.elements("disc", formulation="plane_strain")
    with raises(ValueError, "contact 'touch': master 'ground' is no rigid declared and no region; the rigids []"):
        later._checked()
    later.rigid("ground", point=(0.0, -R), normal=(0.0, 1.0))
    later._checked()
    flor = setup.copy()
    flor.contact("touch", slave="ARC", master="flor")
    with raises(ValueError, "contact 'touch': master 'flor' is no rigid declared and no region; close names: "
                            "'floor'"):
        flor._checked()
    pinned = setup.copy()
    pinned.force("push", nodes="TOP", y=-1.0)
    with raises(ValueError, "force 'push': every dof it loads is prescribed by a displacement or on a node in no "
                            "cell"):
        pinned._checked()
    pinned.force("push", nodes="TOP", x=1.0, y=-1.0)
    pinned._checked()
    mixed = Setup(mesh)
    mixed.material("polymer", E=3000.0, nu=0.3)
    mixed.elements("a", np.arange(10), formulation="axisymmetric")
    mixed.elements("b", np.arange(10, mesh.n_cells), formulation="plane_strain")
    with raises(ValueError, "Setup: the elements mix the formulations ['axisymmetric', 'plane_strain']; an "
                            "axisymmetric model is axisymmetric everywhere"):
        mixed._checked()
    shared = setup.copy()
    shared.displacement("corner", nodes="AXIS", x=0.0, y=0.0)
    lone = Mesh(np.vstack([mesh.nodes, [[50.0, 50.0, 0.0]]]), mesh.cells, mesh.node_sets)
    orphan = Setup.from_mapping(shared.to_mapping(), lone)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        checked = orphan._checked()
    corner = np.intersect1d(mesh.node_sets["AXIS"], mesh.node_sets["TOP"])
    assert f"displacement 'corner': {mesh.node_sets['AXIS'].size} dofs x are already prescribed by 'symmetry'" \
        in caplog.text
    assert f"displacement 'corner': {corner.size} dofs y are already prescribed by 'press'" in caplog.text
    assert f"Setup: 1 nodes are in no cell, dropped from the model, e.g. [{mesh.n_nodes}]" in caplog.text
    assert (checked.prescribed[mesh.node_sets["AXIS"], 0] == 0).all()
    assert (checked.prescribed[corner, 1] == 1).all() and checked.orphans.tolist() == [mesh.n_nodes]
    assert [d.name for d in checked.displacements] == ["symmetry", "press", "corner"]


def test_a_tree_whose_zones_name_unknown_sets_is_refused():
    """``Setup(mesh, tree)`` reads the parts of the tree: a zone naming a set unknown to the mesh fails there."""
    mesh = rectangle(2, 1)
    tree = ProductTree(Part("plate", zone=Zone(elements="PLATE")))
    with pytest.raises(KeyError, match="element set 'PLATE' unknown to the mesh"):
        Setup(mesh, tree)
    with raises(TypeError, "Setup: mesh is a model.Mesh, got dict"):
        Setup({}, None)
    with raises(TypeError, "Setup: tree is a model.ProductTree or None, got str"):
        Setup(mesh, "plate")
