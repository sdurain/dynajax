"""Defining a material and assigning it are two commands (task MD1, decision
``docs/decisions/2026-12-15-material-assignment.md``; since MD8 the only form, decision
``docs/decisions/2026-12-15-no-backward-compatibility.md``): ``Setup.material(name, E=..., nu=...)`` defines,
``Setup.assign(material, cells=...)`` gives the material to cells.

The reference is independent of the assignment: one material whose E is a field of the cells [n_cells], assembled by
the same elements but through another path (no region in the declarations). Measured on the CPU of this server (15
December 2026), on a box of 30 hex8 cells in a row (30 components of one cell), 1, 2 and 30 components:

* K and M against the fields E and rho [n_cells] of the same values: relative difference 0 (tolerance 1e-14);
* ``vmap`` of the tip deflection over ``"m0.E"`` against the loop: relative difference 1.5e-11 (tolerance 1e-10).
"""
import inspect
import json
import logging
import pickle
import re
import typing
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from dyna_jax.model import Assembly, Part, ProductTree, Setup, Zone

jax.config.update("jax_enable_x64", True)

N = 30


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def row():
    """30 hex8 cells in a row, the element sets ``C0`` to ``C29`` (one cell each) and a clamped end."""
    mesh = box(N, 1, 1, lx=3.0, ly=0.1, lz=0.1)
    sets = {f"C{k}": np.array([k]) for k in range(N)}
    return mesh.with_sets(element_sets=sets, node_sets={"root": mesh.nodes_where(lambda x, y, z: x == 0.0)})


def modulus(k):
    return 100e9 + 3e9 * k


def models(n):
    """The same model of ``n`` components, written by ``assign`` and by one material of fields E and rho."""
    mesh = row()
    parts = np.array_split(np.arange(N), n)                                # the cells of each component
    new = Setup(mesh)
    for k, cells in enumerate(parts):
        new.material(f"m{k}", E=modulus(k), nu=0.3, rho=7000.0 + k)
        new.assign(f"m{k}", cells=[f"C{c}" for c in cells])
    new.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    field = np.concatenate([np.full(len(cells), modulus(k)) for k, cells in enumerate(parts)])
    rho = np.concatenate([np.full(len(cells), 7000.0 + k) for k, cells in enumerate(parts)])
    plain = Setup(mesh)
    plain.material("all", E=field, nu=0.3, rho=rho)
    plain.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    return new, plain


def matrix(structure, kind):
    return getattr(structure, kind)().to_scipy().toarray()


@pytest.mark.parametrize("n", [1, 2, 30])
def test_the_assignment_gives_the_matrices_of_the_fields(n):
    """K and M of ``assign`` against one material whose E and rho are fields [n_cells] (relative difference 0,
    tolerance 1e-14), for 1, 2 and 30 components; the named values keep their names (``"m0.E"``)."""
    new, plain = models(n)
    a, c = new.build(), plain.build()
    for kind in ("stiffness", "mass"):
        ma, mc = (matrix(s, kind) for s in (a, c))
        assert np.abs(ma - mc).max() <= 1e-14 * np.abs(mc).max()
    assert f"m{n - 1}.E" in a.values and "m0.rho" in a.values


def test_the_mapping_round_trips_and_the_pickles_give_the_same_matrices():
    """``to_mapping``/``from_mapping`` through JSON give the same mapping (exact, the assignments included, with their
    names), the setup and the structure pickle and give the same K (identical to the bit)."""
    mesh = row()
    again = Setup(mesh)
    again.material("steel", E=210e9, nu=0.3, rho=7850.0)
    again.material("alu", E=70e9, nu=0.33, rho=2700.0)
    again.assign("steel", cells=["C0", "C1"], name="front")
    again.assign("steel", cells=[f"C{k}" for k in range(2, N - 1)], name="middle")
    again.assign("alu", cells=("cell", "C29"))
    again = Setup.from_mapping(json.loads(json.dumps(again.to_mapping())), mesh)
    assert [d.name for d in again._declarations.values() if d.kind == "assign"] == ["front", "middle", "alu@cells"]
    assert json.loads(json.dumps(again.to_mapping())) == again.to_mapping()
    structure = again.build()
    back = pickle.loads(pickle.dumps(structure))
    assert np.array_equal(matrix(back, "stiffness"), matrix(structure, "stiffness"))
    other = pickle.loads(pickle.dumps(again))
    assert np.array_equal(matrix(other.build(), "mass"), matrix(structure, "mass"))


def test_the_errors_name_what_to_fix(caplog):
    """An unknown material (the close names), an overlap (both assignments named), cells in a spring, a material
    defined and never used (WARNING), and cells without material (listed): exact messages."""
    mesh = row()
    setup = Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.material("aluminium", E=70e9, nu=0.33)
    with raises(ValueError, "assign('stele', ...): no material of this name; define it first, setup.material('stele', "
                            "...); defined: ['steel', 'aluminium']; close names: 'steel'"):
        setup.assign("stele", cells="C0")
    setup.assign("steel", cells=["C0", "C1", "C2"], name="front")
    with raises(ValueError, "assign 'back': 2 of its cells are in the assignment 'front' (material 'steel'), e.g. "
                            "[1, 2]; a cell has one material: assign each cell once"):
        setup.assign("aluminium", cells=["C1", "C2", "C3"], name="back")
    with raises(ValueError, "assign 'steel@cells': cells takes a part or an element set; 'root' is a node set"):
        setup.assign("steel", cells=["C9", "root"])
    with raises(ValueError, "assign 'steel@nothing': cells"):
        setup.assign("steel", cells="nothing", name="steel@nothing")
    setup.assign("steel", cells=["C0", "C1", "C2"], name="front")           # again: itself, no overlap
    with raises(ValueError, "Setup: 26 cells have no material (e.g. [4, 5, 6, 7, 8]; there is no tree); give them one: "
                            "setup.assign(name, cells=...)"):
        solo = Setup(mesh)
        solo.material("steel", E=210e9, nu=0.3)
        solo.material("aluminium", E=70e9, nu=0.33)
        solo.assign("steel", cells=["C0", "C1", "C2"])
        solo.assign("aluminium", cells="C3")
        solo._checked()
    caplog.clear()
    complete = Setup(mesh)
    complete.material("steel", E=210e9, nu=0.3)
    complete.material("spare", E=1.0, nu=0.3)
    complete.assign("steel", cells=[f"C{k}" for k in range(N)])
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        complete._checked()
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and warned[0].getMessage() == (
        "material 'spare' is defined and assigned to no cell (setup.assign('spare', cells=...)): its values change "
        "nothing, their derivatives are zero")


def test_an_assignment_wins_over_the_tree_with_an_info_line(caplog):
    """A part of the tree gives its material to its cells; an ``assign`` of the same cells wins (one INFO line that
    names the material of the tree and the count), the other cells keep the material of their part; exact."""
    mesh = row()
    left, right = np.arange(N // 2), np.arange(N // 2, N)
    mesh = mesh.with_sets(element_sets={"LEFT": left, "RIGHT": right})
    tree = ProductTree(Assembly("beam", [Part("left", zone=Zone(elements="LEFT"), material="steel"),
                                         Part("right", zone=Zone(elements="RIGHT"), material="steel")]))
    setup = Setup(mesh, tree)
    setup.material("steel", E=210e9, nu=0.3)
    setup.material("copper", E=120e9, nu=0.34)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.assign("copper", cells="beam/right")
    assert f"assign 'copper@cells': {right.size} of its cells are in parts of the tree that give them the " \
        "material ['steel']; the assignment wins" in caplog.text
    checked = setup._checked()
    assert checked.materials == ["steel", "copper"]
    assert (checked.material[left] == 0).all() and (checked.material[right] == 1).all()
    K = setup.build().stiffness().to_scipy().toarray()
    plain = Setup(mesh)
    plain.material("steel", E=210e9, nu=0.3)
    plain.material("copper", E=120e9, nu=0.34)
    plain.assign("steel", cells="LEFT")
    plain.assign("copper", cells="RIGHT")
    assert np.array_equal(plain.build().stiffness().to_scipy().toarray(), K)


def test_vmap_and_grad_pass_through_the_assigned_values():
    """The named values of an assigned material are swept by ``jax.vmap`` and differentiated: ``vmap`` of the tip
    deflection over ``"m0.E"`` against the loop (relative difference 1.5e-11, tolerance 1e-10), and ``jax.grad`` against
    the central difference (step 1e8 on E = 1.5e11: relative difference 4.6e-7, tolerance 1e-5)."""
    new, _ = models(2)
    new.force("tip", nodes=new._mesh.nodes_where(lambda x, y, z: x == 3.0), z=-1e3, total=True)
    structure = new.build()
    tip = np.flatnonzero(new._mesh.nodes[:, 0] == 3.0)

    def deflection(E):
        result = dj.analysis.static_analysis(structure, {"m0.E": E})
        return -result.displacement[tip, 2].mean()

    grid = jnp.array([100e9, 150e9, 200e9])
    batch = jax.vmap(deflection)(grid)
    loop = jnp.stack([deflection(E) for E in grid])
    assert float(jnp.abs(batch - loop).max()) <= 1e-10 * float(jnp.abs(loop).max())
    E0, step = 150e9, 1e8
    exact = jax.grad(deflection)(E0)
    central = (deflection(E0 + step) - deflection(E0 - step)) / (2 * step)
    assert abs(float(exact - central)) <= 1e-5 * abs(float(central))


def test_the_editor_shows_the_parameters_of_each_law():
    """The hover of ``material``: one signature per law (``typing.overload``) that names its parameters, none of
    them ``cells``; ``assign`` shows ``material``, ``cells``, ``name`` and ``frame``."""
    shown = {}
    for signature in typing.get_overloads(Setup.material):
        parameters = inspect.signature(signature).parameters
        shown[tuple(p for p in parameters if p not in ("self", "name", "rho", "law", "damping_mass",
                                                       "damping_stiffness"))] = parameters
        assert {"damping_mass", "damping_stiffness"} <= set(parameters)              # every law takes them
    assert ("E", "nu") in shown and "cells" not in {p for names in shown for p in names}
    assert ("Ex", "Ey", "Ez", "nu_xy", "nu_yz", "nu_xz", "G_xy", "G_yz", "G_xz") in shown
    assert list(inspect.signature(Setup.assign).parameters) == ["self", "material", "cells", "name", "frame"]
    hints = typing.get_type_hints(Setup.assign)
    assert hints["material"] is str


def test_a_deck_gives_its_assignments_and_an_explicit_one_wins(caplog):
    """``Setup.from_deck`` declares the material of a deck with its cells as the assignment ``"<material>@deck"``,
    without a warning; an explicit ``assign`` of cells of the deck wins over it (one INFO line that names it) where two
    explicit assignments refuse to overlap; K identical to the bit (max |difference| 0) to the setup written by hand."""
    from types import SimpleNamespace
    from dyna_jax.exchange.deck import SETUP_SCHEMA

    mesh = row()
    bodies = [{"kind": "material", "name": "steel", "cells": [f"C{k}" for k in range(N)],
               "values": {"E": 210e9, "nu": 0.3}},
              {"kind": "material", "name": "alu", "values": {"E": 70e9, "nu": 0.33}}]
    deck = SimpleNamespace(setup={"schema": SETUP_SCHEMA, "steps": [], "declarations": bodies})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        setup = Setup.from_deck(deck, mesh)
    assert [(d.kind, d.name) for d in setup._declarations.values()] == [
        ("material", "steel"), ("assign", "steel@deck"), ("material", "alu")]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.assign("alu", cells=["C10", "C11"])
    assert "assign 'alu@cells': 2 of its cells are in the assignment 'steel@deck' (material 'steel'); the explicit " \
        "assignment, not the one of the deck, takes them" in caplog.text
    with raises(ValueError, "assign 'again': 1 of its cells are in the assignment 'alu@cells' (material 'alu')"):
        setup.assign("alu", cells="C11", name="again")
    checked = setup._checked()
    assert np.flatnonzero(checked.material == 1).tolist() == [10, 11]
    with raises(ValueError, "assign 'x@deck': a name that ends with '@deck' or '@cells' is that of the assignments "
                            "of a deck or by default (the first one of a material, which a second replaces); give "
                            "name= another one"):
        setup.assign("alu", cells="C1", name="x@deck")
    mapping = setup.to_mapping()                                                   # the deck's one first
    reversed_ = {**mapping, "declarations": [b for b in mapping["declarations"] if b["kind"] == "material"]
                 + [b for b in mapping["declarations"] if b["kind"] == "assign"][::-1]}
    assert np.flatnonzero(Setup.from_mapping(reversed_, mesh)._checked().material == 1).tolist() == [10, 11]
    setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    hand = Setup(mesh)
    hand.material("steel", E=210e9, nu=0.3)
    hand.material("alu", E=70e9, nu=0.33)
    hand.assign("alu", cells=["C10", "C11"])
    hand.assign("steel", cells=[f"C{k}" for k in range(N) if k not in (10, 11)])
    hand.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
    assert np.array_equal(matrix(setup.build(), "stiffness"), matrix(hand.build(), "stiffness"))


def test_a_second_assign_of_a_material_replaces_the_first(caplog):
    """MD1 review, point 1: the default name of an assignment is ``"<material>@cells"``, so that a cell run again with
    another region replaces the former assignment (one INFO line that says it replaces) instead of keeping both: A
    then B gives steel on B alone (and the cells of A are refused, there being no material for them); a list, or
    distinct ``name=``, assign several regions. Exact (indices compared). Fails on 7985ff5, where steel took A and B."""
    mesh = row().with_sets(element_sets={"A": np.array([0, 1]), "B": np.array([2, 3]), "REST": np.arange(4, N)})
    setup = Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3)
    setup.material("alu", E=70e9, nu=0.33)
    setup.assign("steel", cells="A")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.assign("steel", cells="B")
    assert "assign 'steel@cells' declared again: the new declaration replaces the former one" in caplog.text
    setup.assign("alu", cells=["A", "REST"])
    checked = setup._checked()
    assert np.flatnonzero(checked.material == 0).tolist() == [2, 3]
    assert [d.name for d in setup._declarations.values() if d.kind == "assign"] == ["steel@cells", "alu@cells"]
    keep = Setup(mesh)
    keep.material("steel", E=210e9, nu=0.3)
    keep.material("alu", E=70e9, nu=0.33)
    keep.assign("steel", cells="A", name="first")
    keep.assign("steel", cells="B", name="second")
    keep.assign("alu", cells="REST")
    assert np.flatnonzero(keep._checked().material == 0).tolist() == [0, 1, 2, 3]


def test_the_tree_of_the_user_wins_over_the_deck(caplog):
    """MD1 review, point 2: the order is explicit, then the tree, then the deck; a part that the user's tree gives a
    material keeps it against the deck's assignment, without a line (the INFO line is for an explicit assignment).
    Exact. Fails on 7985ff5, where the deck replaced the material of the tree."""
    from types import SimpleNamespace
    from dyna_jax.exchange.deck import SETUP_SCHEMA

    mesh = row().with_sets(element_sets={"LEFT": np.arange(N // 2), "RIGHT": np.arange(N // 2, N)})
    tree = ProductTree(Assembly("beam", [Part("left", zone=Zone(elements="LEFT")),
                                         Part("right", zone=Zone(elements="RIGHT"))]))
    tree = tree.with_material("beam/left", "steel")
    bodies = [{"kind": "material", "name": "alu", "cells": [f"C{k}" for k in range(N)],
               "values": {"E": 70e9, "nu": 0.3}},
              {"kind": "material", "name": "steel", "values": {"E": 210e9, "nu": 0.3}}]
    deck = SimpleNamespace(setup={"schema": SETUP_SCHEMA, "steps": [], "declarations": bodies})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup = Setup.from_deck(deck, mesh, tree)
        checked = setup._checked()
    assert "wins" not in caplog.text and "takes them" not in caplog.text
    material = np.array(checked.materials)[checked.material]
    assert (material[: N // 2] == "steel").all() and (material[N // 2:] == "alu").all()


def test_no_material_takes_the_cells_that_remain_once_there_is_an_assign(caplog):
    """MD1 review, point 3: in a model with an ``assign`` of the new form, a material defined and assigned to nothing
    does not take the cells that remain: the build refuses them and lists them (and names the forgotten material), and
    the material is a WARNING when nothing is missing. A model of one material and no ``assign`` keeps every cell.
    Exact. Fails on 7985ff5, where the forgotten material took the cells that remain."""
    mesh = row().with_sets(element_sets={"A": np.array([0, 1]), "B": np.array([2, 3])})
    setup = Setup(mesh)
    for name, E in (("steel", 1.0), ("alu", 2.0), ("rubber", 3.0)):
        setup.material(name, E=E, nu=0.3)
    setup.assign("steel", cells="A")
    setup.assign("alu", cells="B")
    with raises(ValueError, "Setup: 26 cells have no material (e.g. [4, 5, 6, 7, 8]; there is no tree); give them one: "
                            "setup.assign(name, cells=...); the materials ['rubber'] are defined and assigned to "
                            "nothing; once a model has an assign, no material takes the cells that remain"):
        setup._checked()
    lone = Setup(mesh)
    lone.material("steel", E=1.0, nu=0.3)
    assert (lone._checked().material == 0).all()                      # one material, no assign: every cell
    lone.assign("steel", cells="A")
    with raises(ValueError, "Setup: 28 cells have no material"):
        lone._checked()


def test_a_name_that_imitates_the_default_is_refused():
    """Second review, point 2: ``name=`` may not end with ``"@cells"`` (the default name, which a later ``assign``
    of that material replaces), nor ``"@deck"``; exact message."""
    setup = Setup(row())
    setup.material("a", E=1.0, nu=0.3)
    setup.material("b", E=1.0, nu=0.3)
    with raises(ValueError, "assign 'b@cells': a name that ends with '@deck' or '@cells' is that of the assignments "
                            "of a deck or by default (the first one of a material, which a second replaces); give "
                            "name= another one"):
        setup.assign("a", "C0", name="b@cells")


def test_a_deck_material_that_the_tree_replaces_says_so(caplog):
    """Second review, point 3: the material of a deck whose every cell the user's tree gives another material is a
    WARNING that says the tree replaced it (not that nothing was assigned); exact message."""
    from types import SimpleNamespace
    from dyna_jax.exchange.deck import SETUP_SCHEMA

    mesh = row().with_sets(element_sets={"ALL": np.arange(N)})
    tree = ProductTree(Assembly("beam", [Part("all", zone=Zone(elements="ALL"))])).with_material("beam/all", "steel")
    bodies = [{"kind": "material", "name": "alu", "cells": [f"C{k}" for k in range(N)],
               "values": {"E": 70e9, "nu": 0.3}},
              {"kind": "material", "name": "steel", "values": {"E": 1.0, "nu": 0.3}}]
    setup = Setup.from_deck(SimpleNamespace(setup={"schema": SETUP_SCHEMA, "steps": [], "declarations": bodies}),
                            mesh, tree)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup._checked()
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warned == ["material 'alu': its assignment (a deck's) is replaced, on every cell, by the material of the "
                      "tree of the user or by an explicit assignment: its values change nothing, their derivatives "
                      "are zero"]
