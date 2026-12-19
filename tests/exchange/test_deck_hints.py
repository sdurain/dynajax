"""What a deck says beyond its mesh, kept as data and never declared (task E7, decision
``docs/decisions/2026-12-02-deck-hints.md``; D-018 holds: the readers declare nothing).

* The formulation of the hexahedra: ``ElementBlock.options`` keeps the nonzero KEYOPT of an Ansys element type,
  ``Mesh.from_deck`` reads the formulation of each block (``exchange._formulations``) and ``Setup.build`` says at INFO
  level the cells whose declared ``integration=`` is not that of the file, with the line that gives it, or that
  dyna_jax has none. A SOLID185 deck written here: the INFO without ``integration="bbar"``, not with it, on part of
  the cells with ``(of n)``; the KEYOPT that split the blocks; the table, row by row.
* The material constants: ``DeckData.materials``, by Ansys MP and MPDATA (blocked, unblocked; a temperature table
  or temperature coefficients left out and named in the reason), Abaqus ``*MATERIAL`` (options as written, the
  element sets of the sections, at model level and through the instances of a part), Nastran MAT1 (the PID sets);
  the form checked by ``DeckData``.
* The reasons of the cards not taken name ``dyna_jax.model.Setup``, not hytwin.
* Slow, with ``HYTWIN_PINDISC``: the four materials of the pin-disc deck equal those that notebook 13 declares, the
  pad after the conversion of its Poisson ratios written here, and the INFO on its 97,872 SOLID185.
"""
from __future__ import annotations

import logging
import os
import textwrap
from pathlib import Path

import numpy as np
import pytest

from dyna_jax.exchange import read_deck
from dyna_jax.exchange._formulations import formulation
from dyna_jax.exchange.deck import DeckData, ElementBlock
from dyna_jax.model import Mesh, Setup
from test_ansys_additions import card, eblock, line_of, nblock, write_cdb
from test_nastran_acceptance import cube, free_card, write_deck

#: Two unit cubes side by side along x (Ansys node order I J K L M N O P, that of VTK).
TWO_CUBES = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1),
             8: (0, 1, 1), 9: (2, 0, 0), 10: (2, 1, 0), 11: (2, 0, 1), 12: (2, 1, 1)}
LEFT, RIGHT = (1, 2, 3, 4, 5, 6, 7, 8), (2, 9, 10, 3, 6, 11, 12, 7)

BBAR = ("Setup: {cells} are Ansys SOLID185 elements of the file (KEYOPT(2)=0, the default: full "
        "integration with the mean dilatation, B-bar) and are integrated 'full' here: setup.elements(name, cells, "
        "integration='bbar') gives them the formulation of the file")


def two_cubes(tmp_path, *commands, types=(1, 1), materials=(1, 1)):
    """A deck of the two cubes, SOLID185 of the element types ``types`` and materials ``materials``, with the
    commands ``commands`` before the nodes; read in metres."""
    elements = [(1, types[0], materials[0], 1, 0, LEFT), (2, types[1], materials[1], 1, 0, RIGHT)]
    path = write_cdb(tmp_path, "cubes.cdb", *commands, nblock(TWO_CUBES), eblock(elements))
    return read_deck(path, units="m"), path


def file_formulations(mesh, caplog, *declared):
    """The INFO lines of ``Setup.build`` on the formulation of the file, for the ``(name, cells, integration)``
    declared."""
    setup = Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    for name, cells, integration in declared:
        setup.elements(name, cells, integration=integration)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.build()
    return [r.getMessage() for r in caplog.records if "of the file" in r.getMessage()]


# ------------------------------------------------------------------------------------------------ formulation
def test_a_solid185_deck_says_its_mean_dilatation_unless_it_is_declared(tmp_path, caplog):
    """A SOLID185 under its default KEYOPT(2) = 0 is in mean dilatation (B-bar): the build says it at INFO level
    with the line that reproduces it, for every cell not declared ``integration="bbar"`` (``(of 2)`` for part of
    them), and says nothing once they all are. ``with_sets`` keeps what the file says; ``with_degree`` (other cells)
    drops it."""
    deck, _ = two_cubes(tmp_path, "ET,1,185")
    (block,) = deck.elements
    assert block.source_type == "SOLID185" and block.type == "hex8" and block.options == {}
    mesh = Mesh.from_deck(deck)
    assert file_formulations(mesh, caplog) == [BBAR.format(cells="2 hex8 cells")]
    assert file_formulations(mesh, caplog, ("all", None, "bbar")) == []
    assert file_formulations(mesh, caplog, ("left", [0], "bbar")) == [BBAR.format(cells="1 hex8 cells (of 2)")]
    assert file_formulations(mesh, caplog, ("all", None, "full")) == [BBAR.format(cells="2 hex8 cells")]
    named = mesh.with_sets(element_sets={"LEFT": np.array([0])})
    assert file_formulations(named, caplog, ("left", "LEFT", "bbar")) == [BBAR.format(cells="1 hex8 cells (of 2)")]
    assert file_formulations(mesh.with_degree(2), caplog) == []


def test_the_keyopt_split_the_blocks_and_choose_the_formulation(tmp_path, caplog):
    """Two element types of SOLID185, KEYOPT(2) = 0 and 1: two blocks, ``options`` the nonzero KEYOPT (read on the
    ET line or by KEYOPT); the one-point rule with hourglass control has no equivalent in dyna_jax, said whatever
    its integration here; KEYOPT(6) = 1 (mixed u-P) neither. COMBIN14 keeps its KEYOPT(2) in ``data``, not in
    ``options`` (its blocks stay whole, ``test_ansys_acceptance``)."""
    deck, _ = two_cubes(tmp_path, "ET,1,185", "ET,2,185", "KEYOPT,2,2,1", types=(1, 2))
    assert [(b.ids.tolist(), b.options) for b in deck.elements] == [([1], {}), ([2], {"KEYOPT(2)": 1})]
    none = ("Setup: 1 hex8 cells are Ansys SOLID185 elements of the file (KEYOPT(2)=1: uniform reduced integration, "
            "one point, with hourglass control), a formulation that dyna_jax does not have: they are integrated "
            "'{rule}' here, and their stiffness differs from that of the file")
    mesh = Mesh.from_deck(deck)
    assert file_formulations(mesh, caplog) == [BBAR.format(cells="1 hex8 cells"), none.format(rule="full")]
    assert file_formulations(mesh, caplog, ("all", None, "bbar")) == [none.format(rule="bbar")]

    deck, _ = two_cubes(tmp_path, "ET,1,185,,,,,,1", types=(1, 1))      # KEYOPT(6) = 1 on the ET line
    assert deck.elements[0].options == {"KEYOPT(6)": 1}
    (said,) = file_formulations(Mesh.from_deck(deck), caplog, ("all", None, "bbar"))
    assert ("(KEYOPT(2)=0, the default, and KEYOPT(6)=1: full integration with the mean dilatation, B-bar, in "
            "the mixed u-P formulation), a formulation that dyna_jax does not have") in said

    deck, _ = two_cubes(tmp_path, "ET,1,185", "ET,1,186,,1")    # a type declared twice: the first ET line
    assert [(b.source_type, b.options) for b in deck.elements] == [("SOLID185", {})]
    assert file_formulations(Mesh.from_deck(deck), caplog) == [BBAR.format(cells="2 hex8 cells")]


@pytest.mark.parametrize("source_type, cell_type, options, expected", [
    ("SOLID185", "hex8", {}, ("Ansys SOLID185", "KEYOPT(2)=0, the default: full integration with the mean "
                              "dilatation, B-bar", "bbar")),
    ("SOLID185", "hex8", {"KEYOPT(2)": 2}, ("Ansys SOLID185", "KEYOPT(2)=2: the enhanced strain formulation",
                                            None)),
    ("SOLID185", "hex8", {"KEYOPT(2)": 3}, ("Ansys SOLID185", "KEYOPT(2)=3: the simplified enhanced strain "
                                            "formulation", None)),
    ("SOLID186", "hex20", {}, ("Ansys SOLID186", "KEYOPT(2)=0, the default: uniform reduced integration, 2x2x2",
                               "reduced")),
    ("SOLID186", "hex20", {"KEYOPT(2)": 1}, ("Ansys SOLID186", "KEYOPT(2)=1: full integration, 3x3x3", "full")),
    ("C3D8", "hex8", {}, ("Abaqus C3D8", "selectively reduced integration, the dilatation by its mean over the "
                          "cell: B-bar", "bbar")),
    ("C3D8R", "hex8", {}, ("Abaqus C3D8R", "reduced integration, one point, with hourglass control", None)),
    ("C3D8I", "hex8", {}, ("Abaqus C3D8I", "incompatible modes", None)),
    ("C3D20", "hex20", {}, ("Abaqus C3D20", "full integration, 3x3x3", "full")),
    ("C3D20R", "hex20", {}, ("Abaqus C3D20R", "reduced integration, 2x2x2", "reduced")),
    ("C3D8H", "hex8", {}, ("Abaqus C3D8H", "the hybrid formulation, mixed u-P", None)),
    ("C3D8RH", "hex8", {}, ("Abaqus C3D8RH", "the hybrid formulation, mixed u-P, with reduced integration, one "
                            "point, and hourglass control", None)),
    ("C3D8IH", "hex8", {}, ("Abaqus C3D8IH", "the hybrid formulation, mixed u-P, with incompatible modes", None)),
    ("C3D20H", "hex20", {}, ("Abaqus C3D20H", "the hybrid formulation, mixed u-P, with full integration, 3x3x3",
                             None)),
    ("C3D20RH", "hex20", {}, ("Abaqus C3D20RH", "the hybrid formulation, mixed u-P, with reduced integration, "
                              "2x2x2", None)),
    ("CHEXA", "hex8", {}, ("Nastran CHEXA", "probably reduced shear integration with bubble functions, the default "
                           "of a PSOLID without IN and ISOP; the PSOLID is not read", None)),
    ("SOLID185", "tet4", {}, None),               # a degenerate SOLID185: another cell type, nothing said
    ("SOLID185", "hex8", {"KEYOPT(2)": 7}, None),  # an option value outside the table
    ("SOLID186", "hex8", {}, None),               # a SOLID186 without its midside nodes
    ("CHEXA", "hex20", {}, None),
    ("SOLID187", "tet10", {}, None),              # integrated as in dyna_jax: not in the table
    ("C3D10", "tet10", {}, None),
])
def test_the_table_of_the_formulations(source_type, cell_type, options, expected):
    """Each row of the table of ``exchange._formulations``: the words and the ``integration=`` that reproduces the
    formulation of the file (None: dyna_jax has none); a type, a cell type or an option outside the table says
    nothing."""
    assert formulation(source_type, cell_type, options) == expected


def test_the_abaqus_and_nastran_hexahedra_say_their_formulation(tmp_path, caplog):
    """A C3D8 (selectively reduced: B-bar) and a CHEXA (probably reduced shear with bubble functions: none in
    dyna_jax) give their INFO at the build."""
    inp = tmp_path / "c3d8.inp"
    inp.write_text(textwrap.dedent("""\
        *NODE
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 1., 1., 0.
        4, 0., 1., 0.
        5, 0., 0., 1.
        6, 1., 0., 1.
        7, 1., 1., 1.
        8, 0., 1., 1.
        *ELEMENT, TYPE=C3D8, ELSET=Block
        1, 1, 2, 3, 4, 5, 6, 7, 8
        """))
    (said,) = file_formulations(Mesh.from_deck(read_deck(inp, units="mm")), caplog)
    assert said.startswith("Setup: 1 hex8 cells are Abaqus C3D8 elements of the file (selectively reduced "
                           "integration") and said.endswith("integration='bbar') gives them the formulation of the "
                                                            "file")
    bdf = write_deck(tmp_path, "chexa.bdf", cube() + [free_card("CHEXA", 1, 7, *range(1, 9)),
                                                       free_card("PSOLID", 7, 3)])
    (said,) = file_formulations(Mesh.from_deck(read_deck(bdf, units="mm")), caplog, ("all", None, "bbar"))
    assert said.startswith("Setup: 1 hex8 cells are Nastran CHEXA elements of the file (probably reduced shear")
    assert "a formulation that dyna_jax does not have: they are integrated 'bbar' here" in said


# -------------------------------------------------------------------------------------------------- materials
def test_the_ansys_material_constants(tmp_path):
    """MP and MPDATA (blocked R5.0 and UNBL, as CDWRITE writes them, and unblocked) -> ``MAT_<m>``, labels and
    values as written, the last command of a label counting; a property at two temperatures (MPDATA at locations
    1 and 2) or with temperature coefficients (MP with C1) is left out and named in the reason of its command; a
    material without elements has no element set; MPTEMP says that the temperatures are not read."""
    deck, path = two_cubes(
        tmp_path, "ET,1,185",
        "MPTEMP,R5.0, 1, 1,  0.00000000    ,",
        "MPDATA,R5.0, 1,EX  ,       1, 1,  2.10000000E+11,",
        "MPTEMP,UNBL, 1, 1,  0.00000000    ,",
        "MPDATA,UNBL, 1,NUXY,       1, 1, 0.300000000    ,",
        "MPDATA,DENS,1,1,7850.0",
        "MP,EX,2,7.0E10", "MP,PRXY,2,0.33", "MP,PRXY,2,0.34", "MP,DENS,2,2700.0,0.5",
        "MPTEMP,R5.0, 2, 1, 20.0, 100.0,",
        "MPDATA,R5.0, 2,EY  ,       2, 1, 7.0E10, 6.9E10,",
        "MP,EX,5,1.0E9",
        materials=(1, 2))
    assert deck.materials == {
        "MAT_1": {"card": "MPDATA", "constants": {"EX": 2.1e11, "NUXY": 0.3, "DENS": 7850.0},
                  "element_sets": ["MAT_1"], "location": line_of(path, "MPDATA,R5.0, 1,EX")},
        "MAT_2": {"card": "MP", "constants": {"EX": 7.0e10, "PRXY": 0.34}, "element_sets": ["MAT_2"],
                  "location": line_of(path, "MP,EX,2")},
        "MAT_5": {"card": "MP", "constants": {"EX": 1.0e9}, "element_sets": [], "location": line_of(path, "MP,EX,5")},
    }
    assert card(deck, "MP").reason == (
        "5 MP: material constants, read into DeckData.materials as written (labels and conventions of Ansys), not "
        "declared: declare the materials with dyna_jax.model.Setup.material on the sets MAT_<n>; left out of "
        "DeckData.materials: DENS of MAT_2 (temperature coefficients)")
    assert card(deck, "MPDATA").reason.endswith("; left out of DeckData.materials: EY of MAT_2 (2 temperatures)")
    assert card(deck, "MPTEMP").count == 3 and "not read" in card(deck, "MPTEMP").reason
    assert deck.check() == []


@pytest.mark.parametrize("anisotropic", [True, False])
def test_the_element_coordinate_system_of_an_anisotropic_ansys_material_is_said(tmp_path, caplog, anisotropic):
    """The two cubes in the element coordinate system 11 (the ESYS field of their EBLOCK rows), of the material 1: an
    orthotropic one (MP EX, EY, EZ...) is said at WARNING level, its axes not read, with what to declare (task T03.4,
    exact message); an isotropic one (EX, PRXY) is not (its axes change nothing)."""
    constants = ["MP,EX,1,150e9", "MP,PRXY,1,0.3"] + (["MP,EY,1,10e9", "MP,EZ,1,12e9", "MP,GXY,1,5e9"]
                                                      if anisotropic else [])
    rows = ["EBLOCK,19,SOLID,         2,         2", "(19i10)"]
    for number, nodes in ((1, LEFT), (2, RIGHT)):
        values = [1, 1, 1, 0, 11, 0, 0, 0, len(nodes), 0, number, *nodes]
        rows.append("".join(f"{v:10d}" for v in values))
    rows.append("        -1")
    path = write_cdb(tmp_path, "turned.cdb", "ET,1,185", *constants, nblock(TWO_CUBES), rows)
    with caplog.at_level(logging.WARNING, logger="dyna_jax.exchange"):
        read_deck(path, units="m")
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if not anisotropic:
        assert warned == []
        return
    assert warned == ["Ansys turned.cdb: 2 elements of MAT_1 (e.g. [1, 2]) are in the element coordinate systems "
                      "ESYS [11], and the constants of the material are anisotropic (EY, EZ): these axes are not "
                      "read, a material declared from them is in the global axes of the mesh; declare its axes, "
                      "setup.frame(name, axes=...) (or shape='cylindrical'), then setup.assign(material, "
                      "cells='MAT_1', frame=name)"]


def test_the_ansys_material_commands_written_by_hand(tmp_path):
    """An empty STLOC is the last location filled + 1 (1 for the first MPDATA of a label: kept; twice: a table of
    two, left out); an empty material number is said; the location of a material is its first command, even when
    the property of that command is left out."""
    deck, path = two_cubes(
        tmp_path, "ET,1,185",
        "MPDATA,EX,3,,2.1e11",
        "MPDATA,PRXY,3,,0.3", "MPDATA,PRXY,3,,0.31",
        "MP,DENS,,7850",
        "MPDATA,EY,4,1,1e9,2e9", "MP,EX,4,3e9")
    assert deck.materials["MAT_3"]["constants"] == {"EX": 2.1e11}
    assert deck.materials["MAT_4"] == {"card": "MP", "constants": {"EX": 3e9}, "element_sets": [],
                                       "location": line_of(path, "MPDATA,EY,4")}
    assert sorted(deck.materials) == ["MAT_3", "MAT_4"]
    assert card(deck, "MPDATA").reason.endswith(
        "; left out of DeckData.materials: PRXY of MAT_3 (2 temperatures), EY of MAT_4 (2 temperatures)")
    assert card(deck, "MP").reason.endswith("; left out of DeckData.materials: DENS of MAT_? (no material number)")


def test_the_abaqus_material_options_and_their_sections(tmp_path):
    """Each ``*MATERIAL`` under its name: its options (keyword line without ``*``, parameters as written) and the
    numbers of their data lines (an engineering constants table over two lines); the element sets of the sections
    that name it, ``<instance>.<ELSET>`` for a section in a part (each instance); a material of no section has
    none."""
    inp = tmp_path / "two.inp"
    inp.write_text(textwrap.dedent("""\
        *PART, NAME=Beam
        *NODE
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 1., 1., 0.
        4, 0., 1., 0.
        5, 0., 0., 1.
        6, 1., 0., 1.
        7, 1., 1., 1.
        8, 0., 1., 1.
        *ELEMENT, TYPE=C3D8R, ELSET=Body
        1, 1, 2, 3, 4, 5, 6, 7, 8
        *SOLID SECTION, ELSET=Body, MATERIAL=Alu
        ,
        *END PART
        *ASSEMBLY, NAME=A
        *INSTANCE, NAME=Beam-1, PART=Beam
        *END INSTANCE
        *INSTANCE, NAME=Beam-2, PART=Beam
        0., 0., 5.
        *END INSTANCE
        *END ASSEMBLY
        *MATERIAL, NAME=Alu
        *ELASTIC, TYPE=ENGINEERING CONSTANTS
        70000., 60000., 50000., 0.3, 0.25, 0.2, 26000., 25000.
        24000.,
        *DENSITY
        2.7e-9,
        *EXPANSION, ZERO=20.
        2.3e-5,
        *MATERIAL, NAME=unused
        *ELASTIC
        1., 0.1
        """))
    deck = read_deck(inp, units="mm")
    assert deck.materials == {
        "Alu": {"card": "MATERIAL", "constants": {
            "ELASTIC, TYPE=ENGINEERING CONSTANTS": (7e4, 6e4, 5e4, 0.3, 0.25, 0.2, 2.6e4, 2.5e4, 2.4e4),
            "DENSITY": (2.7e-9,), "EXPANSION, ZERO=20.": (2.3e-5,)},
            "element_sets": ["Beam-1.Body", "Beam-2.Body"], "location": f"{inp.name}:23"},
        "unused": {"card": "MATERIAL", "constants": {"ELASTIC": (1.0, 0.1)}, "element_sets": [],
                   "location": f"{inp.name}:31"},
    }
    reasons = {u.card: u.reason for u in deck.unsupported}
    assert reasons["*MATERIAL"] == ("2 *MATERIAL: material: its constants are in DeckData.materials as written, not "
                                    "declared: declare it with dyna_jax.model.Setup.material on the element set of "
                                    "its section")
    assert deck.check() == []


def test_the_abaqus_sub_options_an_instance_mesh_and_materials_not_kept(tmp_path):
    """A sub-option unknown to the reader (``*RATE DEPENDENT`` under ``*PLASTIC``) keeps the material open: the
    ``*DENSITY`` after it is kept; a keyword of something else (``*INITIAL CONDITIONS``) closes it. A section in an
    instance that holds its own mesh names ``<instance>.<ELSET>``. A material option outside a ``*MATERIAL`` with
    ``NAME=`` is not kept, and its reason says so."""
    nodes = "\n".join(f"{i}, {x}., {y}., {z}." for i, (x, y, z) in TWO_CUBES.items() if i in LEFT)
    inp = tmp_path / "instance.inp"
    inp.write_text(textwrap.dedent("""\
        *ELASTIC
        1., 0.2
        *PART, NAME=Empty
        *END PART
        *ASSEMBLY, NAME=A
        *INSTANCE, NAME=Block-1, PART=Empty
        *NODE
        {nodes}
        *ELEMENT, TYPE=C3D8H, ELSET=E
        1, 1, 2, 3, 4, 5, 6, 7, 8
        *SOLID SECTION, ELSET=E, MATERIAL=Steel
        ,
        *END INSTANCE
        *END ASSEMBLY
        *MATERIAL, NAME=Steel
        *PLASTIC
        250., 0.
        *RATE DEPENDENT
        40., 5.
        *DENSITY
        7.85e-9,
        *INITIAL CONDITIONS, TYPE=TEMPERATURE
        Block-1.E, 20.
        *DENSITY
        1.,
        """).format(nodes=nodes))
    deck = read_deck(inp, units="mm")
    assert deck.materials == {"Steel": {"card": "MATERIAL", "constants": {"PLASTIC": (250.0, 0.0),
                                                                          "DENSITY": (7.85e-9,)},
                                        "element_sets": ["Block-1.E"], "location": f"{inp.name}:22"}}
    reasons = {u.card: u.reason for u in deck.unsupported}
    assert reasons["*ELASTIC"] == ("1 *ELASTIC: material: not kept (no *MATERIAL with NAME= open before it): "
                                   "declare it with dyna_jax.model.Setup.material")
    assert reasons["*DENSITY"].endswith("as written, not declared: declare it with dyna_jax.model.Setup.material on "
                                        "the element set of its section; 1 of them not kept (no *MATERIAL with "
                                        "NAME= open before them)")
    assert deck.check() == []


def test_the_nastran_mat1(tmp_path):
    """A MAT1 -> ``MAT_<mid>``, its fields as Nastran reads them (an empty G from E and NU), the ``PID_<pid>`` of
    the PSOLID that names it; a MAT1 of no property has none."""
    bdf = write_deck(tmp_path, "mat1.bdf", cube() + [
        free_card("CHEXA", 1, 7, *range(1, 9)), free_card("PSOLID", 7, 3),
        free_card("MAT1", 3, 2.1e5, None, 0.3, 7.85e-9, 1.2e-5), free_card("MAT1", 4, 7.0e4, 2.6e4, 0.33)])
    deck = read_deck(bdf, units="mm")
    steel, other = deck.materials["MAT_3"], deck.materials["MAT_4"]
    assert sorted(deck.materials) == ["MAT_3", "MAT_4"]
    assert steel["card"] == "MAT1" and steel["element_sets"] == ["PID_7"] and other["element_sets"] == []
    assert steel["location"] == line_of(bdf, "MAT1,3")
    assert {k: steel["constants"][k] for k in ("E", "NU", "RHO", "A")} == {"E": 2.1e5, "NU": 0.3, "RHO": 7.85e-9,
                                                                          "A": 1.2e-5}
    assert steel["constants"]["G"] == pytest.approx(2.1e5 / 2.6, rel=1e-15)
    assert (other["constants"]["E"], other["constants"]["G"], other["constants"]["NU"]) == (7.0e4, 2.6e4, 0.33)
    assert "DeckData.materials as Nastran reads them" in card(deck, "MAT1").reason
    assert deck.check() == []


def test_the_form_of_the_materials_and_options_is_checked():
    """``DeckData`` refuses a material without its four keys or with a constant that is not a number (nor a tuple
    of numbers and words); ``check`` names an element set that the deck does not have; ``ElementBlock`` refuses
    options that are not integers."""
    nodes = dict(node_ids=np.arange(1, 9), coords=np.asarray(list(TWO_CUBES.values())[:8], dtype=float))
    elements = [ElementBlock("hex8", np.array([1]), np.array([LEFT]))]
    good = {"card": "MP", "constants": {"EX": 1.0, "ELASTIC": (1.0, "x")}, "element_sets": [], "location": "f:1"}
    DeckData(**nodes, elements=elements, materials={"MAT_1": good})
    with pytest.raises(ValueError, match="expected a dict with the keys"):
        DeckData(**nodes, elements=elements, materials={"MAT_1": {"card": "MP"}})
    with pytest.raises(TypeError, match=r"materials\['MAT_1'\]\['constants'\]\['EX'\]: expected a number"):
        DeckData(**nodes, elements=elements, materials={"MAT_1": {**good, "constants": {"EX": [1.0]}}})
    deck = DeckData(**nodes, elements=elements, materials={"MAT_1": {**good, "element_sets": ["NONE"]}})
    assert deck.check() == ["material 'MAT_1': unknown element sets ['NONE']"]
    with pytest.raises(TypeError):
        ElementBlock("hex8", np.array([1]), np.array([LEFT]), options={"KEYOPT(2)": 1.5})


# ------------------------------------------------------------------------------------------------ the reasons
def test_the_reasons_name_dyna_jax(tmp_path):
    """The commands not taken say to declare them with ``dyna_jax.model.Setup`` on the named sets."""
    deck, _ = two_cubes(tmp_path, "ET,1,185", "D,1,UX,0.0", "D,2,UX,0.0")
    assert card(deck, "D").reason == ("2 D: not read (model setup, D-018); declare it with dyna_jax.model.Setup on "
                                      "the named sets")
    assert not any("hytwin" in u.reason for u in deck.unsupported)


# --------------------------------------------------------------------------------------------- the pin-disc
@pytest.mark.slow
def test_the_pin_disc_materials_are_those_of_notebook_13(caplog):
    """The pin-disc deck of the author's thesis (``HYTWIN_PINDISC``: ``ansys/model.cdb``): its four materials carry the
    sets of its four parts and equal the values that notebook 13 declares: the disc, the blade and the mass
    isotropic (EX, NUXY, DENS), the pad orthotropic after the conversion of its minor Poisson ratios, nu_ij = NUij
    E_i / E_j (Ansys NUXY = -eps_x / eps_y under sigma_y), its shear moduli to the 1e-9 of their rounding in the
    deck (G = E / 2.3 in the notebook). Its 97,872 SOLID185 under the default KEYOPT give the INFO without
    ``integration="bbar"``, none with it. Measured: read in 3.1 s, each build 7 s (one socket, load 3)."""
    root = os.environ.get("HYTWIN_PINDISC")
    path = Path(root or "") / "ansys" / "model.cdb"
    if not root or not path.is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    deck = read_deck(path, units="m")
    materials = {name: m["constants"] for name, m in deck.materials.items() if m["element_sets"]}
    parts = {"MAT_1": "DISC", "MAT_2": "LAME", "MAT_3": "PATIN", "MAT_4": "MASS"}
    assert sorted(materials) == sorted(parts)
    for name, part in parts.items():
        assert deck.materials[name]["element_sets"] == [name]
        assert np.array_equal(np.sort(deck.element_sets[name]), np.sort(deck.element_sets[part])), part

    # notebook 13, section 3 (examples/13_pin_disc_squeal.ipynb)
    isotropic = {"MAT_1": dict(E=130e9, nu=0.21, rho=7110.0), "MAT_2": dict(E=77e9, nu=0.32, rho=2760.0),
                 "MAT_4": dict(E=210e9, nu=0.30, rho=7850.0)}
    for name, values in isotropic.items():
        c = materials[name]
        assert dict(E=c["EX"], nu=c["NUXY"], rho=c["DENS"]) == values, name
    e_pad, p = {"x": 2.0e9, "y": 1.7e9, "z": 2.0e9}, 0.15
    notebook = dict(Ex=e_pad["x"], Ey=e_pad["y"], Ez=e_pad["z"], nu_xy=p * e_pad["x"] / e_pad["y"],
                    nu_yz=p * e_pad["y"] / e_pad["z"], nu_xz=p * e_pad["x"] / e_pad["z"], G_xy=2.0e9 / 2.3,
                    G_yz=1.7e9 / 2.3, G_xz=2.0e9 / 2.3, rho=2400.0)
    c = materials["MAT_3"]
    converted = dict(Ex=c["EX"], Ey=c["EY"], Ez=c["EZ"], nu_xy=c["NUXY"] * c["EX"] / c["EY"],
                     nu_yz=c["NUYZ"] * c["EY"] / c["EZ"], nu_xz=c["NUXZ"] * c["EX"] / c["EZ"], G_xy=c["GXY"],
                     G_yz=c["GYZ"], G_xz=c["GXZ"], rho=c["DENS"])
    for key, value in notebook.items():
        tolerance = 1e-9 if key.startswith("G") else 1e-15
        assert converted[key] == pytest.approx(value, rel=tolerance, abs=0.0), key

    mesh = Mesh.from_deck(deck)
    assert file_formulations(mesh, caplog) == [BBAR.format(cells="97872 hex8 cells")]
    assert file_formulations(mesh, caplog, ("all", None, "bbar")) == []
