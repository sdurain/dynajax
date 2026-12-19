"""Abaqus ``.inp`` mesh reader -> ``DeckData``: nodes, elements, named sets (WP35, D-018).

dyna_jax reads the **mesh** of an Abaqus model and its **named sets** (node, element and face
sets, parts, instances, assembly) and stores them in ``dyna_jax.exchange.deck.DeckData``
(contract, schema 3: read ``dyna_jax/exchange/deck.py`` first). By default the model setup
(materials, sections, spring and mass values, couplings, rigid bodies, contacts, boundary
conditions, loads, steps, amplitudes) **is not taken**: it is declared with
``dyna_jax.model.Setup``, on the named sets. With ``setup=True`` (``read_deck(...,
setup=True)``, task T12.3) the reader also translates it into ``DeckData.setup`` (schema
``dyna_jax-deck-setup/1``) that ``dyna_jax.model.Setup.from_deck`` declares: the private module
``dyna_jax/exchange/_abaqus_setup.py`` says what it reads (materials, solid sections, supports,
concentrated, distributed and surface loads, gravity, initial velocities, equations, contact
pairs, amplitudes, static, frequency and dynamic steps), the decisions
``docs/decisions/2026-12-04-deck-setup.md`` (the form, shared by the readers) and
``docs/decisions/2026-12-04-abaqus-setup-reader.md`` (the conventions of this format, its
limits) why. Every keyword not taken is reported in ``DeckData.unsupported`` (one
``UnsupportedCard`` per keyword and per file): nothing is dropped silently (X5); with
``setup=True`` the keywords that the setup takes leave it, and the others stay with what
dyna_jax does of them and the task that would read them. The options of each ``*MATERIAL``
(:data:`MATERIAL_OPTIONS`) are kept as data in ``DeckData.materials``, with the ``ELSET`` of the
sections that name it (decision ``2026-12-02-deck-hints.md``); without ``setup=True`` they are
reported too, as read but not declared.

This module neither assembles nor solves anything: it reads a text file. Nothing is
differentiable; the returned arrays are ``int64`` ids and ``float64`` coordinates without
gradient. The file read is never modified.

Functions (to be written in this order)
---------------------------------------
* :func:`parse_keyword_line`: one ``*KEYWORD, param=value, flag`` line;
* :func:`read_keywords`: the file as :class:`Keyword` blocks (comments, ``*INCLUDE``);
* :func:`place_nodes`: placement of an instance (translation, then rotation);
* :func:`merge_units`, :func:`element_options`, :func:`unknown_element_message`: text
  shared by the five mesh readers (D-018 points 3 and 5), written once in
  ``dyna_jax/exchange/_options.py`` (private, pooled at the integration of WP35, WP36 and
  WP139) and made public here under the same names;
* :func:`read_abaqus_inp`: the reader, registered in the registry (``reader``
  ``"abaqus_inp"``, ``accepts={"deck"}``, extension ``.inp``).

References: Abaqus Keywords Reference (no DOI); Abaqus Analysis User's Guide, "Input syntax
rules", "Beam element library" (Dassault Systemes, online documentation, no DOI); D-018
(``docs/hytwin/decisions.md``). The rotation of the instances goes through
``scipy.spatial.transform.Rotation.from_rotvec`` (Rodrigues' formula).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from dataclasses import dataclass, field as _field
from pathlib import Path


from dyna_jax.exchange._write import digests, text_lines
from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData, ElementBlock, UnsupportedCard
from dyna_jax.exchange._options import element_options, merge_units, unknown_element_message
from dyna_jax.exchange import _abaqus_setup

__all__ = ["AbaqusInpError", "Keyword", "FORMAT", "FORMAT_NAME", "ABAQUS_ELEMENTS",
           "ABAQUS_PERMUTATIONS", "PLANAR_HYPOTHESES", "ELEMENT_NOTES", "FACE_LABELS",
           "EDGE_LABELS", "READ_KEYWORDS", "FATAL_KEYWORDS", "MATERIAL_OPTIONS", "UNSUPPORTED_REASONS",
           "DEFAULT_REASON", "parse_keyword_line", "read_keywords", "place_nodes", "unplace_nodes", "merge_units",
           "element_options", "unknown_element_message", "read_abaqus_inp"]

# The tables below are given: do not change them (the tests read them).
# The arrays are built by np.asarray(..., dtype=...).

#: Value of ``DeckData.source["format"]`` (convention of ``dyna_jax.exchange.deck``).
FORMAT = "abaqus-inp"
#: Format name in the shared messages (:func:`merge_units`, :func:`unknown_element_message`).
FORMAT_NAME = "Abaqus"

#: Abaqus element type (upper case) -> neutral type of ``dyna_jax.exchange.deck.ELEMENT_TYPES``.
#: The node order of Abaqus is that of the contract (meshio, VTK, the wedge included):
#: it is kept as is, except for the types of :data:`ABAQUS_PERMUTATIONS`. A type absent from
#: this table (and from ``element_map``) is unknown (:func:`unknown_element_message`).
#: A joint to the ground (``SPRING1`` -> ``spring1``, ``DASHPOT1`` -> ``damper1``) is a block
#: read as is; the ground ``Part`` is set by the product tree (WP83), not by the reader.
#: The planar continuum elements (2D solids: plane strain ``CPE``, plane stress ``CPS``,
#: axisymmetric ``CAX``) with 3, 4, 6 and 8 nodes are the planar cells ``tri3``, ``quad4``,
#: ``tri6``, ``quad8``, in the node order of Abaqus (counter-clockwise corners, then the middle
#: nodes from that of edge 1-2); their hypothesis is not read (:data:`PLANAR_HYPOTHESES`).
ABAQUS_ELEMENTS = {
    "C3D4": "tet4", "C3D4H": "tet4",
    "C3D10": "tet10", "C3D10H": "tet10", "C3D10M": "tet10", "C3D10MH": "tet10",
    "C3D10HS": "tet10", "C3D10I": "tet10",
    "C3D8": "hex8", "C3D8R": "hex8", "C3D8I": "hex8", "C3D8H": "hex8", "C3D8RH": "hex8",
    "C3D8IH": "hex8",
    "C3D20": "hex20", "C3D20R": "hex20", "C3D20H": "hex20", "C3D20RH": "hex20",
    "C3D6": "wedge6", "C3D6H": "wedge6", "C3D15": "wedge15", "C3D15H": "wedge15",
    "C3D5": "pyramid5", "C3D5H": "pyramid5",
    "S3": "tri3", "S3R": "tri3", "S3RS": "tri3", "STRI3": "tri3", "STRI65": "tri6",
    "S4": "quad4", "S4R": "quad4", "S4R5": "quad4", "S4RS": "quad4",
    "S8R": "quad8", "S8R5": "quad8",
    "R3D3": "tri3", "R3D4": "quad4",
    "B31": "beam2", "B31H": "beam2", "B33": "beam2", "B32": "beam3", "B32H": "beam3",
    "T3D2": "bar2", "T3D2H": "bar2",
    "SPRING1": "spring1", "SPRING2": "spring", "SPRINGA": "spring",
    "DASHPOT1": "damper1", "DASHPOT2": "damper", "DASHPOTA": "damper",
    "MASS": "mass",
    "CPE3": "tri3", "CPE3H": "tri3",
    "CPE4": "quad4", "CPE4H": "quad4", "CPE4I": "quad4", "CPE4IH": "quad4", "CPE4R": "quad4",
    "CPE4RH": "quad4",
    "CPE6": "tri6", "CPE6H": "tri6", "CPE6M": "tri6", "CPE6MH": "tri6",
    "CPE8": "quad8", "CPE8H": "quad8", "CPE8R": "quad8", "CPE8RH": "quad8",
    "CPS3": "tri3", "CPS4": "quad4", "CPS4I": "quad4", "CPS4R": "quad4",
    "CPS6": "tri6", "CPS6M": "tri6", "CPS8": "quad8", "CPS8R": "quad8",
    "CAX3": "tri3", "CAX3H": "tri3",
    "CAX4": "quad4", "CAX4H": "quad4", "CAX4I": "quad4", "CAX4IH": "quad4", "CAX4R": "quad4",
    "CAX4RH": "quad4",
    "CAX6": "tri6", "CAX6H": "tri6", "CAX6M": "tri6", "CAX6MH": "tri6",
    "CAX8": "quad8", "CAX8H": "quad8", "CAX8R": "quad8", "CAX8RH": "quad8",
}

#: Abaqus type -> permutation ``p`` of the nodes: ``neutral[i] = file[p[i]]`` (0-based
#: indices). Quadratic beam: Abaqus numbers end, middle, end (node 2 in the middle; Abaqus
#: Analysis User's Guide, "Beam element library", numbering figure, no DOI); ``beam3`` of
#: ``dyna_jax.exchange.deck`` follows VTK (ends, then middle). To be confirmed on a real export.
ABAQUS_PERMUTATIONS = {"B32": (0, 2, 1), "B32H": (0, 2, 1)}

_FORMULATION = ("topology read, the formulation of dyna_jax used (its integration is declared with "
                "dyna_jax.model.Setup.elements; Setup.build says that of the file for the hexahedra)")
_RIGID = ("rigid surface, no stiffness: dyna_jax.model.Setup has no meshed rigid body (Setup.rigid "
          "declares a rigid plane, sphere or cylinder, the master of a contact)")
#: Abaqus type -> text to report (D-018 point 1): formulation variants (brought back to their
#: geometric type, only the topology is read), rigid surfaces, and every planar continuum type
#: (the hypothesis to declare in code, :data:`PLANAR_HYPOTHESES`). A type of
#: :data:`ABAQUS_ELEMENTS` absent from here is not reported.
ELEMENT_NOTES = {t: _FORMULATION for t in (
    "C3D4H", "C3D10H", "C3D10M", "C3D10MH", "C3D10HS", "C3D10I", "C3D8R", "C3D8I", "C3D8H",
    "C3D8RH", "C3D8IH", "C3D20R", "C3D20H", "C3D20RH", "C3D6H", "C3D15H", "C3D5H", "S3R",
    "S3RS", "STRI3", "STRI65", "S4R", "S4R5", "S4RS", "S8R", "S8R5", "B31H", "B33", "B32H",
    "T3D2H")}
ELEMENT_NOTES.update({"R3D3": _RIGID, "R3D4": _RIGID})

#: Planar continuum type of :data:`ABAQUS_ELEMENTS` -> the hypothesis its card implies, among
#: ``dyna_jax.elements.solid.HYPOTHESES`` (``CPE``: plane strain, ``CPS``: plane stress,
#: ``CAX``: axisymmetric, x = r, y = z). The reader does not apply it (D-018: the mesh only, and
#: the neutral cell says nothing of the mechanics): it is declared in code,
#: ``Setup.elements(..., formulation=...)``, and :data:`ELEMENT_NOTES` reports it.
_FAMILIES = {"CPE": "plane_strain", "CPS": "plane_stress", "CAX": "axisymmetric"}
PLANAR_HYPOTHESES = {t: _FAMILIES[t[:3]] for t in ABAQUS_ELEMENTS if t[:3] in _FAMILIES}
_THICKNESS = " in Setup.elements, and thickness= that of its *SOLID SECTION (1 by default)"
_HYPOTHESIS_NOTES = {
    "plane_strain": 'plane strain: declare formulation="plane_strain"' + _THICKNESS,
    "plane_stress": 'plane stress: declare formulation="plane_stress"' + _THICKNESS,
    "axisymmetric": ('axisymmetric (x = r, y = z, 360 degrees): declare formulation="axisymmetric" '
                     "in Setup.elements"),
}
# a planar type is always reported (its hypothesis is not read); a variant (letters after the
# node count: R, H, I, M) is also a formulation brought back to its geometric type
ELEMENT_NOTES.update({t: _HYPOTHESIS_NOTES[h] if t[3:].isdigit()
                      else f"{_FORMULATION}; {_HYPOTHESIS_NOTES[h]}"
                      for t, h in PLANAR_HYPOTHESES.items()})
# the reduced rule of the hex20 and the quad8 continuum types (R after the node count: C3D20R,
# CPE8R, CPS8R, CAX8R and their H variants) is not read either: it is declared in code, by the
# integration of their elements
_REDUCED_NOTE = 'reduced integration: declare integration="reduced" in Setup.elements'
ELEMENT_NOTES.update({t: f"{ELEMENT_NOTES[t]}; {_REDUCED_NOTE}" for t, cell in ABAQUS_ELEMENTS.items()
                      if cell in ("hex20", "quad8") and (t.startswith("C3D") or t in PLANAR_HYPOTHESES)
                      and t.endswith(("R", "RH"))})

_TET = {"S1": 3, "S2": 0, "S3": 1, "S4": 2}
_HEX = {"S1": 4, "S2": 5, "S3": 2, "S4": 1, "S5": 3, "S6": 0}
_PENTA = {"S1": 0, "S2": 1, "S3": 2, "S4": 3, "S5": 4}
_SHELL = {"SPOS": -1, "SNEG": -2}
#: Abaqus face label -> face index of the contract (``dyna_jax.exchange.deck.FACES[type]``), per
#: neutral type. Established from the nodes of each face: S1 of a tetrahedron (Abaqus nodes
#: 1-2-3) is ``FACES["tet4"][3] = (0, 2, 1)``; S3 of a hexahedron (1-5-6-2) is
#: ``FACES["hex8"][2] = (0, 1, 5, 4)``. Shell or rigid surface: SPOS -> -1 (positive face),
#: SNEG -> -2 (negative face), convention of ``DeckData``.
FACE_LABELS = {"tet4": _TET, "tet10": _TET, "hex8": _HEX, "hex20": _HEX, "wedge6": _PENTA,
               "wedge15": _PENTA, "pyramid5": _PENTA, "tri3": _SHELL, "tri6": _SHELL,
               "quad4": _SHELL, "quad8": _SHELL}

_TRI_EDGES = {"S1": 0, "S2": 1, "S3": 2}
_QUAD_EDGES = {"S1": 0, "S2": 1, "S3": 2, "S4": 3}
#: Abaqus face label of a planar continuum element (type of :data:`PLANAR_HYPOTHESES`) -> edge
#: index of the contract (``FACES[type]``), per neutral type. Abaqus face k is the edge from
#: corner k to the next one (the last back to corner 1: "Two-dimensional solid element library",
#: element faces), which is ``FACES[type][k - 1]``: S3 of a quadrilateral (corners 3-4) is
#: ``FACES["quad4"][2] = (2, 3)``. These labels replace those of :data:`FACE_LABELS` for the
#: types of the planar families (``CPE``, ``CPS``, ``CAX``: Abaqus names its 2D solids so), a
#: type read through ``element_map`` included (``CPE4T``): S1 stays impossible on a shell, SPOS
#: on a planar element.
EDGE_LABELS = {"tri3": _TRI_EDGES, "tri6": _TRI_EDGES, "quad4": _QUAD_EDGES, "quad8": _QUAD_EDGES}

#: Keywords read (normalized name) -> parameters read. Any other parameter of a keyword read
#: is reported (card ``"*NSET, UNSORTED"``, see :func:`read_abaqus_inp`, section 9).
#: ``INCLUDE`` is read by :func:`read_keywords`.
READ_KEYWORDS = {
    "PART": frozenset({"NAME"}), "END PART": frozenset(),
    "ASSEMBLY": frozenset({"NAME"}), "END ASSEMBLY": frozenset(),
    "INSTANCE": frozenset({"NAME", "PART"}), "END INSTANCE": frozenset(),
    "NODE": frozenset({"NSET", "SYSTEM"}),
    "ELEMENT": frozenset({"TYPE", "ELSET"}),
    "NSET": frozenset({"NSET", "INSTANCE", "GENERATE", "INTERNAL"}),
    "ELSET": frozenset({"ELSET", "INSTANCE", "GENERATE", "INTERNAL"}),
    "SURFACE": frozenset({"NAME", "TYPE", "INTERNAL"}),
    "TRANSFORM": frozenset({"NSET", "TYPE"}),
}

#: Keywords that would change the mesh if they were ignored (generation of nodes or
#: elements, definition coordinate system, parameters): ``AbaqusInpError`` as soon as they
#: appear.
FATAL_KEYWORDS = frozenset({"PARAMETER", "SYSTEM", "NGEN", "NFILL", "NCOPY", "NMAP", "ELGEN",
                            "ELCOPY"})

#: Default reason of a card not read (what to know, and what to declare with dyna_jax.model.Setup).
DEFAULT_REASON = ("card not read (D-018: dyna_jax reads only the mesh and its named sets); "
                  "declare it with dyna_jax.model.Setup if it matters")
_MAT = ("material: its constants are in DeckData.materials as written, not declared: declare it "
        "with dyna_jax.model.Setup.material on the element set of its section")
_SECTION = ("section and material: declare them with dyna_jax.model.Setup (material, elements) on "
            "their element set")
_CONTACT = "contact: declare it with dyna_jax.model.Setup.contact on the surfaces read"
_JOINT = "joint: not read (dyna_jax.model.Setup has no joint declaration)"
_ANALYSIS = "analysis (step, procedure, amplitude): not read; run it with dyna_jax.analysis"
_OUTPUT = "output request or solver option: nothing to declare"
#: The options of a ``*MATERIAL``: the keywords that follow it and belong to it. Their data lines go
#: to ``DeckData.materials``. A keyword that the reader knows otherwise (read, fatal, or with a reason
#: in ``UNSUPPORTED_REASONS``), a ``*... BEHAVIOR`` or one of ``_CLOSE_MATERIAL`` closes the material;
#: an unknown keyword, such as a sub-option (``*RATE DEPENDENT`` under ``*PLASTIC``), keeps it open.
MATERIAL_OPTIONS = frozenset({
    "ELASTIC", "DENSITY", "DAMPING", "EXPANSION", "PLASTIC", "CONDUCTIVITY", "SPECIFIC HEAT",
    "HYPERELASTIC", "HYPERFOAM", "VISCOELASTIC", "VISCOUS", "CREEP", "DEPVAR", "USER MATERIAL",
    "DAMAGE INITIATION", "DAMAGE EVOLUTION", "DAMAGE STABILIZATION", "LATENT HEAT",
    "POROUS ELASTIC", "MULLINS EFFECT"})
#: Keywords without a reason here that are no part of a material and close it.
_CLOSE_MATERIAL = frozenset({"INITIAL CONDITIONS", "PHYSICAL CONSTANTS", "DISTRIBUTION",
                             "PREDEFINED FIELD"})
#: The reason of a material card that no open ``*MATERIAL`` with ``NAME=`` takes.
_MAT_NOT_KEPT = ("material: not kept (no *MATERIAL with NAME= open before it): declare it with "
                 "dyna_jax.model.Setup.material")
#: Keyword not read (normalized name) -> reason. A keyword absent from here takes
#: :data:`DEFAULT_REASON`.
UNSUPPORTED_REASONS = {
    "MATERIAL": _MAT, **{option: _MAT for option in sorted(MATERIAL_OPTIONS)},
    "SOLID SECTION": _SECTION, "SHELL SECTION": _SECTION, "BEAM SECTION": _SECTION,
    "MEMBRANE SECTION": _SECTION, "SHELL GENERAL SECTION": _SECTION,
    "BEAM GENERAL SECTION": _SECTION,
    "SPRING": "spring values: not read (dyna_jax.model.Setup has no spring element)",
    "DASHPOT": "dashpot values: not read (dyna_jax.model.Setup has no dashpot element)",
    "MASS": "mass values: not read (dyna_jax.model.Setup has no point mass)",
    "ROTARY INERTIA": "inertias: not read (dyna_jax.model.Setup has no point mass)",
    "RIGID BODY": "rigid body: not read (dyna_jax.model.Setup has no rigid body of a part)",
    "COUPLING": _JOINT, "KINEMATIC": _JOINT, "DISTRIBUTING": _JOINT, "TIE": _JOINT,
    "MPC": _JOINT, "EQUATION": _JOINT, "KINEMATIC COUPLING": _JOINT,
    "CONTACT PAIR": _CONTACT, "CONTACT": _CONTACT, "SURFACE INTERACTION": _CONTACT,
    "FRICTION": _CONTACT, "SURFACE BEHAVIOR": _CONTACT, "SURFACE SMOOTHING": _CONTACT,
    "CONTACT INCLUSIONS": _CONTACT, "CONTACT PROPERTY ASSIGNMENT": _CONTACT,
    "BOUNDARY": ("boundary conditions: declare them with dyna_jax.model.Setup.displacement on the "
                 "sets read"),
    "CLOAD": "load: declare it with dyna_jax.model.Setup.force",
    "DLOAD": "load: declare it with dyna_jax.model.Setup (pressure, gravity)",
    "DSLOAD": "load: declare it with dyna_jax.model.Setup.pressure",
    "STEP": _ANALYSIS, "END STEP": _ANALYSIS, "STATIC": _ANALYSIS, "FREQUENCY": _ANALYSIS,
    "DYNAMIC": _ANALYSIS, "MODAL DYNAMIC": _ANALYSIS, "STEADY STATE DYNAMICS": _ANALYSIS,
    "AMPLITUDE": _ANALYSIS,
    "HEADING": _OUTPUT, "PREPRINT": _OUTPUT, "RESTART": _OUTPUT, "OUTPUT": _OUTPUT,
    "NODE OUTPUT": _OUTPUT, "ELEMENT OUTPUT": _OUTPUT, "CONTACT OUTPUT": _OUTPUT,
    "ENERGY OUTPUT": _OUTPUT, "NODE PRINT": _OUTPUT, "EL PRINT": _OUTPUT,
    "NODE FILE": _OUTPUT, "EL FILE": _OUTPUT, "MONITOR": _OUTPUT,
    "ORIENTATION": ("coordinate system not read (the frames of a deck: T12.2 to T12.4); the axes of a "
                    "material are declared by dyna_jax.model.Setup.frame and Setup.assign(material, cells, "
                    "frame=)"),
    "TRANSFORM": ("cylindrical or spherical coordinate system of the DOFs of a node set (TYPE=C, TYPE=S): "
                  "not read (DeckData.frames has the rectangular ones); declare setup.frame(name, "
                  "shape=\"cylindrical\", origin=a, axis=b - a) on this set, a and b the two points of "
                  "its line, or axes= with one set of axes per node for a spherical one"),
}


class AbaqusInpError(ValueError):
    """Abaqus deck that is unreadable, inconsistent, or that the reader refuses (R5).

    ``ValueError``: ``except ValueError`` catches it. The message names the ``file:line`` of
    the keyword at fault when there is one (``"deck.inp:42: ..."``) and says what to fix.
    """


@dataclass(frozen=True)
class Keyword:
    """A keyword and its data lines, as read by :func:`read_keywords`.

    Attributes
    ----------
    name : str
        Normalized name: without ``*``, whitespace reduced to a single space, upper case
        (``"*Rigid  body"`` -> ``"RIGID BODY"``).
    params : dict
        ``{PARAMETER NAME: value}`` (see :func:`parse_keyword_line`).
    data : list of list of str
        One list per data line, in file order: the fields separated by commas, without
        surrounding whitespace, without enclosing quotes, the **trailing** empty fields
        removed (``"1, 2,"`` -> ``["1", "2"]``; ``","`` -> ``[]``), the internal empty
        fields kept (``", S_Bolt"`` -> ``["", "S_Bolt"]``).
    location : str
        ``"<file name>:<line number of the keyword>"`` (1-based numbering, name only,
        without directory: ``"deck.inp:12"``).
    file : str
        The path of the file of the keyword, as ``DeckData.source`` writes it (``"path"`` for
        the main file, an entry of ``"files"`` for an included one); not compared.
    lines : list of (str, int)
        The file and the line (1-based) of each data line, in the order of ``data``: the places
        of the values of the setup (``read_deck(..., setup=True)``); not compared.
    raw : str
        The physical line of the keyword, as written (the first one when it is continued); not compared.
    """

    name: str
    params: dict
    data: list
    location: str
    file: str = _field(default="", compare=False)
    lines: list = _field(default_factory=list, compare=False)
    raw: str = _field(default="", compare=False)


def _normalized_name(text: str) -> str:
    """Keyword or parameter name: whitespace reduced to one space, upper case."""
    return " ".join(text.split()).upper()


def _split_fields(fields: str, keep_quotes: bool = False) -> list:
    """Fields separated by commas, except between double quotes (removed, or kept with ``keep_quotes``: the text of
    a line to write again)."""
    out, current, quoted = [], [], False
    for char in fields:
        if char == '"':
            quoted = not quoted
            if keep_quotes:
                current.append(char)
        elif char == "," and not quoted:
            out.append("".join(current))
            current = []
        else:
            current.append(char)
    out.append("".join(current))
    return out


def _data_fields(line: str) -> list:
    """Fields of a data line: without edge whitespace, trailing empty fields removed."""
    fields = [value.strip() for value in _split_fields(line)]
    while fields and not fields[-1]:
        fields.pop()
    return fields


def _integer(text, location: str, what: str) -> int:
    """Integer of a field read, or ``AbaqusInpError`` that names the field and the line."""
    try:
        return int(text)
    except (TypeError, ValueError):
        raise AbaqusInpError(f"{location}: {what} {text!r} is not an integer") from None


def _float(text, location: str, what: str) -> float:
    """Float of a field read, or ``AbaqusInpError`` that names the field and the line."""
    try:
        return float(text)
    except (TypeError, ValueError):
        raise AbaqusInpError(f"{location}: {what} {text!r} is not a number") from None


def _integer_or_none(text):
    """``int(text)``, or None when the token is not an integer (it is a name)."""
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- syntax
def parse_keyword_line(line: str) -> tuple:
    """Split an Abaqus keyword line.

    Rules (Abaqus, "Input syntax rules")
    ------------------------------------
    * the line (edge whitespace removed) starts with ``*`` and not with ``**`` (comment);
    * the fields are separated by commas, except between double quotes;
    * first field: the keyword, normalized (``*`` removed, whitespace reduced to one space,
      upper case);
    * following fields: ``key=value`` -> key normalized like the keyword (``"ref node"`` ->
      ``"REF NODE"``), value without edge whitespace or enclosing quotes, case kept
      (it is a name); ``flag`` without ``=`` -> ``True``; an empty field is skipped.

    Example: ``"*Nset, nset=Bottom, internal, instance=Specimen-1"`` ->
    ``("NSET", {"NSET": "Bottom", "INTERNAL": True, "INSTANCE": "Specimen-1"})``.

    Parameters
    ----------
    line : str

    Returns
    -------
    (str, dict)

    Raises
    ------
    AbaqusInpError
        Line that is not a keyword line, empty keyword, parameter without a name or repeated.
    """
    text = line.strip()
    if not text.startswith("*") or text.startswith("**"):
        raise AbaqusInpError(f"{line!r}: keyword line expected (it starts with '*'; "
                             "'**' is a comment)")
    fields = _split_fields(text)
    name = _normalized_name(fields[0].lstrip("*"))
    if not name:
        raise AbaqusInpError(f"{line!r}: empty keyword (a name is expected after '*')")
    params = {}
    for field in fields[1:]:
        field = field.strip()
        if not field:
            continue
        key, separator, value = field.partition("=")
        if separator:
            key = _normalized_name(key)
            if not key:
                raise AbaqusInpError(f"{line!r}: parameter without a name (before '=')")
            value = value.strip()
        else:
            key, value = _normalized_name(field), True
        if key in params:
            raise AbaqusInpError(f"{line!r}: parameter {key!r} repeated")
        params[key] = value
    return name, params


def read_keywords(path, *, encoding: str = "latin-1", files=None, includes=None) -> list:
    """Read an ``.inp`` file into a list of :class:`Keyword`, ``*INCLUDE`` included.

    Rules, line by line (1-based numbering)
    ---------------------------------------
    1. Edge whitespace removed; empty line or line starting with ``**``: skipped.
    2. Line starting with ``*``: keyword line. If it ends with a comma, it continues on the
       next line (not empty, not a comment), joined as is, as many times as needed. Then
       :func:`parse_keyword_line`.
    3. ``*INCLUDE, INPUT=path``: the included file is read at this place, line by line,
       with the same rules; a relative ``path`` is relative to the directory of the
       including file. The data lines at the start of the included file continue the
       current keyword (common use: ``*NODE`` then ``*INCLUDE`` of a node file). The
       ``INCLUDE`` keyword itself does not appear in the result.
    4. Other line: data line of the last keyword (see ``Keyword.data``).

    Parameters
    ----------
    path : str or Path
    encoding : str
        ``"latin-1"`` by default: it decodes any byte (a comment with accents does not make
        the reading fail).
    files : list or None
        If it is a list, the ``str`` of the path of each **included** file is appended to it,
        in reading order (``str(Path(directory of the parent) / path)``); the main file is
        not in it.
    includes : list or None
        If it is a list, ``(file that includes, INPUT= as written, file included)`` of each ``*INCLUDE`` is appended
        to it (what ``write_deck`` needs to know where a written deck reads its included files).

    Returns
    -------
    list of Keyword
        In file order, inclusions expanded; the ``location`` of a keyword of an included
        file names that file.

    Raises
    ------
    FileNotFoundError
        Main or included file missing (the message names the path).
    AbaqusInpError
        Data line before the first keyword; ``*INCLUDE`` without ``INPUT=``; recursive
        inclusion (a file already being read, compared by ``Path.resolve()``); error of
        :func:`parse_keyword_line`.
    """
    result = []
    current = [None]
    being_read = []

    def next_line(lines, start):
        """Next line that is not empty and not a comment (for a continued keyword line)."""
        k = start
        while k < len(lines):
            text = lines[k].strip()
            k += 1
            if text and not text.startswith("**"):
                return text, k
        return None, k

    def read_file(file_path):
        file_path = Path(file_path)
        resolved = file_path.resolve()
        if resolved in being_read:
            raise AbaqusInpError(f"{file_path}: recursive inclusion (this file is already being "
                                 "read)")
        being_read.append(resolved)
        try:
            lines = text_lines(file_path.read_text(encoding=encoding))
            k = 0
            while k < len(lines):
                line = lines[k].strip()
                number = k + 1
                k += 1
                if not line or line.startswith("**"):
                    continue
                if line.startswith("*"):
                    while line.endswith(","):
                        continuation, k = next_line(lines, k)
                        if continuation is None:
                            break
                        line += continuation
                    name, params = parse_keyword_line(line)
                    if name == "INCLUDE":
                        target = params.get("INPUT")
                        if not target:
                            raise AbaqusInpError(f"{file_path.name}:{number}: *INCLUDE without "
                                                 "INPUT=: name the file to include")
                        if includes is not None:
                            includes.append((str(file_path), target, str(file_path.parent / target)))
                        target = file_path.parent / target
                        if files is not None:
                            files.append(str(target))
                        read_file(target)
                        continue
                    current[0] = Keyword(name, params, [], f"{file_path.name}:{number}",
                                         str(file_path), [], lines[number - 1])
                    result.append(current[0])
                else:
                    if current[0] is None:
                        raise AbaqusInpError(f"{file_path.name}:{number}: data line before "
                                             "the first keyword")
                    current[0].data.append(_data_fields(line))
                    current[0].lines.append((str(file_path), number))
        finally:
            being_read.remove(resolved)

    read_file(path)
    return result


def place_nodes(coords, translation=None, rotation=None) -> np.ndarray:
    """Placement of an instance: translation, then rotation (lines of ``*INSTANCE``).

    Formula (Abaqus applies the translation **then** the rotation)::

        y = x + t                      t = translation (3 numbers)
        z = a + R (y - a)              rotation = (xa, ya, za, xb, yb, zb, angle)

    ``R``: rotation by ``angle`` **degrees** about the unit axis ``k = (b - a) / |b - a|``,
    right-hand rule, ``a`` and ``b`` in the coordinate system of the assembly (after
    translation). ``R = exp(th [k]x)`` (``th`` = angle in radians, Rodrigues' formula): that
    of ``scipy.spatial.transform.Rotation.from_rotvec``; do not recode it.

    Parameters
    ----------
    coords : array ``[n, 3]`` (list, numpy array or tensor)
    translation : sequence of 3 numbers or None (no translation)
    rotation : sequence of 7 numbers or None (no rotation)

    Returns
    -------
    array ``[n, 3]`` float64 (a new array; the input is not modified).

    Raises
    ------
    ValueError
        ``coords`` not of shape ``[n, 3]``; translation that does not have 3 numbers;
        rotation that does not have 7; points ``a`` and ``b`` coincident.
    """
    points = np.array(coords, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"place_nodes: expected coordinates of shape [n, 3], got "
                         f"{tuple(points.shape)}")
    result = points
    if translation is not None:
        t = np.asarray(translation, dtype=np.float64)
        if t.shape != (3,):
            raise ValueError(f"place_nodes: expected a translation of 3 numbers, got "
                             f"{translation!r}")
        result = result + t
    if rotation is not None:
        a, matrix = _rotation(rotation)
        result = a + (result - a) @ matrix.T
    return result


def _rotation(rotation) -> tuple:
    """The point ``a`` and the matrix ``R`` of the 7 numbers of a rotation (see :func:`place_nodes`)."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (7,):
        raise ValueError("place_nodes: expected a rotation of 7 numbers (xa, ya, za, xb, "
                         f"yb, zb, angle), got {rotation!r}")
    a, b, angle = r[:3], r[3:6], r[6]
    axis = b - a
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("place_nodes: points a and b coincide (no rotation possible): "
                         "the axis a -> b must be non-zero")
    # Rodrigues through scipy (Rotation.from_rotvec): angle in degrees, converted to radians
    return a, Rotation.from_rotvec(angle * (np.pi / 180.0) * (axis / norm)).as_matrix()


def unplace_nodes(coords, translation=None, rotation=None) -> np.ndarray:
    """The inverse of :func:`place_nodes`: the coordinates of the part that an instance places at ``coords``
    (inverse rotation, then inverse translation). Same arguments and errors; used by ``write_deck``."""
    result = np.array(coords, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError(f"unplace_nodes: expected coordinates of shape [n, 3], got {tuple(result.shape)}")
    if rotation is not None:
        a, matrix = _rotation(rotation)
        result = a + (result - a) @ matrix
    if translation is not None:
        t = np.asarray(translation, dtype=np.float64)
        if t.shape != (3,):
            raise ValueError(f"unplace_nodes: expected a translation of 3 numbers, got {translation!r}")
        result = result - t
    return result


# --------------------------------------------------------------------------- the reader
#: Face labels recognized by Abaqus (the others, ``E1``..., are lines not read).
_KNOWN_FACE_LABELS = frozenset({"S1", "S2", "S3", "S4", "S5", "S6", "SPOS", "SNEG"})
#: Reason of the ``*SURFACE`` card (data line or TYPE not read).
_SURFACE_NOT_READ = ("face or surface type not read: make the surface in dyna_jax "
                     "(Mesh.with_sets, facet_sets=)")


class _Container:
    """Local mesh and set events of a reading container.

    A container (flat model, part, instance block, assembly) numbers its nodes and its
    elements locally; its sets and surfaces are kept as events (``events``, ``surfaces``)
    and resolved in pass 2, when the offsets of the instances are known (sheet 3.11).
    ``by_id`` is authoritative: ``id -> None`` = element skipped by ``skip_elements``,
    ``id -> neutral type`` = element read.
    """

    def __init__(self, name=None, location=""):
        self.name = name
        self.location = location
        self.nodes = {}               # local id -> (x, y, z), in file order
        self.elements = []            # (id, key, neutral, local nodes, location, skipped)
        self.by_id = {}               # local id -> neutral type, or None if skipped
        self.events = []              # (space, name, items, instance, location)
        self.surfaces = []            # (name, data lines, location), TYPE=ELEMENT
        self.node_set_names = set()   # names (upper case) of the node sets already defined
        self.surface_names = {}       # surface name (upper case) -> name as written
        self.transforms = []          # (node set, TYPE, data lines, location) of the *TRANSFORM


def _set_items(kw, generate: bool) -> list:
    """Items of a ``*NSET``/``*ELSET``: ``("id", n)``, ``("name", str)`` or
    ``("range", first, last, step)`` for ``GENERATE``."""
    items = []
    if generate:
        for line in kw.data:
            if not line:
                continue
            if len(line) < 2:
                raise AbaqusInpError(f"{kw.location}: GENERATE expects first, last[, step]")
            first = _integer(line[0], kw.location, "first of GENERATE")
            last = _integer(line[1], kw.location, "last of GENERATE")
            step = _integer(line[2], kw.location, "step of GENERATE") if len(line) > 2 else 1
            if first > last or step < 1:
                raise AbaqusInpError(f"{kw.location}: GENERATE {first}, {last}, {step} "
                                     "reversed (first <= last and step >= 1 expected)")
            items.append(("range", first, last, step))
    else:
        for line in kw.data:
            for token in line:
                value = _integer_or_none(token)
                items.append(("id", value) if value is not None else ("name", token))
    return items


def _token_items(token: str) -> list:
    """Item of a single surface token: local id or set name."""
    value = _integer_or_none(token)
    return [("id", value)] if value is not None else [("name", token)]


def _element_packets(kw, k) -> list:
    """Elements of an ``*ELEMENT``: packets of ``1 + k`` non-empty tokens put end to end.

    ``k`` = number of nodes of the neutral type; ``None`` (skipped type that the table does
    not know): one data line per element (sheet 3.7).
    """
    if k is None:
        return [[line[0]] for line in kw.data if line]
    tokens = [token for line in kw.data for token in line if token]
    size = 1 + k
    if len(tokens) % size:
        raise AbaqusInpError(f"{kw.location}: *ELEMENT {kw.params.get('TYPE')}: "
                             f"{len(tokens)} tokens are not a multiple of {size} "
                             f"(1 id + {k} nodes); check the nodes written")
    return [tokens[d:d + size] for d in range(0, len(tokens), size)]


def _add_to_set(ns: dict, name: str, ids) -> None:
    """Union of the members of a named set, or definition of the first one (name as written
    kept)."""
    key = name.upper()
    if key in ns:
        ns[key][1] |= set(ids)
    else:
        ns[key] = [name, set(ids)]


def _local_members(items, space: str, nodes: dict, by_id: dict, ns: dict, location: str):
    """Local ids of a set event (integers and names already defined).

    ``space``: ``"NODE"`` or ``"ELEMENT"``; ``nodes``: known local node ids; ``by_id``:
    local element ids -> neutral type (``None``: skipped by ``skip_elements``). An unknown
    id raises ``AbaqusInpError``; a skipped element is removed silently.
    """
    members = set()
    for item in items:
        if item[0] == "name":
            ref = ns.get(item[1].upper())
            if ref is None:
                raise AbaqusInpError(f"{location}: unknown set {item[1]!r}: it must be "
                                     "defined before it is cited")
            members |= ref[1]
            continue
        if item[0] == "range":
            _, first, last, step = item
            candidates = range(first, last + 1, step)
        else:
            candidates = (item[1],)
        for ident in candidates:
            if space == "NODE":
                if ident not in nodes:
                    raise AbaqusInpError(f"{location}: unknown node id {ident}")
                members.add(ident)
            elif ident in by_id:
                if by_id[ident] is not None:
                    members.add(ident)
            else:
                raise AbaqusInpError(f"{location}: unknown element id {ident}")
    return members


def _check_elements(elements, nodes: dict) -> None:
    """Element read that cites a node absent from its container: ``AbaqusInpError``."""
    for eid, key, neutral, element_nodes, location, skipped in elements:
        if skipped:
            continue
        for node in element_nodes:
            if node not in nodes:
                raise AbaqusInpError(f"{location}: element {eid} cites node {node}, "
                                     "absent from the mesh of the container")


def _merge_instance_mesh(part: _Container, block: _Container, instance_name: str) -> tuple:
    """Local mesh of an independent instance: part, then instance block.

    Same local ids on both sides: ``AbaqusInpError`` (node or element defined twice in the
    same container). Returns ``(nodes, elements, by_id)``.
    """
    nodes = dict(part.nodes)
    for ident, point in block.nodes.items():
        if ident in nodes:
            raise AbaqusInpError(f"{block.location}: node {ident} defined in the part and "
                                 f"in the instance {instance_name!r} (same local ids)")
        nodes[ident] = point
    by_id = dict(part.by_id)
    elements = list(part.elements)
    for element in block.elements:
        if element[0] in by_id:
            raise AbaqusInpError(f"{element[4]}: element {element[0]} defined in the part and "
                                 f"in the instance {instance_name!r} (same local ids)")
        by_id[element[0]] = None if element[5] else element[2]
        elements.append(element)
    _check_elements(elements, nodes)
    return nodes, elements, by_id


def _resolve_sets(events, nodes: dict, by_id: dict, node_ns=None, element_ns=None):
    """Set events of a container, in file order.

    Returns ``(node_ns, element_ns)``: ``{upper-case name: [name as written, local ids]}``.
    A given ``*_ns`` is completed (the events of an instance block are added to those of
    its part).
    """
    node_ns = {} if node_ns is None else node_ns
    element_ns = {} if element_ns is None else element_ns
    for space, set_name, items, instance_param, location in events:
        ns = node_ns if space == "NODE" else element_ns
        members = _local_members(items, space, nodes, by_id, ns, location)
        _add_to_set(ns, set_name, members)
    return node_ns, element_ns


def _transform_axes(lines, location: str) -> np.ndarray:
    """[3, 3]: the axes (rows) of a ``*TRANSFORM, TYPE=R``, of the points a and b of its data line (missing fields 0):
    X' along the line from the origin to a, b in the plane X'Y' on the side of Y' (section 8 of `read_abaqus_inp`)."""
    fields = [field for line in lines for field in line]
    if len([line for line in lines if line]) != 1 or len(fields) > 6:
        raise AbaqusInpError(f"{location}: *TRANSFORM: one data line of 6 numbers is expected, the points a and b of "
                             f"its axes, got {[line for line in lines if line]}")
    points = np.zeros(6)
    points[:len(fields)] = [_float(f, location, "point of *TRANSFORM") if f else 0.0 for f in fields]
    a, b = points[:3], points[3:]
    z = np.cross(a, b)
    if np.linalg.norm(z) <= 1e-10 * np.linalg.norm(a) * np.linalg.norm(b):
        raise AbaqusInpError(f"{location}: *TRANSFORM: the points a = {a.tolist()} and b = {b.tolist()} are on one "
                             "line through the origin: they give no plane X'Y'")
    x, z = a / np.linalg.norm(a), z / np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z]) + 0.0


def _types_of(elements, offset: int = 0) -> dict:
    """``{id + offset: (Abaqus type, neutral type)}`` of the elements read (not skipped)."""
    return {eid + offset: (key, neutral)
            for eid, key, neutral, nodes, location, skipped in elements if not skipped}


def _resolve_surfaces(definitions, ids_of_token, type_of, offset, report) -> dict:
    """``TYPE=ELEMENT`` surfaces of a container -> ``{upper-case name: [name, rows]}``.

    ``ids_of_token(token, location)`` returns the local ids (global for the assembly) of the
    token; ``type_of(eid, location)`` the ``(Abaqus type, neutral type)`` of the element;
    ``offset`` is added to each id. The labels are those of :data:`EDGE_LABELS` for a type of
    the planar families (``CPE``, ``CPS``, ``CAX``, element_map included), of
    :data:`FACE_LABELS` otherwise (by neutral type). A label outside ``S1``..``S6``, ``SPOS``,
    ``SNEG`` is a line not read (card ``*SURFACE``); a face impossible for the type of the
    element raises.
    """
    resolved = {}
    for surface, lines, location in definitions:
        rows = []
        for line in lines:
            label = line[1].upper() if len(line) > 1 else ""
            if label not in _KNOWN_FACE_LABELS:
                report("*SURFACE", location, _SURFACE_NOT_READ)
                continue
            for eid in sorted(ids_of_token(line[0], location)):
                key, neutral = type_of(eid, location)
                labels = EDGE_LABELS if key[:3] in _FAMILIES else FACE_LABELS
                table = labels.get(neutral, {})
                if label not in table:
                    raise AbaqusInpError(f"{location}: face {label} impossible for "
                                         f"element {eid} ({key}, read as {neutral})")
                rows.append((eid + offset, table[label]))
        resolved[surface.upper()] = [surface, rows]
    return resolved


def _id_array(ids, offset: int = 0) -> np.ndarray:
    """Sorted int64 array of the ids (local, shifted by ``offset``)."""
    return np.asarray(sorted(i + offset for i in ids), dtype=np.int64)


def _face_array(rows) -> np.ndarray:
    """int64 ``[n, 2]`` array of the pairs (element id, face)."""
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def read_abaqus_inp(path, *, units=None, element_map=None, skip_elements=None,
                    encoding: str = "latin-1", setup: bool = False) -> DeckData:
    """Read the mesh of an Abaqus ``.inp`` deck and return a ``DeckData`` (schema 3, D-018).

    The work package sheet (section 3) gives the method step by step and a worked example;
    here are the complete rules. A name (part, instance, set, surface) is looked up
    **ignoring case** (Abaqus ignores it) and stored **as it was written at its first
    definition**.

    0. Arguments (before reading the file)
    --------------------------------------
    ``element_options(element_map, skip_elements)``, then ``deck_units = merge_units({},
    units, fmt=FORMAT_NAME, name=Path(path).name)``: Abaqus never gives the unit, ``units``
    (with ``"length"``) is mandatory, and it is checked before reading the file. Then
    :func:`read_keywords` (``files`` = list of the included files).

    1. Structure (pass 1: the blocks are stored, nothing is resolved)
    -----------------------------------------------------------------
    * **Flat** deck: neither ``*PART`` nor ``*ASSEMBLY``; the mesh is at model level.
    * Deck **with parts**: ``*PART, NAME=P`` ... ``*END PART``; ``*ASSEMBLY, NAME=A`` ...
      ``*END ASSEMBLY`` (only one; ``NAME`` absent: ``"Assembly"``), which contains the
      ``*INSTANCE, NAME=I, PART=P`` ... ``*END INSTANCE``, assembly nodes and elements
      (reference points), sets and surfaces. An instance can contain its own mesh
      (independent instance): it is added to that of its part, in the local numbering of
      the instance, and it is placed like it.
    * Keywords read: those of :data:`READ_KEYWORDS`. :data:`FATAL_KEYWORDS`:
      ``AbaqusInpError``. Any other keyword (wherever it is): card not read (section 9).
    * Data lines of ``*INSTANCE`` (empty field = 0): two lines = translation (1 to 3
      numbers, the missing ones at 0) then rotation (exactly 7 numbers); **a single line**:
      1 to 3 numbers = translation, exactly 7 numbers = rotation; any other number of
      fields, or more than two lines: ``AbaqusInpError``.
    * ``*NODE``: ``id, x, y, z`` (missing coordinates at 0; fields beyond the 4th ignored;
      ids kept in file order, even when not increasing); ``NSET=`` adds the nodes to this
      set; ``SYSTEM=`` other than ``R``: ``AbaqusInpError`` (non-Cartesian coordinates).
      ``*ELEMENT, TYPE=t`` (``t`` in upper case): the non-empty tokens of all the lines, put
      end to end, in packets of 1 + k (id then k nodes, k = ``ELEMENT_TYPES[neutral]``): an
      element can span two lines (C3D20); ``ELSET=`` adds the elements to this set.
      ``INPUT=`` on ``*NODE``, ``*ELEMENT``, ``*NSET``, ``*ELSET``: ``AbaqusInpError``
      (replace it with ``*INCLUDE``).
    * Structure errors (``AbaqusInpError``): ``*PART`` or ``*ASSEMBLY`` opened inside a
      block, block not closed at end of file, ``*END ...`` without an open block,
      ``*INSTANCE`` outside the assembly, two ``*ASSEMBLY``; deck with parts without
      ``*ASSEMBLY``; mesh (``*NODE``, ``*ELEMENT``, sets, surfaces) outside part, instance
      and assembly in a deck with parts; ``*PART``, ``*INSTANCE`` without ``NAME`` (or
      without ``PART``); part or instance defined twice; unknown part of an instance.
    * Part never instantiated: its content is not read; card not read ``*PART`` (section 9,
      reason: ``"part not instantiated: not read"``).

    2. Element types (D-018 points 1 and 5)
    ---------------------------------------
    For each ``*ELEMENT``, the key ``t`` = ``TYPE`` in upper case: in ``skip_elements``
    -> elements skipped; otherwise in :data:`ABAQUS_ELEMENTS` -> this neutral type;
    otherwise in ``element_map`` -> this neutral type (a key of a type of the table has no
    effect); otherwise **unknown**. At the end of pass 1, if there are unknown types:
    ``AbaqusInpError(unknown_element_message(FORMAT_NAME, {t: (n, loc)}, read_types))``,
    all the unknown types (``n`` = their elements written in the file, inclusions included:
    a part instantiated N times counts once; one data line per element; ``loc`` =
    ``location`` of the keyword of their first ``*ELEMENT``; ``read_types`` = keys read
    successfully). Same count (``count``) and same ``location`` for the cards of
    :data:`ELEMENT_NOTES` and of ``skip_elements``. Element read through ``element_map``
    with a wrong number of nodes: ``AbaqusInpError`` that names it. A skipped element
    appears nowhere (neither block, nor set, nor surface; a set or a surface that cites it
    loses it without error); its nodes remain.

    3. Numbering (pass 2) and coordinates
    -------------------------------------
    * Flat deck: ids of the file, unchanged.
    * Deck with parts: containers = the instances in the order of their ``*INSTANCE``, then
      the assembly. Offset of the first: 0; offset of the next = offset of the previous +
      largest local id of the previous (0 if it has none); nodes on the one hand, elements
      on the other (skipped elements included). Global id = local + offset. ``node_ids``:
      containers in order, nodes in file order (part, then instance block).
    * Coordinates of an instance: :func:`place_nodes` (translation, rotation); nodes of the
      assembly: as they are. Node or element defined twice in the same container:
      ``AbaqusInpError``. Node cited by an element but absent: ``AbaqusInpError``.
    * ``instances[I] = {"part": P, "node_offset": n, "element_offset": m}`` plus
      ``"translation": (tx, ty, tz)`` and ``"rotation": (7 numbers)`` (tuples of float) if
      the lines of ``*INSTANCE`` give them; ``node_sets[I]`` and ``element_sets[I]``: all the
      nodes and all the elements of the instance (global ids).
    * ``source["assembly"] = {"name": A, "node_offset": ..., "element_offset": ...}``
      (offsets of the assembly; absent for a flat deck).
    * ``assemblies = {A: [names of the instances, in the order of *INSTANCE]}`` (``{}`` for
      a flat deck). Assembly name equal (case ignored) to that of an instance or of an
      element set: ``AbaqusInpError`` (rename it).

    4. Names and tokens
    -------------------
    * Sets and surfaces of a part or of an instance block: stored for each instance I under
      ``"I.name"`` (``"Specimen-1.ALL"``); those of the assembly or of a flat deck: under
      ``"name"`` (``"Bottom"``, ``"S_Bolt"``).
    * A data token of a set or of a surface: an integer = local id of the container; in the
      assembly, ``"I.n"`` (I an instance, n an integer) = local id n of I, and ``"I.name"``
      = part set of I; another name = set of the container. With ``INSTANCE=I`` on ``*NSET``
      or ``*ELSET`` (in the assembly): integers and names are those of the instance I
      (``name`` -> ``"I.name"``), the new set stays in the assembly. ``*SURFACE`` has no
      ``INSTANCE`` parameter: it is reported as a parameter not read
      (``"*SURFACE, INSTANCE"``, section 9) and has no effect; a surface of the assembly
      cites an instance through its tokens ``I.n`` or ``I.name``.
    * A set of the assembly that has the name of an instance (case ignored):
      ``AbaqusInpError`` (it would overwrite the set of the instance).

    5. Sets (``*NSET, NSET=``, ``*ELSET, ELSET=``), in file order
    -------------------------------------------------------------
    Data: tokens (ids or names of sets **already defined**, otherwise ``AbaqusInpError``);
    ``GENERATE``: lines ``first, last[, step]`` (step 1 by default; ``first <= last`` and
    ``step >= 1``, otherwise ``AbaqusInpError``). A name already defined (case ignored): the
    new members are added. Unknown id: ``AbaqusInpError`` (except a skipped element).
    Result: sorted int64 array, without duplicates.

    6. Surfaces (``*SURFACE, NAME=, TYPE=``)
    ----------------------------------------
    * ``TYPE=NODE``: lines ``token[, weight]`` -> a **node set** (``node_sets``, convention
      of ``DeckData``); name already taken by a node set: ``AbaqusInpError``. The weight is
      not read.
    * ``TYPE=ELEMENT`` (default): lines ``token, face`` -> one row ``[element,
      FACE_LABELS[type][face]]`` per element (order of the data lines; a set in its sorted
      order); for a planar continuum element (Abaqus type of the families ``CPE``, ``CPS``,
      ``CAX``, a type read through ``element_map`` included: ``CPE4T``),
      ``EDGE_LABELS[type][face]``, an edge (``S1`` = corners 1-2). Face absent or outside
      ``S1``..``S6``, ``SPOS``, ``SNEG`` (``E1``...): line not read, card ``"*SURFACE"``
      (section 9); face impossible for the type (``S5`` on a tetrahedron, ``S1`` on a shell,
      ``SPOS`` or ``S4`` on a ``CPE3``): ``AbaqusInpError``. ``surfaces[name]``: int64
      ``[n, 2]``. Surface defined twice: ``AbaqusInpError``.
    * Other ``TYPE``: surface not read, card ``"*SURFACE"``.

    7. Element blocks
    -----------------
    One ``ElementBlock`` per Abaqus type, in order of first appearance (order of the
    containers, then of the file): neutral ``type``, ``source_type`` = Abaqus type,
    ``property=None`` (D-018: Abaqus has no property group), ``data={}``, connectivity in
    global ids, permuted by :data:`ABAQUS_PERMUTATIONS` for the types listed there (B32:
    ``[n1, n3, n2]``).

    8. Frames of the DOFs (``*TRANSFORM, NSET=``)
    ---------------------------------------------
    ``TYPE=R`` (the default), data line ``Xa, Ya, Za, Xb, Yb, Zb``: ``frames["<set>_FRAME"] =
    {"origin": (0, 0, 0), "axes": [X', Y', Z']}`` and ``node_frames["<set>_FRAME"]`` the ids of
    the set, under its name in ``node_sets`` (``"I.set_FRAME"`` for that of a part or of an
    instance I). X' is along a, a point of a line through the **origin** of the coordinates; b is
    in the plane X'Y', on or near the positive Y' axis; Z' = X' x Y' (Abaqus Analysis User's Guide,
    "Transformed coordinate systems", and the Keywords Reference, ``*TRANSFORM``). The axes given in a
    part or in an instance turn with the ``rotation`` of the instance. Set not defined, a and b on one
    line through the origin, a node with two systems of different axes (the format forbids it):
    ``AbaqusInpError``. ``TYPE=C`` and ``S``: card not read (section 9). With ``setup=True``, the supports, the
    loads, the velocities and the equations on nodes with such a system (of any type) are reported, not
    declared: their components are not along the global axes.

    9. Cards not read (``unsupported``)
    -----------------------------------
    One ``UnsupportedCard`` per card and per file (the file name is the part of
    ``location`` before ``":"``): ``location`` = first occurrence, ``count`` = number of
    occurrences in this file, ``reason = f"{count} {card}: {text}"``, except the card of
    ``skip_elements`` (one per key for the whole deck, text of :func:`element_options`).
    Cards:

    * keyword not read: ``card = "*" + name`` (``"*SOLID SECTION"``), one occurrence per
      keyword, ``text = UNSUPPORTED_REASONS.get(name, DEFAULT_REASON)``;
    * parameter not read of a keyword read: ``card = f"*{name}, {PARAMETER}"``, ``text =
      "parameter not read"``;
    * ``*PART`` not instantiated, line or ``TYPE`` of ``*SURFACE`` not read: ``card =
      "*PART"`` or ``"*SURFACE"``, ``text`` = ``"part not instantiated: not read"`` or
      ``"face or surface type not read: make the surface in dyna_jax (Mesh.with_sets,
      facet_sets=)"``;
    * element type of :data:`ELEMENT_NOTES` (variant, rigid surface, planar continuum
      element whose hypothesis is to declare): ``card`` = the type, one occurrence per
      element written in the file, ``text = ELEMENT_NOTES[t]``;
    * key of ``skip_elements``: card of :func:`element_options` (``count`` = elements
      skipped). A type read through ``element_map`` is not reported.
    The order of the list is not imposed. With ``setup=True``, a keyword of the setup that
    ``_abaqus_setup.translate`` declares is not reported; one it does not (or a line of it) is,
    with its own text: what dyna_jax does of it and the task that would read it.

    10. Output
    ----------
    ``DeckData(node_ids, coords, elements=..., node_sets=..., element_sets=..., surfaces=...,
    units=deck_units, unsupported=..., source=..., instances=..., frames=..., node_frames=...,
    assemblies=..., setup=...)``, ``setup`` None without ``setup=True``,
    ``source = {"format": FORMAT, "path": str(path), "files": included files}`` (+
    ``"assembly"``). Two readings of the same file give equal ``DeckData``
    (``dyna_jax.exchange.deck.same``); ``check()`` is empty for a consistent deck.

    Parameters
    ----------
    path : str or Path
    units : str or dict (None raises)
        Units of the file: ``"mm"`` or ``{"length": "mm", "mass": "t", ...}``
        (:func:`merge_units`); ``"length"`` mandatory.
    element_map : dict or None
        ``{Abaqus type: neutral type}`` for an unknown type (:func:`element_options`).
    skip_elements : collection or None
        Abaqus types to skip (reported).
    encoding : str
    setup : bool
        False (the default): the mesh and its named sets, ``DeckData.setup`` None. True: the
        model setup too (``DeckData.setup``, `_abaqus_setup.translate`), and the sets it adds
        to the deck (the node or element numbers of a card, the faces of a ``*DLOAD``).

    Returns
    -------
    DeckData

    Raises
    ------
    TypeError
        ``units``, ``element_map``, ``skip_elements`` malformed.
    ValueError
        Length unit missing, unknown unit key (:func:`merge_units`), malformed option.
    FileNotFoundError
        File missing (or included file missing).
    AbaqusInpError
        See above (it is a ``ValueError``).
    """
    type_map, skipped_types = element_options(element_map, skip_elements)
    deck_units = merge_units({}, units, fmt=FORMAT_NAME, name=Path(path).name)
    files = []
    keywords = read_keywords(path, encoding=encoding, files=files)

    cards = {}            # (card, file) -> [count, location, text]
    unknown = {}          # unknown type -> [count, location]
    read_types = set()    # types read successfully (types of the table and of element_map)
    skipped_seen = {}     # key of skip_elements -> [count, location]

    def report(card, location, text, count=1):
        """Card not read, aggregated per card and per file (first occurrence); with ``setup``,
        per card, file and reason (the setup reader gives each card its own)."""
        key = (card, location.split(":", 1)[0], text if setup else None)
        if key in cards:
            cards[key][0] += count
        else:
            cards[key] = [count, location, text]

    model = _Container()
    parts = {}
    instances_by_key = {}
    instance_order = []
    assembly = None
    zone = "model"
    current_part = None
    current_instance = None
    part_deck = False
    model_has_mesh = False
    materials_read = {}   # material name (upper case) -> {"name", "constants", "location"}
    current_material = None
    sections = []         # (scope, ELSET, MATERIAL) of the sections: scope None (model level),
    #                       ("part", part key) or ("instance", instance name)
    not_kept = {}         # (material card, file) -> its occurrences that no material takes
    deferred = []         # with setup: the keywords not read by the mesh reader, for the setup

    def start_parts(location):
        """*PART or *ASSEMBLY: refuse a mesh already read at model level."""
        nonlocal part_deck
        part_deck = True
        if model_has_mesh:
            raise AbaqusInpError(
                f"{location}: mesh already read at model level, then *PART/*ASSEMBLY: in a "
                "deck with parts, the mesh lives in the *PART (or the assembly); move the "
                "*NODE, *ELEMENT, *NSET, *ELSET and *SURFACE")

    def mesh_container(location):
        """Container of the current mesh keyword (model, part, instance, assembly)."""
        nonlocal model_has_mesh
        if zone == "model":
            if part_deck:
                raise AbaqusInpError(f"{location}: mesh at model level in a deck with parts: "
                                     "put it in a *PART (or the assembly)")
            model_has_mesh = True
            return model
        if zone == "part":
            return current_part
        if zone == "instance":
            return current_instance["container"]
        return assembly

    def report_unread_params(kw):
        """Parameters not read of a keyword read: card ``*KEYWORD, PARAM`` (section 9)."""
        for param in kw.params:
            if param == "INPUT" and kw.name in ("NODE", "ELEMENT", "NSET", "ELSET"):
                raise AbaqusInpError(f"{kw.location}: INPUT= on *{kw.name} is not read; "
                                     "replace it with *INCLUDE, INPUT=file")
            if param not in READ_KEYWORDS[kw.name]:
                report(f"*{kw.name}, {param}", kw.location, "parameter not read")

    def register_elements(kw, container, key, neutral, packets, skipped):
        """Elements of an ``*ELEMENT`` already split into packets; returns the local ids
        read."""
        added = []
        for packet in packets:
            eid = _integer(packet[0], kw.location, "element id")
            if eid in container.by_id:
                raise AbaqusInpError(f"{kw.location}: element {eid} defined twice in the "
                                     "same container")
            nodes = tuple(_integer(x, kw.location, "element node") for x in packet[1:])
            container.by_id[eid] = None if skipped else neutral
            container.elements.append((eid, key, neutral, nodes, kw.location, skipped))
            if not skipped:
                added.append(eid)
        return added

    def transform_instance(kw):
        """Translation and rotation of the lines of ``*INSTANCE`` (3.2): tuples or None."""
        lines = [line for line in kw.data if line]
        if len(lines) > 2:
            raise AbaqusInpError(f"{kw.location}: *INSTANCE: at most two data lines "
                                 f"(translation then rotation), got {len(lines)}")

        def translation_of(line):
            if not 1 <= len(line) <= 3:
                raise AbaqusInpError(f"{kw.location}: *INSTANCE: expected a translation of 1 "
                                     f"to 3 numbers, got {len(line)} fields")
            values = [_float(c, kw.location, "translation") if c else 0.0 for c in line]
            return tuple(values + [0.0] * (3 - len(values)))

        def rotation_of(line):
            if len(line) != 7:
                raise AbaqusInpError(f"{kw.location}: *INSTANCE: expected a rotation of 7 "
                                     "numbers (xa, ya, za, xb, yb, zb, angle), got "
                                     f"{len(line)} fields")
            return tuple(_float(c, kw.location, "rotation") if c else 0.0 for c in line)

        if not lines:
            return None, None
        if len(lines) == 1:
            if len(lines[0]) == 7:
                return None, rotation_of(lines[0])
            return translation_of(lines[0]), None
        return translation_of(lines[0]), rotation_of(lines[1])

    # ---- pass 1: structure and collection (the offsets are not known)
    for kw in keywords:
        name = kw.name
        if name != "MATERIAL" and name not in MATERIAL_OPTIONS and (
                name in READ_KEYWORDS or name in FATAL_KEYWORDS or name in UNSUPPORTED_REASONS
                or name in _CLOSE_MATERIAL or name.endswith(" BEHAVIOR")):
            current_material = None       # a keyword of something else closes the material
        if name in FATAL_KEYWORDS:
            raise AbaqusInpError(f"{kw.location}: *{name} would change the mesh (generation of "
                                 "nodes or elements): expand it in the mesher; dyna_jax does "
                                 "not read it")
        if name == "PART":
            if zone != "model":
                raise AbaqusInpError(f"{kw.location}: *PART inside a block: close the current "
                                     "block (part, instance or assembly) first")
            if not kw.params.get("NAME"):
                raise AbaqusInpError(f"{kw.location}: *PART without NAME=: name the part")
            start_parts(kw.location)
            part_name = kw.params["NAME"]
            if part_name.upper() in parts:
                raise AbaqusInpError(f"{kw.location}: part {part_name!r} defined twice")
            current_part = _Container(part_name, kw.location)
            parts[part_name.upper()] = current_part
            zone = "part"
        elif name == "END PART":
            if zone != "part":
                raise AbaqusInpError(f"{kw.location}: *END PART without an open *PART")
            zone, current_part = "model", None
        elif name == "ASSEMBLY":
            if zone != "model":
                raise AbaqusInpError(f"{kw.location}: *ASSEMBLY inside a block: close the "
                                     "current block first")
            if assembly is not None:
                raise AbaqusInpError(f"{kw.location}: two *ASSEMBLY: only one is read")
            start_parts(kw.location)
            assembly = _Container(kw.params.get("NAME") or "Assembly", kw.location)
            zone = "assembly"
        elif name == "END ASSEMBLY":
            if zone != "assembly":
                raise AbaqusInpError(f"{kw.location}: *END ASSEMBLY without an open *ASSEMBLY")
            zone = "model"
        elif name == "INSTANCE":
            if zone != "assembly":
                raise AbaqusInpError(f"{kw.location}: *INSTANCE outside the assembly")
            instance_name, part_name = kw.params.get("NAME"), kw.params.get("PART")
            if not instance_name:
                raise AbaqusInpError(f"{kw.location}: *INSTANCE without NAME=: name the "
                                     "instance")
            if not part_name:
                raise AbaqusInpError(f"{kw.location}: *INSTANCE without PART=: name the part")
            part = parts.get(part_name.upper())
            if part is None:
                raise AbaqusInpError(f"{kw.location}: part {part_name!r} of the instance "
                                     f"{instance_name!r} is unknown: define it before")
            if instance_name.upper() in instances_by_key:
                raise AbaqusInpError(f"{kw.location}: instance {instance_name!r} defined "
                                     "twice")
            translation, rotation = transform_instance(kw)
            current_instance = {"name": instance_name, "part": part.name,
                                "part_key": part_name.upper(), "part_container": part,
                                "container": _Container(instance_name, kw.location),
                                "translation": translation, "rotation": rotation}
            instances_by_key[instance_name.upper()] = current_instance
            instance_order.append(instance_name)
            zone = "instance"
        elif name == "END INSTANCE":
            if zone != "instance":
                raise AbaqusInpError(f"{kw.location}: *END INSTANCE without an open *INSTANCE")
            zone, current_instance = "assembly", None
        elif name == "NODE":
            container = mesh_container(kw.location)
            system = kw.params.get("SYSTEM")
            if system and system.upper() != "R":
                raise AbaqusInpError(f"{kw.location}: *NODE, SYSTEM={system}: only Cartesian "
                                     "coordinates (SYSTEM=R) are read")
            added = []
            for line in kw.data:
                if not line:
                    continue
                ident = _integer(line[0], kw.location, "node id")
                if ident in container.nodes:
                    raise AbaqusInpError(f"{kw.location}: node {ident} defined twice in the "
                                         "same container")
                point = [0.0, 0.0, 0.0]
                for j in range(3):
                    if j + 1 < len(line) and line[j + 1]:
                        point[j] = _float(line[j + 1], kw.location, "coordinate")
                container.nodes[ident] = tuple(point)
                added.append(ident)
            set_name = kw.params.get("NSET")
            if set_name:
                container.events.append(("NODE", set_name, [("id", i) for i in added], None,
                                         kw.location))
                container.node_set_names.add(set_name.upper())
        elif name == "ELEMENT":
            container = mesh_container(kw.location)
            key = (kw.params.get("TYPE") or "").upper()
            if not key:
                raise AbaqusInpError(f"{kw.location}: *ELEMENT without TYPE=: name the type")
            added = []
            if key in skipped_types:
                neutral = ABAQUS_ELEMENTS.get(key)
                k = ELEMENT_TYPES[neutral] if neutral is not None else None
                packets = _element_packets(kw, k)
                register_elements(kw, container, key, None, packets, True)
                seen = skipped_seen.setdefault(key, [0, kw.location])
                seen[0] += len(packets)
            elif key in ABAQUS_ELEMENTS or key in type_map:
                neutral = ABAQUS_ELEMENTS[key] if key in ABAQUS_ELEMENTS else type_map[key]
                k = ELEMENT_TYPES[neutral]
                if key in type_map and key not in ABAQUS_ELEMENTS:
                    for line in kw.data:
                        if len(line) > 1 + k:
                            raise AbaqusInpError(
                                f"{kw.location}: element {line[0]}: {len(line) - 1} nodes "
                                f"written, {k} expected for the neutral type {neutral!r} "
                                "(element_map)")
                packets = _element_packets(kw, k)
                added = register_elements(kw, container, key, neutral, packets, False)
                read_types.add(key)
                if key in ELEMENT_NOTES:
                    report(key, kw.location, ELEMENT_NOTES[key], len(packets))
            else:
                count = sum(1 for line in kw.data if line)
                if key in unknown:
                    unknown[key][0] += count
                else:
                    unknown[key] = [count, kw.location]
            set_name = kw.params.get("ELSET")
            if set_name:
                container.events.append(("ELEMENT", set_name, [("id", i) for i in added], None,
                                         kw.location))
        elif name in ("NSET", "ELSET"):
            container = mesh_container(kw.location)
            space = "NODE" if name == "NSET" else "ELEMENT"
            set_name = kw.params.get(name)
            if not set_name:
                raise AbaqusInpError(f"{kw.location}: *{name} without {name}=: name the set")
            instance_param = kw.params.get("INSTANCE")
            if instance_param and zone != "assembly":
                raise AbaqusInpError(f"{kw.location}: INSTANCE= on *{name} is read only in "
                                     "the assembly")
            items = _set_items(kw, "GENERATE" in kw.params)
            container.events.append((space, set_name, items, instance_param, kw.location))
            if space == "NODE":
                container.node_set_names.add(set_name.upper())
        elif name == "SURFACE":
            container = mesh_container(kw.location)
            surface = kw.params.get("NAME")
            if not surface:
                raise AbaqusInpError(f"{kw.location}: *SURFACE without NAME=: name the surface")
            surface_type = (kw.params.get("TYPE") or "ELEMENT").upper()
            if surface.upper() in container.surface_names:
                raise AbaqusInpError(f"{kw.location}: surface {surface!r} defined twice")
            if surface_type == "NODE":
                if surface.upper() in container.node_set_names:
                    raise AbaqusInpError(f"{kw.location}: node-based surface {surface!r} has "
                                         "the name of a node set already defined: rename it")
                items = []
                for line in kw.data:
                    if line:
                        items.extend(_token_items(line[0]))
                container.events.append(("NODE", surface, items, None, kw.location))
                container.node_set_names.add(surface.upper())
                container.surface_names[surface.upper()] = surface
            elif surface_type == "ELEMENT":
                container.surfaces.append((surface, kw.data, kw.location))
                container.surface_names[surface.upper()] = surface
            else:
                report("*SURFACE", kw.location, _SURFACE_NOT_READ)
        elif name == "TRANSFORM":
            set_name = kw.params.get("NSET")
            if not isinstance(set_name, str) or not set_name:
                raise AbaqusInpError(f"{kw.location}: *TRANSFORM without NSET=: name the node set")
            kind = str(kw.params.get("TYPE") or "R").upper()
            if kind not in ("R", "C", "S"):
                raise AbaqusInpError(f"{kw.location}: *TRANSFORM, TYPE={kind}: R, C or S is expected")
            owner = {"model": model, "part": current_part, "assembly": assembly}.get(zone) \
                or current_instance["container"]
            owner.transforms.append((set_name, kind, kw.data, kw.location))
            if kind != "R":
                report("*TRANSFORM", kw.location, UNSUPPORTED_REASONS["TRANSFORM"])
        else:
            if name == "MATERIAL":
                current_material = None
                if kw.params.get("NAME") and kw.params["NAME"] is not True:
                    current_material = materials_read.setdefault(
                        kw.params["NAME"].upper(),
                        {"name": kw.params["NAME"], "constants": {}, "location": kw.location})
            elif name in MATERIAL_OPTIONS and current_material is not None:
                key = name + "".join(f", {p}" if v is True else f", {p}={v}"
                                     for p, v in kw.params.items())
                current_material["constants"][key] = tuple(
                    _material_value(v) for line in kw.data for v in line)
            if (name == "MATERIAL" or name in MATERIAL_OPTIONS) and current_material is None:
                where = ("*" + name, kw.location.split(":", 1)[0])
                not_kept[where] = not_kept.get(where, 0) + 1
            scope = (("part", current_part.name.upper()) if zone == "part" else
                     ("instance", current_instance["name"]) if zone == "instance" else None)
            if name.endswith("SECTION") and isinstance(kw.params.get("ELSET"), str) \
                    and isinstance(kw.params.get("MATERIAL"), str):
                sections.append((scope, kw.params["ELSET"], kw.params["MATERIAL"]))
            if setup:
                owner = None
                if name in MATERIAL_OPTIONS:          # "": an option of no material read
                    owner = current_material["name"].upper() if current_material is not None else ""
                deferred.append(_abaqus_setup._Card(kw, scope, owner))
            else:
                report("*" + name, kw.location, UNSUPPORTED_REASONS.get(name, DEFAULT_REASON))
            continue
        report_unread_params(kw)

    if zone != "model":
        opened = {"part": "*PART", "assembly": "*ASSEMBLY", "instance": "*INSTANCE"}[zone]
        raise AbaqusInpError(f"{Path(path).name}: {opened} still open at end of file")
    if unknown:
        raise AbaqusInpError(unknown_element_message(
            FORMAT_NAME, {key: tuple(values) for key, values in unknown.items()}, read_types))
    if parts and assembly is None:
        raise AbaqusInpError(f"{Path(path).name}: deck with parts without *ASSEMBLY: the parts "
                             "are read only through their instances")
    for key, part in parts.items():
        if key not in {info["part_key"] for info in instances_by_key.values()}:
            report("*PART", part.location, "part not instantiated: not read")

    # ---- pass 2: sets and surfaces, then numbering and placement
    instances_out = {}
    blocks = {}
    node_sets, element_sets, surfaces = {}, {}, {}
    transformed = []      # (set name, its ids, TYPE, axes or None, location) of the *TRANSFORM

    def transform(events, stored, rotation=None):
        """The *TRANSFORM ``events`` of a container, whose sets are known (``stored(name)`` -> the name in
        ``node_sets``, None: unknown), turned by the ``rotation`` of an instance."""
        for set_name, kind, lines, location in events:
            name = stored(set_name)
            if name is None:
                raise AbaqusInpError(f"{location}: *TRANSFORM: unknown node set {set_name!r}")
            axes = _transform_axes(lines, location) if kind == "R" else None
            if axes is not None and rotation is not None:
                axes = place_nodes(axes, None, rotation) - place_nodes(np.zeros((1, 3)), None, rotation)
            transformed.append((name, node_sets[name], kind, axes, location))

    def add_blocks(elements, offset, node_offset):
        """One block per Abaqus type, in order of first appearance (section 7)."""
        for eid, key, neutral, nodes, location, skipped in elements:
            if skipped:
                continue
            block = blocks.setdefault(key, [neutral, [], []])
            permutation = ABAQUS_PERMUTATIONS.get(key)
            ordered = [nodes[j] for j in permutation] if permutation else list(nodes)
            block[1].append(eid + offset)
            block[2].append([n + node_offset for n in ordered])

    node_ids, coords = [], []
    assembly_node_offset = assembly_element_offset = 0
    if not part_deck:
        node_ns, element_ns = _resolve_sets(model.events, model.nodes, model.by_id)
        _check_elements(model.elements, model.nodes)
        node_ids.extend(model.nodes)
        coords.extend(model.nodes.values())
        add_blocks(model.elements, 0, 0)
        for set_name, ids in node_ns.values():
            node_sets[set_name] = _id_array(ids)
        for set_name, ids in element_ns.values():
            element_sets[set_name] = _id_array(ids)
        model_types = _types_of(model.elements)
        resolved = _resolve_surfaces(
            model.surfaces,
            lambda token, location: _local_members(_token_items(token), "ELEMENT",
                                                   model.nodes, model.by_id, element_ns,
                                                   location),
            lambda eid, location: model_types[eid], 0, report)
        for surface_name, rows in resolved.values():
            surfaces[surface_name] = _face_array(rows)
        transform(model.transforms, lambda n: node_ns.get(n.upper(), (None,))[0])
    else:
        for name in instance_order:
            info = instances_by_key[name.upper()]
            info["nodes"], info["elements"], info["by_id"] = _merge_instance_mesh(
                info["part_container"], info["container"], name)
        node_offset = element_offset = 0
        for name in instance_order:
            info = instances_by_key[name.upper()]
            info["node_offset"], info["element_offset"] = node_offset, element_offset
            node_offset += max(info["nodes"], default=0)
            element_offset += max(info["by_id"], default=0)
        assembly_node_offset, assembly_element_offset = node_offset, element_offset
        for name in instance_order:
            info = instances_by_key[name.upper()]
            node_ns, element_ns = _resolve_sets(info["part_container"].events, info["nodes"],
                                                info["by_id"])
            _resolve_sets(info["container"].events, info["nodes"], info["by_id"],
                          node_ns, element_ns)
            info["node_ns"], info["element_ns"] = node_ns, element_ns
            info["types"] = _types_of(info["elements"])
            info["surfaces"] = _resolve_surfaces(
                info["part_container"].surfaces + info["container"].surfaces,
                lambda token, location, info=info: _local_members(
                    _token_items(token), "ELEMENT", info["nodes"], info["by_id"],
                    info["element_ns"], location),
                lambda eid, location, info=info: info["types"][eid],
                info["element_offset"], report)
            local_ids = list(info["nodes"])
            if local_ids:
                placed = place_nodes([info["nodes"][i] for i in local_ids],
                                     info["translation"], info["rotation"]).tolist()
            else:
                placed = []
            node_ids.extend(i + info["node_offset"] for i in local_ids)
            coords.extend(placed)
            add_blocks(info["elements"], info["element_offset"], info["node_offset"])
            for set_name, ids in info["node_ns"].values():
                node_sets[name + "." + set_name] = _id_array(ids, info["node_offset"])
            for set_name, ids in info["element_ns"].values():
                element_sets[name + "." + set_name] = _id_array(ids, info["element_offset"])
            for surface_name, rows in info["surfaces"].values():
                surfaces[name + "." + surface_name] = _face_array(rows)
            node_sets[name] = _id_array(local_ids, info["node_offset"])
            element_sets[name] = _id_array(
                (e[0] for e in info["elements"] if not e[5]), info["element_offset"])
            instances_out[name] = {"part": info["part"], "node_offset": info["node_offset"],
                                   "element_offset": info["element_offset"]}
            transform(info["part_container"].transforms + info["container"].transforms,
                      lambda n, name=name, node_ns=node_ns: f"{name}.{node_ns[n.upper()][0]}"
                      if n.upper() in node_ns else None, info["rotation"])
            if info["translation"] is not None:
                instances_out[name]["translation"] = info["translation"]
            if info["rotation"] is not None:
                instances_out[name]["rotation"] = info["rotation"]

        # mesh and sets of the assembly: tokens I.n, I.name, local integers, names
        _check_elements(assembly.elements, assembly.nodes)
        global_types = {}
        for name in instance_order:
            info = instances_by_key[name.upper()]
            global_types.update(_types_of(info["elements"], info["element_offset"]))
        global_types.update(_types_of(assembly.elements, assembly_element_offset))
        instance_sets = {}
        for name in instance_order:
            info = instances_by_key[name.upper()]
            for key, value in info["node_ns"].items():
                instance_sets[("NODE", name.upper(), key)] = [
                    value[0], {i + info["node_offset"] for i in value[1]}]
            for key, value in info["element_ns"].items():
                instance_sets[("ELEMENT", name.upper(), key)] = [
                    value[0], {i + info["element_offset"] for i in value[1]}]
        assembly_node_ns, assembly_element_ns = {}, {}

        def global_instance(info, local, space, location):
            """Global id of a local id of an instance (empty if the element is skipped)."""
            table = info["nodes"] if space == "NODE" else info["by_id"]
            if local not in table:
                raise AbaqusInpError(f"{location}: id {local} unknown to the instance "
                                     f"{info['name']!r}")
            if space == "ELEMENT" and table[local] is None:
                return set()
            offset = info["node_offset"] if space == "NODE" else info["element_offset"]
            return {local + offset}

        def global_token(token, space, instance_param, location):
            """Global ids of a set or surface token of the assembly."""
            ns = assembly_node_ns if space == "NODE" else assembly_element_ns
            if "." in token:
                instance_name, _, rest = token.partition(".")
                info = instances_by_key.get(instance_name.upper())
                if info is None:
                    raise AbaqusInpError(f"{location}: unknown instance {instance_name!r}")
                local = _integer_or_none(rest)
                if local is not None:
                    return global_instance(info, local, space, location)
                ref = instance_sets.get((space, instance_name.upper(), rest.upper()))
                if ref is None:
                    raise AbaqusInpError(f"{location}: unknown set {token!r}: neither an "
                                         "element of the instance, nor one of its sets")
                return set(ref[1])
            if instance_param is not None:
                info = instances_by_key.get(instance_param.upper())
                if info is None:
                    raise AbaqusInpError(f"{location}: unknown instance {instance_param!r}")
                local = _integer_or_none(token)
                if local is not None:
                    return global_instance(info, local, space, location)
                ref = instance_sets.get((space, instance_param.upper(), token.upper()))
                if ref is None:
                    raise AbaqusInpError(f"{location}: set {token!r} unknown to the instance "
                                         f"{instance_param!r}")
                return set(ref[1])
            local = _integer_or_none(token)
            if local is not None:
                table = assembly.nodes if space == "NODE" else assembly.by_id
                if local not in table:
                    raise AbaqusInpError(f"{location}: id {local} unknown to the assembly")
                if space == "ELEMENT" and table[local] is None:
                    return set()
                offset = (assembly_node_offset if space == "NODE"
                          else assembly_element_offset)
                return {local + offset}
            ref = ns.get(token.upper())
            if ref is None:
                raise AbaqusInpError(f"{location}: unknown set {token!r}: it must be defined "
                                     "before")
            return set(ref[1])

        for space, set_name, items, instance_param, location in assembly.events:
            if set_name.upper() in instances_by_key:
                raise AbaqusInpError(f"{location}: set {set_name!r} of the assembly has the "
                                     "name of an instance: rename it (it would overwrite the "
                                     "set of the instance)")
            ns = assembly_node_ns if space == "NODE" else assembly_element_ns
            members = set()
            for item in items:
                if item[0] == "range":
                    _, first, last, step = item
                    for local in range(first, last + 1, step):
                        members |= global_token(str(local), space, instance_param, location)
                else:
                    members |= global_token(str(item[1]) if item[0] == "id" else item[1],
                                            space, instance_param, location)
            _add_to_set(ns, set_name, members)

        def global_type(eid, location):
            if eid not in global_types:
                raise AbaqusInpError(f"{location}: element {eid} unknown or skipped: surface "
                                     "impossible")
            return global_types[eid]

        assembly_surfaces = _resolve_surfaces(
            assembly.surfaces,
            lambda token, location: global_token(token, "ELEMENT", None, location),
            global_type, 0, report)
        node_ids.extend(i + assembly_node_offset for i in assembly.nodes)
        coords.extend(assembly.nodes.values())
        add_blocks(assembly.elements, assembly_element_offset, assembly_node_offset)
        for set_name, ids in assembly_node_ns.values():
            node_sets[set_name] = _id_array(ids)
        for set_name, ids in assembly_element_ns.values():
            element_sets[set_name] = _id_array(ids)
        for surface_name, rows in assembly_surfaces.values():
            surfaces[surface_name] = _face_array(rows)
        stored_names = {name.upper(): name for name in node_sets}
        transform(model.transforms + assembly.transforms, lambda n: stored_names.get(n.upper()))
        element_set_names = {name.upper() for name in element_sets}
        if assembly.name.upper() in element_set_names or assembly.name.upper() in {
                name.upper() for name in instance_order}:
            raise AbaqusInpError(f"{assembly.location}: assembly {assembly.name!r} has the name "
                                 "of an instance or of an element set: rename it")

    frames, node_frames, turned = _frames(transformed)

    # ---- the model setup (read_deck(..., setup=True)): the sets and surfaces are known
    setup_out = None
    if setup:
        if part_deck:
            element_types = global_types
            instances_setup = {
                key: (info["name"], info["part_key"], info["node_offset"], info["element_offset"])
                for key, info in instances_by_key.items()}
        else:
            element_types, instances_setup = _types_of(model.elements), {}
        setup_out = _read_setup(deferred, report, node_sets, element_sets, surfaces, node_ids,
                                blocks, element_types, instances_setup, part_deck,
                                (assembly_node_offset, assembly_element_offset), turned)

    # ---- pass 3: the DeckData
    elements_out = []
    for key, (neutral, ids, connectivities) in blocks.items():
        elements_out.append(ElementBlock(
            type=neutral, ids=np.asarray(ids, dtype=np.int64),
            connectivity=np.asarray(connectivities, dtype=np.int64,
                                    device="cpu").reshape(-1, ELEMENT_TYPES[neutral]),
            property=None, source_type=key, data={}))
    unsupported = []
    for (card, file_name, _), (count, location, text) in cards.items():
        lost = not_kept.get((card, file_name), 0) if not setup else 0
        if lost == count:
            text = _MAT_NOT_KEPT
        elif lost:
            text += f"; {lost} of them not kept (no *MATERIAL with NAME= open before them)"
        unsupported.append(UnsupportedCard(card, location, f"{count} {card}: {text}",
                                           count=count))
    for key, (count, location) in skipped_seen.items():
        unsupported.append(UnsupportedCard(
            key, location, f"{count} element(s) {key} skipped by skip_elements: absent from the "
            "mesh and from the sets", count=count))
    source = {"format": FORMAT, "path": str(path), "files": files, "encoding": encoding,
              "sha256": digests([path, *files])}
    materials_out = _materials(materials_read, sections, element_sets, instance_order,
                               instances_by_key)
    assemblies_out = {}
    if part_deck:
        source["assembly"] = {"name": assembly.name, "node_offset": assembly_node_offset,
                              "element_offset": assembly_element_offset}
        assemblies_out = {assembly.name: list(instance_order)}
    return DeckData(
        np.asarray(node_ids, dtype=np.int64),
        np.asarray(coords, dtype=np.float64).reshape(-1, 3),
        elements=elements_out, node_sets=node_sets, element_sets=element_sets,
        surfaces=surfaces, units=deck_units, unsupported=unsupported, source=source,
        instances=instances_out, frames=frames, node_frames=node_frames,
        assemblies=assemblies_out, materials=materials_out, setup=setup_out)


def _frames(transformed) -> tuple:
    """``(frames, node_frames, turned)`` of the *TRANSFORM read (set name, ids, TYPE, axes, location): the rectangular
    ones, and the ids of the nodes of all of them, ``{id: set name}``. Refused: a node in two of different axes."""
    frames, node_frames, turned = {}, {}, {}
    for name, ids, kind, axes, location in transformed:
        for node in ids.tolist():
            first, its_axes = turned.setdefault(node, (name, axes))
            if its_axes is not axes and (its_axes is None or axes is None or np.abs(its_axes - axes).max() > 1e-10):
                raise AbaqusInpError(f"{location}: *TRANSFORM: the node {node} of {name!r} has another system by the "
                                     f"*TRANSFORM of {first!r}: one per node (the rule of the format)")
        if kind == "R":
            frames[f"{name}_FRAME"] = {"origin": (0.0, 0.0, 0.0), "axes": axes}
            node_frames[f"{name}_FRAME"] = ids
    return frames, node_frames, {node: name for node, (name, _) in turned.items()}


def _read_setup(deferred, report, node_sets, element_sets, surfaces, node_ids, blocks,
                element_types, instances, part_deck, assembly_offsets, turned=None) -> dict:
    """``DeckData.setup`` of the keywords ``deferred`` (`_abaqus_setup.translate`): the sets
    and surfaces that its cards write are added to ``node_sets``, ``element_sets`` and
    ``surfaces``; each keyword not taken, or taken in part, is reported once, its reasons
    joined (the others leave ``unsupported``)."""
    continuum, every = set(), set()
    planar_only = True
    for key, (neutral, ids, connectivities) in blocks.items():
        every.update(n for row in connectivities for n in row)
        if key[:3] in _abaqus_setup._CONTINUUM:
            continuum.update(n for row in connectivities for n in row)
            planar_only = planar_only and key[:3] in _FAMILIES

    def face_of(eid, label):
        key, neutral = element_types[eid]
        table = (EDGE_LABELS if key[:3] in _FAMILIES else FACE_LABELS).get(neutral, {})
        return table.get(label)

    sets = _abaqus_setup.Sets(
        node_sets, element_sets, surfaces, instances, assembly_offsets, part_deck,
        set(int(i) for i in node_ids), element_types, face_of, continuum,
        2 if planar_only and continuum else 3, element_nodes=every, turned=turned or {})
    reasons = {}

    def note(kw, text):
        reasons.setdefault(id(kw), (kw, []))[1].append(text)

    setup = _abaqus_setup.translate(deferred, sets, PLANAR_HYPOTHESES, note)
    for card in deferred:
        if id(card.kw) in reasons:
            kw, texts = reasons[id(card.kw)]
            report("*" + kw.name, kw.location, "; ".join(dict.fromkeys(texts)))
    return setup


def _material_value(text):
    """A field of a data line of a material option: its float, or the text as written."""
    try:
        return float(text.replace("D", "E").replace("d", "e"))
    except ValueError:
        return text


def _materials(materials_read, sections, element_sets, instance_order, instances_by_key):
    """``DeckData.materials``: each ``*MATERIAL`` (in the order of the file) under its name as
    written, card ``"MATERIAL"``, its options (keyword line without ``*``, parameters as written ->
    the numbers of its data lines), and the element sets of the sections that name it: the
    ``ELSET`` as is at model level, ``<instance>.<ELSET>`` for each instance of the part of a
    section in a part, and for the instance of a section in an instance (names compared in upper
    case, as Abaqus does)."""
    by_upper = {set_name.upper(): set_name for set_name in element_sets}
    out = {}
    for key, material in materials_read.items():
        found = []
        for scope, elset, name in sections:
            if name.upper() != key:
                continue
            if scope is None:
                candidates = [elset]
            elif scope[0] == "instance":
                candidates = [scope[1] + "." + elset]
            else:
                candidates = [instance + "." + elset for instance in instance_order
                              if instances_by_key[instance.upper()]["part_key"] == scope[1]]
            for candidate in candidates:
                set_name = by_upper.get(candidate.upper())
                if set_name is not None and set_name not in found:
                    found.append(set_name)
        out[material["name"]] = {"card": "MATERIAL", "constants": material["constants"],
                                 "element_sets": found, "location": material["location"]}
    return out
