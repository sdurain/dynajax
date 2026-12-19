"""Nastran / OptiStruct mesh reader -> ``DeckData`` (WP36, batch X2; decision D-018).

From a Nastran deck, dyna_jax reads only **the mesh and its named sets** (D-018): nodes
(coordinates in the basic system), elements by type, property groups ``PID_<n>``, SET1 sets,
nodes of the RBE2 and RBE3, HyperMesh components, and the geometry carried by the element card
(orientation of the beams, coordinate system of the bushes, components of the scalar springs,
ZOFFS offset of the shells). The model setup (materials, properties, values of the springs and
masses, kinematics of the RBE, boundary conditions, loads, Case Control) is not taken: each card
not taken gives an ``UnsupportedCard`` (nothing dropped silently, X5), and the user declares it
with ``dyna_jax.model.Setup`` on the named sets; dyna_jax assembles K and M with its own elements.
The fields of the MAT1 cards are kept as data in ``DeckData.materials`` (:data:`MAT1_FIELDS`,
decision ``2026-12-02-deck-hints.md``), never declared; the other material cards are not read.

Reused component (R12): pyNastran, commit 252eb607 (BSD-3, decision D-005), imported **inside**
``read_nastran``, never at the top of the module: ``import dyna_jax.exchange._nastran`` must work
without pyNastran. pyNastran splits the cards (free fields, small fixed fields of 8 columns,
large fields of 16, continuations, INCLUDE, THRU); this module does no card splitting itself.

Conventions (those of ``dyna_jax.exchange.deck``, to be read in full)
--------------------------------------------------------------------
* Ids: those of the deck, ``np.int64``. Nodes sorted by increasing id.
* Coordinates: ``float64 [N, 3]``, basic coordinate system (the CP coordinate system of a GRID
  is converted on reading, rectangular or not), units of the file (no conversion).
* Output coordinate system CD of a GRID: rectangular (CORD1R, CORD2R) -> ``frames`` and
  ``node_frames`` under the name ``"<coordinate system card>_<CID>"`` (``"CORD2R_5"``);
  cylindrical or spherical -> ``unsupported``.
* Node order of the elements: that of DeckData (VTK, meshio); the quadratic elements with
  mid-side nodes on vertical edges (hex20, wedge15) are permuted by ``NODE_ORDER``; the others
  keep the order of the card.
* Names: property group ``"PID_<pid>"``; set ``"SET1_<sid>"``; nodes of an RBE
  ``"RBE2_<eid>_ind"`` and ``"RBE2_<eid>_dep"`` (likewise for RBE3); value card ``"CONM2"``,
  ``"CELAS2"``, ``"CMASS2"``, ``"CDAMP2"``; HyperMesh component: its name (``"Peau sup"``), or
  ``"COMP_<id>"`` without a name.
* Order of the dicts (``node_sets``, ``element_sets``, ``frames``, ``node_frames``,
  ``units``): sorted keys (``sorted``). Ids of the sets: sorted, without duplicates.
* Location of a card (``UnsupportedCard.location`` and unknown element message):
  ``"<file name without directory>:<line>"``, line counted from 1, first occurrence of the
  keyword in reading order (main file, then included files); not found:
  ``"<main file name>:?"``.

The reader differentiates nothing (rule RD: reading a file has no gradient): NumPy float64 and
int64 arrays.

References: MSC Nastran Quick Reference Guide (GRID, CORD1R, CORD2R, CORD2C, CQUAD4, CTRIA3,
CQUAD8, CTRIA6, CHEXA, CTETRA, CPENTA, CPYRAM, CBAR, CBEAM, CBUSH, CELAS1, CELAS2, CDAMP1,
CDAMP2, CMASS1, CMASS2, CONM2, RBE2, RBE3, SET1, INCLUDE); pyNastran (S. Doyle et al.,
https://github.com/SteveDoyle2/pyNastran, BSD-3); Altair HyperMesh, ``$HMNAME`` and ``$HMMOVE``
comments of the Nastran and OptiStruct interfaces; decision D-018 (docs/hytwin/decisions.md).
No DOI.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData, ElementBlock, UnsupportedCard
from dyna_jax.exchange._options import (check_units, element_options, merge_units,
                                         unknown_element_message)

__all__ = ["NASTRAN_ELEMENTS", "NODE_ORDER", "VALUE_CARDS", "GEOMETRY_CARDS", "MAT1_FIELDS",
           "HyperMeshComponents", "hypermesh_components", "read_nastran"]

#: Element card -> {number of non-empty nodes: neutral type of ``dyna_jax.exchange.deck.ELEMENT_TYPES``}.
#: Scalar springs, dashpots and masses: 1 node = to ground (G2 empty or 0).
#: CBUSH: 1 node = GB empty (to ground). A card absent from the table, or a number of nodes
#: absent from its row (CPYRAM with 13 nodes, CHEXA with incomplete mid-side nodes), is an
#: unknown type.
NASTRAN_ELEMENTS = {
    "CQUAD4": {4: "quad4"}, "CTRIA3": {3: "tri3"}, "CQUAD8": {8: "quad8"}, "CTRIA6": {6: "tri6"},
    "CHEXA": {8: "hex8", 20: "hex20"}, "CTETRA": {4: "tet4", 10: "tet10"},
    "CPENTA": {6: "wedge6", 15: "wedge15"}, "CPYRAM": {5: "pyramid5"},
    "CBAR": {2: "bar2"}, "CBEAM": {2: "beam2"}, "CBUSH": {1: "bush1", 2: "bush"},
    "CELAS1": {1: "spring1", 2: "spring"}, "CELAS2": {1: "spring1", 2: "spring"},
    "CDAMP1": {1: "damper1", 2: "damper"}, "CDAMP2": {1: "damper1", 2: "damper"},
    "CMASS1": {1: "mass"}, "CMASS2": {1: "mass"}, "CONM2": {1: "mass"},
}

#: Permutation of the Nastran nodes to the DeckData order: ``neutral[i] = nastran[perm[i]]``.
#: Nastran stores the mid-side nodes of the bottom edges, then of the vertical edges, then of
#: the top edges; DeckData (VTK): bottom, top, then vertical. The other types keep the order of
#: the card (10-node CTETRA, CQUAD8, CTRIA6: same order in both; wedge: G1 G2 G3 at the
#: bottom, G4 above G1, as in DeckData).
NODE_ORDER = {
    "hex20": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15),
    "wedge15": (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11),
}

#: The fields of a MAT1 card that ``DeckData.materials`` keeps, by their name in the Nastran Quick
#: Reference Guide, in the order of the card -> the attribute of pyNastran's MAT1 (an empty E, G or
#: NU is computed from the two others, as Nastran does; the other empty fields are 0).
MAT1_FIELDS = {"E": "e", "G": "g", "NU": "nu", "RHO": "rho", "A": "a", "TREF": "tref", "GE": "ge",
               "ST": "St", "SC": "Sc", "SS": "Ss", "MCSID": "mcsid"}
#: The attributes of a property that name its materials (PSOLID, PSHELL, PBAR...; a PCOMP: ``mids``).
_PROPERTY_MATERIALS = ("mid", "mid1", "mid2", "mid3", "mid4")

#: Cards whose physical value is on the element card (D-018 point 1) -> what is not read.
#: Their elements have no property group (``property=None``) and go to
#: ``element_sets[<card>]``.
VALUE_CARDS = {"CONM2": "mass, inertia and offset", "CELAS2": "stiffness",
               "CMASS2": "mass", "CDAMP2": "damping"}

#: Geometry cards that are read (or consumed by pyNastran): never reported as not read. The
#: element cards that are read, RBE2 and RBE3 are not reported here either (own report).
GEOMETRY_CARDS = frozenset({"GRID", "CORD1R", "CORD2R", "CORD1C", "CORD2C", "CORD1S", "CORD2S",
                            "ENDDATA", "INCLUDE", "SET1"})


@dataclass
class HyperMeshComponents:
    """What the HyperMesh comments of a file say about the components (provided; do not
    modify).

    Attributes
    ----------
    names : dict[int, str]
        ``{component id: name}`` for each line ``$HMNAME COMP <id>"<name>"`` (name stripped
        of surrounding blanks; a second line with the same id replaces the first).
    moves : dict[int, list[int]]
        ``{component id: element ids}`` of the ``$HMMOVE`` blocks, ``THRU`` ranges expanded,
        in file order, duplicates kept; several blocks with the same id are concatenated.
    properties : dict[int, int]
        ``{component id: PID}`` when the line ``$HMNAME COMP`` carries an integer after the
        name (``$HMNAME COMP 13"Raidisseur" 4 "prop4" 4``: PID 4).
    """

    names: dict = field(default_factory=dict)
    moves: dict = field(default_factory=dict)
    properties: dict = field(default_factory=dict)


def hypermesh_components(lines) -> HyperMeshComponents:
    """Read the HyperMesh component comments in the lines of a deck file.

    HyperMesh writes its components as Nastran comments, which pyNastran does not keep: the
    reader therefore rereads each file read as text. Real forms (HyperMesh decks):

        $HMNAME COMP                  12"Peau sup"
        $HMNAME COMP                  13"Raidisseur"       4 "prop4" 4
        $HMMOVE       12
        $            111THRU         113    1001

    Rules, line by line (line ending ``\\r\\n`` removed):

    1. ``$HMNAME COMP <id> "<name>" [rest]``: regular expression (case ignored)
       ``^\\$HMNAME\\s+COMP\\s+(\\d+)\\s*"([^"]*)"(.*)$`` (the quote may touch the id).
       ``names[id] = name.strip()``. If the rest starts with an integer (``^\\s*(\\d+)``),
       ``properties[id]`` = this integer. The other ``$HMNAME`` lines (PROP, MAT, LOADCOL...)
       are ignored.
    2. ``$HMMOVE <id>`` (expression ``^\\$HMMOVE\\s+(\\d+)\\s*$``, case ignored) opens a block:
       ``moves.setdefault(id, [])``. The following lines made of ``$`` then only integers,
       ``THRU`` (case ignored) and blanks (expression ``^\\$(\\s*(\\d+|THRU))+\\s*$``) are its
       continuations; the first line that is not one closes the block and is read normally
       (it may open another block).
    3. Tokens of a continuation: ``re.findall(r"\\d+|THRU", line[1:], re.I)`` (``111THRU``
       gives ``111`` and ``THRU``). An integer is appended to the list; ``a THRU b`` appends
       a+1, ..., b after a (already appended); a decreasing range (b < a) appends nothing; a
       ``THRU`` at the end of a line, or without an integer before it in the block, is
       ignored.

    Parameters
    ----------
    lines : iterable of str (lines already decoded, with or without line ending).

    Returns
    -------
    HyperMeshComponents.

    Example: the four lines above give ``names = {12: "Peau sup", 13:
    "Raidisseur"}``, ``properties = {13: 4}``, ``moves = {12: [111, 112, 113, 1001]}``.
    """
    info = HyperMeshComponents()
    name_re = re.compile(r'^\$HMNAME\s+COMP\s+(\d+)\s*"([^"]*)"(.*)$', re.I)
    pid_re = re.compile(r"^\s*(\d+)")
    move_re = re.compile(r"^\$HMMOVE\s+(\d+)\s*$", re.I)
    continuation_re = re.compile(r"^\$(\s*(\d+|THRU))+\s*$", re.I)
    current = None
    last = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        if current is not None and continuation_re.match(line):
            pending = None
            for token in re.findall(r"\d+|THRU", line[1:], re.I):
                if token.upper() == "THRU":
                    pending = last
                    continue
                number = int(token)
                if pending is not None:
                    current.extend(range(pending + 1, number + 1))    # nothing if decreasing
                    pending = None
                else:
                    current.append(number)
                last = number
            continue
        current = None
        found = name_re.match(line)
        if found:
            cid = int(found.group(1))
            info.names[cid] = found.group(2).strip()
            pid = pid_re.match(found.group(3))
            if pid:
                info.properties[cid] = int(pid.group(1))
            continue
        found = move_re.match(line)
        if found:
            current = info.moves.setdefault(int(found.group(1)), [])
            last = None
    return info


def read_nastran(path, *, units=None, element_map=None, skip_elements=None, encoding="latin-1"):
    """Read the mesh of a Nastran or OptiStruct deck and return a ``DeckData`` (D-018).

    Parameters
    ----------
    path : str or os.PathLike. Complete deck (with ``BEGIN BULK``) or a file of cards only.
    units : None, str or dict (keyword). The Nastran format does not state the length unit:
        it is mandatory. ``"mm"`` means ``{"length": "mm"}``; a dict has keys from
        ``dyna_jax.exchange.deck.UNIT_KEYS`` and non-empty string values. Copied into
        ``DeckData.units`` (keys sorted); the coordinates are never converted.
    element_map : None or dict {file type: neutral type} (keyword). Reads an unknown type as
        this neutral type, when its geometry is that of the neutral type (same number of
        nodes, order of the card). A type the reader can read is not affected (key without
        effect).
    skip_elements : None or collection (set, frozenset, list, tuple) of types (keyword).
        Skips these elements (known or not): absent from the blocks and from the sets,
        reported.
    encoding : str (keyword), encoding of the files (HyperMesh writes accented names).

    A "type" is named by its card (``"CQUADR"``, ``"CHEXA"``); a card of the table with a
    number of non-empty nodes outside its row is named ``"<card>/<n>"`` (``"CPYRAM/13"``).
    ``skip_elements`` accepts both forms (``{"CHEXA"}`` skips every CHEXA).

    Steps (one private function per step is advised)
    ------------------------------------------------
    1. Options (text shared by the readers, work package sheet FICHE_WP36.md section 3.6,
       written in ``_options.py``):``element_map`` not a dict -> TypeError; key not a
       non-empty string -> TypeError; value outside ``ELEMENT_TYPES`` -> ValueError that
       lists the neutral types; ``skip_elements`` a single string, not iterable, or item not
       a non-empty string -> TypeError; a type in both -> ValueError. ``units``: wrong type
       -> TypeError; key outside ``UNIT_KEYS`` -> ValueError; without ``"length"`` ->
       ValueError with the message of the sheet (3.6), which cites ``units=``.
    2. ``Path(path)``; not a file -> ``FileNotFoundError`` that names the path. Read the text
       (``encoding``); ``punch = True`` if no line matches ``^\\s*BEGIN\\s+BULK`` (case
       ignored).
    3. pyNastran (sheet 3.2 and pitfalls 3.7): set ``USER`` if it is missing;
       ``BDF(debug=None, log=SimpleLogger(level="warning", log_func=...))`` that captures the
       ``ERROR`` messages; ``read_bdf(str(path), xref=False, punch=punch,
       encoding=encoding)``. Missing INCLUDE (OSError from pyNastran) ->
       ``FileNotFoundError``; other exception -> ``ValueError`` that names the file; a
       captured ``ERROR`` message that contains ``duplicate`` (duplicate GRID or element) ->
       ``ValueError``. Then ``cross_reference`` of the nodes and coordinate systems only
       (``xref_nodes=True``, all the other ``xref_*=False``); failure -> ``ValueError``.
       Always (``finally``): delete ``pyNastran_crash.bdf`` (current directory) and
       ``pyNastran_include_error.bdf`` (directory of the deck) if they did not exist before
       the call.
    4. Files read: ``model.active_filenames`` (main file first). Scan their text (sheet 3.3):
       first occurrence of each card keyword, and lines of the HyperMesh comments.
    5. Nodes: sorted ids; ``get_position()`` of each GRID (basic); CD coordinate systems
       (conventions of the module): ``frames[name] = {"origin": (x, y, z) as floats, "axes":
       Tensor [3, 3] float64}`` (rows = axes in basic: ``coord.beta()``);
       ``node_frames[name]`` = sorted ids; CD 0, empty or -1: nothing. GRID with a
       non-rectangular CD: a single ``UnsupportedCard("GRID", <first GRID>, reason,
       count=<number of these GRID>)``, reason = ``"<k> GRID with a non-rectangular output
       coordinate system CD (<sorted names>): coordinate system not read; dyna_jax.model.Setup
       expresses the DOFs of every node in the global axes"``.
    6. Elements: ``model.elements`` and ``model.masses`` (CONM2, CMASS), by increasing id.
       Non-empty nodes (neither None nor 0): ``nid`` for CONM2, ``nodes`` for CELAS, CDAMP,
       CMASS, ``node_ids`` otherwise. ``skip_elements`` first: the key ``<card>`` skips all
       the elements of this card, the key ``<card>/<n>`` only those with n non-empty nodes;
       if both are given, the element is counted under ``<card>``. Then: a scalar element
       (CELAS, CDAMP, CMASS) one of whose nodes is a SPOINT (``model.spoints``, not a GRID)
       -> ``ValueError`` that names the card, the element and the SPOINT and says to convert
       it to a GRID in the mesher. Type: table, otherwise ``element_map`` (only the exact key
       counts), otherwise unknown. Unknown: ``ValueError`` (message of sheet 3.6, one
       sentence per unknown type, sorted, joined by ``"\\n"``) before building anything.
       Skipped: one ``UnsupportedCard`` per key (sheet 3.6).
    7. Blocks: one ``ElementBlock`` per (neutral type, card, property), in the order of their
       first element (increasing ids); ``property = "PID_<pid>"`` (``pid`` of the card),
       ``None`` for the cards of ``VALUE_CARDS`` and for a ``pid`` that is absent or <= 0
       (CONROD: pyNastran returns a negative pid), without a PID set; nodes in the order of
       the card (the Nastran orientation is that of DeckData: positive volume);
       ``source_type`` = card; nodes permuted by ``NODE_ORDER`` (types of the table only; a
       type of ``element_map`` keeps the order of the card and ``data = {}``).
       ``element_sets["PID_<pid>"]`` = its elements; ``element_sets[<card>]`` for the cards
       of ``VALUE_CARDS``.
    8. ``data`` of the blocks (sheet 3.4): CBAR, CBEAM ``"orientation"`` [n, 3]; CBUSH
       ``"frame"`` [n, 3, 3]; CELAS1, CELAS2, CDAMP1, CDAMP2, CMASS1, CMASS2 ``"components"``
       [n, 2] int64 (C1, C2 as on the card, 0 if empty, not permuted: a one-node element has
       as component whichever of the two is not 0); CQUAD4, CTRIA3, CQUAD8, CTRIA6
       ``"offset"`` [n] float64 (ZOFFS, 0.0 if empty); others: ``{}``. Every coordinate system
       error (neither X nor G0, non-rectangular CID or CD coordinate system, CBUSH to ground
       without CID or without vector, zero length, and the orientation error of
       ``beam_frames``: v zero or parallel to the axis) is a ``ValueError`` whose message
       contains the card and the id of the element (``"CBUSH 22"``) and says what to do.
       CBAR and CBEAM whose WA or WB is not zero, or whose PA or PB is not 0: one
       ``UnsupportedCard(<card>, ..., count=<k>)``, reason ``"<k> <card> with offset WA/WB or
       pin flags PA/PB: offset and pin flags not read (dyna_jax.model.Setup has no beam
       element)"``. The other
       fields of the cards read that are not read (THETA, MCID, T1 to T4, OCID, S, SA, SB)
       are not reported (the rule applies per card).
    9. RBE2, RBE3 (``model.rigid_elements``; the other types of this table are cards not
       read): ``node_sets["<type>_<eid>_ind"]`` = ``independent_nodes``,
       ``node_sets["<type>_<eid>_dep"]`` = ``dependent_nodes`` (sorted, without duplicates);
       one ``UnsupportedCard`` per type, reason ``"<k> <type>: nodes stored in
       <type>_<eid>_ind and <type>_<eid>_dep; DOFs (CM) and weights not read
       (dyna_jax.model.Setup has no joint declaration)"``.
    10. SET1 (``model.sets``): ids (THRU expanded by pyNastran) all GRID ->
        ``node_sets["SET1_<sid>"]``; otherwise all kept elements ->
        ``element_sets["SET1_<sid>"]``; otherwise (or empty): not read; these SET1 give a
        single ``UnsupportedCard("SET1", ..., count=<number of SET1>)``.
    11. HyperMesh components (sheet 3.5): ``hypermesh_components`` on each file read,
        merged; element sets; ``assemblies``.
    12. Cards not read: for each keyword of ``model.card_count`` (alphabetical order)
        outside ``GEOMETRY_CARDS``, RBE2, RBE3 and the element cards of step 6:
        ``UnsupportedCard(card, location, reason, count=card_count[card])``, reason
        ``"<n> <card>: not read (model setup, D-018); declare it with dyna_jax.model.Setup on
        the named sets"`` (MAT1: its fields are in ``DeckData.materials``). Then, for each card
        of ``VALUE_CARDS`` present: reason ``"<n> <card>: <VALUE_CARDS[card]> not read (set
        <card>); dyna_jax.model.Setup has no such element: drop them with
        skip_elements={'<card>'}"``,
        count = number of elements of this card.
    13. Materials: ``DeckData.materials["MAT_<mid>"]`` for each MAT1, in increasing MID: card
        ``"MAT1"``, ``constants`` = the fields of :data:`MAT1_FIELDS` as Nastran reads them (an
        empty E, G or NU from the two others, the other empty fields 0), ``element_sets``
        = the ``PID_<pid>`` of the properties that name the MID (and have kept elements),
        ``location`` = its MAT1 card.
    14. ``DeckData(node_ids, coords, elements=..., node_sets=..., element_sets=..., units=...,
        unsupported=..., source={"format": "nastran-bdf", "path": str(path), "files":
        [included files, without the main one, names given by pyNastran]}, frames=...,
        node_frames=..., assemblies=...)``.

    Returns
    -------
    DeckData; ``check()`` is empty on a consistent deck. Two readings of the same file are
    equal in the sense of ``dyna_jax.exchange.deck.same``; the file is not modified; nothing
    is written to disk.

    Raises
    ------
    FileNotFoundError: missing file or INCLUDE.
    TypeError, ValueError: wrong options (step 1).
    ValueError: unreadable deck, duplicate id, inconsistent coordinate system, unknown
    element type (message of D-018 point 5), SPOINT in a scalar element, coordinate system
    error of a CBAR, CBEAM or CBUSH (step 8: the message contains the card and the id of the
    element, and says what to do).
    """
    type_map, skipped = element_options(element_map, skip_elements)
    given_units = check_units(units, fmt="Nastran")
    deck_path = Path(path)
    deck_units = merge_units({}, given_units, fmt="Nastran", name=deck_path.name)
    if not deck_path.is_file():
        raise FileNotFoundError(f"Nastran: file not found: {deck_path}")
    main_lines = _file_lines(deck_path, encoding)
    punch = not any(re.match(r"\s*BEGIN\s+BULK", line, re.I) for line in main_lines)
    model = _open_deck(deck_path, encoding, punch)
    locations, files = _scan_files(model.active_filenames, encoding, deck_path)
    name = deck_path.name
    unsupported = []

    # --- step 5: nodes (positions in basic) and output coordinate systems CD
    grid_ids = sorted(int(i) for i in model.nodes)
    xyz = np.array([_node_position(model, i) for i in grid_ids], dtype="float64")
    node_ids = np.asarray(grid_ids, dtype=np.int64)
    coords = np.asarray(xyz + 0.0, dtype=np.float64)
    frames, node_frames, cd_non_rect = {}, {}, []
    cd_names = set()
    for nid in grid_ids:
        cd = int(model.nodes[nid].cd or 0)
        if cd <= 0:
            continue
        coord = model.coords[cd]
        key = f"{coord.type}_{cd}"
        if coord.type in ("CORD1R", "CORD2R"):
            frames[key] = _rect_frame(coord)
            node_frames.setdefault(key, []).append(nid)
        else:
            cd_non_rect.append(nid)
            cd_names.add(key)
    if cd_non_rect:
        unsupported.append(UnsupportedCard(
            "GRID", _location(locations, "GRID", name),
            f"{len(cd_non_rect)} GRID with a non-rectangular output coordinate system CD "
            f"({', '.join(sorted(cd_names))}): coordinate system not read; dyna_jax.model.Setup "
            "expresses the DOFs of every node in the global axes", count=len(cd_non_rect)))
    node_frames = {key: _int64(ids) for key, ids in node_frames.items()}

    # --- steps 6 to 8: elements, blocks, property groups, geometry of the cards
    seen_cards, unknown, read_types, skipped_counts, kept = set(), {}, set(), {}, []
    for eid in sorted(set(model.elements) | set(model.masses)):
        elem = model.elements[eid] if eid in model.elements else model.masses[eid]
        card = elem.type
        seen_cards.add(card)
        nodes = _element_nodes(elem, card)
        if card in skipped:
            _count_skipped(skipped_counts, card, locations, name)
            continue
        if f"{card}/{len(nodes)}" in skipped:
            _count_skipped(skipped_counts, f"{card}/{len(nodes)}", locations, name)
            continue
        if card in _SCALAR_CARDS:
            points = [i for i in nodes if i in model.spoints]
            if points:
                raise ValueError(
                    f"{card} {eid}: node {points[0]} is a SPOINT (scalar point, not a GRID); "
                    "convert it to a GRID in the mesher")
        table = NASTRAN_ELEMENTS.get(card)
        if table is not None and len(nodes) in table:
            neutral, key, permute = table[len(nodes)], card, True
        else:
            key = card if table is None else f"{card}/{len(nodes)}"
            neutral, permute = type_map.get(key), False
            if neutral is None:
                k, where = unknown.get(key, (0, _location(locations, card, name)))
                unknown[key] = (k + 1, where)
                continue
            if ELEMENT_TYPES[neutral] != len(nodes):
                raise ValueError(
                    f"{card} {eid}: element_map reads {key!r} as {neutral}, but the card has "
                    f"{len(nodes)} nodes and a {neutral} expects {ELEMENT_TYPES[neutral]}; "
                    "fix element_map or the card")
        read_types.add(key)
        pid = int(getattr(elem, "pid", 0) or 0)
        prop = None if card in VALUE_CARDS else (f"PID_{pid}" if pid > 0 else None)
        kept.append((eid, card, nodes, neutral, prop, key, permute, elem))
    if unknown:
        raise ValueError(unknown_element_message("Nastran", unknown, read_types))
    for key, (k, where) in skipped_counts.items():
        unsupported.append(UnsupportedCard(
            key, where, f"{k} element(s) {key} skipped by skip_elements: absent from the mesh "
            "and from the sets", count=k))

    blocks, order, offset_counts = {}, [], {}
    for eid, card, nodes, neutral, prop, source, permute, elem in kept:
        key = (neutral, card, prop)
        if key not in blocks:
            blocks[key] = {"ids": [], "conn": [], "data": {}}
            order.append(key)
        block = blocks[key]
        connectivity = [nodes[p] for p in NODE_ORDER[neutral]] \
            if permute and neutral in NODE_ORDER else list(nodes)
        block["ids"].append(eid)
        block["conn"].append(connectivity)
        if card in ("CBAR", "CBEAM"):
            orientation = _orientation(model, elem, card, eid)
            block["data"].setdefault("orientation", []).append(orientation)
            if _has_offset_or_release(elem):
                offset_counts[card] = offset_counts.get(card, 0) + 1
        elif card == "CBUSH":
            block["data"].setdefault("frame", []).append(_bush_frame(model, elem, eid))
        elif card in _SCALAR_CARDS:
            block["data"].setdefault("components", []).append(_components(elem))
        elif card in ("CQUAD4", "CTRIA3", "CQUAD8", "CTRIA6"):
            block["data"].setdefault("offset", []).append(float(elem.zoffset or 0.0))
    for card in sorted(offset_counts):
        k = offset_counts[card]
        unsupported.append(UnsupportedCard(
            card, _location(locations, card, name),
            f"{k} {card} with offset WA/WB or pin flags PA/PB: offset and pin flags not read "
            "(dyna_jax.model.Setup has no beam element)", count=k))

    elements, pid_ids, card_ids = [], {}, {}
    for key in order:
        neutral, card, prop = key
        block = blocks[key]
        data = {}
        for field_name in ("orientation", "frame"):
            if field_name in block["data"]:
                data[field_name] = np.asarray(np.stack(block["data"][field_name]) + 0.0,
                                              dtype=np.float64)
        if "components" in block["data"]:
            data["components"] = np.asarray(block["data"]["components"], dtype=np.int64)
        if "offset" in block["data"]:
            data["offset"] = np.asarray(np.array(block["data"]["offset"]) + 0.0,
                                        dtype=np.float64)
        elements.append(ElementBlock(type=neutral, ids=_int64(block["ids"]),
                                     connectivity=np.asarray(block["conn"], dtype=np.int64),
                                     property=prop, source_type=card, data=data))
        if prop is not None:
            pid_ids.setdefault(prop, []).extend(block["ids"])
        if card in VALUE_CARDS:
            card_ids.setdefault(card, []).extend(block["ids"])
    kept_ids = {int(i) for block in blocks.values() for i in block["ids"]}
    element_sets = {set_name: _int64(ids) for set_name, ids in pid_ids.items()}
    element_sets.update({card: _int64(ids) for card, ids in card_ids.items()})

    # --- step 9: RBE2 and RBE3 (independent and dependent nodes)
    node_sets, rbe_counts = {}, {}
    for eid in sorted(model.rigid_elements):
        rigid = model.rigid_elements[eid]
        if rigid.type not in ("RBE2", "RBE3"):
            continue
        typ = rigid.type
        rbe_counts[typ] = rbe_counts.get(typ, 0) + 1
        node_sets[f"{typ}_{eid}_ind"] = _int64(sorted({int(i) for i in rigid.independent_nodes}))
        node_sets[f"{typ}_{eid}_dep"] = _int64(sorted({int(i) for i in rigid.dependent_nodes}))
    for typ in sorted(rbe_counts):
        k = rbe_counts[typ]
        unsupported.append(UnsupportedCard(
            typ, _location(locations, typ, name),
            f"{k} {typ}: nodes stored in {typ}_<eid>_ind and {typ}_<eid>_dep; DOFs (CM) and "
            "weights not read (dyna_jax.model.Setup has no joint declaration)", count=k))

    # --- step 10: SET1 (nodes, or kept elements; otherwise reported)
    grid_id_set = set(grid_ids)
    set1_not_read = 0
    for sid in sorted(model.sets):
        set_card = model.sets[sid]
        if set_card.type != "SET1":
            continue
        ids = [int(i) for i in set_card.ids]
        if ids and all(i in grid_id_set for i in ids):
            node_sets[f"SET1_{sid}"] = _int64(sorted(set(ids)))
        elif ids and all(i in kept_ids for i in ids):
            element_sets[f"SET1_{sid}"] = _int64(sorted(set(ids)))
        else:
            set1_not_read += 1
    if set1_not_read:
        unsupported.append(UnsupportedCard(
            "SET1", _location(locations, "SET1", name),
            f"{set1_not_read} SET1 neither all nodes nor all kept elements: no set; make them in "
            "dyna_jax (Mesh.with_sets)", count=set1_not_read))

    # --- step 11: HyperMesh components and assembly
    info = HyperMeshComponents()
    for _file_name, lines in files:
        chunk = hypermesh_components(lines)
        info.names.update(chunk.names)
        info.properties.update(chunk.properties)
        for cid, ids in chunk.moves.items():
            info.moves.setdefault(cid, []).extend(ids)
    kept_pids = {int(prop[4:]): list(ids) for prop, ids in pid_ids.items()}
    outside, empty_components, components = 0, [], []
    component_sets = {}
    for cid in sorted(set(info.names) | set(info.moves)):
        component_name = info.names.get(cid, f"COMP_{cid}")
        if cid in info.moves:
            raw_ids = list(info.moves[cid])
        elif cid in info.properties:
            raw_ids = list(kept_pids.get(info.properties[cid], []))
        else:
            raw_ids = []
        kept_in_component = sorted(set(raw_ids) & kept_ids)
        outside += len(set(raw_ids) - kept_ids)
        if kept_in_component:
            component_sets.setdefault(component_name, []).extend(kept_in_component)
            components.append(component_name)
        else:
            empty_components.append(component_name)
    for component_name, ids in component_sets.items():
        element_sets[component_name] = _int64(sorted(set(ids)))
    if outside:
        unsupported.append(UnsupportedCard(
            "$HMMOVE", _location(locations, "$HMMOVE", name),
            f"{outside} HyperMesh component id(s) outside the elements read (RBE, skipped or "
            "absent elements): removed from the sets", count=outside))
    if empty_components:
        unsupported.append(UnsupportedCard(
            "$HMNAME COMP", _location(locations, "$HMNAME COMP", name),
            f"{len(empty_components)} HyperMesh component(s) without an element read "
            f"({', '.join(empty_components)}): no set", count=len(empty_components)))
    assemblies = {}
    if components:
        root = deck_path.stem
        if root in element_sets or root in node_sets:
            root += "_assembly"
        seen = []
        for component_name in components:
            if component_name not in seen:
                seen.append(component_name)
        assemblies[root] = seen

    # --- step 12: cards not read
    for card in sorted(model.card_count):
        if card in GEOMETRY_CARDS or card in ("RBE2", "RBE3") or card in seen_cards:
            continue
        k = model.card_count[card]
        if card == "MAT1":
            reason = (f"{k} MAT1: material constants, read into DeckData.materials as Nastran reads "
                      "them (the fields of the MAT1, an empty E, G or NU from the two others), not "
                      "declared: declare the materials with dyna_jax.model.Setup.material on the sets "
                      "PID_<n>")
        else:
            reason = (f"{k} {card}: not read (model setup, D-018); declare it with dyna_jax.model.Setup "
                      "on the named sets")
        unsupported.append(UnsupportedCard(card, _location(locations, card, name), reason, count=k))
    for card, what in VALUE_CARDS.items():
        ids = card_ids.get(card)
        if not ids:
            continue
        unsupported.append(UnsupportedCard(
            card, _location(locations, card, name),
            f"{len(ids)} {card}: {what} not read (set {card}); dyna_jax.model.Setup has no such "
            f"element: drop them with skip_elements={{'{card}'}}",
            count=len(ids)))

    # --- step 13: the MAT1 as data
    materials = _materials(model, element_sets, files, name)

    main_file = os.path.abspath(deck_path)
    included = [str(f) for f in model.active_filenames if os.path.abspath(str(f)) != main_file]
    return DeckData(
        node_ids, coords, elements=elements,
        node_sets=dict(sorted(node_sets.items())),
        element_sets=dict(sorted(element_sets.items())),
        units=deck_units, unsupported=unsupported,
        source={"format": "nastran-bdf", "path": str(path), "files": included},
        frames=dict(sorted(frames.items())),
        node_frames=dict(sorted(node_frames.items())),
        assemblies=assemblies, materials=materials)


# ------------------------------------------------------------------ private helpers
# The options (sheet 3.6: element_map, skip_elements, units) and the R5 message are shared by
# the mesh readers: dyna_jax/exchange/_options.py.
#: Scalar element cards: a SPOINT is refused in them (step 6).
_SCALAR_CARDS = frozenset({"CELAS1", "CELAS2", "CDAMP1", "CDAMP2", "CMASS1", "CMASS2"})


def _int64(ids):
    """int64 array, sorted, without duplicates."""
    return np.asarray(sorted({int(i) for i in ids}), dtype=np.int64)


def _materials(model, element_sets, files, main_name):
    """``DeckData.materials`` of the MAT1 cards (step 13): ``MAT_<mid>`` in increasing MID."""
    mids = sorted(mid for mid, card in model.materials.items() if card.type == "MAT1")
    if not mids:
        return {}
    users = {}                                 # MID -> the PID_<pid> sets of its properties
    for pid in sorted(model.properties):
        prop = model.properties[pid]
        named = [getattr(prop, attribute, None) for attribute in _PROPERTY_MATERIALS]
        named += list(getattr(prop, "mids", None) or [])
        for mid in {int(m) for m in named if isinstance(m, (int, np.integer)) and m > 0}:
            if f"PID_{pid}" in element_sets:
                users.setdefault(mid, []).append(f"PID_{pid}")
    where = _card_lines("MAT1", files)
    out = {}
    for mid in mids:
        card = model.materials[mid]
        constants = {}
        for label, attribute in MAT1_FIELDS.items():
            value = getattr(card, attribute, None)
            if value is not None:
                constants[label] = int(value) if label == "MCSID" else float(value)
        out[f"MAT_{mid}"] = {"card": "MAT1", "constants": constants, "element_sets": users.get(mid, []),
                             "location": where.get(mid, f"{main_name}:?")}
    return out


def _card_lines(card, files):
    """{id: "file:line"} of the cards ``card`` (their first field after the keyword), in the files read
    (free fields separated by commas, small fixed fields of 8 columns, large ones of 16 after a ``*``)."""
    out = {}
    for file_name, lines in files:
        for i, line in enumerate(lines):
            if not line[:len(card)].upper() == card or line.startswith("$"):
                continue
            if "," in line[:8]:
                fields = line.split(",")
                keyword, first = fields[0], fields[1] if len(fields) > 1 else ""
            else:
                keyword = line[:8]
                first = line[8:24] if keyword.strip().endswith("*") else line[8:16]
            if keyword.strip().rstrip("*").upper() != card:
                continue
            try:
                out.setdefault(int(first.strip()), f"{file_name}:{i + 1}")
            except ValueError:
                continue
    return out


def _file_lines(path, encoding):
    """The lines of a file, split (line endings removed)."""
    with open(path, "r", encoding=encoding) as stream:
        return stream.read().splitlines()


def _location(locations, card, main_name):
    """``file:line`` of the first occurrence of a card; ``<main file>:?`` if not found."""
    return locations.get(card, f"{main_name}:?")


def _node_position(model, nid):
    """Coordinates of a GRID in the basic system (position converted by pyNastran)."""
    return np.asarray(model.nodes[nid].get_position(), dtype="float64")


def _rect_frame(coord):
    """``frames`` entry of a rectangular coordinate system: origin and axes (rows of
    ``beta()``)."""
    axes = np.asarray(coord.beta(), dtype="float64")
    origin = tuple(float(v) for v in np.asarray(coord.origin, dtype="float64"))
    return {"origin": origin,
            "axes": np.asarray(axes + 0.0, dtype=np.float64)}


def _element_nodes(elem, card):
    """Non-empty nodes of an element or a mass (neither None nor 0), in the order of the
    card."""
    if card == "CONM2":
        values = [elem.nid]
    elif card in _SCALAR_CARDS:
        values = list(elem.nodes)
    else:
        values = list(elem.node_ids)
    return [int(i) for i in values if i is not None and int(i) != 0]


def _count_skipped(counts, key, locations, main_name):
    """Count an element skipped by ``skip_elements``, under its exact key."""
    k, where = counts.get(key, (0, _location(locations, key.split("/")[0], main_name)))
    counts[key] = (k + 1, where)


def _open_deck(path, encoding, punch):
    """Open the deck with pyNastran (sheet 3.2 and 3.7); leave nothing on disk."""
    if not any(os.environ.get(var) for var in ("LOGNAME", "USER", "LNAME", "USERNAME")):
        os.environ["USER"] = "hytwin"
    from cpylog import SimpleLogger
    from pyNastran.bdf.bdf import BDF
    from pyNastran.bdf.bdf_interface.attributes import map_update

    class BDFHytwin(BDF):
        """BDF whose main file is read in ``encoding`` (fixes a defect of 252eb607)."""

        def _parse_primary_file_header(self, bdf_filename):
            """Reread the header of the main file with the requested encoding."""
            with open(bdf_filename, "r", encoding=self._encoding, errors="replace") as stream:
                lines = stream.readlines()
            self._check_pynastran_header(lines, check_header=True)
            map_update(self, self.nastran_format)

    duplicates = []

    def on_log(typ, _file, _line, message):
        if typ == "ERROR" and "duplicate" in message:
            duplicates.append(message.split("\n", 1)[0])

    watched = [Path("pyNastran_crash.bdf"), Path("pyNastran_include_error.bdf"),
               path.parent / "pyNastran_crash.bdf",
               path.parent / "pyNastran_include_error.bdf"]
    existed_before = {p: p.exists() for p in watched}
    try:
        model = BDFHytwin(debug=None, log=SimpleLogger(level="warning", log_func=on_log))
        try:
            model.read_bdf(str(path), xref=False, punch=punch, encoding=encoding)
        except OSError as err:
            raise FileNotFoundError(
                f"Nastran: file or INCLUDE not found ({path}): {err}") from err
        except Exception as err:  # noqa: BLE001 - any failure of pyNastran becomes ValueError
            raise ValueError(f"Nastran: unreadable deck ({path}): "
                             f"{type(err).__name__}: {err}") from err
        if duplicates:
            raise ValueError(f"Nastran: duplicate id ({path}): {duplicates[0]}")
        try:
            model.cross_reference(xref=True, xref_nodes=True, xref_elements=False,
                                  xref_masses=False, xref_rigid_elements=False,
                                  xref_properties=False, xref_materials=False, xref_loads=False,
                                  xref_constraints=False, xref_aero=False, xref_sets=False,
                                  xref_optimization=False)
        except Exception as err:  # noqa: BLE001 - any failure of pyNastran becomes ValueError
            raise ValueError(f"Nastran: inconsistent nodes or coordinate systems ({path}): "
                             f"{type(err).__name__}: {err}") from err
        return model
    finally:
        for watched_path, existed in existed_before.items():
            if not existed and watched_path.exists():
                try:
                    watched_path.unlink()
                except OSError:
                    pass


def _scan_files(paths, encoding, main):
    """First occurrence of the keywords (sheet 3.3); lines of each file read.

    Returns ``(locations, files)``: ``locations`` = {keyword: "file:line"},
    ``files`` = [(name, lines)] in reading order (main file first).
    """
    locations, files = {}, []
    main_path = Path(main)
    for raw in paths:
        file_path = Path(raw)
        lines = _file_lines(file_path, encoding)
        files.append((file_path.name, lines))
        start = 0
        if file_path.resolve() == main_path.resolve():
            for i, line in enumerate(lines):
                if re.match(r"\s*BEGIN\s+BULK", line, re.I):
                    start = i + 1
                    break
        for i in range(start, len(lines)):
            line = lines[i]
            if line.startswith("$"):
                if re.match(r"^\$HMNAME\s+COMP\b", line, re.I):
                    locations.setdefault("$HMNAME COMP", f"{file_path.name}:{i + 1}")
                elif re.match(r"^\$HMMOVE\b", line, re.I):
                    locations.setdefault("$HMMOVE", f"{file_path.name}:{i + 1}")
                continue
            keyword = line.split(",", 1)[0] if "," in line[:8] else line[:8]
            keyword = keyword.split("\t", 1)[0].strip().rstrip("*").upper()
            if re.fullmatch(r"[A-Z][A-Z0-9]*", keyword):
                locations.setdefault(keyword, f"{file_path.name}:{i + 1}")
    return locations, files


def _cd_axes(model, nid, card, eid):
    """Axes of the output coordinate system CD of the GRID ``nid`` (None if CD is 0 or
    empty)."""
    cd = int(model.nodes[nid].cd or 0)
    if cd <= 0:
        return None
    coord = model.coords.get(cd)
    if coord is None or coord.type not in ("CORD1R", "CORD2R"):
        raise ValueError(
            f"{card} {eid}: output coordinate system CD={cd} is not rectangular; convert the "
            "coordinate system in the mesher (dyna_jax reads only rectangular coordinate "
            "systems)")
    return np.asarray(coord.beta(), dtype="float64")


def _orientation(model, elem, card, eid):
    """Orientation vector v, in the basic system, of a CBAR, CBEAM or CBUSH (sheet 3.4)."""
    ga = int(elem.node_ids[0])
    if elem.g0 is not None:
        return _node_position(model, int(elem.g0)) - _node_position(model, ga)
    x = elem.x
    if x is None or any(v is None for v in x):
        raise ValueError(f"{card} {eid}: neither X nor G0; give one of the two on the card")
    v = np.asarray(list(x), dtype="float64")
    offt = getattr(elem, "offt", "") or ""
    if str(offt).upper().startswith("B"):
        return v
    axes = _cd_axes(model, ga, card, eid)
    return v if axes is None else axes.T @ v


def _bush_frame(model, elem, eid):
    """Local coordinate system [3, 3] of a CBUSH (sheet 3.4): axes of the CID, or
    beam_frames."""
    cid = elem.cid
    if cid is not None and int(cid) >= 0:
        cid = int(cid)
        if cid == 0:
            return np.eye(3, dtype="float64")
        coord = model.coords.get(cid)
        if coord is None or coord.type not in ("CORD1R", "CORD2R"):
            raise ValueError(
                f"CBUSH {eid}: coordinate system CID={cid} is not rectangular; convert the "
                "coordinate system in the mesher (dyna_jax reads only rectangular coordinate "
                "systems)")
        return np.asarray(coord.beta(), dtype="float64")
    if len(elem.node_ids) < 2 or elem.node_ids[1] in (None, 0):
        raise ValueError(f"CBUSH {eid}: no node GB and no CID; give CID (coordinate system of "
                         "the bush) on the card")
    v = _orientation(model, elem, "CBUSH", eid)
    xa = np.asarray(_node_position(model, int(elem.node_ids[0])), dtype=np.float64)
    xb = np.asarray(_node_position(model, int(elem.node_ids[1])), dtype=np.float64)
    try:
        return _beam_frame(xa, xb, np.asarray(v + 0.0, dtype=np.float64))
    except ValueError as err:
        raise ValueError(f"CBUSH {eid}: {err}; fix X or G0 (or give CID) on the card") from err


def _beam_frame(xa, xb, v):
    """Local coordinate system [3, 3] (rows e1, e2, e3, right-handed orthonormal) of a beam
    a -> b.

    ``e1 = (xb - xa) / L``; ``w = v - (v . e1) e1``; ``e2 = w / |w|``; ``e3 = e1 x e2``: the
    formula of ``beam_frames`` of hytwin, for a single element. ``v`` need not be normalized
    nor orthogonal to the axis; ``e2 . v > 0``.
    """
    d = xb - xa
    length = np.linalg.norm(d)
    if length <= 1e-12 * max(np.abs(xa).max(), np.abs(xb).max()):
        raise ValueError("zero length: element 0 (L <= 1e-12 max|points|)")
    e1 = d / length
    w = v - (v @ e1) * e1
    if np.linalg.norm(w) <= 1e-8 * np.linalg.norm(v):
        raise ValueError("orientation: zero vector or vector parallel to the beam axis "
                         "(|w| <= 1e-8 |v|)")
    e2 = w / np.linalg.norm(w)
    return np.stack([e1, e2, np.cross(e1, e2)])


def _has_offset_or_release(elem):
    """True if WA or WB is not zero, or if PA or PB is not 0."""
    for attr in ("wa", "wb"):
        value = getattr(elem, attr, None)
        if value is not None and bool((np.asarray(value, dtype="float64") != 0.0).any()):
            return True
    return bool(getattr(elem, "pa", 0)) or bool(getattr(elem, "pb", 0))


def _components(elem):
    """Pair (C1, C2) of a scalar element, 0 for an empty field, not permuted."""
    return [int(getattr(elem, "c1", 0) or 0), int(getattr(elem, "c2", 0) or 0)]
