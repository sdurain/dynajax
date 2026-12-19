"""UNV mesh reader (Universal File, I-DEAS) -> ``DeckData``: nodes, elements, sets (WP139, D-018).

dyna_jax reads the **mesh** of a UNV file and its **named sets** and stores them in
``dyna_jax.exchange.deck.DeckData`` (contract, schema 3: read ``dyna_jax/exchange/deck.py``
first). Datasets read: 164 (units), 2411 (nodes), 2412 (elements, with their property and
material tables), 2467 and 2477 (permanent groups; gmsh writes 2477, read here in the format of
2467: assumption not verified by a source). Any other dataset
(58 for measurements, 151 for the header, 2420 for coordinate systems...) is reported in
``DeckData.unsupported``: nothing is dropped silently (X5).

This module neither assembles nor solves anything: it reads a text file. Nothing is
differentiable. It imports neither ``hytwin_solver.exchange.experiments.uff`` nor
``abaqus_inp`` (sibling work packages of step1: WP07, WP35): the shared rules
(:func:`merge_units`, :func:`element_options`, :func:`unknown_element_message`, section 3.6 of
WP36), copied here during the work package, are pooled in ``dyna_jax/exchange/_options.py``
(private, gate G4) and made public here under the same names. Likewise, the splitting into
datasets (:func:`read_datasets`) is that of ``read_uff``: ``dyna_jax/exchange/_uff_sets.py``
(private, gate G4).

Functions (to write in this order)
----------------------------------
* :func:`read_datasets`: the file as datasets (:class:`UnvDataset`);
* :func:`merge_units`, :func:`element_options`, :func:`unknown_element_message`: rules shared
  by the five mesh readers (``_options.py``);
* :func:`read_unv`: the reader, registered in the registry (``reader`` ``"unv"``,
  ``accepts={"deck"}``, extension ``.unv``).

Format (fixed widths; reference: Universal File Format, SDRC/Siemens, no DOI)
-----------------------------------------------------------------------------
* A dataset: line ``"    -1"``, number line, data lines, line ``"    -1"``.
* 164: line 1 = code, description (20 characters), temperature mode; line 2 = three factors
  (length, force, temperature), exponent ``D`` or ``E``; line 3 = temperature offset. Only
  the first two numbers count (the 4th number of the dataset is the temperature offset). Each
  factor counts the file units per SI unit (SI value = file value / factor: length 1000 for
  mm, force 1000 for mN).
* 2411: per node, line 1 = 4 integers (label, definition coordinate system, DOF coordinate
  system, color), line 2 = 3 reals (x, y, z), exponent ``D`` or ``E``.
* 2412: per element, line 1 = 6 integers (label, descriptor, property table, material table,
  color, number of nodes); for a beam (:data:`BEAM_DESCRIPTORS`), one more line (orientation
  node, sections); then the nodes, 8 per line.
* 2467, 2477: per group, line 1 = 8 integers (the last: number of entities), line 2 = the
  name; then the entities, two per line, 4 integers each (type code, label, 0, 0): code 7 =
  node, 8 = element.
"""

from __future__ import annotations

import numpy as np

import os
from dataclasses import dataclass, field


from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData, ElementBlock, UnsupportedCard
from dyna_jax.exchange._uff_sets import UffSetError, split_sets, strip_cr
from dyna_jax.exchange._options import element_options, merge_units, unknown_element_message

__all__ = ["UnvError", "UnvDataset", "FORMAT", "FORMAT_NAME", "UNV_ELEMENTS", "UNV_NOTES",
           "BEAM_DESCRIPTORS", "READ_DATASETS", "UNV_REASONS", "DEFAULT_REASON", "LENGTH_UNITS",
           "FORCE_UNITS", "read_datasets", "merge_units", "element_options",
           "unknown_element_message", "read_unv"]

# The tables below are given: do not change them (the tests read them).

#: Value of ``DeckData.source["format"]`` (convention of ``dyna_jax.exchange.deck``).
FORMAT = "unv"
#: Name of the format in the shared messages (:func:`merge_units`,
#: :func:`unknown_element_message`).
FORMAT_NAME = "UNV"

_TRI6 = (0, 2, 4, 1, 3, 5)
_QUAD8 = (0, 2, 4, 6, 1, 3, 5, 7)
_TET10 = (0, 2, 4, 9, 1, 3, 5, 6, 7, 8)
_HEX20 = (0, 2, 4, 6, 12, 14, 16, 18, 1, 3, 5, 7, 13, 15, 17, 19, 8, 9, 10, 11)
_WEDGE15 = (0, 2, 4, 9, 11, 13, 1, 3, 5, 10, 12, 14, 6, 7, 8)
#: Element descriptor of dataset 2412 -> (neutral type, permutation or None). The permutation
#: ``p`` gives the nodes of ``DeckData``: ``neutral[i] = file[p[i]]`` (indices from 0). I-DEAS
#: orders the nodes of a quadratic element in rings (corner, midside, corner, midside...);
#: ``DeckData`` (VTK) orders the corners, then the midsides. Example, 10-node tetrahedron
#: (118): file ``c1 m12 c2 m23 c3 m31 m14 m24 m34 c4`` -> ``DeckData``
#: ``c1 c2 c3 c4 m12 m23 m31 m14 m24 m34``. Linear elements keep the order of the file.
#: 11 rod; 21 linear beam; 41, 91 triangle; 44, 94 quadrilateral; 42, 92 6-node triangle;
#: 45, 95 8-node quadrilateral; 111 tetrahedron; 112 wedge; 113 15-node wedge; 115
#: hexahedron; 116 20-node hexahedron; 118 10-node tetrahedron; 136 spring between two nodes;
#: 138 spring to ground; 141 damper; 142 damper to ground; 161 mass. 138 and 142 (to ground)
#: are blocks read as they are; the ground ``Part`` is set by the product tree (WP83), not by
#: the reader.
UNV_ELEMENTS = {
    11: ("bar2", None), 21: ("beam2", None),
    41: ("tri3", None), 91: ("tri3", None), 44: ("quad4", None), 94: ("quad4", None),
    42: ("tri6", _TRI6), 92: ("tri6", _TRI6), 45: ("quad8", _QUAD8), 95: ("quad8", _QUAD8),
    111: ("tet4", None), 112: ("wedge6", None), 113: ("wedge15", _WEDGE15),
    115: ("hex8", None), 116: ("hex20", _HEX20), 118: ("tet10", _TET10),
    136: ("spring", None), 138: ("spring1", None), 141: ("damper", None),
    142: ("damper1", None), 161: ("mass", None),
}

#: Descriptors whose element has one more line (orientation node, sections) before its
#: nodes. 11 and 21 to 24: documented; 31 and 32 (pipes): assumption not verified by a
#: source.
BEAM_DESCRIPTORS = frozenset({11, 21, 22, 23, 24, 31, 32})

#: Descriptor (string) -> text to report: the orientation node of beams is not read.
UNV_NOTES = {"21": "orientation node not read (dyna_jax.model.Setup has no beam element)"}

#: Datasets read.
READ_DATASETS = frozenset({164, 2411, 2412, 2467, 2477})

#: Default reason for a dataset not read.
DEFAULT_REASON = ("dataset not read (D-018: dyna_jax reads only the mesh and its named sets); "
                  "declare it with dyna_jax.model.Setup if it matters")
#: Dataset not read -> reason. A dataset absent from here takes :data:`DEFAULT_REASON`.
UNV_REASONS = {
    151: "file header: nothing to declare",
    58: "measurement (response function or signal): read it with the UFF experiment reader",
    55: "data at nodes (modes): read them with the UFF experiment reader",
    15: "single precision nodes (dataset 15): export dataset 2411",
    2420: ("coordinate systems not read: dyna_jax.model.Setup expresses the DOFs in the global "
           "axes"),
    2414: "results at nodes not read",
}

#: Length units that dataset 164 can state -> meters per unit.
LENGTH_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 1e-6, "in": 0.0254, "ft": 0.3048}
#: Force units that dataset 164 can state -> newtons per unit.
FORCE_UNITS = {"N": 1.0, "mN": 0.001, "cN": 0.01, "kN": 1000.0, "lbf": 4.4482216152605,
               "kgf": 9.80665}


class UnvError(ValueError):
    """UNV file that is unreadable, inconsistent, or refused by the reader (R5).

    ``ValueError``: ``except ValueError`` catches it. The message names ``file:line`` when
    there is one (``"mesh.unv:42: ..."``) and says what to fix.
    """


@dataclass
class UnvDataset:
    """A dataset of the file, as read by :func:`read_datasets`.

    Attributes
    ----------
    number : int
        Dataset number (``2411``; ``58`` for a binary ``58b``).
    line : int
        Number (from 1) of the number line; data line ``k`` (from 0) is line
        ``line + 1 + k`` of the file.
    lines : list of str
        Data lines (between the number line and the end delimiter), final ``"\\r"``
        removed, blanks kept.
    binary : bool
        True if the number ends with ``b`` (``58b``): ``lines`` is then not to be read.
    """

    number: int
    line: int
    lines: list = field(default_factory=list)
    binary: bool = False


def _real(word: str) -> float:
    """A real of the file: the Fortran ``D`` exponent means ``E``."""
    return float(word.replace("D", "E").replace("d", "e"))


def _ints(tokens, name: str, line: int, what: str) -> list:
    """The tokens of a line of integers, or a ``UnvError`` that names ``file:line``."""
    try:
        return [int(x) for x in tokens]
    except ValueError:
        raise UnvError(f"{name}:{line}: {what}: unreadable integers "
                       f"({' '.join(tokens)}); fix the file") from None


def _reals(tokens, name: str, line: int, what: str) -> list:
    """The tokens of a line of reals (exponent ``D`` or ``E``), or a ``UnvError``."""
    try:
        return [_real(x) for x in tokens]
    except ValueError:
        raise UnvError(f"{name}:{line}: {what}: unreadable numbers "
                       f"({' '.join(tokens)}); fix the file") from None


def read_datasets(path) -> list:
    """Split a UNV file into datasets, in the order of the file.

    The splitting is that of ``read_uff`` (``dyna_jax.exchange._uff_sets.split_sets``, shared
    by the two readers of the format); the returned lines are decoded as ``latin-1``.

    Rules
    -----
    1. The file is read as bytes, split on ``"\\n"``; the final ``"\\r"`` of each line is
       removed. Lines are numbered from 1.
    2. Delimiter: a line whose first 6 characters are ``"    -1"`` and whose rest is made of
       spaces or tabs (or empty).
    3. Outside a dataset, the lines of spaces and tabs are skipped; any other line:
       ``UnvError`` ``f"{name}:{line}: text outside a dataset"``.
    4. After an opening delimiter: the number line (first word; a final ``b`` or ``B`` =
       binary), then the data lines up to the next delimiter (closing; binary dataset: first
       occurrence of ``"    -1"`` at the end of a line, searched in the bytes).
       ``line`` = number of the number line (the one after the opening delimiter);
       exact messages:

       * unreadable number (empty word, or not an integer):
         ``UnvError(f"{name}:{line}: unreadable dataset number")``; an opening delimiter at
         the end of the file, without a number line, is handled the same way (``line`` =
         number of the missing line);
       * no closing delimiter:
         ``UnvError(f"{name}:{line}: dataset {number} truncated (no end delimiter)")``.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    list of UnvDataset

    Raises
    ------
    FileNotFoundError
        Missing file.
    UnvError
        See above.
    """
    try:
        raw, raw_sets = split_sets(path)
    except UffSetError as e:
        raise UnvError(str(e)) from None
    return [UnvDataset(s.number, s.num_idx + 1,
                       [strip_cr(raw[k]).decode("latin-1") for k in s.body], s.binary)
            for s in raw_sets]


# --------------------------------------------------------------------------- the reader
def read_unv(path, *, units=None, element_map=None, skip_elements=None) -> DeckData:
    """Read the mesh of a UNV file and return a ``DeckData`` (schema 3, D-018).

    ``name`` = name of the file without directory; a ``location`` is written
    ``f"{name}:{line}"``.

    0. Arguments
    ------------
    ``element_options(element_map, skip_elements)`` (keys: descriptor as a string,
    ``"118"``), then :func:`read_datasets`; ``units`` is checked at step 1, after reading
    dataset 164 (like ``/UNITS`` of Ansys).

    1. Units (dataset 164)
    ----------------------
    The first dataset 164 gives the keys it can state: ``fL``, ``fF`` = first and second
    numbers of its second data line (``D`` read as ``E``).

    * ``"length"``: the key ``u`` of :data:`LENGTH_UNITS` such that
      ``abs(LENGTH_UNITS[u] * fL - 1) <= 1e-6``; none: ``UnvError``
      ``f"{name}:{line}: unknown length factor {fL!r} in dataset 164; known units:
      {', '.join(LENGTH_UNITS)}"`` (``line`` = number line of the dataset).
    * ``"force"``: the key ``u`` of :data:`FORCE_UNITS` such that
      ``abs(FORCE_UNITS[u] * fF - 1) <= 1e-6``; none: no ``"force"`` key, and a card
      ``"164"`` (section 5, ``text = "force factor not recognized: force unit not read,
      pass it with units="``).
    * The temperature is not read (its factor and its mode do not name a unit).

    Without dataset 164: ``{}``. Then ``deck_units = merge_units(file_units, units,
    fmt=FORMAT_NAME, name=name)``.

    2. Nodes (datasets 2411, in the order of the file)
    --------------------------------------------------
    Lines in pairs (odd number: ``UnvError``). Label = ``node_ids``; x, y, z = ``coords``
    (units of the file). Definition coordinate system (2nd integer) other than 0 and 1:
    ``UnvError`` (``"coordinate system"`` in the message: export the nodes in the global
    coordinate system). Duplicate label: ``UnvError``.

    3. Elements (datasets 2412)
    ---------------------------
    * For each element: line 1 (6 integers), orientation line if the descriptor is in
      :data:`BEAM_DESCRIPTORS`, then ``ceil(n / 8)`` node lines of ``min(8, remaining)``
      tokens each; a node line with a different number of tokens: ``UnvError`` with
      ``file:line`` of the element (its line 1). End of the dataset in the middle of an
      element: ``UnvError``.
    * Key ``t = str(descriptor)``: in ``skip_elements`` -> skipped; in
      :data:`UNV_ELEMENTS` -> this neutral type and its permutation; otherwise in
      ``element_map`` -> this neutral type, nodes in the order of the file (a key of a
      descriptor of the table has no effect); otherwise **unknown**: after reading all the
      datasets 2412, ``UnvError(unknown_element_message(FORMAT_NAME, {t: (n, loc)}, read))``
      for all the unknown types (``loc`` = line 1 of their first element, ``n`` = their
      elements written in the file, ``read`` = keys read successfully). Same count and same
      ``location`` for the cards of :data:`UNV_NOTES` and of ``skip_elements``.
    * ``n`` different from ``ELEMENT_TYPES[neutral]``: ``UnvError`` (``file:line`` of the
      element). Duplicate label: ``UnvError``. Unknown node: ``UnvError``.
    * Blocks: one ``ElementBlock`` per pair (descriptor, property table), in the order of
      first appearance: neutral ``type``, ``source_type = t``, ``property = f"PID_{p}"``
      (``None`` if ``p == 0``), ``data={}``.
    * Sets by attribute (D-018 point 1): ``element_sets[f"PID_{p}"]`` (``p != 0``) and
      ``element_sets[f"MAT_{m}"]`` (material table ``m != 0``): the labels of their
      elements, sorted.

    4. Groups (datasets 2467 and 2477)
    ----------------------------------
    Name = line 2, leading and trailing blanks removed. Entities of code 7 ->
    ``node_sets[name]``, code 8 -> ``element_sets[name]`` (sorted, without duplicates; a group
    without nodes does not create a node set, likewise for elements); skipped element:
    removed without error; unknown label: ``UnvError``. Other code: not read, card of the
    dataset (section 5, ``text = "entities other than nodes (7) and elements (8) not
    read"``, one occurrence per entity). Name already taken (group with the same name, or
    ``PID_<n>``, ``MAT_<n>``): ``UnvError``.

    5. Cards not read (``unsupported``)
    -----------------------------------
    One ``UnsupportedCard`` per card: ``location`` = first occurrence, ``count`` = number
    of occurrences, ``reason = f"{count} {card}: {text}"``, except the card of
    ``skip_elements`` (text of :func:`element_options`). Cards:

    * dataset not read (number outside :data:`READ_DATASETS`, or binary dataset): ``card =
      str(number)``, ``location`` = number line, one occurrence per dataset, ``text =
      UNV_REASONS.get(number, DEFAULT_REASON)``;
    * type of :data:`UNV_NOTES`: ``card = t``, one occurrence per element, ``location`` =
      line 1 of the first, ``text = UNV_NOTES[t]``;
    * key of ``skip_elements``: card of :func:`element_options` (``count`` = skipped
      elements, ``location`` = line 1 of the first). A type read through ``element_map`` is
      not reported.
    The order of the list is not imposed.

    6. Output
    ---------
    ``DeckData(node_ids, coords, elements=..., node_sets=..., element_sets=...,
    units=deck_units, unsupported=..., source={"format": FORMAT, "path": str(path),
    "files": []})``; ``check()`` is empty for a consistent file; two reads give equal
    ``DeckData`` (``dyna_jax.exchange.deck.same``).

    Parameters
    ----------
    path : str or Path
    units : None, str or dict
        Completes the units of dataset 164 (:func:`merge_units`); ``"length"`` required
        without dataset 164; a value that contradicts dataset 164: error.
    element_map : dict or None
        ``{descriptor as a string: neutral type}`` for an unknown descriptor (``"122"``).
    skip_elements : collection or None
        Descriptors to skip (reported).

    Returns
    -------
    DeckData

    Raises
    ------
    TypeError, ValueError
        Malformed options; missing length unit, unknown key, unit that contradicts the
        file.
    FileNotFoundError
        Missing file.
    UnvError
        See above (it is a ``ValueError``).
    """
    name = os.path.basename(os.fspath(path))
    type_map, skipped = element_options(element_map, skip_elements)
    datasets = read_datasets(path)

    def loc(line: int) -> str:
        return f"{name}:{line}"

    # --- 1. units (dataset 164) ---------------------------------------------
    cards = {}           # card -> [count, location, text]
    file_units = {}
    ds_164 = next((d for d in datasets if d.number == 164 and not d.binary), None)
    if ds_164 is not None:
        lines = ds_164.lines
        if len(lines) < 2 or len(lines[1].split()) < 2:
            raise UnvError(f"{loc(ds_164.line)}: dataset 164 without its two factors (length, "
                           "force); export the complete dataset 164")
        fL, fF = _reals(lines[1].split()[:2], name, ds_164.line + 2, "dataset 164")
        length = next((u for u in LENGTH_UNITS
                       if abs(LENGTH_UNITS[u] * fL - 1) <= 1e-6), None)
        if length is None:
            raise UnvError(f"{loc(ds_164.line)}: unknown length factor {fL!r} in dataset 164; "
                           f"known units: {', '.join(LENGTH_UNITS)}")
        file_units["length"] = length
        force = next((u for u in FORCE_UNITS
                      if abs(FORCE_UNITS[u] * fF - 1) <= 1e-6), None)
        if force is None:
            cards["164"] = [1, loc(ds_164.line), "force factor not recognized: force unit "
                                                  "not read, pass it with units="]
        else:
            file_units["force"] = force
    deck_units = merge_units(file_units, units, fmt=FORMAT_NAME, name=name)

    # --- 2. nodes (datasets 2411, in the order of the file) -----------------
    node_ids, coords = [], []
    seen_nodes = {}      # label -> location
    for ds in datasets:
        if ds.number != 2411 or ds.binary:
            continue
        lines, base = ds.lines, ds.line + 1
        if len(lines) % 2:
            raise UnvError(f"{loc(base)}: dataset 2411: odd number of lines "
                           f"({len(lines)}); each node has 4 integers then 3 reals")
        for k in range(0, len(lines), 2):
            ints = _ints(lines[k].split(), name, base + k, "dataset 2411 (node)")
            if len(ints) != 4:
                raise UnvError(f"{loc(base + k)}: node: 4 integers expected (label, "
                               f"definition coordinate system, DOF coordinate system, color), "
                               f"{len(ints)} received; check the line")
            label, csys = ints[0], ints[1]
            xyz = _reals(lines[k + 1].split(), name, base + k + 1, "dataset 2411 (coordinates)")
            if len(xyz) != 3:
                raise UnvError(f"{loc(base + k + 1)}: node {label}: 3 coordinates "
                               f"expected, {len(xyz)} received; check the line")
            if csys not in (0, 1):
                raise UnvError(f"{loc(base + k)}: node {label}: definition coordinate system "
                               f"{csys} other than 0 (global) and 1; export the nodes in the "
                               "global coordinate system")
            if label in seen_nodes:
                raise UnvError(f"{loc(base + k)}: duplicate node label {label} (already "
                               f"read at {seen_nodes[label]}); renumber the nodes")
            seen_nodes[label] = loc(base + k)
            node_ids.append(label)
            coords.append(xyz)

    # --- 3. elements (datasets 2412) ----------------------------------------
    blocks = {}          # (file type, property table) -> [neutral type, ids, conn]
    element_labels = {}  # element label -> location
    skipped_labels = set()  # labels skipped by skip_elements
    read_types = []      # keys of the types read successfully
    unknown = {}         # key -> [count, location]
    notes = {}           # key of UNV_NOTES -> [count, location]
    skipped_seen = {}    # key of skip_elements -> [count, location]
    pid_sets = {}        # property table -> labels
    mat_sets = {}        # material table -> labels

    def count_first(table, key, line):
        if key in table:
            table[key][0] += 1
        else:
            table[key] = [1, loc(line)]

    for ds in datasets:
        if ds.number != 2412 or ds.binary:
            continue
        lines, base = ds.lines, ds.line + 1
        k = 0
        while k < len(lines):
            line1 = base + k
            ints = _ints(lines[k].split(), name, line1, "dataset 2412 (element)")
            if len(ints) != 6:
                raise UnvError(f"{loc(line1)}: element: 6 integers expected (label, "
                               "descriptor, property table, material table, color, "
                               f"number of nodes), {len(ints)} received; check the line")
            lab, desc, p, m, n = ints[0], ints[1], ints[2], ints[3], ints[5]
            k += 1
            if desc in BEAM_DESCRIPTORS:
                if k >= len(lines):
                    raise UnvError(f"{loc(line1)}: element {lab}: missing orientation "
                                   "line; export a complete dataset 2412")
                k += 1
            nodes = []
            remaining = n
            while remaining > 0:
                expected = min(8, remaining)
                if k >= len(lines):
                    raise UnvError(f"{loc(line1)}: element {lab}: dataset 2412 cut before its "
                                   f"{n} nodes; export the complete mesh")
                tokens = lines[k].split()
                if len(tokens) != expected:
                    raise UnvError(f"{loc(line1)}: element {lab}: node line of "
                                   f"{len(tokens)} token(s) instead of {expected}; write the "
                                   f"nodes {expected} per line")
                nodes.extend(_ints(tokens, name, base + k, f"element {lab} (nodes)"))
                remaining -= expected
                k += 1
            t = str(desc)
            if t in skipped:
                count_first(skipped_seen, t, line1)
                skipped_labels.add(lab)
                continue
            if t in UNV_NOTES:
                count_first(notes, t, line1)
            if desc in UNV_ELEMENTS:
                neutral, perm = UNV_ELEMENTS[desc]
            elif t in type_map:
                neutral, perm = type_map[t], None
            else:
                count_first(unknown, t, line1)
                continue
            expected = ELEMENT_TYPES[neutral]
            if n != expected:
                raise UnvError(f"{loc(line1)}: element {lab}: {n} nodes announced, "
                               f"{expected} expected for {neutral}; fix the file or "
                               f"pass element_map={{{t!r}: '<neutral type>'}}")
            if lab in element_labels:
                raise UnvError(f"{loc(line1)}: duplicate element label {lab} (already "
                               f"read at {element_labels[lab]}); renumber the elements")
            element_labels[lab] = loc(line1)
            missing = sorted({i for i in nodes if i not in seen_nodes})
            if missing:
                raise UnvError(f"{loc(line1)}: element {lab}: unknown node(s) {missing}; "
                               "declare them in a dataset 2411 before the elements")
            conn = [nodes[i] for i in perm] if perm else nodes
            key = (t, p)
            if key not in blocks:
                blocks[key] = [neutral, [], []]
            blocks[key][1].append(lab)
            blocks[key][2].append(conn)
            read_types.append(t)
            if p != 0:
                pid_sets.setdefault(p, []).append(lab)
            if m != 0:
                mat_sets.setdefault(m, []).append(lab)

    if unknown:
        raise UnvError(unknown_element_message(
            FORMAT_NAME, {t: (v[0], v[1]) for t, v in unknown.items()}, read_types))
    element_sets = {f"PID_{p}": sorted(v) for p, v in pid_sets.items()}
    element_sets.update({f"MAT_{m}": sorted(v) for m, v in mat_sets.items()})

    # --- 4. permanent groups (datasets 2467 and 2477) -----------------------
    node_sets = {}
    group_names = set()
    for ds in datasets:
        if ds.number not in (2467, 2477) or ds.binary:
            continue
        lines, base = ds.lines, ds.line + 1
        k = 0
        while k < len(lines):
            line1 = base + k
            ints = _ints(lines[k].split(), name, line1, "dataset 2467/2477 (header)")
            if len(ints) != 8:
                raise UnvError(f"{loc(line1)}: group: 8 integers expected (the last: "
                               f"number of entities), {len(ints)} received; check the line")
            n_entities = ints[7]
            k += 1
            if k >= len(lines):
                raise UnvError(f"{loc(line1)}: group: missing name; export a complete "
                               "dataset 2467/2477")
            group_name = lines[k].strip()
            k += 1
            if group_name in group_names or group_name in node_sets \
                    or group_name in element_sets:
                raise UnvError(f"{loc(line1)}: group {group_name!r}: name already taken (two "
                               "groups with the same name, or a name PID_<n> / MAT_<n>); "
                               "rename the group")
            group_names.add(group_name)
            group_nodes, group_elems, n_done = [], [], 0
            while n_done < n_entities:
                if k >= len(lines):
                    raise UnvError(f"{loc(line1)}: group {group_name!r}: dataset cut before "
                                   f"its {n_entities} entities; export a complete dataset")
                entity_line = base + k
                tokens = lines[k].split()
                k += 1
                if len(tokens) not in (4, 8) or len(tokens) > 4 * (n_entities - n_done):
                    raise UnvError(f"{loc(entity_line)}: group {group_name!r}: malformed "
                                   "entity line (4 integers per entity, two entities per "
                                   "line)")
                quad = _ints(tokens, name, entity_line, f"group {group_name!r} (entities)")
                for r in range(0, len(quad), 4):
                    code, label = quad[r], quad[r + 1]
                    if code == 7:
                        if label not in seen_nodes:
                            raise UnvError(f"{loc(entity_line)}: group {group_name!r}: "
                                           f"unknown node {label}; declare it in a dataset "
                                           "2411")
                        group_nodes.append(label)
                    elif code == 8:
                        if label in element_labels:
                            group_elems.append(label)
                        elif label not in skipped_labels:
                            raise UnvError(f"{loc(entity_line)}: group {group_name!r}: "
                                           f"unknown element {label}; the labels come from "
                                           "the datasets 2412")
                    else:
                        card = str(ds.number)
                        if card in cards:
                            cards[card][0] += 1
                        else:
                            cards[card] = [1, loc(entity_line), "entities other than nodes "
                                                                "(7) and elements (8) not "
                                                                "read"]
                    n_done += 1
            if group_nodes:
                node_sets[group_name] = sorted(set(group_nodes))
            if group_elems:
                element_sets[group_name] = sorted(set(group_elems))

    # --- 5. cards not read --------------------------------------------------
    for ds in datasets:
        if not ds.binary and ds.number in READ_DATASETS:
            continue
        card = str(ds.number)
        if card in cards:
            cards[card][0] += 1
        else:
            cards[card] = [1, loc(ds.line), UNV_REASONS.get(ds.number, DEFAULT_REASON)]
    unsupported = [UnsupportedCard(c, where, f"{n} {c}: {text}", count=n)
                   for c, (n, where, text) in cards.items()]
    for t, (n, where) in notes.items():
        unsupported.append(UnsupportedCard(t, where, f"{n} {t}: {UNV_NOTES[t]}", count=n))
    for t, (n, where) in skipped_seen.items():
        unsupported.append(UnsupportedCard(
            t, where, f"{n} element(s) {t} skipped by skip_elements: absent from the mesh and "
                      "from the sets", count=n))

    # --- 6. output ----------------------------------------------------------
    elements = [ElementBlock(
        type=blocks[key][0],
        ids=np.asarray(blocks[key][1], dtype=np.int64),
        connectivity=np.asarray(blocks[key][2], dtype=np.int64),
        property=None if key[1] == 0 else f"PID_{key[1]}",
        source_type=key[0],
        data={}) for key in blocks]
    return DeckData(
        np.asarray(node_ids, dtype=np.int64),
        np.asarray(coords, dtype=np.float64).reshape(-1, 3),
        elements=elements,
        node_sets={k: np.asarray(v, dtype=np.int64) for k, v in node_sets.items()},
        element_sets={k: np.asarray(v, dtype=np.int64)
                      for k, v in element_sets.items()},
        units=deck_units,
        unsupported=unsupported,
        source={"format": FORMAT, "path": str(path), "files": []})
