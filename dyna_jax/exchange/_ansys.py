"""Reader of Ansys ``.cdb`` meshes -> ``DeckData`` (WP36, batch X4; decision D-018).

dyna_jax reads from a ``.cdb`` file (CDWRITE, Workbench) **only the mesh and its named sets**
(D-018): nodes, elements (degenerate shapes recognized), sets by element attribute
(``MAT_<n>``, ``REAL_<n>``, ``TYPE_<n>``, ``SECNUM_<n>``), CMBLOCK components, CMGRP groups
(assemblies), the axes of the rotated nodes (``DeckData.frames``, the angles of the NBLOCK) and
the unit system of the file (``/UNITS``). The model setup (MP, MPDATA,
SECTYPE, real constants, D, F, SF, contacts...) is not taken: each command not taken gives an
``UnsupportedCard`` (nothing silently, X5) and is declared with ``dyna_jax.model.Setup`` on the
named sets. Kept as data, never declared (decision ``2026-12-02-deck-hints.md``): the nonzero
KEYOPT of the element type of each block (``ElementBlock.options``) and the constant material
properties of MP and MPDATA (``DeckData.materials``, by Ansys label, under ``MAT_<n>``).

Reused library (R12): ansys-mapdl-reader 0.56.0 (MIT, decision D-005, extra ``ansys`` of
``pyproject.toml``), imported **inside** ``read_ansys_cdb``: ``import dyna_jax.exchange._ansys``
must work without it. It reads the fixed-width blocks (NBLOCK, EBLOCK, CMBLOCK); this module
itself reads the commands the library does not return (ET and KEYOPT, CMGRP, /UNITS, MP, MPDATA)
by a small scan of the text (work package sheet FICHE_WP36.md, section 3.8).

Conventions (those of ``dyna_jax.exchange.deck``, to be read in full)
---------------------------------------------------------------------
* Identifiers: numbers of the file (``np.int64``; the library returns int32).
* Coordinates: ``float64 [N, 3]``, units of the file, never converted.
* Node order: that of DeckData; SOLID185, SOLID186, SOLID187, SHELL181 have the VTK order
  (I J K L at the bottom, M N O P above); the degenerate shapes (repeated nodes) are brought
  back to their type by ``element_nodes``.
* Names: components and groups in upper case (Ansys is case-insensitive); sets by attribute
  ``MAT_<n>``, ``REAL_<n>``, ``TYPE_<n>`` (ET number), ``SECNUM_<n>``; sets ``MASS21`` and
  ``COMBIN14`` (value carried by the real constants, D-018 point 1).
* Order of the dicts (``node_sets``, ``element_sets``, ``units``): sorted keys;
  ``assemblies``: root first, then the groups in the order of their first CMGRP.
* Location of a command: ``"<file name without directory>:<line>"`` (line counted from 1,
  first occurrence); that of an element type: the ``ET`` line that declares it; not found:
  ``"<file name>:?"``.

The reader differentiates nothing (rule RD): float64 and int64 arrays on CPU, through
``np.asarray``.

References: Ansys Mechanical APDL Command Reference (ET, KEYOPT, NBLOCK, EBLOCK, CMBLOCK,
CMGRP, /UNITS) and Element Reference (SOLID185, SOLID186, SOLID187, SHELL181, BEAM188, COMBIN14,
MASS21: degenerate shapes); ansys-mapdl-reader (https://github.com/ansys/pymapdl-reader,
MIT); decision D-018 (docs/hytwin/decisions.md). No DOI.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from dyna_jax.exchange._write import digests, field_number as _number, text_lines
from dyna_jax.exchange.deck import ELEMENT_TYPES, DeckData, ElementBlock, UnsupportedCard
from dyna_jax.exchange._options import (check_units, element_options, merge_units,
                                         unknown_element_message)

_log = logging.getLogger(__name__)

__all__ = ["ANSYS_ELEMENTS", "ANSYS_DROPPED", "ANSYS_UNIT_SYSTEMS", "VALUE_ELEMENTS",
           "IGNORED_COMMANDS", "MATERIAL_COMMANDS", "element_nodes", "read_ansys_cdb"]

#: Number of the Ansys element type (``ET,<n>,<number>``) -> its name. These are the types read.
ANSYS_ELEMENTS = {185: "SOLID185", 186: "SOLID186", 187: "SOLID187", 181: "SHELL181",
                  188: "BEAM188", 14: "COMBIN14", 21: "MASS21"}

#: Types dropped without error and reported: contact (TARGE, CONTA), surface effect (SURF),
#: mesh-only cells (MESH200). They carry model setup (D-018 point 1).
ANSYS_DROPPED = {**{n: f"TARGE{n}" for n in (169, 170)},
                 **{n: f"CONTA{n}" for n in range(171, 179)},
                 **{n: f"SURF{n}" for n in range(151, 157)}, 200: "MESH200"}

#: Argument of ``/UNITS`` (upper case) -> units of ``DeckData.units`` (keys of
#: ``UNIT_KEYS``; a missing key is unknown). ``USER``: nothing is known.
ANSYS_UNIT_SYSTEMS = {
    "SI": {"length": "m", "mass": "kg", "time": "s", "force": "N"},
    "MKS": {"length": "m", "mass": "kg", "time": "s", "force": "N"},
    "MPA": {"length": "mm", "mass": "t", "time": "s", "force": "N"},
    "CGS": {"length": "cm", "mass": "g", "time": "s", "force": "dyn"},
    "BFT": {"length": "ft", "mass": "slug", "time": "s", "force": "lbf"},
    "BIN": {"length": "in", "mass": "lbf s^2/in", "time": "s", "force": "lbf"},
    "USER": {},
}

#: Commands of the material properties: their constant values go to ``DeckData.materials``
#: (``MPTEMP`` gives the temperatures of the tables, which are not read).
MATERIAL_COMMANDS = frozenset({"MP", "MPDATA", "MPTEMP"})

#: Types whose KEYOPT are read into the key and ``data`` of their block, element by element ->
#: these KEYOPT, left out of ``ElementBlock.options`` (they would split the block).
_KEYOPT_IN_DATA = {"COMBIN14": (2, 3)}

#: Types whose physical value is in the real constants -> what is not read.
VALUE_ELEMENTS = {"MASS21": "mass and inertia (real constants)",
                  "COMBIN14": "stiffness and damping (real constants)"}

#: The material properties of MP and MPDATA of a material with axes (orthotropic): elements of such a material in an
#: element coordinate system (ESYS, the field of the EBLOCK) are said at WARNING level, its axes not read (task T03.4).
_ANISOTROPIC_LABELS = frozenset({"EY", "EZ", "PRYZ", "PRXZ", "NUYZ", "NUXZ", "GYZ", "GXZ"})

#: Commands with no mesh content and no model setup: neither read nor reported (ESYS: but its elements of an
#: anisotropic material, `_ANISOTROPIC_LABELS`). The end of
#: block markers ``N,R5.3,LOC,...``, ``N,UNBL,LOC,...`` (Ansys 2023) and ``EN,R5.5,ATTR,...`` are
#: skipped as well (command N or EN whose first field is UNBL or starts with R followed by a digit).
IGNORED_COMMANDS = frozenset({
    "/COM", "/PREP7", "/NOPR", "/GOPR", "/GO", "/TITLE", "/CLEAR", "/FILNAME", "/BATCH",
    "/NOLIST", "FINISH", "*IF", "*ELSE", "*ENDIF", "*SET", "*DIM", "*DEL", "NUMOFF", "DOF",
    "EXTOPT", "TYPE", "MAT", "REAL", "SECNUM", "ESYS"})

#: The commands of nodal conditions, whose components are along the axes of the rotated nodes (their
#: reason says it when the file has such nodes, `DeckData.node_frames`).
NODAL_COMMANDS = frozenset({"D", "F", "IC", "CE", "CP"})


def element_nodes(ansys_name, nodes):
    """Neutral type and nodes of an Ansys element, degenerate shapes recognized.

    Ansys writes a degenerate shape by repeating nodes. ``nodes`` = numbers of the nodes of
    the EBLOCK row, in order (I J K L M N O P, then Q R S T U V W X Y Z A B for SOLID186);
    they are converted to ``int``. Letters in the table: nodes by position.

    =========  ============================================  ==========================
    name       condition (on the corner nodes)               result
    =========  ============================================  ==========================
    SOLID185   8 distinct corners                            ("hex8", [I..P])
    SOLID185   K=L and M=N=O=P, I J K M distinct             ("tet4", [I, J, K, M])
    SOLID185   K=L and O=P, I J K M N O distinct             ("wedge6", [I, J, K, M, N, O])
    SOLID185   M=N=O=P, I J K L M distinct                   ("pyramid5", [I, J, K, L, M])
    SOLID186   the 12 midside nodes are 0 (or absent)        as SOLID185 on I..P
    SOLID186   one midside node zero and another nonzero     None (partial midside nodes)
    SOLID186   8 distinct corners                            ("hex20", the 20 nodes)
    SOLID186   K=L and O=P, I J K M N O distinct             ("wedge15", [I, J, K, M, N, O,
                                                              Q, R, T, U, V, X, Y, Z, A])
    SOLID186   K=L and M=N=O=P, I J K M distinct             ("tet10", [I, J, K, M,
                                                              Q, R, T, Y, Z, A])
    SOLID187   I J K L distinct, 6 nonzero midside nodes     ("tet10", the 10 nodes)
    SOLID187   I J K L distinct, 6 zero (or absent) midsides ("tet4", [I, J, K, L])
    SOLID187   other case (partial midside nodes...)         None
    SHELL181   I J K L distinct                              ("quad4", [I, J, K, L])
    SHELL181   K=L, I J K distinct                           ("tri3", [I, J, K])
    BEAM188    I and J nonzero and distinct                  ("beam2", [I, J])
    COMBIN14   I and J nonzero                               ("spring", [I, J])
    MASS21     I nonzero                                     ("mass", [I])
    =========  ============================================  ==========================

    The conditions are tested in the order of the table; a "distinct" condition applies to
    the nodes listed. The SOLID186 wedge (K=L=S, O=P=W, A=B) takes the midside nodes of the
    edges IJ, JK, KI (Q, R, T), MN, NO, OM (U, V, X) and IM, JN, KO (Y, Z, A): DeckData
    order. Fewer nodes than the row requires, no condition met, or a name outside the table:
    ``None`` (the reader turns it into an unknown type ``"<name>/degenerate"``).

    Parameters
    ----------
    ansys_name : str, name of the type (``ANSYS_ELEMENTS``).
    nodes : sequence of integers (list, tuple, numpy int32 array).

    Returns
    -------
    (str, list[int]) or None.
    """
    ids = [int(v) for v in nodes]

    def linear_solid(i, j, k, l, m, n, o, p):
        """SOLID185 rules on 8 corner nodes I..P (linear shape)."""
        if 0 not in (i, j, k, l, m, n, o, p) and len({i, j, k, l, m, n, o, p}) == 8:
            return "hex8", [i, j, k, l, m, n, o, p]
        if k == l and m == n == o == p and 0 not in (i, j, k, m) and len({i, j, k, m}) == 4:
            return "tet4", [i, j, k, m]
        if k == l and o == p and 0 not in (i, j, k, m, n, o) and len({i, j, k, m, n, o}) == 6:
            return "wedge6", [i, j, k, m, n, o]
        if m == n == o == p and 0 not in (i, j, k, l, m) and len({i, j, k, l, m}) == 5:
            return "pyramid5", [i, j, k, l, m]
        return None

    if ansys_name == "SOLID185":
        return linear_solid(*ids[:8]) if len(ids) >= 8 else None
    if ansys_name == "SOLID186":
        if len(ids) < 8:
            return None
        midsides = (ids[8:20] + [0] * 12)[:12]
        if not any(midsides):
            return linear_solid(*ids[:8])
        if any(v == 0 for v in midsides):
            return None
        i, j, k, l, m, n, o, p = ids[:8]
        q, r, _s, t, u, v, _w, x, y, z, a, _b = midsides
        if 0 not in (i, j, k, l, m, n, o, p) and len({i, j, k, l, m, n, o, p}) == 8:
            return "hex20", ids[:20]
        if k == l and o == p and 0 not in (i, j, k, m, n, o) and len({i, j, k, m, n, o}) == 6:
            return "wedge15", [i, j, k, m, n, o, q, r, t, u, v, x, y, z, a]
        if k == l and m == n == o == p and 0 not in (i, j, k, m) and len({i, j, k, m}) == 4:
            return "tet10", [i, j, k, m, q, r, t, y, z, a]
        return None
    if ansys_name == "SOLID187":
        if len(ids) < 4:
            return None
        i, j, k, l = ids[:4]
        if 0 in (i, j, k, l) or len({i, j, k, l}) != 4:
            return None
        midsides = (ids[4:10] + [0] * 6)[:6]
        if not any(midsides):
            return "tet4", [i, j, k, l]
        if all(midsides):
            return "tet10", ids[:10]
        return None
    if ansys_name == "SHELL181":
        if len(ids) < 4:
            return None
        i, j, k, l = ids[:4]
        if 0 not in (i, j, k, l) and len({i, j, k, l}) == 4:
            return "quad4", [i, j, k, l]
        if k == l and 0 not in (i, j, k) and len({i, j, k}) == 3:
            return "tri3", [i, j, k]
        return None
    if ansys_name == "BEAM188":
        if len(ids) < 2:
            return None
        i, j = ids[:2]
        if 0 not in (i, j) and i != j:
            return "beam2", [i, j]
        return None
    if ansys_name == "COMBIN14":
        if len(ids) < 2:
            return None
        i, j = ids[:2]
        if 0 not in (i, j):
            return "spring", [i, j]
        return None
    if ansys_name == "MASS21":
        if len(ids) < 1:
            return None
        return ("mass", [ids[0]]) if ids[0] else None
    return None


def read_ansys_cdb(path, *, units=None, element_map=None, skip_elements=None, encoding="latin-1"):
    """Read the mesh of an Ansys ``.cdb`` file and return a ``DeckData`` (D-018).

    Parameters
    ----------
    path : str or os.PathLike.
    units : None, str or dict (keyword), as ``read_nastran`` (shared text, FICHE section 3.6,
        written in ``_options.py``).
        Required if the file has no known ``/UNITS`` (or has ``/UNITS,USER``); if it has
        one, ``units`` completes it, and a value that differs from the file raises
        ``ValueError`` (message that quotes both).
    element_map, skip_elements : as ``read_nastran`` (shared text, FICHE section 3.6). A type
        is named by its Ansys name (``"SOLID185"``) if it is in ``ANSYS_ELEMENTS``, otherwise
        by its number as a string (``"189"``); a shape that cannot be converted:
        ``"<name>/degenerate"``; a COMBIN14 with KEYOPT(2) > 6: ``"COMBIN14/<k2>"``; with
        KEYOPT(2) = 0 and KEYOPT(3) nonzero: ``"COMBIN14/k3=<k3>"``. ``skip_elements`` also
        accepts the name alone (``{"SOLID185"}`` skips every SOLID185 and takes precedence
        over ``"SOLID185/degenerate"``); ``element_map``: only the exact key counts.
    encoding : str (keyword).

    Steps
    -----
    1. Options; ``Path(path)``; not a file -> ``FileNotFoundError``.
    2. Commands (FICHE section 3.8): scan the text; keep, for each command line, ``(word in
       upper case, fields, "file:line")``. ``ET,<itype>,<number>[,KOP1,...,KOP6]``: itype
       and number are integers, otherwise ``ValueError`` at ``file:line``; **missing or
       empty number: ValueError at file:line before calling the library** (it crashes the
       process on ``ET,1``); KEYOPT(1..6) read on the ET line (the first ET line of a type
       counts, its KEYOPT too: a later one is ignored); ``KEYO*,itype,k,value``
       (KEYOP, KEYOPT); ``/UNITS,<label>`` (the last one counts); ``CMGRP,<name>,<members...>``
       (names in upper case; several CMGRP of the same name add up, without duplicates). The
       other commands, outside ``IGNORED_COMMANDS`` and the commands read (NBLOCK, EBLOCK,
       CMBLOCK, ET, KEYO*, /UNITS, CMGRP), are counted, with their first occurrence.
    3. Units: ``ANSYS_UNIT_SYSTEMS[label]``; unknown label: units of the file unknown and
       ``UnsupportedCard("/UNITS", <line>, "unknown unit system '<label>': units not
       read")``; then ``units`` (shared text).
    4. Library: ``from ansys.mapdl import reader``; ``reader.Archive(str(path),
       parse_vtk=False)`` (without ``parse_vtk=False`` it removes elements); any exception
       -> ``ValueError`` that names the file. Nodes: ``archive.nnum``, ``archive.nodes``,
       sorted by increasing number (``coords`` follows the same permutation), as for
       Nastran; nonzero ``archive.node_angles`` (THXY, THYZ, THZX, degrees, `_nodal_axes`) ->
       ``frames["ROTATED_<k>"]``, one per distinct triple of angles (rounded to 1e-12 degree), k
       = 1, 2... in the order of their smallest node, origin (0, 0, 0), and ``node_frames`` the
       ids of its nodes. A node without angles has the global axes: no frame.
    5. Elements: each row of ``archive.elem`` = 10 header integers, then the nodes: ``[0]``
       material, ``[1]`` itype (TYPE), ``[2]`` real constants, ``[3]`` section, ``[8]``
       element number, ``[10:]`` nodes. itype without an ET command -> ValueError that quotes
       ``ET``. Ansys number in ``ANSYS_DROPPED``: dropped, counted by name. Otherwise: key and
       shape (``element_nodes``; COMBIN14: k2 = KEYOPT(2) and k3 = KEYOPT(3) of its itype, 0
       by default, read on the ET line or by KEYOPT; KEYOPT(2) takes precedence over
       KEYOPT(3) (Ansys Element Reference, COMBIN14): k2 from 1 to 6 read; k2 = 0 and k3 = 0
       read; k2 = 0 and k3 nonzero -> key ``"COMBIN14/k3=<k3>"`` without a shape; k2 > 6 ->
       key ``"COMBIN14/<k2>"`` without a shape); ``skip_elements``; ``element_map`` for a key
       without a shape (nodes = the nonzero ones of the row, their number must be that of the
       neutral type, otherwise ValueError); otherwise unknown. Unknown types: ``ValueError``
       (message of FICHE section 3.6), location = first ET line that declares this Ansys
       number (a dropped type declared by several ET lines gives a single card; a type
       declared without elements gives none).
    6. Element reports: ``skip_elements`` (shared text); dropped:
       ``UnsupportedCard(<name>, <ET line>, "<k> element(s) <name> (contact, surface effect
       or mesh-only element): dropped; declare the contact with dyna_jax.model.Setup.contact on
       the named sets", count=k)``.
    7. Blocks: by (neutral type, key, property, options) in the order of increasing element
       numbers; ``property = "SECNUM_<s>"`` if s > 0, otherwise None; ``source_type`` = key;
       ``options`` = ``{"KEYOPT(<k>)": value}`` for the nonzero KEYOPT of the element type, read on
       the ET line, by KEYOPT or in the ETBLOCK, in increasing k (but KEYOPT(2) and KEYOPT(3) of
       COMBIN14, read into its key and ``data``); ``data``:
       BEAM188 ``"k_node"`` [n] int64 (3rd node of the row, 0 if missing: I, J, K define the
       x-z plane of the element, Ansys convention, Element Reference, BEAM188; 0 = default
       orientation); COMBIN14 ``"components"`` [n, 2] int64 = (k2, k2) for k2 from 1 to 6
       (UX to ROTZ at both nodes), (0, 0) for k2 = 0 and k3 = 0 (longitudinal spring along
       the segment I J); others ``{}``.
    8. Sets: ``element_sets["MAT_<m>"]``, ``["REAL_<r>"]``, ``["TYPE_<t>"]``,
       ``["SECNUM_<s>"]`` for each value > 0 of the kept elements; ``element_sets["MASS21"]``
       and ``["COMBIN14"]`` and one ``UnsupportedCard`` per type present, reason ``"<n>
       <name>: <VALUE_ELEMENTS[name]> not read (set <name>); dyna_jax.model.Setup has no such
       element: drop them with skip_elements={'<name>'}"``.
    9. Components: ``archive.node_components`` -> ``node_sets[NAME]``;
       ``archive.element_components`` -> ``element_sets[NAME]`` = kept ids (no empty set);
       reduced or empty components (elements dropped or skipped): a single
       ``UnsupportedCard("CMBLOCK", <first CMBLOCK>, ..., count=<number of components>)``.
    10. Assemblies (FICHE section 3.9): CMGRP -> ``assemblies`` and root.
    11. Commands not taken (step 2), sorted: ``UnsupportedCard(word, first, "<n> <word>: not
        read (model setup, D-018); declare it with dyna_jax.model.Setup on the named sets",
        count=n)``; the commands of ``MATERIAL_COMMANDS`` say where their constants are.
    12. Materials (``DeckData.materials``): ``MAT_<m>`` for each material number m of an MP or
        MPDATA, in increasing m: ``card`` ``"MPDATA"`` if one of its properties comes from an
        MPDATA, else ``"MP"``; ``constants`` = {label in upper case: value} in the order of
        their first command, the properties of one value only (``MP,<label>,<m>,<C0>`` without
        C1 to C4; an MPDATA of one value, at location 1); an MP replaces the label, an MPDATA
        writes its locations into the table of the label as Ansys does (an empty STLOC: the last
        location filled + 1; the other locations stay: MPDELE is not read);
        ``element_sets`` = ``["MAT_<m>"]`` when the elements kept carry m, else ``[]``;
        ``location`` = its first command. A property given at several temperatures (MPDATA at
        several locations, MP with C1 to C4) or whose value, material or location is not read is
        left out and named in the reason of its command.
    13. ``DeckData(..., source={"format": "ansys-cdb", "path": str(path), "files": [], "encoding", "sha256"})``.

    Returns
    -------
    DeckData; ``check()`` empty on a consistent file; two reads are equal (``same``); file
    not modified; nothing written to disk.

    Raises
    ------
    FileNotFoundError: missing file. TypeError, ValueError: options. ValueError: faulty ET
    command, element of an undeclared TYPE, unknown type (message of D-018 point 5), unit
    contrary to the file, failure of the library.
    """
    type_map, skipped = element_options(element_map, skip_elements)
    given_units = check_units(units, fmt="Ansys")
    cdb_path = Path(path)
    if not cdb_path.is_file():
        raise FileNotFoundError(f"Ansys: file not found: {cdb_path}")
    name = cdb_path.name
    et, keyopts, label, units_location, cmgrp, positions, not_taken, properties = _scan_commands(
        cdb_path, encoding)
    unsupported = []

    # --- step 3: units of the file (/UNITS), then units= (shared text 3.6)
    file_units = {}
    if label is not None:
        if label in ANSYS_UNIT_SYSTEMS:
            file_units = dict(ANSYS_UNIT_SYSTEMS[label])
        else:
            unsupported.append(UnsupportedCard(
                "/UNITS", units_location,
                f"unknown unit system {label!r}: units not read"))
    deck_units = merge_units(file_units, given_units, fmt="Ansys", name=name)

    # --- step 4: library (parse_vtk=False is required)
    from ansys.mapdl import reader
    try:
        archive = reader.Archive(str(cdb_path), parse_vtk=False)
    except Exception as error:  # noqa: BLE001 - any failure of the library becomes ValueError
        raise ValueError(f"Ansys: unreadable file ({cdb_path}): "
                         f"{type(error).__name__}: {error}") from error

    numbers = [int(v) for v in archive.nnum]
    order = np.argsort(np.asarray(numbers, dtype="int64"), kind="stable")
    sorted_ids = [numbers[i] for i in order]
    node_ids = np.asarray(sorted_ids, dtype=np.int64)
    coords = np.asarray(np.asarray(archive.nodes, dtype="float64")[order] + 0.0,
                             dtype=np.float64)
    angles = np.asarray(archive.node_angles, dtype="float64").reshape(len(numbers), 3)[order]
    frames, node_frames = _rotated_nodes(node_ids, angles)

    # --- steps 5 and 6: elements, dropped types, skip_elements, unknown type
    unknown, read_keys, skipped_seen, dropped, kept = {}, set(), {}, {}, []
    type_location = {}
    for row in archive.elem:
        elem = [int(v) for v in row]
        et_id, enum = elem[1], elem[8]
        if et_id not in et:
            raise ValueError(
                f"Ansys: element {enum} of ET type {et_id} not declared by an ET command "
                f"({name}); add ET,{et_id},<type number> to the file")
        ename, et_location = et[et_id]
        if ename in ANSYS_DROPPED:
            dropped_name = ANSYS_DROPPED[ename]
            k, where = dropped.get(dropped_name, (0, et_location))
            dropped[dropped_name] = (k + 1, where)
            continue
        if ename in ANSYS_ELEMENTS:
            type_name = ANSYS_ELEMENTS[ename]
            shape = element_nodes(type_name, elem[10:])
            key = type_name if shape is not None else f"{type_name}/degenerate"
            if type_name == "COMBIN14":
                ko = keyopts.get(et_id, {})
                k2, k3 = int(ko.get(2, 0)), int(ko.get(3, 0))
                if k2 > 6 or k2 < 0:
                    key, shape = f"COMBIN14/{k2}", None
                elif k2 == 0 and k3 != 0:
                    key, shape = f"COMBIN14/k3={k3}", None
        else:
            type_name, shape, key = str(ename), None, str(ename)
        if type_name in skipped or (key != type_name and key in skipped):
            skipped_key = type_name if type_name in skipped else key
            k, where = skipped_seen.get(skipped_key, (0, et_location))
            skipped_seen[skipped_key] = (k + 1, where)
            continue
        if shape is None and key in type_map:
            neutral = type_map[key]
            mapped_nodes = [v for v in elem[10:] if v != 0]
            if ELEMENT_TYPES[neutral] != len(mapped_nodes):
                raise ValueError(
                    f"Ansys: element {enum}: element_map reads {key!r} as {neutral}, but the "
                    f"row has {len(mapped_nodes)} nonzero node(s) and a {neutral} expects "
                    f"{ELEMENT_TYPES[neutral]}; fix element_map or the file")
            shape = neutral, mapped_nodes
        if shape is None:
            k, where = unknown.get(key, (0, et_location))
            unknown[key] = (k + 1, where)
            continue
        read_keys.add(key)
        type_location.setdefault(key, et_location)
        options = tuple((f"KEYOPT({k})", int(v)) for k, v in sorted(keyopts.get(et_id, {}).items())
                        if v and k not in _KEYOPT_IN_DATA.get(type_name, ()))
        kept.append((enum, key, shape[0], list(shape[1]), elem, options))
    if unknown:
        raise ValueError(unknown_element_message("Ansys", unknown, read_keys))
    for key, (k, where) in skipped_seen.items():
        unsupported.append(UnsupportedCard(
            key, where, f"{k} element(s) {key} skipped by skip_elements: absent from the mesh "
            "and from the sets", count=k))
    for dropped_name in sorted(dropped):
        k, where = dropped[dropped_name]
        unsupported.append(UnsupportedCard(
            dropped_name, where, f"{k} element(s) {dropped_name} (contact, surface effect or "
            "mesh-only element): dropped; declare the contact with dyna_jax.model.Setup.contact on the "
            "named sets", count=k))

    # --- step 7: blocks (neutral type, key, property, options), by increasing element number
    blocks, block_order = {}, []
    for enum, key, neutral, nodes, elem, options in sorted(kept, key=lambda r: r[0]):
        prop = f"SECNUM_{elem[3]}" if elem[3] > 0 else None
        k = (neutral, key, prop, options)
        if k not in blocks:
            blocks[k] = {"ids": [], "conn": [], "data": {}}
            block_order.append(k)
        blocks[k]["ids"].append(enum)
        blocks[k]["conn"].append(nodes)
        if key == "BEAM188":
            raw = elem[10:]
            blocks[k]["data"].setdefault("k_node", []).append(raw[2] if len(raw) > 2 else 0)
        elif key == "COMBIN14":
            ko = keyopts.get(elem[1], {})
            k2 = int(ko.get(2, 0))
            blocks[k]["data"].setdefault("components", []).append(
                [k2, k2] if 1 <= k2 <= 6 else [0, 0])
    elements = []
    for k in block_order:
        neutral, key, prop, options = k
        data = {}
        if "k_node" in blocks[k]["data"]:
            data["k_node"] = np.asarray(blocks[k]["data"]["k_node"], dtype=np.int64)
        if "components" in blocks[k]["data"]:
            data["components"] = np.asarray(blocks[k]["data"]["components"],
                                                 dtype=np.int64)
        elements.append(ElementBlock(type=neutral, ids=_int64(blocks[k]["ids"]),
                                     connectivity=np.asarray(blocks[k]["conn"],
                                                                  dtype=np.int64),
                                     property=prop, source_type=key, data=data,
                                     options=dict(options)))

    # --- step 8: sets by element attribute, and values not read
    attributes = {}
    for enum, key, neutral, nodes, elem, _ in kept:
        for value, prefix in ((elem[0], "MAT"), (elem[2], "REAL"), (elem[1], "TYPE"),
                              (elem[3], "SECNUM")):
            if value > 0:
                attributes.setdefault(f"{prefix}_{value}", []).append(enum)
    element_sets = {set_name: _int64(ids) for set_name, ids in attributes.items()}
    valued = {}
    for enum, key, neutral, nodes, elem, _ in kept:
        if key in VALUE_ELEMENTS:
            valued.setdefault(key, []).append(enum)
    for type_name in sorted(valued):
        ids = valued[type_name]
        element_sets[type_name] = _int64(ids)
        unsupported.append(UnsupportedCard(
            type_name, type_location[type_name],
            f"{len(ids)} {type_name}: {VALUE_ELEMENTS[type_name]} not read (set {type_name}); "
            "dyna_jax.model.Setup has no such element: drop them with "
            f"skip_elements={{'{type_name}'}}", count=len(ids)))

    # --- step 9: CMBLOCK components (names in upper case, kept elements only)
    node_sets = {}
    for raw_name, raw_ids in archive.node_components.items():
        node_sets.setdefault(raw_name.upper(), []).extend(int(v) for v in raw_ids)
    node_sets = {set_name: _int64(ids) for set_name, ids in node_sets.items()}
    kept_ids = {r[0] for r in kept}
    element_components, reduced = {}, 0
    for raw_name, raw_ids in archive.element_components.items():
        ids = {int(v) for v in raw_ids}
        kept_in_component = sorted(ids & kept_ids)
        if kept_in_component:
            element_components.setdefault(raw_name.upper(), []).extend(kept_in_component)
        if ids != set(kept_in_component):
            reduced += 1
    for component_name, ids in element_components.items():
        element_sets[component_name] = _int64(ids)
    if reduced:
        unsupported.append(UnsupportedCard(
            "CMBLOCK", _position(positions, "CMBLOCK", name),
            f"{reduced} CMBLOCK component(s) reduced or empty (elements dropped or skipped): "
            "sets reduced or absent", count=reduced))

    # --- step 10: CMGRP groups and assembly (FICHE section 3.9)
    kept_members, dropped_members = {}, 0
    for group_name, members in cmgrp.items():
        kept_group = []
        for member in members:
            if member in element_components or member in cmgrp:
                if member not in kept_group:
                    kept_group.append(member)
            else:
                dropped_members += 1
        kept_members[group_name] = kept_group
    if dropped_members:
        unsupported.append(UnsupportedCard(
            "CMGRP", _position(positions, "CMGRP", name),
            f"{dropped_members} CMGRP member(s) dropped (node sets, empty components or unknown "
            "names): absent from the assemblies", count=dropped_members))
    assemblies = {}
    if element_components or cmgrp:
        root = cdb_path.stem
        if root in element_sets or root in node_sets or root in cmgrp:
            root += "_assembly"
        all_members = {m for kept_group in kept_members.values() for m in kept_group}
        heads = [g for g in cmgrp if g not in all_members]
        free = sorted(c for c in element_components if c not in all_members)
        assemblies[root] = heads + free
        for group_name in cmgrp:
            assemblies[group_name] = kept_members[group_name]

    # --- step 12 (before 11: its left-out properties go to the reasons): the materials
    materials, left_out = _materials(properties, element_sets)
    _warn_turned(kept, materials, name)

    # --- step 11: commands not taken
    for word in sorted(not_taken):
        k, where = not_taken[word]
        if word in MATERIAL_COMMANDS:
            reason = _material_reason(word, k, left_out.get(word, []))
        else:
            reason = (f"{k} {word}: not read (model setup, D-018); declare it with "
                      "dyna_jax.model.Setup on the named sets")
            if node_frames and word in NODAL_COMMANDS:
                reason += (f"; those of the {sum(map(len, node_frames.values()))} rotated nodes "
                           "(DeckData.node_frames) are along their own axes: frame=")
        unsupported.append(UnsupportedCard(word, where, reason, count=k))

    return DeckData(
        node_ids, coords, elements=elements,
        node_sets=dict(sorted(node_sets.items())),
        element_sets=dict(sorted(element_sets.items())),
        units=deck_units, unsupported=unsupported,
        source={"format": "ansys-cdb", "path": str(path), "files": [], "encoding": encoding,
                "sha256": digests([path])},
        frames=frames, node_frames=node_frames, assemblies=assemblies, materials=materials)


def _rotated_nodes(node_ids, angles):
    """``(frames, node_frames)`` of the nodes ``node_ids`` [N] (increasing) whose ``angles`` [N, 3] (THXY, THYZ, THZX,
    degrees) are not all zero: see step 4."""
    angles = np.round(angles, 12) + 0.0                                  # (+ 0.0: -0 is 0)
    rotated = np.flatnonzero((angles != 0.0).any(axis=1))
    if not rotated.size:
        return {}, {}
    triples, first, of = np.unique(angles[rotated], axis=0, return_index=True, return_inverse=True)
    rank = np.empty(first.size, dtype=np.int64)
    rank[np.argsort(first)] = np.arange(first.size)                      # in the order of the first node
    axes = _nodal_axes(triples)[np.argsort(rank)]
    k = rank[of.ravel()]
    ids = np.split(node_ids[rotated][np.argsort(k, kind="stable")], np.cumsum(np.bincount(k))[:-1])
    names = [f"ROTATED_{i + 1}" for i in range(first.size)]
    return ({name: {"origin": (0.0, 0.0, 0.0), "axes": a} for name, a in zip(names, axes)}, dict(zip(names, ids)))


def _nodal_axes(angles):
    """[n, 3, 3]: the axes (rows) of the nodal coordinate systems of ``angles`` [n, 3], THXY, THYZ, THZX in degrees: the
    global axes turned by THXY about the nodal z (positive from x towards y), then by THYZ about the nodal x so turned
    (from y towards z), then by THZX about the nodal y so turned (from z towards x). The axes are then the columns of
    Rz(THXY) Rx(THYZ) Ry(THZX). Source: the Mechanical APDL Command Reference, command N (arguments THXY, "First
    rotation about nodal Z (positive X toward Y)", THYZ, "Second rotation about nodal X (positive Y toward Z)", THZX,
    "Third rotation about nodal Y (positive Z toward X)"), whose angles the NBLOCK of a CDB file holds."""
    turns = np.round(angles / 90.0)                                      # exact at the multiples of 90 degrees
    rest = np.deg2rad(angles - 90.0 * turns)
    c0, s0 = np.cos(rest), np.sin(rest)
    quarter = turns.astype(np.int64) % 4
    c = np.choose(quarter, [c0, -s0, -c0, s0]) + 0.0
    s = np.choose(quarter, [s0, c0, -s0, -c0]) + 0.0
    zero, one = np.zeros(len(angles)), np.ones(len(angles))

    def rows(*entries):
        return np.stack(entries, axis=1).reshape(-1, 3, 3)

    about_z = rows(c[:, 0], -s[:, 0], zero, s[:, 0], c[:, 0], zero, zero, zero, one)
    about_x = rows(one, zero, zero, zero, c[:, 1], -s[:, 1], zero, s[:, 1], c[:, 1])
    about_y = rows(c[:, 2], zero, s[:, 2], zero, one, zero, -s[:, 2], zero, c[:, 2])
    return np.transpose(about_z @ about_x @ about_y, (0, 2, 1)) + 0.0


def _int64(ids):
    """int64 array, sorted, without duplicates."""
    return np.asarray(sorted({int(i) for i in ids}), dtype=np.int64)


def _material_property(properties, fields, word, where):
    """Record the property of one MP or MPDATA command in ``properties`` = {(material, label):
    {"values": {location: value}, "polynomial": bool, "card": word, "where": "file:line",
    "number": bool}} (the last command of a label replaces the former, an MPDATA at another location
    of the same label adds to it). Returns nothing; a command too short is skipped."""
    blocked = len(fields) > 1 and re.match(r"R\d|UNBL$", fields[1], re.I) is not None
    if word == "MP":                       # MP,Lab,MAT,C0,C1,C2,C3,C4
        if len(fields) < 3 or not fields[1]:
            return
        label, mat, first, values = fields[1], fields[2], 1, fields[3:4] or [""]
        polynomial = any((_number(f) or 0.0) != 0.0 or (f and _number(f) is None) for f in fields[4:8])
    elif blocked:                          # MPDATA,R5.0,LENGTH,Lab,MAT,STLOC,C1,...
        if len(fields) < 6:
            return
        label, mat, first, values = fields[3], fields[4], fields[5], fields[6:]
        length = _number(fields[2])
        if length is not None and length == int(length) and int(length) >= 1:
            values = (values + [None] * int(length))[:int(length)]     # None: a value on a next line
        polynomial = False
    else:                                  # MPDATA,Lab,MAT,STLOC,C1,...,C6
        if len(fields) < 4:
            return
        label, mat, first, values = fields[1], fields[2], fields[3], fields[4:10]
        polynomial = False
    label = label.strip().upper()
    material = _number(mat)
    if not label or material is None or material != int(material):
        why = ("no label" if not label else "no material number" if not mat.strip() else
               "material not read as a number")
        properties[(mat.strip() or "?", label)] = {"values": {}, "polynomial": False, "card": word,
                                                   "where": where, "number": False, "why": why}
        return
    key = (int(material), label)
    entry = properties.get(key)
    if word == "MP":
        start = 1.0
    elif not first.strip():                # an empty STLOC: the last location filled + 1 (Ansys)
        filled = entry["values"] if entry is not None and entry["card"] == "MPDATA" else {}
        start = float(max(filled) + 1 if filled else 1)
    else:
        start = _number(first)
    if start is None or start != int(start) or start < 1:
        properties[key] = {"values": {}, "polynomial": False, "card": word, "number": False,
                           "where": entry["where"] if entry else where, "why": "location not read"}
        return
    while values and values[-1] == "":     # trailing empty fields
        values = values[:-1]
    numbers = [None if v is None else _number(v) if v else 0.0 for v in values] or [0.0]
    if word == "MP" or entry is None or entry["card"] == "MP":
        entry = properties[key] = {"values": {}, "polynomial": False, "card": word,
                                   "where": entry["where"] if entry else where, "number": True}
    entry["polynomial"] = polynomial
    entry["card"] = word
    for i, value in enumerate(numbers):
        entry["values"][int(start) + i] = value
    entry["number"] = entry["number"] and all(v is not None for v in numbers)


def _materials(properties, element_sets):
    """``DeckData.materials`` of the properties of MP and MPDATA (step 12), and the properties left out
    by command: {word: ["<label> of MAT_<m> (<why>)"]}."""
    by_material, left_out, first = {}, {}, {}
    for (material, label), entry in properties.items():
        first.setdefault(material, entry["where"])     # the first command of the material
        why = (entry.get("why", "not read as a number") if not entry["number"] else
               "temperature coefficients" if entry["polynomial"] else
               f"{len(entry['values'])} temperatures" if set(entry["values"]) != {1} else None)
        name = f"MAT_{material}"
        if why is not None:
            left_out.setdefault(entry["card"], []).append(f"{label} of {name} ({why})")
            continue
        record = by_material.setdefault(material, {"card": "MP", "constants": {}, "element_sets":
                                                   [name] if name in element_sets else [],
                                                   "location": first[material]})
        record["constants"][label] = entry["values"][1]
        if entry["card"] == "MPDATA":
            record["card"] = "MPDATA"
    return {f"MAT_{m}": by_material[m] for m in sorted(by_material)}, left_out


def _warn_turned(kept, materials, file_name) -> None:
    """Say at WARNING level the elements of an anisotropic material (`_ANISOTROPIC_LABELS` among its constants) in an
    element coordinate system (ESYS > 0, the fifth field of their EBLOCK row): its axes are not read (task T03.4)."""
    systems = {}
    for enum, _, _, _, elem, _ in kept:
        if elem[4] > 0 and elem[0] > 0:
            systems.setdefault(elem[0], {}).setdefault(elem[4], []).append(enum)
    for material in sorted(systems):
        labels = sorted(set(materials.get(f"MAT_{material}", {}).get("constants", {})) & _ANISOTROPIC_LABELS)
        if not labels:
            continue
        ids = sorted(e for elements in systems[material].values() for e in elements)
        _log.warning("Ansys %s: %d elements of MAT_%d (e.g. %s) are in the element coordinate systems ESYS %s, and "
                     "the constants of the material are anisotropic (%s): these axes are not read, a material "
                     "declared from them is in the global axes of the mesh; declare its axes, setup.frame(name, "
                     "axes=...) (or shape='cylindrical'), then setup.assign(material, cells='MAT_%d', frame=name)",
                     file_name, len(ids), material, ids[:5], sorted(systems[material]), ", ".join(labels), material)


def _material_reason(word, k, left_out):
    """The reason of the ``UnsupportedCard`` of a command of ``MATERIAL_COMMANDS``."""
    if word == "MPTEMP":
        return (f"{k} MPTEMP: temperatures of the material tables, not read: a property of one value is "
                "in DeckData.materials, one given at several temperatures is left out (dyna_jax is isothermal)")
    reason = (f"{k} {word}: material constants, read into DeckData.materials as written (labels and "
              "conventions of Ansys), not declared: declare the materials with dyna_jax.model.Setup.material "
              "on the sets MAT_<n>")
    if left_out:
        shown = ", ".join(left_out[:5]) + (f" and {len(left_out) - 5} more" if len(left_out) > 5 else "")
        reason += f"; left out of DeckData.materials: {shown}"
    return reason


def _file_lines(file_path, encoding):
    """The lines of a file, split (line ends removed)."""
    with open(file_path, "r", encoding=encoding) as stream:
        return text_lines(stream.read())


def _position(positions, command, main_name):
    """``file:line`` of the first occurrence of a command; ``?`` if not found."""
    return positions.get(command, f"{main_name}:?")


def _command_int(fields, i, word, where):
    """Integer expected in field ``i`` of a command; ValueError at ``file:line`` otherwise."""
    if len(fields) <= i or not fields[i]:
        raise ValueError(f"{word}: missing integer field ({where}); check the command")
    try:
        return int(fields[i])
    except ValueError:
        raise ValueError(f"{word}: {fields[i]!r} is not an integer ({where}); check the "
                         "command") from None


def _etblock_format(text, where):
    """Field widths of an ETBLOCK row from its format line, such as ``(2i9,19a9)``: a list with one
    width per field (the integer fields, then the character fields)."""
    match = re.fullmatch(r"\(\s*(\d+)\s*i\s*(\d+)\s*(?:,\s*(\d+)\s*a\s*(\d+)\s*)?\)", text.strip(), re.I)
    if match is None:
        raise ValueError(f"ETBLOCK: format line {text.strip()!r} not read ({where}); expected "
                         "(<n>i<w>,<m>a<w>) as CDWRITE writes it")
    n_int, w_int, n_chr, w_chr = (int(g) if g else 0 for g in match.groups())
    return [w_int] * n_int + [w_chr] * n_chr


def _etblock_row(raw, widths, where):
    """The integers of one ETBLOCK row (``None`` for a blank field), cut by the widths of its format."""
    values, start = [], 0
    for width in widths:
        field = raw[start:start + width].strip()
        start += width
        try:
            values.append(int(field) if field else None)
        except ValueError:
            raise ValueError(f"ETBLOCK: {field!r} is not an integer ({where}); check the block") from None
    if values[:1] == [None] or (values[0] != -1 and (len(values) < 2 or values[1] is None)):
        raise ValueError(f"ETBLOCK: a row needs the type number and the element number ({where})")
    return values


def _scan_commands(file_path, encoding):
    """Scan of the APDL commands of a ``.cdb`` (FICHE section 3.8).

    Returns ``(et, keyopts, label, units_location, cmgrp, positions, not_taken, properties)``:
    ``et`` = {itype: (number of the Ansys type, "file:line")}; ``keyopts`` =
    {itype: {k: value}} of the KEYOPT; ``label`` and ``units_location`` = last ``/UNITS``;
    ``cmgrp`` = {name: [members]}; ``positions`` = first occurrence of each command;
    ``not_taken`` = {word: (count, first occurrence)} of the commands not read (the MP, MPDATA and
    MPTEMP included: they are reported); ``properties`` = the material properties of MP and MPDATA
    (`_material_property`).

    Element types come from ``ET`` lines or from an ``ETBLOCK`` (what CDWRITE writes since
    Ansys 2023 R1; Programmer's Reference, "Coded Database File Commands"):
    ``ETBLOCK,NUMTYPES,MAXTYPE``, a format line such as ``(2i9,19a9)``, then one row per type
    (type number, element number, KEYOPT(1) to KEYOPT(18), INOPR not read) and a closing
    ``-1``. A type declared twice keeps its first declaration, as with ET lines.
    """
    name = file_path.name
    et, keyopts, cmgrp, positions, not_taken, properties = {}, {}, {}, {}, {}, {}
    label, units_location = None, None
    etblock = None                       # inside an ETBLOCK: {"widths", "announced", "rows", "where"}
    for number, raw in enumerate(_file_lines(file_path, encoding), 1):
        if etblock is not None:
            where = f"{name}:{number}"
            if not raw.strip() or raw.lstrip().startswith("!"):
                continue
            if etblock["widths"] is None:
                etblock["widths"] = _etblock_format(raw, where)
                continue
            values = _etblock_row(raw, etblock["widths"], where)
            if values[0] == -1:
                if etblock["rows"] != etblock["announced"]:
                    raise ValueError(f"ETBLOCK announces {etblock['announced']} element types, "
                                     f"{etblock['rows']} rows read ({etblock['where']}); check the block")
                etblock = None
                continue
            etblock["rows"] += 1
            if values[0] not in et:
                et[values[0]] = (values[1], where)
                ko = keyopts.setdefault(values[0], {})        # a KEYOPT command already read stays
                for j, value in enumerate(values[2:20], 1):
                    if value is not None:
                        ko.setdefault(j, value)
            continue
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")]
        word = fields[0].upper()
        if not re.fullmatch(r"[A-Z/*~][A-Z0-9_/*~]*", word):
            continue
        if word in ("N", "EN") and len(fields) > 1 and re.match(r"R\d|UNBL$", fields[1], re.I):
            continue                       # end of block marker N,R5.3,LOC / N,UNBL,LOC / EN,R5.5,ATTR
        where = f"{name}:{number}"
        positions.setdefault(word, where)
        if word == "ET":
            itype = _command_int(fields, 1, "ET", where)
            type_number = _command_int(fields, 2, "ET", where)
            if itype in et:                               # the first ET line of the type counts,
                continue                                  # its KEYOPT too
            et[itype] = (type_number, where)
            ko = keyopts.setdefault(itype, {})
            for j in range(1, 7):
                if len(fields) > 2 + j and fields[2 + j]:
                    ko[j] = _command_int(fields, 2 + j, "ET", where)
        elif word == "ETBLOCK":
            etblock = {"widths": None, "announced": _command_int(fields, 1, "ETBLOCK", where),
                       "rows": 0, "where": where}
        elif word in ("KEYOP", "KEYOPT"):
            itype = _command_int(fields, 1, word, where)
            k = _command_int(fields, 2, word, where)
            keyopts.setdefault(itype, {})[k] = _command_int(fields, 3, word, where)
        elif word == "/UNITS":
            if len(fields) > 1 and fields[1]:
                label, units_location = fields[1].upper(), where
        elif word == "CMGRP":
            if len(fields) < 2 or not fields[1]:
                raise ValueError(f"CMGRP without a name ({where}); write CMGRP,<name>,"
                                 "<members...>")
            members = cmgrp.setdefault(fields[1].upper(), [])
            for value in fields[2:]:
                if value and value.upper() not in members:
                    members.append(value.upper())
        elif word in ("NBLOCK", "EBLOCK", "CMBLOCK") or word in IGNORED_COMMANDS:
            continue
        else:
            if word in ("MP", "MPDATA"):
                _material_property(properties, fields, word, where)
            k, first = not_taken.get(word, (0, where))
            not_taken[word] = (k + 1, first)
    return et, keyopts, label, units_location, cmgrp, positions, not_taken, properties
