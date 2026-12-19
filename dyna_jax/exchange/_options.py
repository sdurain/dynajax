"""Rules shared by the mesh readers (D-018 points 3 and 5): units, options, R5 message.

Private. A single text for the five mesh readers: ``abaqus_inp.py`` (WP35), ``nastran.py``
and ``ansys.py`` (WP36), ``unv.py`` (WP139), ``meshes.py`` (WP140, in the next cycle). During
the work packages, these rules were copied identically into each reader (contract
``independance-step1``: no cross import between bricks); they are pooled here at integration
(gate G4). ``abaqus_inp`` and ``unv`` make them public under the same names
(``from dyna_jax.exchange._abaqus import merge_units`` still works).

* :func:`check_units`: the ``units=`` option alone (step 1 of :func:`merge_units`), for a
  reader that checks its options before opening the file (WP36);
* :func:`merge_units`: units of the ``DeckData`` (file and ``units=``);
* :func:`element_options`: ``element_map`` and ``skip_elements`` options;
* :func:`unknown_element_message`: message of the R5 error for an unknown element type.

The error messages are those of WP35; the four delivered copies differed only in the wording
of the option ``TypeError`` and ``ValueError`` (error types, order of the checks, R5 message,
messages for a unit conflict and for a missing length unit: the same). No computation,
nothing differentiable.
"""

from __future__ import annotations

from dyna_jax.exchange.deck import ELEMENT_TYPES, UNIT_KEYS

__all__ = ["check_units", "merge_units", "element_options", "unknown_element_message"]


def check_units(units, *, fmt: str) -> dict:
    """Check the ``units=`` option and return it as a ``dict`` (step 1 of :func:`merge_units`).

    ``units``: None (``{}``), ``str`` (``"mm"`` means ``{"length": "mm"}``) or ``dict``
    (copied); any other type: ``TypeError``. Key outside ``dyna_jax.exchange.deck.UNIT_KEYS``:
    ``ValueError``. Value that is not a non-empty string: ``TypeError``. The keys are checked
    in dict order.

    Parameters
    ----------
    units : None, str or dict
        The ``units=`` option of the user.
    fmt : str (keyword)
        Format name in the messages.

    Returns
    -------
    dict : the given units (``{}`` for None).
    """
    if units is None:
        given = {}
    elif isinstance(units, str):
        given = {"length": units}
    elif isinstance(units, dict):
        given = dict(units)
    else:
        raise TypeError(f"{fmt}: units must be None, a string (\"mm\") or a dict with keys "
                        f"{sorted(UNIT_KEYS)}, got {type(units).__name__}")
    for key, value in given.items():
        if key not in UNIT_KEYS:
            raise ValueError(f"{fmt}: unknown unit key {key!r}; allowed "
                             f"{sorted(UNIT_KEYS)}")
        if not isinstance(value, str) or not value:
            raise TypeError(f"{fmt}: unit {key!r}: expected a non-empty string, got {value!r}")
    return given


def merge_units(file_units, units, *, fmt: str, name: str) -> dict:
    """Units of the ``DeckData`` (D-018 point 3; text shared by all the mesh readers).

    ``DeckData`` stays in the units of the file: no coordinate is converted (the conversion
    to meters belongs to WP50). Rules, in this order:

    1. ``units``: :func:`check_units` (None, ``str`` or ``dict``; ``TypeError`` or
       ``ValueError`` otherwise).
    2. A key given both by the file (``file_units``) and by ``units`` with two different
       values: ``ValueError`` (first conflicting key in sorted order), exact message::

           f"{fmt}: unit {key} of the file {name} = {from_file!r}, units= gives {given!r}: "
           f"the two differ; remove units= or fix the file (DeckData stays in the units of "
           f"the file)"

    3. Merge ``{**file_units, **units}``; without ``"length"``: ``ValueError``, exact
       message::

           f"{fmt}: the file {name} does not state the length unit; pass units=\"mm\" "
           f"(or \"m\"...), the unit of the coordinates in the file"

    4. Returns the merge, keys sorted.

    Example: ``merge_units({"force": "N", "length": "m"}, {"time": "s"}, fmt="UNV",
    name="m.unv")`` returns ``{"force": "N", "length": "m", "time": "s"}``.

    Parameters
    ----------
    file_units : dict
        Units the file gives (``{}`` for Abaqus and Nastran; dataset 164 for UNV;
        ``/UNITS`` for Ansys).
    units : None, str or dict
        The ``units=`` option of the user (or its form already checked by :func:`check_units`).
    fmt : str (keyword)
        Format name in the messages: ``"Abaqus"``, ``"Nastran"``, ``"Ansys"``, ``"UNV"``.
    name : str (keyword)
        Name of the file read, without directory.

    Returns
    -------
    dict : ``DeckData.units``, keys sorted.
    """
    given = check_units(units, fmt=fmt)
    for key in sorted(set(file_units) & set(given)):
        if file_units[key] != given[key]:
            raise ValueError(f"{fmt}: unit {key} of the file {name} = {file_units[key]!r}, "
                             f"units= gives {given[key]!r}: the two differ; remove units= or "
                             "fix the file (DeckData stays in the units of the file)")
    merged = {**file_units, **given}
    if "length" not in merged:
        raise ValueError(f"{fmt}: the file {name} does not state the length unit; pass "
                         "units=\"mm\" (or \"m\"...), the unit of the coordinates in the file")
    return dict(sorted(merged.items()))


def element_options(element_map=None, skip_elements=None) -> tuple:
    """Check the ``element_map`` and ``skip_elements`` options (D-018 point 5; shared text).

    * ``element_map``: None or ``dict`` ``{file type key: neutral type}``. Not a dict:
      ``TypeError``; key that is not a non-empty string: ``TypeError``; value outside
      ``dyna_jax.exchange.deck.ELEMENT_TYPES``: ``ValueError`` that lists the neutral types
      (``sorted(ELEMENT_TYPES)``).
    * ``skip_elements``: None or a collection (``set``, ``frozenset``, ``list``, ``tuple``) of
      keys. A single string, or an object that is not one of these collections: ``TypeError``
      (a string would be split into letters); item that is not a non-empty string:
      ``TypeError``.
    * A key in both ``element_map`` and ``skip_elements``: ``ValueError``.

    Keys are compared as they are (no change of case): Abaqus type in upper case
    (``"C3D27"``), Nastran card (``"CHEXA"``, ``"CPYRAM/13"``), UNV descriptor as a string
    (``"122"``).

    Use in a reader: an element of an **unknown** type whose key is in ``element_map`` is read
    as this neutral type, nodes in the order of the file, ``data = {}``, ``source_type`` = the
    key; its number of nodes must be that of the neutral type, otherwise a ``ValueError`` that
    names the element. A key of a type the reader can read has no effect. The elements of a
    ``skip_elements`` key are absent from the blocks and from the element sets (their nodes
    remain), and reported by one card per key:
    ``UnsupportedCard(key, first occurrence, f"{n} element(s) {key} skipped by skip_elements:
    absent from the mesh and from the sets", count=n)``.

    Returns
    -------
    (dict, frozenset) : ``(dict(element_map), frozenset(skip_elements))`` (``{}`` and
    ``frozenset()`` for None).
    """
    if element_map is None:
        type_map = {}
    elif isinstance(element_map, dict):
        type_map = dict(element_map)
    else:
        raise TypeError("element_map: expected a dict {file type: neutral type}, "
                        f"got {type(element_map).__name__}")
    for key, neutral in type_map.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"element_map: expected non-empty string keys (file type), "
                            f"got {key!r}")
        if not isinstance(neutral, str) or neutral not in ELEMENT_TYPES:
            raise ValueError(f"element_map[{key!r}] = {neutral!r}: unknown neutral type; "
                             f"allowed {', '.join(sorted(ELEMENT_TYPES))}")
    if skip_elements is None:
        skipped = frozenset()
    elif isinstance(skip_elements, (set, frozenset, list, tuple)):
        skipped = frozenset(skip_elements)
    else:
        raise TypeError("skip_elements: expected a set, frozenset, list or tuple of keys (a "
                        "single string would be split into letters), got "
                        f"{type(skip_elements).__name__}")
    for key in sorted(skipped, key=repr):
        if not isinstance(key, str) or not key:
            raise TypeError(f"skip_elements: expected non-empty string keys, got {key!r}")
    both = sorted(set(type_map) & skipped)
    if both:
        raise ValueError(f"key {both[0]!r} in both element_map and skip_elements: "
                         "choose one of the two options")
    return type_map, skipped


def unknown_element_message(fmt: str, unknown: dict, read_types) -> str:
    """Message of the R5 error for unknown element types (D-018 point 5; shared text).

    One sentence per unknown type, keys sorted, sentences joined by ``"\\n"``. Each sentence,
    character for character::

        f"{fmt}: element type {key!r} unknown to dyna_jax ({n} element(s), first "
        f"occurrence {location}); types read: {read}; what to do: convert it in the "
        f"mesher (example: C3D27 -> C3D20), or element_map={{{key!r}: '<neutral type>'}} if "
        f"its geometry is that of a neutral type ({neutral}), or skip_elements={{{key!r}}} "
        f"to skip it (reported)"

    with ``read = ", ".join(sorted(set(read_types)))`` (``"none"`` if empty) and
    ``neutral = ", ".join(sorted(ELEMENT_TYPES))``. The reader raises ``ValueError`` (its
    error class) with this message, before any computation.

    Parameters
    ----------
    fmt : str
        ``"Abaqus"``, ``"Nastran"``, ``"Ansys"``, ``"UNV"``.
    unknown : dict
        ``{key: (n, location)}``: number of elements of the type and first occurrence
        ``"<file>:<line>"`` (file without directory).
    read_types : collection of str
        Keys of the types read successfully in the file (types of the table and of
        ``element_map``; not those of ``skip_elements``).

    Returns
    -------
    str
    """
    read = ", ".join(sorted(set(read_types))) or "none"
    neutral = ", ".join(sorted(ELEMENT_TYPES))
    sentences = []
    for key in sorted(unknown):
        n, location = unknown[key]
        sentences.append(
            f"{fmt}: element type {key!r} unknown to dyna_jax ({n} element(s), first "
            f"occurrence {location}); types read: {read}; what to do: convert it in the "
            f"mesher (example: C3D27 -> C3D20), or element_map={{{key!r}: '<neutral type>'}} "
            f"if its geometry is that of a neutral type ({neutral}), or "
            f"skip_elements={{{key!r}}} to skip it (reported)")
    return "\n".join(sentences)
