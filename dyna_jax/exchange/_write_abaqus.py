"""The patch of an Abaqus ``.inp`` for ``write_deck``: the coordinates of its nodes, the values of its setup.

A node is a data line ``id, x, y, z`` of ``*NODE`` (free format: the fields are cut at the commas as the reader cuts
them, ``_split_fields``); its place in the deck is found by the same scan of the keywords as the reader's
(``read_keywords``, which also gives the ``*INCLUDE`` lines) and a walk through the ``*PART``, ``*ASSEMBLY`` and
``*INSTANCE`` blocks, with the offsets and the placement of each instance that ``DeckData.instances`` keeps. The
reader's own walk is inside a 700-line function that numbers elements and sets at the same time: it is not shared (the
zones are six lines here). A node line is read once for each instance of its part, and for each part that includes the
file: the new coordinates of each copy are brought back to the frame of the part by the inverse placement, and all the
copies of a line must agree. A value of the setup is rewritten at its place ``[line, field]`` of ``DeckData.setup`` (a
data line cut at the commas, or the ``NAME=value`` of a keyword line). A field is rewritten only if its number changes;
the number is written by ``repr`` (up to 24 characters: free format, see the decision).
"""
from __future__ import annotations

import numpy as np

from dyna_jax.exchange._abaqus import _split_fields, read_keywords, unplace_nodes
from dyna_jax.exchange._write import Files, canonical, declared_values, field_number, split_eol
from dyna_jax.exchange.deck import DeckData

#: Two copies of one node line agree when their frames of the part differ by less than this, relative to the
#: coordinates of the node.
_AGREE = 1e-10


def _field(text: str, k: int, new: float, *, parameter: bool = False) -> str:
    """The line ``text`` (without its end) with the field ``k`` (cut at the commas outside quotes) rewritten as the
    number ``new``, its surrounding blanks kept; ``parameter``: the field is ``NAME=value``, the name and the ``=``
    are kept. A field beyond the end of the line is added."""
    parts = _split_fields(text, keep_quotes=True)
    while len(parts) <= k:
        parts.append("")
    old = parts[k]
    lead = old[:len(old) - len(old.lstrip())] or (" " if k else "")
    trail = old[len(old.rstrip()):]
    if parameter:
        head, _, tail = old.partition("=")
        blanks = tail[:len(tail) - len(tail.lstrip())]
        parts[k] = f"{head}={blanks}{new!r}{trail}"
    else:
        parts[k] = f"{lead}{new!r}{trail}"
    return ",".join(parts)


def _coordinate(fields: list, j: int, where: str) -> float:
    """The coordinate in field ``j`` of a node line; a field the line leaves out (or leaves empty) is zero."""
    if j >= len(fields) or not fields[j].strip():
        return 0.0
    number = field_number(fields[j])
    if number is None:
        raise ValueError(f"write_deck: {where}: the coordinate {fields[j].strip()!r} is not a number: the node "
                         "cannot be patched")
    return number


def _scan(deck: DeckData, files: Files) -> list:
    """The data lines of the ``*NODE`` of the file: ``[(file, line, id, owner)]``, ``owner`` ``("flat",)``,
    ``("part", NAME)``, ``("instance", NAME)`` or ``("assembly",)`` as the reader's zones; fills ``files.includes``."""
    zone, owner, rows = "model", None, []
    for kw in read_keywords(deck.source["path"], encoding=deck.source["encoding"], includes=files.includes):
        if kw.name == "PART":
            zone, owner = "part", ("part", str(kw.params.get("NAME", "")).upper())
        elif kw.name == "ASSEMBLY":
            zone, owner = "assembly", ("assembly",)
        elif kw.name == "INSTANCE":
            zone, owner = "instance", ("instance", str(kw.params.get("NAME", "")))
        elif kw.name == "END INSTANCE":
            zone, owner = "assembly", ("assembly",)
        elif kw.name in ("END PART", "END ASSEMBLY"):
            zone, owner = "model", None
        elif kw.name == "NODE":
            who = owner if zone != "model" else ("flat",)
            for fields, (file, line) in zip(kw.data, kw.lines):
                if fields:
                    rows.append((file, line, int(fields[0]), who))
    return rows


def _copies(deck: DeckData, owner: tuple, ident: int) -> list:
    """The nodes of the deck that a node line is for one owner: ``[(deck id, instance, translation, rotation)]``."""
    if owner[0] == "flat":
        return [(ident, None, None, None)]
    if owner[0] == "assembly":
        if "assembly" not in deck.source:
            raise ValueError("write_deck: the *NODE lines of the assembly are not in the deck read (no "
                             "source['assembly']): read the deck again")
        return [(ident + deck.source["assembly"]["node_offset"], None, None, None)]
    found = []
    for name, info in deck.instances.items():
        if (owner[0] == "part" and info["part"].upper() == owner[1]) or (owner[0] == "instance" and name == owner[1]):
            found.append((ident + info["node_offset"], name, info.get("translation"), info.get("rotation")))
    return found


def patch_nodes(deck: DeckData, files: Files, nodes: np.ndarray) -> int:
    """Rewrite the coordinates that differ in the ``*NODE`` lines; returns the number of nodes rewritten."""
    row_of = {int(i): k for k, i in enumerate(deck.node_ids.tolist())}
    lines = {}                                   # (file, line) -> (id, [copies]): one line, however many owners
    for file, line, ident, owner in _scan(deck, files):
        lines.setdefault((canonical(file), line), (ident, []))[1].extend(_copies(deck, owner, ident))
    count, seen = 0, set()
    for (file, line), (ident, copies) in lines.items():
        text, eol = split_eol(files.lines(file)[line - 1])
        fields = _split_fields(text)
        original = np.array([_coordinate(fields, j, f"{file}:{line}") for j in (1, 2, 3)])
        implied = []
        for deck_id, _, translation, rotation in copies:
            seen.add(deck_id)
            k = row_of.get(deck_id)
            if k is None:
                raise ValueError(f"write_deck: {file}:{line}: node {ident} is not a node of the deck: read the "
                                 "deck again (its file has changed or it was edited)")
            if translation is None and rotation is None:
                implied.append(nodes[k].copy())
            elif (nodes[k] == deck.coords[k]).all():
                implied.append(original)
            else:
                implied.append(unplace_nodes(nodes[k][None], translation, rotation)[0])
        if not implied:
            continue
        scale = _AGREE * (1.0 + max(float(np.abs(v).max()) for v in implied))
        for other in implied[1:]:
            if float(np.abs(other - implied[0]).max()) > scale:
                names = [c[1] for c in copies if c[1]] or ["the deck"]
                raise ValueError(f"write_deck: the node line {file}:{line} (node {ident}) is read {len(copies)} "
                                 f"times (by {', '.join(names)}) and the new coordinates give it different shapes in "
                                 f"the frame of its part: {implied[0].tolist()} and {other.tolist()}: give the same "
                                 "shape to every instance of a part and to the parts that include one file, or make "
                                 "them independent")
        new = implied[0]
        changed = [j for j in range(3) if new[j] != original[j]]
        if changed:
            for j in changed:
                text = _field(text, j + 1, float(new[j]))
            files.replace(file, line, text + eol)
            count += 1
    missing = len(deck.node_ids) - len(seen)
    if missing:
        raise ValueError(f"write_deck: {missing} nodes of the deck are in no *NODE line of its file: the nodes "
                         "of a generated set or of another file cannot be patched; read the deck again")
    return count


def patch_values(files: Files, items: list) -> int:
    """Rewrite the values of the setup at their places; returns the number of fields rewritten."""
    count = 0
    for key, body, keyword, place, new in items:
        file = body["source"]["file"]
        places = [place] if isinstance(place[0], int) else list(place)
        if new.ndim == 0 and len(places) > 1 or new.ndim == 1 and new.shape[0] != len(places) or new.ndim > 1:
            raise ValueError(f"write_deck: values[{key!r}] has {len(places)} place(s) in the file: give "
                             f"{'a list of that length' if len(places) > 1 else 'one number'}")
        read = body["values"][keyword]
        read = [read] if np.ndim(read) == 0 else list(read)
        for k, spot in enumerate(places):
            line, field = int(spot[0]), int(spot[1])
            conversion = spot[2] if len(spot) > 2 else None
            if conversion not in (None, "opposite"):
                raise ValueError(f"write_deck: values[{key!r}]: the value is converted from the file "
                                 f"({conversion!r}): this conversion is not written back")
            sign = -1.0 if conversion == "opposite" else 1.0
            value = float(new if new.ndim == 0 else new[k]) * sign
            text, eol = split_eol(files.lines(file)[line - 1])
            parts = _split_fields(text, keep_quotes=True)
            current = parts[field] if field < len(parts) else ""
            parameter = "=" in current
            number = field_number(current.partition("=")[2] if parameter else current)
            if number is None or float(read[min(k, len(read) - 1)]) * sign != number:
                raise ValueError(f"write_deck: {file}:{line}: field {field} is {current.strip()!r}, not the "
                                 f"value read for {key!r}: the file has changed, or the place is not a simple "
                                 "field; read the deck again")
            if number != value:
                files.replace(file, line, _field(text, field, value, parameter=parameter) + eol)
                count += 1
    return count


def patch(deck: DeckData, files: Files, nodes, values) -> dict:
    """The patch of an Abaqus deck: ``{"nodes": n rewritten, "values": n rewritten, "long": []}``."""
    items = declared_values(deck, values) if values else []
    report = {"nodes": 0, "values": 0, "long": []}
    if nodes is not None:
        report["nodes"] = patch_nodes(deck, files, nodes)
    else:
        _scan(deck, files)                         # the include lines, for the check of the files written
    if items:
        report["values"] = patch_values(files, items)
    return report
