"""The patch of an ANSYS ``.cdb`` for ``write_deck``: the coordinates of the nodes of its ``NBLOCK``.

The ``NBLOCK`` is a block of fixed-width lines whose layout its second line gives as a Fortran format, for example
``(3i9,6e21.13e3)``: three integers of 9 columns (node, solid-model entity, line location) then up to six reals of 21
columns (x, y, z, then the three angles of a rotated node). A coordinate that changes is rewritten in its own columns,
as the format writes it (one digit before the point, ``d`` decimals, the exponent on ``e`` digits when the format
says it: ``-6.0000000000000E-002``); the other fields of the line are kept as they are. A format with fewer than 12
decimals would not read back to 1e-12, and a number that does not fit its columns is refused: the layout of the file
is that of the code that reads it, and it is not changed. The ANSYS reader does not read the model setup yet (task
T12.2): no value is written.
"""
from __future__ import annotations

import re

import numpy as np

from dyna_jax.exchange._write import Files, field_number, split_eol
from dyna_jax.exchange.deck import DeckData

_FORMAT = re.compile(r"^\(\s*(\d+)\s*i\s*(\d+)\s*,\s*(\d+)\s*[ed]\s*(\d+)\s*\.\s*(\d+)\s*(?:[ed]\s*(\d+))?\s*\)$",
                     re.IGNORECASE)
#: The fewest decimals of the mantissa for a rewritten number to read back to 1e-12 relative (5e-13 at 12).
_MIN_DECIMALS = 12


def _real(value: float, width: int, decimals: int, digits: int | None, where: str) -> str:
    """``value`` in a field of ``width`` columns as Fortran writes ``E<width>.<decimals>E<digits>`` (one digit before
    the point); refuses a number that does not fit."""
    mantissa, _, exponent = f"{value:.{decimals}E}".partition("E")
    exponent = int(exponent)
    size = digits if digits else 2
    if abs(exponent) >= 10 ** size:
        raise ValueError(f"write_deck: {where}: the exponent of {value!r} does not fit the format of the NBLOCK "
                         f"(E{width}.{decimals}{f'E{digits}' if digits else ''})")
    text = f"{mantissa}E{'-' if exponent < 0 else '+'}{abs(exponent):0{size}d}"
    if len(text) > width:
        raise ValueError(f"write_deck: {where}: {value!r} does not fit the {width} columns of the NBLOCK")
    return text.rjust(width)


def patch_nodes(deck: DeckData, files: Files, nodes: np.ndarray) -> int:
    """Rewrite the coordinates that differ in the ``NBLOCK`` lines; returns the number of nodes rewritten."""
    file = files.main
    lines = files.lines(file)
    row_of = {int(i): k for k, i in enumerate(deck.node_ids.tolist())}
    count, seen, i = 0, 0, 0
    while i < len(lines):
        if lines[i].lstrip()[:7].upper() != "NBLOCK,":
            i += 1
            continue
        where = f"{file}:{i + 1}"
        found = _FORMAT.match(lines[i + 1].strip()) if i + 1 < len(lines) else None
        if found is None:
            raise ValueError(f"write_deck: {where}: the NBLOCK format line is not understood (expected something "
                             "like (3i9,6e21.13e3))")
        n_int, w_int, w_real = int(found.group(1)), int(found.group(2)), int(found.group(4))
        decimals = int(found.group(5))
        digits = int(found.group(6)) if found.group(6) else None
        first = n_int * w_int
        i += 2
        while i < len(lines):
            text, eol = split_eol(lines[i])
            head = text[:w_int].strip()
            if not head or head == "-1" or text.lstrip().upper().startswith("N,"):
                break
            try:
                ident = int(head)
            except ValueError:
                raise ValueError(f"write_deck: {file}:{i + 1}: {head!r} is not a node number in the NBLOCK that "
                                 f"starts at {where}: read the deck again") from None
            k = row_of.get(ident)
            if k is None:
                raise ValueError(f"write_deck: {file}:{i + 1}: node {ident} is not a node of the deck: read the "
                                 "deck again")
            seen += 1
            read = [field_number(text[first + j * w_real:first + (j + 1) * w_real]) or 0.0 for j in range(3)]
            changed = [j for j in range(3) if nodes[k][j] != read[j]]       # against the text, not deck.coords
            if changed:
                if decimals < _MIN_DECIMALS:
                    raise ValueError(f"write_deck: {where}: the format of the NBLOCK keeps {decimals} decimals, "
                                     f"fewer than the {_MIN_DECIMALS} that read back to 1e-12: not patched")
                zero = _real(0.0, w_real, decimals, digits, f"{file}:{i + 1}")
                for j in changed:
                    start = first + j * w_real
                    text = text.ljust(start + w_real)
                    for before in range(j):             # a field the line left out reads as zero
                        a = first + before * w_real
                        if not text[a:a + w_real].strip():
                            text = text[:a] + zero + text[a + w_real:]
                    text = (text[:start] + _real(float(nodes[k][j]), w_real, decimals, digits, f"{file}:{i + 1}")
                            + text[start + w_real:])
                lines[i] = text + eol
                files.changed.add(file)
                count += 1
            i += 1
    if seen != len(deck.node_ids):
        raise ValueError(f"write_deck: {len(deck.node_ids)} nodes in the deck, {seen} in the NBLOCK lines of its "
                         "file: read the deck again")
    return count


def patch(deck: DeckData, files: Files, nodes, values) -> dict:
    """The patch of an ANSYS deck: ``{"nodes": n rewritten, "values": 0, "long": []}``."""
    if values:
        raise ValueError("write_deck: the ANSYS reader does not read the model setup yet (task T12.2): no value "
                         "has a place in a .cdb; only nodes= can be written")
    return {"nodes": 0 if nodes is None else patch_nodes(deck, files, nodes), "values": 0, "long": []}
