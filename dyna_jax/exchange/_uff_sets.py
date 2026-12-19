"""Splitting of a Universal File (UFF, UNV) into datasets, without pyuff (private).

A single splitter for the two readers of the format: ``exchange/experiments/uff.py``
(``_split_datasets``, WP07: measurements 58, 55, 164...) and ``exchange/fe/unv.py``
(``read_datasets``, WP139: mesh 2411, 2412, 2467...). Written first in ``uff.py``, copied
into ``unv.py`` during the WP139 work package (contract ``independance-step1``), pooled here at
integration (gate G4). Neither pyuff nor numpy: bytes and line numbers.

Rules (those of ``uff.py``)
---------------------------
1. The file is read as bytes and split on ``b"\\n"``; a last empty line (file that ends with
   a newline) is removed. The final ``b"\\r"`` of a line is removed before any test
   (:func:`strip_cr`). Lines are numbered from 1 in the messages.
2. Delimiter (:func:`is_delim`): ``"    -1"`` (four spaces) followed only by spaces or
   tabs.
3. Outside a dataset, a line of spaces and tabs is skipped; any other line: error
   ``"outside"``.
4. After an opening delimiter, the number line: its first word, a final ``b`` or ``B`` =
   binary dataset (``58b``). No line after the delimiter: ``"no_number"``; a delimiter in its
   place: ``"empty"``; empty word or word that is not an integer: ``"number"``.
5. Text dataset: the lines up to the next (closing) delimiter; no closing delimiter:
   ``"truncated"``. Binary dataset: the end is the first occurrence of ``"    -1"`` followed
   by spaces, tabs, ``\\r`` and then a newline or the end of the file, searched in the bytes
   (binary data may contain ``b"\\n"``); absent: ``"truncated"``.

The errors are :class:`UffSetError` (``ValueError``) that carry their kind and their lines;
their text names ``file:line`` (that of ``unv.py``). ``uff.py`` turns them into its own
messages (prefixed by the line number), unchanged.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

__all__ = ["UffSetError", "RawSet", "strip_cr", "is_delim", "split_sets"]

#: Dataset delimiter: four spaces, "-1", then blanks.
_DELIM_RE = re.compile(rb"^ {4}-1[ \t]*$")
#: End of a binary dataset: the first occurrence of "    -1" followed by a newline, spaces or
#: the end.
_BIN_END_RE = re.compile(rb"    -1[ \t\r]*(?:\n|\Z)")

#: Text of each kind of error (dataset ``number`` for ``"truncated"``).
_TEXTS = {
    "outside": "text outside a dataset",
    "no_number": "unreadable dataset number",
    "empty": "unreadable dataset number",
    "number": "unreadable dataset number",
    "truncated": "dataset {number} truncated (no end delimiter)",
}


class UffSetError(ValueError):
    """Universal File that cannot be split (see the rules of the module).

    Attributes
    ----------
    kind : str
        ``"outside"`` (text outside a dataset), ``"no_number"`` (opening delimiter at the end
        of the file), ``"empty"`` (opening delimiter followed by a delimiter), ``"number"``
        (unreadable number), ``"truncated"`` (no end delimiter).
    name : str
        Name of the file, without directory.
    line : int
        Line named by the message (from 1): the faulty line for ``"outside"``; the number line
        (or the missing one) for the other kinds.
    open : int
        Line of the opening delimiter (``line`` for ``"outside"``).
    number : int or None
        Dataset number (``"truncated"`` only).

    Message: ``f"{name}:{line}: {text}"`` (``"m.unv:6: unreadable dataset number"``,
    ``"m.unv:2: dataset 2411 truncated (no end delimiter)"``).
    """

    def __init__(self, kind: str, name: str, line: int, open_line: int, number=None):
        super().__init__(f"{name}:{line}: " + _TEXTS[kind].format(number=number))
        self.kind = kind
        self.name = name
        self.line = line
        self.open = open_line
        self.number = number


@dataclass
class RawSet:
    """A split dataset.

    Attributes
    ----------
    number : int
        Dataset number (``58`` for a ``58b``).
    binary : bool
        True if the number ends with ``b`` or ``B``.
    open : int
        Line of the opening delimiter (from 1).
    num_idx : int
        Index (from 0) of the number line in ``raw``: it is line ``num_idx + 1`` of the
        file.
    body : list of int
        Indices of the data lines, between the number line and the closing delimiter (binary
        dataset: the whole lines before the line of its end).
    """

    number: int
    binary: bool
    open: int
    num_idx: int
    body: list = field(default_factory=list)


def strip_cr(line: bytes) -> bytes:
    """Remove the final carriage return of a raw line."""
    if line.endswith(b"\r"):
        return line[:-1]
    return line


def is_delim(line: bytes) -> bool:
    """True if the line (without CR) is a dataset delimiter."""
    return _DELIM_RE.match(line) is not None


def split_sets(path) -> tuple:
    """Split a Universal File into datasets, in the order of the file.

    Parameters
    ----------
    path : str or os.PathLike

    Returns
    -------
    (raw, sets) : ``raw`` = raw lines (``bytes``, split on ``b"\\n"``, ``\\r`` kept);
    ``sets`` = list of :class:`RawSet`.

    Raises
    ------
    FileNotFoundError
        Missing file.
    UffSetError
        See the rules of the module.
    """
    name = os.path.basename(os.fspath(path))
    with open(path, "rb") as fh:
        data = fh.read()
    raw = data.split(b"\n")
    if raw and raw[-1] == b"":
        raw.pop()
    n = len(raw)
    offsets = [0] * (n + 1)
    acc = 0
    for k in range(n):
        offsets[k] = acc
        acc += len(raw[k]) + 1
    offsets[n] = acc
    sets = []
    i = 0
    while i < n:
        core = strip_cr(raw[i])
        if not is_delim(core):
            if core.strip(b" \t") == b"":
                i += 1
                continue
            raise UffSetError("outside", name, i + 1, i + 1)
        open_no = i + 1
        num_idx = i + 1
        if num_idx >= n:
            raise UffSetError("no_number", name, num_idx + 1, open_no)
        if is_delim(strip_cr(raw[num_idx])):
            raise UffSetError("empty", name, num_idx + 1, open_no)
        words = strip_cr(raw[num_idx]).split()
        word = words[0].decode("latin-1") if words else ""
        binary = word.lower().endswith("b")
        try:
            number = int(word[:-1] if binary else word)
        except ValueError:
            raise UffSetError("number", name, num_idx + 1, open_no) from None
        if binary:
            start = offsets[num_idx + 1]
            find = _BIN_END_RE.search(data, start)
            if find is None:
                raise UffSetError("truncated", name, num_idx + 1, open_no, number)
            close_idx = num_idx + 1 + data.count(b"\n", start, find.start())
            sets.append(RawSet(number, True, open_no, num_idx, list(range(num_idx + 1, close_idx))))
            i = close_idx + 1
            continue
        body = []
        j = num_idx + 1
        while j < n and not is_delim(strip_cr(raw[j])):
            body.append(j)
            j += 1
        if j >= n:
            raise UffSetError("truncated", name, num_idx + 1, open_no, number)
        sets.append(RawSet(number, False, open_no, num_idx, body))
        i = j + 1
    return raw, sets
