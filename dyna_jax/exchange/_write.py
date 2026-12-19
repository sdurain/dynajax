"""``write_deck``: a deck read, written again with new coordinates and new values (task T12.5).

The file the deck was read from is copied line by line and **only the patched fields are rewritten**: every other
byte (comments, line ends, encoding, the fields that keep their value) is kept, the included files that are
referenced by a relative path are written beside the output (patched or copied as they are). The text of each
format is patched by its private module (``_write_abaqus.py``, ``_write_ansys.py``); this one holds what they share:
the checks of the arguments and of the files, the lines of each file, the values to patch and the writing.
Decision ``docs/decisions/2026-12-15-patched-deck-writer.md``.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from pathlib import Path

import numpy as np

from dyna_jax.exchange.deck import DeckData

_log = logging.getLogger(__name__)

#: ``DeckData.source["format"]`` -> name of the format as `read_deck` says it, for the formats that have no writer.
_NO_WRITER = {
    "nastran-bdf": "nastran: its writer is not planned (the reader of its setup, task T12.4, is withdrawn from the "
                   "plan); patch the file with its own tools",
}


def digests(paths) -> dict:
    """``{str(path): SHA-256 hex digest}`` of the files: the fingerprint that `read_deck` keeps in
    ``DeckData.source["sha256"]`` and that `write_deck` compares."""
    result = {}
    for path in paths:
        result[str(path)] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return result


_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


def text_lines(text: str, keepends: bool = False) -> list:
    """The lines of a text, cut at CR LF, LF and CR only, as the code the files come from cuts them: ``str.splitlines``
    also cuts at the form feed, the file, group and record separators and NEL (the cp1252 ellipsis, byte 0x85, read as
    latin-1), and a comment holding one would shift every line after it. The one cut of the readers and of
    `write_deck`, so that they number the same lines."""
    lines = _LINE.findall(text)
    return lines if keepends else [line.rstrip("\r\n") for line in lines]


def field_number(text: str):
    """The float of a field of a file (a Fortran ``D`` exponent read), or None (a name, an expression, empty)."""
    try:
        return float(text.strip().replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def numbers(value, what: str) -> np.ndarray:
    """``value`` as a float64 array; a traced value (under ``jax.jit``) is refused, a non-finite one too."""
    try:
        result = np.asarray(value, dtype=np.float64)
    except Exception as error:  # noqa: BLE001 - a tracer raises a TypeError subclass of jax
        if "Tracer" in type(error).__name__:
            raise TypeError(f"write_deck: {what} is traced: write_deck writes numbers, outside jit (call it "
                            "with the values of a computation that has ended)") from error
        raise TypeError(f"write_deck: {what} is not a number or an array of numbers ({error})") from error
    if not np.isfinite(result).all():
        raise ValueError(f"write_deck: {what} holds a NaN or an infinite value")
    return result


def canonical(file) -> str:
    """The one name of a file: two spellings of a path (``sub/../nodes.inp``, ``nodes.inp``) are one file."""
    return str(Path(file).resolve())


class Files:
    """The lines of the files of a deck, loaded when a patch asks for them, and the set of those it changed.

    Every file is known by its resolved path (`canonical`): an included file reached by two spellings of its path is
    one file, one list of lines, one copy. ``lines(file)`` is the list of the lines of a file with their line ends (cut
    as the readers cut: `text_lines`); ``replace(file, number, text)`` changes the line ``number`` (from 1)."""

    def __init__(self, deck: DeckData):
        source = deck.source
        self.encoding = source["encoding"]
        self.main = canonical(source["path"])
        names = dict.fromkeys(canonical(f) for f in source.get("files", []))
        self.included = [f for f in names if f != self.main]
        self._lines = {}
        self.changed = set()
        self.includes = []           # (file that includes, INPUT= as written, file included): set by the format

    def lines(self, file: str) -> list:
        file = canonical(file)
        if file not in self._lines:
            if file != self.main and file not in self.included:
                raise ValueError(f"write_deck: the place of a value is in {file!r}, which the deck did not read "
                                 f"(its files: {[self.main] + self.included})")
            self._lines[file] = text_lines(Path(file).read_bytes().decode(self.encoding), True)
        return self._lines[file]

    def replace(self, file: str, number: int, text: str) -> None:
        lines = self.lines(file)
        if not 1 <= number <= len(lines):
            raise ValueError(f"write_deck: line {number} of {file} does not exist: read the deck again")
        lines[number - 1] = text
        self.changed.add(canonical(file))


def split_eol(line: str) -> tuple:
    """``(text, line end)`` of a line with its end kept."""
    body = line.rstrip("\r\n")
    return body, line[len(body):]


def declared_values(deck: DeckData, values: dict) -> list:
    """The values of ``values`` (``{"<declaration>.<keyword>": number}``) at the places of the deck.

    Returns ``[(key, body, keyword, place, new value)]``, ``body`` the declaration of ``deck.setup`` and ``place``
    the place(s) of its ``source``; refuses, saying why, a deck read without ``setup=True``, an unknown
    declaration or keyword, a value of no single place (computed by the reader), and a field by node or by cell."""
    if not isinstance(values, dict):
        raise TypeError(f"write_deck: values is a dict {{'<declaration>.<keyword>': number}}, got {values!r}")
    if deck.setup is None:
        raise ValueError("write_deck: values= patches the declarations of deck.setup, which this deck does not "
                         "have: read it with read_deck(..., setup=True) (the formats whose reader reads the setup: "
                         "Abaqus; the ANSYS reader does not yet, task T12.2: only nodes= can be written for a .cdb)")
    bodies = {}
    for body in list(deck.setup["declarations"]) + [d for step in deck.setup["steps"] for d in step["declarations"]]:
        bodies.setdefault(body["name"], []).append(body)
    result = []
    for key, value in values.items():
        name, point, keyword = str(key).rpartition(".")
        if not point or not name or not keyword:
            raise ValueError(f"write_deck: values key {key!r}: expected '<declaration>.<keyword>', e.g. "
                             "'MAT_1.E'")
        if name not in bodies:
            raise ValueError(f"write_deck: values key {key!r}: no declaration named {name!r} in deck.setup "
                             f"(its names: {sorted(bodies)[:12]}{'...' if len(bodies) > 12 else ''})")
        if len(bodies[name]) > 1:
            raise ValueError(f"write_deck: values key {key!r}: {len(bodies[name])} declarations are named "
                             f"{name!r} (the model and its steps): not patched, to avoid choosing one")
        body = bodies[name][0]
        if keyword not in body["values"]:
            raise ValueError(f"write_deck: values key {key!r}: the declaration {name!r} has no value "
                             f"{keyword!r} (its values: {sorted(body['values'])})")
        read = body["values"][keyword]
        if isinstance(read, dict):
            raise ValueError(f"write_deck: values key {key!r}: a value by node or by cell is not patched "
                             "(the fields are written in several places of the file): patch the nodes= or "
                             "edit the file")
        place = body["source"]["values"].get(keyword)
        if place is None:
            raise ValueError(f"write_deck: values key {key!r}: {keyword!r} of {name!r} has no place in the file "
                             "(a value computed by the reader, a default of the format, written in no single "
                             "field, or written in another file than its *MATERIAL): it cannot be patched; patch "
                             "the values it comes from")
        result.append((key, body, keyword, place, numbers(value, f"values[{key!r}]")))
    return result


def check_files(deck: DeckData, path: Path) -> tuple:
    """The format of the deck, after the checks of the file and of the output: ``(format name, Files)``."""
    source = deck.source
    fmt = source.get("format")
    if fmt in _NO_WRITER:
        raise ValueError(f"write_deck: {_NO_WRITER[fmt]}")
    from dyna_jax.exchange import _WRITERS
    if fmt not in _WRITERS:
        raise ValueError(f"write_deck: no writer for the deck of format {fmt!r}; the formats written: "
                         f"{sorted(_WRITERS)}")
    name = _WRITERS[fmt][0]
    if "sha256" not in source or "path" not in source:
        raise ValueError("write_deck: this deck does not say which file it was read from (source['path'], "
                         "source['sha256']): build it with read_deck")
    origin = Path(source["path"])
    expected = source["sha256"]
    try:
        found = digests(expected)
    except OSError as error:
        raise ValueError(f"write_deck: the file of the deck is missing ({error}): the original file must stay "
                         "where it was read") from error
    for file, digest in expected.items():
        if found[file] != digest:
            raise ValueError(f"write_deck: the file {file} has changed since its reading (its SHA-256 differs): "
                             "read it again with read_deck, a patch of the old places would be wrong")
    suffixes = _WRITERS[fmt][1]
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"write_deck: the output {path.name!r} must have the extension of the format of the "
                         f"deck ({name}: {', '.join(suffixes)}), not {path.suffix!r}")
    if path.resolve() == origin.resolve():
        raise ValueError(f"write_deck: the output {path} is the file the deck was read from: give another "
                         "path (the original is never overwritten)")
    return name, Files(deck)


def written_paths(files: Files, path: Path) -> dict:
    """Where each file of the deck is written: ``{file read: file written}``. The main file goes to ``path``; an
    included file under the folder of the main file beside it, at the same relative place; one outside that folder is
    not copied."""
    base = Path(files.main).parent
    out = {files.main: path}
    for file in files.included:
        relative = os.path.relpath(file, base)
        if relative.startswith(os.pardir) or Path(relative).is_absolute():
            continue
        out[file] = path.parent / relative
    return out


def _reach(start: Path, target: str, folders: set):
    """The file that ``INPUT=target`` reads from the folder ``start`` once the files are written, or None when a
    folder on the way does not exist (``sub/../nodes.inp`` needs ``sub/``): the lexical result, each folder checked
    against the disk and against the ``folders`` that the writing creates."""
    absolute = Path(target).is_absolute()
    current = Path(Path(target).anchor) if absolute else Path(os.path.abspath(start))
    parts = Path(target).parts[1:] if absolute else Path(target).parts
    for k, part in enumerate(parts):
        if part == os.pardir:
            current = current.parent
        elif part != os.curdir:
            if k < len(parts) - 1 and not (current / part).is_dir() and (current / part) not in folders:
                return None
            current = current / part
    return current


def check_includes(files: Files, places: dict) -> None:
    """Refuse a patch that the written deck would not read, and say where an unchanged include leads.

    The include lines are copied as written, so from its new place an ``*INCLUDE`` reads ``INPUT=`` against the folder
    of the file written that holds it. A patched file must be the copy: else the deck written reads the old numbers
    while the message says that they were rewritten. An unchanged file that is not found where the original was
    read is only said (WARNING)."""
    folders = {Path(os.path.abspath(p)).parent for p in places.values()}
    folders |= {parent for f in list(folders) for parent in f.parents}
    lost = []
    for parent, target, included in files.includes:
        parent, included = canonical(parent), canonical(included)
        copy = places.get(included)
        where = _reach(places[parent].parent, target, folders) if parent in places else None
        copy_path = Path(os.path.abspath(copy)) if copy is not None else None
        if included in files.changed and (copy_path is None or where != copy_path):
            raise ValueError(f"write_deck: {included} must be patched, but the line INPUT={target} of {parent} would "
                             f"not read its copy from the place where the deck is written (it leads to "
                             f"{where if where is not None else 'a folder that is not written'}, the copy is "
                             f"{copy_path if copy_path is not None else 'not made'}): the patch would be lost "
                             "without a trace. Include the file by a relative path that stays under the folder of "
                             "the main file (no absolute path, no '..' that leaves it or goes through a folder that "
                             "is not there), or patch it yourself")
        reads = [p for p in (copy_path, Path(included)) if p is not None]
        if included not in files.changed and (where is None or where not in reads):
            lost.append((parent, target, str(where) if where is not None else "no such folder"))
    if lost:
        _log.warning("write_deck: from its new place the deck reads other files than the ones it was read from "
                     "(include lines are kept as written): %s", lost)


def write(files: Files, path: Path) -> list:
    """Write the main file and the included files to their places; returns the files written."""
    places = written_paths(files, path)
    check_includes(files, places)
    for file in files.changed:
        if file not in places:
            raise ValueError(f"write_deck: {file} must be patched but lies outside the folder of the main file")
    origins = {Path(f).resolve() for f in [files.main] + files.included}
    seen = {}
    for file, target in places.items():
        if target.resolve() in origins:
            raise ValueError(f"write_deck: writing {target} would overwrite a file of the deck read: choose a "
                             "folder that is not the one of the original")
        if target.resolve() in seen:
            raise ValueError(f"write_deck: {file} and {seen[target.resolve()]} would both be written to {target}")
        seen[target.resolve()] = file
    for file, target in places.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if file in files.changed:
            target.write_bytes("".join(files.lines(file)).encode(files.encoding))
        else:
            shutil.copyfile(file, target)
    return list(places.values())
