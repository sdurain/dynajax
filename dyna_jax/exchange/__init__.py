"""Exchange with other finite-element tools: reading meshes, writing decks patched, writing scenes for ParaView.

``read_deck(path)`` reads the mesh of a model file and its named groups into a ``DeckData`` (file
ids, element blocks, node / element sets, surfaces, instances, units, and every card it did not
take, never dropped silently). ``dyna_jax.model.Mesh.from_deck(deck)`` turns it into the
computational mesh. By default only the mesh is read, and the materials, supports and loads are
declared in dyna_jax on the named groups; ``read_deck(path, setup=True)`` also reads the model
setup of the file (``DeckData.setup``, schema ``SETUP_SCHEMA``), which
``dyna_jax.model.Setup.from_deck(deck)`` declares: the Abaqus reader today (decisions
``docs/decisions/2026-12-04-deck-setup.md`` and ``2026-12-04-abaqus-setup-reader.md``).

The readers come from hytwin (decision D-018), ported from
PyTorch to NumPy. Each format has its own private module behind ``read_deck``, the one entry of the reading (the
extensions it recognizes: ``EXTENSIONS``):

=========  =======================================  ==========================================
format     extensions                               dependency (optional extra)
=========  =======================================  ==========================================
nastran    .bdf .dat .nas .fem (Nastran, OptiStruct)  pyNastran (BSD-3), extra ``nastran``
abaqus     .inp                                     none
ansys      .cdb                                     ansys-mapdl-reader (MIT), extra ``ansys``
unv        .unv (I-DEAS universal file)             none
meshio     .msh .med .vtk .vtu .xdmf .xmf .e .exo   meshio (MIT), extra ``meshio``
           .ex2 (gmsh, MED, VTK, XDMF, Exodus)
=========  =======================================  ==========================================

``write_deck(deck, path, nodes=, values=)`` writes a deck read again with new coordinates and new values of its
setup (Abaqus: nodes, instances, values; Ansys: nodes), the rest of the file copied byte for byte (decision
``docs/decisions/2026-12-15-patched-deck-writer.md``).

``read_deck`` writes what it read at INFO level to the logger ``dyna_jax.exchange``, one line (the file name, the
nodes, the elements by type, the sets, the duration), and the cards not read on a second line by what they hold
(materials, damping, rotation, gravity...; task MD7); the full path and each card not read at DEBUG level.

The scene of a model or of its results (``scene.py``): ``Scene`` and ``Field`` hold plain arrays (nodes, cells,
steps, fields, sets, a JSON ``meta``), which ``dyna_jax.view.scene`` builds and the viewer draws;
``write_scene(scene, path)`` writes it to one VTKHDF file that ParaView 5.12 or newer opens, ``read_scene(path)``
reads it back (schema ``SCHEMA``, ``"dyna_jax-scene/2"``). h5py (extra ``view``) is imported inside these two
functions only.
"""
from __future__ import annotations

import logging as _logging
import time as _time
from collections import Counter as _Counter
from pathlib import Path as _Path
from types import MappingProxyType as _MappingProxyType

import numpy as _np

from dyna_jax import _messages as _say
from dyna_jax.exchange import _abaqus, _ansys, _meshio, _nastran, _unv, _write, _write_abaqus, _write_ansys
from dyna_jax.exchange.deck import (ELEMENT_TYPES, FACES, SETUP_SCHEMA, UNIT_KEYS, DeckData, ElementBlock,
                                    UnsupportedCard)
from dyna_jax.exchange.scene import SCHEMA, Field, Scene, read_scene, write_scene
import os as _os
from collections.abc import Iterable as _Iterable

#: Format name -> (reader, file extensions, accepts an ``encoding``): the private readers of `read_deck`, which no
#: other public name reaches (one entry for reading a model file).
_READERS = {
    "nastran": (_nastran.read_nastran, (".bdf", ".dat", ".nas", ".fem"), True),
    "abaqus": (_abaqus.read_abaqus_inp, (".inp",), True),
    "ansys": (_ansys.read_ansys_cdb, (".cdb",), True),
    "unv": (_unv.read_unv, (".unv",), False),
    "meshio": (_meshio.read_meshio, tuple(_meshio.MESH_FORMATS), False),
}
#: ``DeckData.source["format"]`` -> (format name, file extensions, patch) of the formats that `write_deck` writes (the
#: names of `_READERS`); the others have no writer (decision ``docs/decisions/2026-12-15-patched-deck-writer.md``).
_WRITERS = {
    _abaqus.FORMAT: ("abaqus", _READERS["abaqus"][1], _write_abaqus.patch),
    "ansys-cdb": ("ansys", _READERS["ansys"][1], _write_ansys.patch),
}
#: The formats whose reader reads the model setup (``read_deck(..., setup=True)``), and the task that will give the
#: others one (decision ``docs/decisions/2026-12-04-deck-setup.md``).
_SETUP_READERS = frozenset({"abaqus"})
_SETUP_TASKS = {"ansys": "T12.2", "nastran": "T12.4"}
#: File extension (lower case, with its dot) -> format that `read_deck` chooses for it; read-only.
EXTENSIONS = _MappingProxyType({ext: name for name, (_, exts, _) in _READERS.items() for ext in exts})
#: What the cards not read hold, by their name (the name of the card in its format, upper case, without its ``*``
#: or ``,``): the INFO message of `read_deck` groups them so; the others are counted.
_HOLDS = {
    "materials": ("MP", "MPDATA", "MPTEMP", "TB", "TBDATA", "TBTEMP", "MAT1", "MAT2", "MAT8", "MAT9", "MATERIAL",
                  "ELASTIC", "DENSITY", "PLASTIC", "HYPERELASTIC", "CRPLIM"),
    "damping": ("ALPHAD", "BETAD", "DMPRAT", "MDAMP", "DAMPING"),
    "rotation": ("OMEGA", "CMOMEGA", "CGOMEGA", "DOMEGA", "DCGOMG", "CGLOC", "RFORCE"),
    "gravity": ("ACEL", "GRAV"),
    "supports": ("D", "DSYM", "SPC", "SPC1", "BOUNDARY"),
    "loads": ("F", "SF", "SFE", "BF", "BFE", "BFUNIF", "FORCE", "MOMENT", "PLOAD", "PLOAD4", "CLOAD", "DLOAD", "TEMP"),
}
_HOLD = {name: hold for hold, names in _HOLDS.items() for name in names}

_log = _logging.getLogger(__name__)


def read_deck(path: str | _os.PathLike, *, format: str | None = None, units: str | dict | None = None,
              element_map: dict | None = None, skip_elements: _Iterable[str] | None = None, encoding: str | None = None,
              setup: bool = False) -> DeckData:
    """Read the mesh of a model file and its named groups; with ``setup=True``, its model setup too.

    Parameters
    ----------
    path : str or Path
        The file. Abaqus, Nastran, ANSYS, UNV or any ``meshio`` format.
    format : str, optional
        ``"nastran"``, ``"abaqus"``, ``"ansys"``, ``"unv"`` or ``"meshio"``. Default: from the file extension.
    units : str or dict, optional
        Units when the file does not state them: a length unit (``"mm"``), or a dict with keys among ``length``,
        ``mass``, ``time``, ``force``, ``temperature``. Values are never converted.
    element_map : dict, optional
        Element type of the file (``"CQUAD4"``, ``"C3D10"``, ...) to a neutral type of ``ELEMENT_TYPES``, for a type the
        reader does not know.
    skip_elements : iterable of str, optional
        Element types of the file to drop (reported in ``DeckData.unsupported``).
    encoding : str, optional
        Text encoding of a Nastran, Abaqus or ANSYS file. Default ``"latin-1"``.
    setup : bool, default False
        Also read the model setup (materials, sections, supports, loads, contacts, steps) as plain data in
        ``DeckData.setup``, which `Setup.from_deck` declares. Abaqus only.

    Returns
    -------
    DeckData
        File ids, element blocks, node and element sets, surfaces, instances, units, and ``unsupported``: every card
        read but not taken, with the reason.

    Notes
    -----
    See ``docs/guide/exchange.md#read_deck``.

    Examples
    --------
    >>> deck = dj.exchange.read_deck("model.inp", units="mm", setup=True)
    >>> setup = dj.model.Setup.from_deck(deck, step=0)
    """
    path = _Path(path)
    if format is None:
        format = EXTENSIONS.get(path.suffix.lower())
        if format is None:
            raise ValueError(f"no reader for the extension {path.suffix!r} of {path.name}; known "
                             f"extensions {sorted(EXTENSIONS)}, or pass format= among {sorted(_READERS)}")
    if format not in _READERS:
        raise ValueError(f"unknown format {format!r}; available: {sorted(_READERS)}")
    reader, _, accepts_encoding = _READERS[format]
    options = {"units": units, "element_map": element_map, "skip_elements": skip_elements}
    if encoding is not None:
        if not accepts_encoding:
            raise ValueError(f"encoding= applies to the text formats nastran, abaqus and ansys, not {format!r}")
        options["encoding"] = encoding
    if not isinstance(setup, bool):
        raise TypeError(f"read_deck: setup is True or False, got {setup!r}")
    if setup:
        if format not in _SETUP_READERS:
            task = f" (task {_SETUP_TASKS[format]})" if format in _SETUP_TASKS else ""
            raise ValueError(f"read_deck: setup=True: the {format} reader does not read the model setup yet{task}; "
                             f"the formats that do are {sorted(_SETUP_READERS)}. Read the mesh with setup=False and "
                             "declare the setup with dyna_jax.model.Setup on its named groups")
        options["setup"] = True
    began = _time.perf_counter()
    deck = reader(path, **options)
    if _log.isEnabledFor(_logging.INFO):
        _report(path, format, deck, _time.perf_counter() - began)
    return deck


def write_deck(deck: DeckData, path: str | _os.PathLike, *, nodes: _np.ndarray | None = None,
               values: dict | None = None) -> _Path:
    """Write a deck again with new node coordinates and new values of its setup, patching only those fields.

    Parameters
    ----------
    deck : DeckData
        As returned by `read_deck` (``setup=True`` for ``values``). The file it was read from must exist and be
        unchanged.
    path : str or Path
        The file written: the extension of the deck's format, not the original file.
    nodes : array [n_nodes, 3] or [n_nodes, 2], optional
        Coordinates in the order of ``deck.node_ids`` and in the units of the file (after `Structure.with_nodes`). A
        coordinate equal to the one read is not rewritten.
    values : dict, optional
        ``{"<declaration>.<keyword>": number}`` of the declarations of ``deck.setup`` whose value is written in one
        field of a card (E, nu, rho, ...). Fields by node or cell are refused.

    Returns
    -------
    Path
        ``path``. Abaqus ``.inp`` (nodes and values), ANSYS ``.cdb`` (nodes). See ``docs/guide/exchange.md#write_deck``.

    Raises
    ------
    ValueError
        The file changed, the output is the original, a key has no place, or a value is traced or does not fit.

    Examples
    --------
    >>> dj.exchange.write_deck(deck, "brake_updated.inp", values={"S355M.E": 1.9e5})
    """
    if not isinstance(deck, DeckData):
        raise TypeError(f"write_deck: expected a DeckData read by read_deck, got {type(deck).__name__}")
    path = _Path(path)
    name, files = _write.check_files(deck, path)
    table = None
    if nodes is not None:
        table = _write.numbers(nodes, "nodes")
        if table.ndim != 2 or table.shape[0] != deck.n_nodes or table.shape[1] not in (2, 3):
            raise ValueError(f"write_deck: nodes has shape {table.shape}, expected [{deck.n_nodes}, 3] (or [..., 2] "
                             "for a plane model), in the order of deck.node_ids")
        if table.shape[1] == 2:
            table = _np.concatenate([table, deck.coords[:, 2:]], axis=1)
    report = _WRITERS[deck.source["format"]][2](deck, files, table, values)
    written = _write.write(files, path)
    _log.info("wrote %s (%s): %d nodes and %d values rewritten, %d file(s) written", path, name, report["nodes"],
              report["values"], len(written))
    return path


def _report(path: _Path, format: str, deck: DeckData, seconds: float) -> None:
    """The messages of `read_deck`: what was read (INFO, one line), the cards not read (INFO, by what they hold), the
    full path and each card not read (DEBUG)."""
    types = _Counter()
    for block in deck.elements:
        types[block.type] += int(block.ids.shape[0])
    sets = [_say.counted(len(sets), noun) for sets, noun in ((deck.node_sets, "node set"),
                                                              (deck.element_sets, "element set"),
                                                              (deck.surfaces, "surface")) if sets]
    _log.info("read: %s (%s): %s, %s; %s", path.name, format, _say.counted(deck.n_nodes, "node"),
              ", ".join(([f"{_say.count(n)} {name}" for name, n in types.items()] or ["no element"]) + sets),
              _say.took(seconds))
    _log.debug("read: %s", path)
    if deck.setup is not None:
        kinds = _Counter(body["kind"] for body in deck.setup["declarations"])
        steps = [f"{step['name']} ({step['analysis']}, {len(step['declarations'])} declarations)"
                 for step in deck.setup["steps"]]
        added = sum(len(names) for names in deck.setup["sets"].values())
        _log.info("setup of %s: %d model declarations (%s), %d steps%s; %d sets added", path.name,
                  sum(kinds.values()), ", ".join(f"{count} {kind}" for kind, count in kinds.items()) or "none",
                  len(steps), f": {', '.join(steps)}" if steps else "", added)
    if not deck.unsupported:
        return
    held, others = {}, _Counter()
    for card in deck.unsupported:
        hold = _HOLD.get(card.card.lstrip("*").upper().split(",")[0].strip())
        if hold is None:
            others[card.card] += card.count
        else:
            held.setdefault(hold, {})[card.card] = None
    text = ", ".join(f"{hold} ({', '.join(held[hold])})" for hold in _HOLDS if hold in held)
    if others:
        text += ("; " if text else "") + _say.counted(sum(others.values()), "other card")
    _log.info("read: not read from the deck: %s (DeckData.unsupported)", text)
    for card in deck.unsupported:
        _log.debug("not read: %s x%d at %s: %s", card.card, card.count, card.location, card.reason)


__all__ = ["DeckData", "ELEMENT_TYPES", "EXTENSIONS", "ElementBlock", "FACES", "Field", "SCHEMA", "SETUP_SCHEMA",
           "Scene", "UNIT_KEYS", "UnsupportedCard", "read_deck", "read_scene", "write_deck", "write_scene"]
