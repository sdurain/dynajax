"""The files of ``cache=`` of the two costly steps of a reduction: ``analysis.modal_analysis(K, M, n, cache=path)``
and ``reduction.static_basis(structure, what, cache=path)`` (task RB1, decision
``docs/decisions/2026-12-03-reduction-basis.md``; the mechanics of task E4, decision ``2026-12-02-reduced-cache.md``).

    <path>   a zip of .npy arrays (``numpy.savez``, read with ``allow_pickle=False``):
      manifest       the JSON of the format of the step (``dyna_jax.<step>/1``), the version of dyna_jax, the key
                     (`key`), what the step adds (its names, its times) and the date
      <name>         the arrays of the result of the step

**The key** is what the result depends on, as digests (SHA-256): the bytes of the inputs (the pattern and the values
of the sparse matrices, the dense arrays), the settings, and the source of the code that computes the step (`code`,
per file). A result computed from other bytes (another value of a material, another mesh, a K assembled on another
device and differing by the round-off) is computed again: it is a cache, it is built again, never taken wrongly. A
file of another format, of another version of dyna_jax or of another key, absent or unreadable: the step computes and
writes the file over it, after an INFO that says why (which part of the key differs).

**The writing** goes into a temporary file beside the path (its own name per writer, process or thread), flushed and
synced, then renamed over it (`os.replace`): a crash or a concurrent reader never sees half a file.

Everything here is on the host; the messages are those of the step (its logger), which says what this module finds.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import time
import uuid
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from dyna_jax._version import __version__
from dyna_jax.linalg.sparse import SparseMatrix
from dyna_jax.reduction import _structure

#: The errors of a file that cannot be read: truncated, not a zip, an array or the manifest missing or broken (a
#: part of it not of its type: ``AttributeError``, ``TypeError``).
UNREADABLE = (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile)


class Mismatch(Exception):
    """Why a file does not hold the result asked: its message says it, for the INFO of the step."""


# ------------------------------------------------------------------------------------------------------ the key
@functools.cache
def code(entries: tuple) -> dict:
    """{file: digest} of the sources of ``entries`` (relative to the package: a file, or a folder and its ``.py``
    files), read once per process (the code that runs is the one imported then)."""
    root = Path(__file__).resolve().parents[1]
    files = []
    for entry in entries:
        place = root / entry
        files += sorted(place.rglob("*.py")) if place.is_dir() else [place]
    out = {}
    for file in files:
        try:
            out[file.relative_to(root).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()[:16]
        except OSError:                           # an install without its sources: the version alone tells
            out[file.relative_to(root).as_posix()] = None
    return out


def _feed(digest, item) -> None:
    """Feed ``item`` to ``digest``, typed and delimited: None, bools, integers, floats (as float64), complex numbers,
    strings, mappings (sorted by key), sequences, arrays (dtype, shape, bytes), the sparse matrices of SciPy (their
    CSR pattern and values) and of dyna_jax (`linalg.SparseMatrix`: its pattern and its values); anything else by its
    type and its repr (an object of no fixed repr then never matches: the step computes again, never takes wrongly)."""
    if item is None:
        digest.update(b"N")
    elif isinstance(item, (bool, np.bool_)):
        digest.update(b"B1" if item else b"B0")
    elif isinstance(item, (int, np.integer)):
        digest.update(b"I%d;" % int(item))
    elif isinstance(item, (float, np.floating)):
        digest.update(b"F" + np.float64(item).tobytes())
    elif isinstance(item, (complex, np.complexfloating)):
        digest.update(b"C" + np.complex128(item).tobytes())
    elif isinstance(item, str):
        text = item.encode()
        digest.update(b"S%d:" % len(text) + text)
    elif isinstance(item, Mapping):
        digest.update(b"D%d:" % len(item))
        for key in sorted(item, key=str):
            _feed(digest, key)
            _feed(digest, item[key])
    elif isinstance(item, (list, tuple)):
        digest.update(b"L%d:" % len(item))
        for part in item:
            _feed(digest, part)
    elif hasattr(item, "tocsr") and hasattr(item, "nnz"):                     # SciPy sparse
        A = item.tocsr()
        A.sort_indices()
        digest.update(b"P" + repr(A.shape).encode())
        for array in (A.indptr.astype(np.int64), A.indices.astype(np.int64), A.data):
            _feed(digest, array)
    elif isinstance(item, SparseMatrix):
        csc = item.pattern.csc
        digest.update(b"M")
        _feed(digest, [int(csc.n), np.asarray(csc.indptr, np.int64), np.asarray(csc.indices, np.int64)])
        _feed(digest, np.asarray(item.values))
    elif hasattr(item, "shape") and hasattr(item, "dtype"):
        array = np.ascontiguousarray(np.asarray(item))
        digest.update(b"A" + array.dtype.str.encode() + repr(array.shape).encode())
        digest.update(array.tobytes())
    else:
        digest.update(b"R" + type(item).__qualname__.encode() + repr(item).encode())


def digest(item) -> str:
    """The SHA-256 of ``item`` (`_feed`), 32 hexadecimal characters."""
    out = hashlib.sha256()
    _feed(out, item)
    return out.hexdigest()[:32]


def key(code_of: dict, inputs: dict, settings: dict) -> dict:
    """The key of a result: ``{"code": {file: digest}, "inputs": {name: digest}, "settings": {name: digest}}``, plain
    data (JSON); ``inputs`` and ``settings`` named as the INFO says them (``"the stiffness K"``, ``"n_modes"``)."""
    return {"code": dict(code_of), "inputs": {name: digest(value) for name, value in inputs.items()},
            "settings": {name: digest(value) for name, value in settings.items()}}


def differences(found: dict, current: dict) -> list:
    """What differs between the key ``found`` (a file's) and ``current``, in words (empty: the same)."""
    out = []
    files = sorted(name for name in set(found.get("code", {})) | set(current["code"])
                   if found.get("code", {}).get(name) != current["code"].get(name))
    if files:
        out.append(f"the code of dyna_jax ({_few(files)})")
    for part in ("inputs", "settings"):
        names = [name for name in current[part] if found.get(part, {}).get(name) != current[part][name]]
        names += [name for name in found.get(part, {}) if name not in current[part]]
        if names:
            out.append(_few(names))
    return out


def _few(names: list, shown: int = 4) -> str:
    return ", ".join(names[:shown]) + (f" and {len(names) - shown} more" if len(names) > shown else "")


# --------------------------------------------------------------------------------------------------- the file
def path_of(cache, what: str) -> Path:
    """The file of ``cache=`` (a str or a path), its folder made (before the computation: a folder that cannot be
    made fails then, not after minutes); a folder refused. ``what`` starts the messages."""
    if not isinstance(cache, (str, os.PathLike)):
        raise TypeError(f"{what}: cache is the path of a file (str or pathlib.Path) or None, got "
                        f"{type(cache).__name__}")
    path = Path(cache).expanduser()
    if path.is_dir():
        raise ValueError(f"{what}: cache={str(cache)!r} is a folder; give the path of a file, e.g. "
                         f"{str(path / 'basis.npz')!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def concrete(trees, what: str) -> None:
    """Refuse ``cache=`` under a trace of JAX (``jax.jit``, ``jax.vmap``, ``jax.grad``): the file is read and written
    on the host, from the bytes of concrete inputs."""
    _structure.concrete(trees, f"{what}: cache= reads and writes a file from the bytes of its inputs, on the host: "
                        "call it outside jax.jit, jax.vmap and jax.grad (concrete inputs), or give cache=None")


def read(path: Path, step: str, current: dict) -> tuple:
    """``(manifest, arrays)`` of the file ``path`` when it holds the result of the step ``step`` (its format
    ``dyna_jax.<step>/1``) for the key ``current``; else raises `Mismatch`, which says why: absent, unreadable, of
    another format or version, or of another key (and what differs)."""
    if not path.exists():
        raise Mismatch(f"{path} does not exist")
    expected = _format(step)
    try:
        with np.load(path, allow_pickle=False) as data:
            manifest = json.loads(str(data["manifest"][()]))
            if not isinstance(manifest, dict) or manifest.get("format") != expected:
                kind = manifest.get("format") if isinstance(manifest, dict) else None
                raise Mismatch(f"{path} is of the format {kind!r}, this step reads {expected!r}")
            if manifest.get("dyna_jax") != __version__:
                raise Mismatch(f"{path} was written by dyna_jax {manifest.get('dyna_jax')}, this one is {__version__}")
            reasons = differences(manifest["key"], current)
            if reasons:
                raise Mismatch(f"{path} holds the result of other inputs: {'; '.join(reasons)} differ")
            arrays = {name: data[name] for name in data.files if name != "manifest"}
    except Mismatch:
        raise
    except UNREADABLE as err:
        raise Mismatch(f"{path} cannot be read ({type(err).__name__}: {err})") from None
    return manifest, arrays


def write(path: Path, step: str, current: dict, arrays: dict, extra: dict) -> int:
    """Write the file of the step ``step``: its manifest (format, version, the key ``current``, ``extra`` and the date)
    and ``arrays``, into a temporary file beside it (its own name: two processes or threads writing the same path
    never share it), then renamed over ``path`` (`os.replace`): never half a file. Returns its size in bytes."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")
    manifest = {"format": _format(step), "dyna_jax": __version__, "key": current, **extra,
                "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        with open(temporary, "wb") as file:
            np.savez(file, manifest=np.array(json.dumps(manifest)), **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path.stat().st_size


def _format(step: str) -> str:
    return f"dyna_jax.{step}/1"
