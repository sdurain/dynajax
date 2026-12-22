"""Writing `Results` to files, and reading them back.

The format follows the path:

========== ================================================================ ===============
path       content                                                          read by `load`
========== ================================================================ ===============
folder     native format (the one of ``run(store=...)``): ``results.json``   yes, memory-mapped
           and one ``.npy`` per array
``.npz``   one file holding every array and the JSON metadata                yes, in memory
``.csv``   `Results.table` (parameters, outputs, gradients as columns), and  no (exchange)
           ``<name>.csv.json`` beside it for the provenance
``.json``  metadata and table in one JSON document, for the web interface   no (exchange)
========== ================================================================ ===============
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from dyna_jax.doe import _storage
from dyna_jax.doe.results import Results
import os

#: Largest results written as JSON (a text format: use .npz or a folder beyond).
JSON_MAX_BYTES = 64 * 2**20


def export(results: Results, path: str | os.PathLike, overwrite: bool = False) -> Path:
    """Write ``results`` to ``path``: a folder (no suffix), ``.npz``, ``.csv`` or ``.json``.

    Parameters
    ----------
    results : Results
        The results to write.
    path : str or Path
        The destination; its suffix chooses the format.
    overwrite : bool, default False
        Replace an existing file or non-empty folder (kept otherwise).

    Returns
    -------
    Path
        The path written.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in ("", ".npz", ".csv", ".json"):
        raise ValueError(f"{path}: export to a folder (no suffix), .npz, .csv or .json")
    if path.exists() and not overwrite and (path.is_file() or any(path.iterdir())):
        raise FileExistsError(f"{path} exists: pass overwrite=True to replace it")
    if overwrite and path.is_dir() and suffix == "":
        if results.info.get("store") and Path(results.info["store"]).resolve() == path.resolve():
            return path                                         # already there
        _remove_folder(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    outputs, gradients = _storage.specs_of(results)
    metadata = _storage.manifest_of(results.design, outputs, gradients, results.selection,
                                    {**results.info, "store": None})
    if suffix == "":
        _storage.write_folder(results, path)
    elif suffix == ".npz":
        _storage.write_npz(results, path)
    elif suffix == ".csv":
        table = results.table()
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(table)
            writer.writerows(zip(*(map(repr, map(float, column)) for column in table.values())))
        path.with_name(path.name + ".json").write_text(json.dumps({**metadata, "table": path.name}, indent=1))
    else:
        if results.nbytes > JSON_MAX_BYTES:
            raise ValueError(f"results of {results.nbytes} bytes: too large for JSON, export to .npz or a folder")
        table = {k: [None if x != x else x for x in v.tolist()] for k, v in results.table().items()}   # NaN: null
        path.write_text(json.dumps({**metadata, "table": table}, allow_nan=False))
    return path


def load(path: str | os.PathLike) -> Results:
    """Read results written by ``run(store=...)`` or `export`.

    Parameters
    ----------
    path : str or Path
        A folder (memory-mapped) or a ``.npz`` file.

    Returns
    -------
    Results
        The design, the outputs and the gradients, as `run` returned them.
    """
    path = Path(path)
    if path.is_dir():
        return _storage.open_folder(path)
    if path.suffix.lower() == ".npz":
        return _storage.read_npz(path)
    raise ValueError(f"{path}: load a results folder or a .npz file (.csv and .json are exchange formats)")


def _remove_folder(folder: Path) -> None:
    """Remove a results folder written by this module (refuses any other folder)."""
    if not (folder / _storage.MANIFEST).exists():
        raise FileExistsError(f"{folder} is not a results folder: refusing to replace it")
    for item in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        item.rmdir() if item.is_dir() else item.unlink()
    folder.rmdir()
