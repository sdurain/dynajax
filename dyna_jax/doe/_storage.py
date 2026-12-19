"""The native results folder: one writer for `run(store=...)` and `export`, one reader for `load`.

    <folder>/results.json            format, design (laws, settings), fingerprint, selection,
                                     shapes and dtypes, provenance
    <folder>/unit.npy                points in the unit hypercube [n, d] (if the design has them)
    <folder>/inputs/<name>.npy       parameter values [n]
    <folder>/outputs/<name>.npy      outputs [n, ...]
    <folder>/gradients/<out>/<p>.npy derivatives [n, ...]
    <folder>/done.npy                points computed [n] (written after their outputs)

Arrays are ``.npy`` files, opened memory-mapped: writing goes point batch by point batch and reading
loads only the rows asked for.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from dyna_jax.doe.lhs import Design
from dyna_jax.doe.results import Results

FORMAT = "dyna_jax.doe/1"
MANIFEST = "results.json"


def _spec(shape, dtype) -> dict:
    return {"shape": list(shape), "dtype": np.dtype(dtype).name}


def _unset(dtype):
    """The value of an output not computed: NaN, -1 for a signed integer (a status of Diffrax: 0 is a success), else
    0 (``Results.done`` tells the points computed)."""
    dtype = np.dtype(dtype)
    return np.nan if np.issubdtype(dtype, np.inexact) else -1 if np.issubdtype(dtype, np.signedinteger) else 0


def specs_of(results: Results) -> tuple:
    """``(outputs, gradients)`` specs ``{name: {"shape", "dtype"}}`` of the arrays per point."""
    outputs = {k: _spec(a.shape[1:], a.dtype) for k, a in results.outputs.items()}
    gradients = None if results.gradients is None else \
        {o: {p: _spec(a.shape[1:], a.dtype) for p, a in per.items()} for o, per in results.gradients.items()}
    return outputs, gradients


def manifest_of(design: Design, outputs: dict, gradients: dict | None, selection, info: dict) -> dict:
    return {"format": FORMAT, "design": design.to_mapping(arrays=False), "fingerprint": design.fingerprint(),
            "selection": selection, "outputs": outputs, "gradients": gradients, "info": info}


def write_manifest(folder: Path, manifest: dict) -> None:
    """Atomic: a crash leaves the previous manifest."""
    tmp = folder / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, folder / MANIFEST)


def create(folder, design: Design, outputs: dict, gradients: dict | None, selection, info: dict) -> Results:
    """A new results folder, with its arrays allocated on disk (nothing done yet)."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} exists and is not empty: choose another folder, or delete it")
    for sub in ("inputs", "outputs"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    if design.unit is not None:
        np.save(folder / "unit.npy", np.asarray(design.unit))
    for name in design.names:
        np.save(folder / "inputs" / f"{name}.npy", np.asarray(design.samples[name]))
    n = len(design)
    arrays = {k: open_memmap(folder / "outputs" / f"{k}.npy", "w+", s["dtype"], (n, *s["shape"]))
              for k, s in outputs.items()}
    for a in arrays.values():                   # a status not computed is no success (0); the floats stay 0
        if np.issubdtype(a.dtype, np.signedinteger):
            a[:] = _unset(a.dtype)
    grads = None
    if gradients is not None:
        grads = {}
        for o, per in gradients.items():
            (folder / "gradients" / o).mkdir(parents=True, exist_ok=True)
            grads[o] = {p: open_memmap(folder / "gradients" / o / f"{p}.npy", "w+", s["dtype"], (n, *s["shape"]))
                        for p, s in per.items()}
    done = open_memmap(folder / "done.npy", "w+", bool, (n,))
    info = {**info, "store": str(folder)}
    write_manifest(folder, manifest_of(design, outputs, gradients, selection, info))
    return Results(design, arrays, grads, selection, info, done)


def read_manifest(folder) -> dict:
    folder = Path(folder)
    try:
        manifest = json.loads((folder / MANIFEST).read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"{folder} is not a results folder: no {MANIFEST}") from None
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{folder}: format {manifest.get('format')!r}, expected {FORMAT!r}")
    return manifest


def open_folder(folder, mode: str = "r") -> Results:
    """The results of a folder, memory-mapped (``mode="r+"`` to resume writing)."""
    folder = Path(folder)
    manifest = read_manifest(folder)
    mapping = dict(manifest["design"])
    mapping["unit"] = np.load(folder / "unit.npy") if (folder / "unit.npy").exists() else None
    mapping["samples"] = {k: np.load(folder / "inputs" / f"{k}.npy") for k in mapping["names"]}
    design = Design.from_mapping(mapping)
    outputs = {k: np.load(folder / "outputs" / f"{k}.npy", mmap_mode=mode) for k in manifest["outputs"]}
    gradients = None if manifest["gradients"] is None else \
        {o: {p: np.load(folder / "gradients" / o / f"{p}.npy", mmap_mode=mode) for p in per}
         for o, per in manifest["gradients"].items()}
    done = np.load(folder / "done.npy", mmap_mode=mode)
    info = {**manifest["info"], "store": str(folder)}
    return Results(design, outputs, gradients, manifest["selection"], info, done)


def flush(results: Results) -> None:
    """Outputs first, then the ``done`` flags: a point marked done has its outputs on disk."""
    for a in list(results.outputs.values()) + [a for per in (results.gradients or {}).values() for a in per.values()]:
        if isinstance(a, np.memmap):
            a.flush()
    if isinstance(results.done, np.memmap):
        results.done.flush()


def write_folder(results: Results, folder) -> Results:
    """Write in-memory (or other) results as a new folder."""
    outputs, gradients = specs_of(results)
    target = create(folder, results.design, outputs, gradients, results.selection, results.info)
    for k, a in results.outputs.items():
        target.outputs[k][:] = a
    for o, per in (results.gradients or {}).items():
        for p, a in per.items():
            target.gradients[o][p][:] = a
    target.done[:] = results.done
    flush(target)
    return target


def write_npz(results: Results, path) -> None:
    outputs, gradients = specs_of(results)
    arrays = {f"inputs/{k}": np.asarray(v) for k, v in results.samples.items()}
    if results.design.unit is not None:
        arrays["unit"] = np.asarray(results.design.unit)
    arrays.update({f"outputs/{k}": np.asarray(a) for k, a in results.outputs.items()})
    for o, per in (results.gradients or {}).items():
        arrays.update({f"gradients/{o}/{p}": np.asarray(a) for p, a in per.items()})
    arrays["done"] = np.asarray(results.done)
    manifest = manifest_of(results.design, outputs, gradients, results.selection, {**results.info, "store": None})
    arrays[MANIFEST] = np.array(json.dumps(manifest))
    np.savez(path, **arrays)


def read_npz(path) -> Results:
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data[MANIFEST]))
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{path}: format {manifest.get('format')!r}, expected {FORMAT!r}")
        mapping = dict(manifest["design"])
        mapping["unit"] = data["unit"] if "unit" in data else None
        mapping["samples"] = {k: data[f"inputs/{k}"] for k in mapping["names"]}
        outputs = {k: data[f"outputs/{k}"] for k in manifest["outputs"]}
        gradients = None if manifest["gradients"] is None else \
            {o: {p: data[f"gradients/{o}/{p}"] for p in per} for o, per in manifest["gradients"].items()}
        done = data["done"]
    return Results(Design.from_mapping(mapping), outputs, gradients, manifest["selection"],
                   manifest["info"], done)
