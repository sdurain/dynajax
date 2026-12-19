"""Evaluation of a model at every point of a design: `run`, the one entry for every design method.

The points go by batches of ``batch_size``. One function ``jit(vmap(point))`` is compiled once, the
last batch is padded with copies of its last point, and each batch is one vectorized call: the host
callbacks of the sparse solves (SuperLU) and of ARPACK receive the whole batch at once.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.doe import _storage
from dyna_jax.doe.lhs import Design
from dyna_jax.doe.results import Results, _size
from dyna_jax.doe.select import _check_name, _messages, _Selection
import os
from collections.abc import Callable

#: The message of `run` when ``gradients=True`` (``jax.jacfwd``) meets a computation of the reverse mode only.
_REVERSE_ONLY = ("doe.run(gradients=True) differentiates the model in forward mode (jax.jacfwd), and the model holds a "
                "computation that the reverse mode alone differentiates (JAX: {error}), such as a transient analysis "
                "with derivatives='reverse', its default: give it settings=dj.analysis.transient_settings("
                "derivatives='forward'), or run without gradients=True")


def run(model: Callable[[dict], dict], design: Design | dict, outputs: list | dict | None = None,
        gradients: bool = False, batch_size: int = 16, store: str | os.PathLike | None = None,
        memory_limit: int = 2 * 2**30, metadata: dict | None = None) -> Results:
    """Evaluate ``model`` at every point of ``design`` and keep the chosen outputs.

    Parameters
    ----------
    model : callable
        ``model(sample) -> dict``: ``sample`` maps each parameter name to a scalar; the result maps names to arrays
        (nodal fields as ``[..., n_nodes, d]``). It must be traceable by JAX. A transient analysis keeps its
        ``observe=`` observations only.
    design : Design or dict of array [n]
        The points; a plain dict is a design given as arrays.
    outputs : list of str or dict, optional
        What is kept at every point. Default None: everything the model returns. A list keeps those quantities; a dict
        ``{stored name: choice}`` takes a name, a `Select` or a function of the model's dict.
    gradients : bool, default False
        Also keep the derivative of every real output with respect to every parameter (``jax.jacfwd``). A transient
        analysis then needs ``transient_settings(derivatives="forward")``.
    batch_size : int, default 16
        Points per vectorized call. Keep ``batch_size`` times the factorizations of one point below ``STORE.max_count``.
    store : str or Path, optional
        A folder where the results are written batch by batch (memory-mapped ``.npy``); calling again resumes. Default:
        in memory.
    memory_limit : int, default 2 GiB
        Bytes allowed in memory without ``store``; beyond, `run` raises.
    metadata : dict, optional
        JSON-ready provenance kept in ``results.info["metadata"]``.

    Returns
    -------
    Results
        The ``samples``, the outputs and, with ``gradients``, ``results.gradients[output][parameter]``. A point that
        fails with ``throw=False`` gives NaN and its status.

    Notes
    -----
    Values that make the matrices not finite (a NaN modulus) raise for the batch, at the factorization or the stable
    step, whatever ``throw``; leave them out of the design. See ``docs/guide/doe.md#run``.

    Examples
    --------
    >>> results = dj.doe.run(model, design, outputs={"tip": dj.doe.Select("displacement", nodes="TIP")})
    """
    design = _as_design(design)
    selection = _Selection(outputs)
    names, n = design.names, len(design)
    for name in names:
        _check_name(name, "parameter")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    point = _point(model, selection, gradients)

    folder = None if store is None else Path(store)
    results = None
    if folder is not None and (folder / _storage.MANIFEST).exists():
        results = _reopen(folder, design, selection, gradients)
        if results.complete:
            return _storage.open_folder(folder)

    try:
        values, jac = jax.eval_shape(point, {name: jax.ShapeDtypeStruct((), jnp.float64) for name in names})
    except TypeError as error:                           # JAX's words for a custom_vjp under jax.jacfwd
        if gradients and "forward-mode autodiff" in str(error) and "custom_vjp" in str(error):
            raise TypeError(_REVERSE_ONLY.format(error=error)) from error
        raise
    order = selection.traced_names                       # JAX sorts dict keys: keep the user's order
    out_specs = {k: _storage._spec(values[k].shape, values[k].dtype) for k in order}
    grad_specs = None if jac is None else \
        {o: {p: _storage._spec(jac[o][p].shape, jac[o][p].dtype) for p in names} for o in order if o in jac}
    per_point = sum(int(np.prod(s["shape"], dtype=np.int64)) * np.dtype(s["dtype"]).itemsize
                    for s in list(out_specs.values())
                    + [s for per in (grad_specs or {}).values() for s in per.values()])
    if folder is None and n * per_point > memory_limit:
        raise ValueError(f"the results need {_size(n * per_point)} ({n} points x {_size(per_point)}), more than "
                         f"memory_limit={_size(memory_limit)}: keep fewer values (outputs=, Select(nodes=..., "
                         "reduce=...)) or write them to disk with store='<folder>'")

    info = {"model": getattr(model, "__qualname__", type(model).__name__), "batch_size": int(batch_size),
            "bytes": n * per_point, "created": _now(), "finished": None, "compile_seconds": 0.0, "seconds": 0.0,
            "batches": 0, "versions": _versions(), "metadata": dict(metadata or {})}
    if selection.statuses:
        info["statuses"] = {name: _messages() for name in selection.statuses}
    if results is not None:
        if _storage.specs_of(results) != (out_specs, grad_specs):
            raise FileExistsError(f"{folder} holds outputs of other shapes: use another folder")
        info = {**results.info, "batch_size": int(batch_size)}
    elif folder is not None:
        results = _storage.create(folder, design, out_specs, grad_specs, selection.to_mapping(), info)
    else:
        results = Results(design, {k: _empty(n, s) for k, s in out_specs.items()},
                          None if grad_specs is None else
                          {o: {p: _empty(n, s) for p, s in per.items()} for o, per in grad_specs.items()},
                          selection.to_mapping(), info, np.zeros(n, dtype=bool))

    batched = None
    todo = np.flatnonzero(~np.asarray(results.done))
    size = min(int(batch_size), len(todo))
    for start in range(0, len(todo), size):
        index = todo[start:start + size]
        padded = np.concatenate([index, np.repeat(index[-1:], size - len(index))])
        batch = {name: jnp.asarray(design.samples[name][padded]) for name in names}
        if batched is None:                              # compiled once, timed apart from the evaluation
            tic = time.perf_counter()
            batched = jax.jit(jax.vmap(point)).lower(batch).compile()
            info["compile_seconds"] = info.get("compile_seconds", 0.0) + time.perf_counter() - tic
        tic = time.perf_counter()
        values, jac = _call(batched, batch)
        info["seconds"] += time.perf_counter() - tic
        info["batches"] += 1
        m = len(index)
        for k, a in results.outputs.items():
            a[index] = values[k][:m]
        for o, per in (results.gradients or {}).items():
            for p, a in per.items():
                a[index] = jac[o][p][:m]
        results.done[index] = True
        if folder is not None:
            _storage.flush(results)
    info["finished"] = _now()
    results.info = info if folder is None else {**info, "store": str(folder)}
    if folder is not None:
        _storage.write_manifest(folder, _storage.manifest_of(design, out_specs, grad_specs, selection.to_mapping(),
                                                             results.info))
    return results


def _point(model, selection: _Selection, gradients: bool):
    """The evaluation of one point: ``(outputs, jacobian or None)``."""
    def evaluate(sample):
        return selection(model(sample))

    if not gradients:
        return lambda sample: (evaluate(sample), None)

    def with_jacobian(sample):
        def both(s):                                     # the real outputs differentiated, the others kept
            out = evaluate(s)
            return {k: v for k, v in out.items() if jnp.issubdtype(v.dtype, jnp.inexact)}, out
        jac, out = jax.jacfwd(both, has_aux=True)(sample)
        return out, {k: {p: _unknown(out[k], d) for p, d in per.items()} for k, per in jac.items()}
    return with_jacobian


def _unknown(value, derivative):
    """The derivative of an output, NaN where the output is NaN (a point that failed: its analysis gives NaN from the
    instant of the failure, which ``jax.jacfwd`` differentiates as constants)."""
    return jnp.where(jnp.isnan(value).reshape(value.shape + (1,) * (derivative.ndim - value.ndim)), jnp.nan,
                     derivative)


def _call(batched, batch: dict):
    """One vectorized call, brought back to the host."""
    return jax.device_get(batched(batch))


def _as_design(design) -> Design:
    if isinstance(design, Design):
        return design
    if isinstance(design, dict) and design:
        samples = {str(k): np.asarray(v, dtype=np.float64).reshape(-1) for k, v in design.items()}
        if len({len(v) for v in samples.values()}) != 1:
            raise ValueError(f"design: arrays of one length expected, got { {k: len(v) for k, v in samples.items()} }")
        return Design(None, samples)
    raise TypeError(f"design: a Design (dyna_jax.doe.lhs) or a dict {{name: values}} expected, "
                    f"got {type(design).__name__}")


def _reopen(folder: Path, design: Design, selection: _Selection, gradients: bool) -> Results:
    """The results already in ``folder``, if they are those of this design and choice of outputs."""
    manifest = _storage.read_manifest(folder)
    same = (manifest["fingerprint"] == design.fingerprint()
            and manifest["selection"] == selection.to_mapping()
            and (manifest["gradients"] is not None) == bool(gradients))
    if not same:
        raise FileExistsError(f"{folder} holds the results of another design or choice of outputs: "
                              "use another folder")
    return _storage.open_folder(folder, "r+")


def _empty(n: int, spec: dict) -> np.ndarray:
    """The outputs of points not computed: NaN, -1 for a signed integer (a status: 0 is a success), else 0."""
    dtype = np.dtype(spec["dtype"])
    return np.full((n, *spec["shape"]), _storage._unset(dtype), dtype=dtype)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _versions() -> dict:
    import platform

    import scipy

    from dyna_jax._version import __version__
    return {"dyna_jax": __version__, "jax": jax.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "python": platform.python_version()}
