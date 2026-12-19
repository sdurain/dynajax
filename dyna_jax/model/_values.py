"""The named values of a structure built by ``Setup.build``: their check, their merge with the declared ones, and
how a value reaches the cells or the nodes of its region.

A named value is ``"<declaration>.<keyword>"`` (``"polymer.E"``, ``"press.y"``): a key never split (a name may hold
dots and blanks). Each one has a place, set by its declaration (``model.setup.PLACES``): ``"cell"`` (a number or one
value per cell [n_cells]), ``"node"`` (a number or one value per node [n_nodes]), ``"number"`` (a number: a total
force, the angle of a rigid), ``"vector"`` (a vector [d]: the point, the normal and the axes of a rigid),
``"node_vector"`` (a vector [d] or one vector per node [n_nodes, d]: the drive velocity of a contact) or ``"axes"``
(the axes of a frame as rows [d, d], ``"<frame>.axes"`` of a frame that gives the axes of a material: task T03.4).
Wherever
values are given, they are optional and partial: the given ones replace the declared ones, the others stay. A key
unknown fails with the close names; a shape that the place does not take fails with the shapes it takes. A value that is
not traced is checked as its declaration was: finite, and the rules of ``checks`` (a thickness or a penalty positive on
its region, the thickness of curved shells below twice their radius of curvature, rho and the damping >= 0, a positive
radius and a nonzero normal, axis or rotation axis of a rigid, a nonzero axis of a contact driven by a rotation, an
orientation of beams that leaves the axis of each of their cells; the parameters of an orthotropic material together,
its stiffness positive definite on its cells, when one of them is given and none is traced; the axes of a frame of a
material orthonormal and right-handed, its axis nonzero and off the points of its cells); a traced one (under
``jit``, ``vmap``, ``grad``) is not. The values are normalized to float64 arrays (not weakly typed), so that the same
keys and shapes always give the same compiled programs.

A load path (`stepped`, the ``path`` of `analysis.static_analysis`) gives values with a leading axis, that of the
increments: each slice is checked as a value is (its shape, finite, the rules), and the values that the path does
not take (``fixed``: those that enter K) are refused.
"""
from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from dyna_jax.elements.beam import PARALLEL
from dyna_jax.model._regions import close_names


def merged(declared: dict, places: dict, given, sizes: dict, what: str, checks=None) -> tuple:
    """``(merged, normalized)``: the declared values with the given ones in place, and the given ones as float64
    arrays, after their checks. ``places`` {key: place}, ``sizes`` {"cell": n_cells, "node": n_nodes, "vector": d}
    (the place ``"node_vector"`` takes the last two); ``what`` starts the messages (``"static_analysis"``);
    ``checks`` {key: (rule, indices)}, the rule
    ``"positive"`` (on ``indices`` for a field), ``"nonnegative"``, ``"nonzero"`` (a vector), ``"zero"`` (``indices``
    the reason: the point of a spin in axisymmetry) or ``"transverse"`` (the
    orientation of beams, ``indices`` the unit axes of their cells and the cells: `_parallel`) or ``"thickness"`` (that
    of shells, ``indices`` their cells and the limit of each, twice its radius of curvature), and {(key, ...): ("law",
    refusal, cells, material)}, the parameters of a law together (`_together`), or {(key, ...): ("frame", refusal,
    None, frame)}, the values of a frame together; and the rule ``"refusal"`` of one key, ``indices`` a function of the
    value that says why it is refused (None: accepted); and {key: ("fixed", why)}, a key that is no named value, and
    why (the axes of a frame that the supports take too: task T03.4). ``given`` None gives the declared values."""
    if given is None:
        return dict(declared), {}
    if not isinstance(given, Mapping):
        raise TypeError(f"{what}: values is a dict {{'<declaration>.<keyword>': value}} (structure.values lists them), "
                        f"got {type(given).__name__}")
    normalized = {key: _normalized(key, value, places, sizes, what, checks) for key, value in given.items()}
    out = {**declared, **normalized}
    _together(out, normalized, checks, what)
    return out, normalized


def _together(merged: dict, given: dict, checks, what: str) -> None:
    """The rules of several values together, the keys of ``checks`` that are tuples of keys: ``("law", refusal, cells,
    material)``, the parameters of the law of ``material`` in the order of its signature, read on its ``cells`` and
    refused when ``refusal`` (`elements.materials._REFUSALS`) says why; ``("frame", refusal, None, frame)``, the values
    of a frame that gives the axes of a material, whole (`model._frames.off_axis`: no point of its cells on its axis).
    Checked when one of them is given and none of them is traced, as every rule: under ``jit``, ``vmap`` or ``grad`` the
    values are traced, the numbers written inside the traced function too (JAX stages every operation of a trace), and
    not checked; the declared ones were checked by the setup."""
    for keys, rule in (checks or {}).items():
        if not isinstance(keys, tuple) or not any(key in given for key in keys):
            continue
        values = [merged[key] for key in keys]
        if any(isinstance(value, jax.core.Tracer) for value in values):
            continue
        kind, refusal, cells, owner = rule
        host = [np.asarray(value) if kind == "frame" or np.ndim(value) == 0 else np.asarray(value)[cells]
                for value in values]
        why = refusal(*host)
        if why is not None:
            mine = [key for key in keys if key in given]
            raise ValueError(f"{what}: the {'frame' if kind == 'frame' else 'material'} {owner!r} with the values "
                             f"{mine}: {why}")


def stepped(places: dict, path, sizes: dict, what: str, checks=None, fixed=None, given=()) -> dict:
    """The values of a load path as float64 arrays, their leading axis that of the increments (the same number n >= 1
    for every key), after the checks of each slice (those of `merged` on one value; the rules of several values
    together, `_together`, are not needed: a path takes no parameter of a law, ``fixed``). ``fixed`` {key: why}: the
    values that a path does not take (refused, with ``why``: what they are, and what to use instead); ``given``: the
    keys given as values, which the path cannot give again."""
    if not isinstance(path, Mapping):
        raise TypeError(f"{what}: path is a dict {{'<declaration>.<keyword>': values per increment}} (a leading axis "
                        f"of increments), got {type(path).__name__}")
    if not path:
        raise ValueError(f"{what}: the path is empty; give at least one named value with a leading axis of increments, "
                         "or no path (path=None: one increment from rest)")
    normalized = {}
    for key, value in path.items():
        if key in (fixed or {}):
            raise ValueError(f"{what}: {key!r} cannot be on the path: {fixed[key]}")
        if key in given:
            raise ValueError(f"{what}: the value {key!r} is given in values and on the path: give it once (on the "
                             "path, every increment has its own)")
        normalized[key] = _normalized(key, value, places, sizes, what, checks, path=True)
    counts = {key: value.shape[0] for key, value in normalized.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"{what}: the values of the path have different numbers of increments (their leading axis): "
                         f"{counts}")
    return normalized


def _normalized(key, value, places: dict, sizes: dict, what: str, checks, *, path: bool = False):
    """``value`` of the key ``key`` as a float64 array, after its checks; with ``path``, a leading axis of increments
    (n >= 1) and the checks of each slice."""
    if key not in places:
        fixed = (checks or {}).get(key)
        if fixed is not None and fixed[0] == "fixed":      # a key that is no value, and why (`checks`)
            raise ValueError(f"{what}: {key!r} is no named value of this structure: {fixed[1]}")
        listed = sorted(places)
        listed = repr(listed) if len(listed) <= 12 else repr(listed[:12])[:-1] + f", ... ({len(listed)} in all)]"
        raise ValueError(f"{what}: {key!r} is no named value of this structure"
                         f"{close_names(str(key), list(places), f'the values are {listed}')}")
    if value is None or isinstance(value, (bool, np.bool_, str)):
        raise TypeError(f"{what}: the value {key!r} is {'per increment ' if path else ''}a number or an array of "
                        f"numbers, got {value!r}")
    array = jnp.asarray(value, dtype=jnp.float64)
    place = places[key]
    allowed = {"cell": [(), (sizes["cell"],)], "node": [(), (sizes["node"],)], "number": [()],
               "vector": [(sizes["vector"],)],
               "node_vector": [(sizes["vector"],), (sizes["node"], sizes["vector"])],
               "axes": [(sizes["vector"], sizes["vector"])]}[place]
    wanted = {"cell": f"a number or one value per cell [{sizes['cell']}]",
              "node": f"a number or one value per node [{sizes['node']}]", "number": "a number",
              "vector": f"a vector [{sizes['vector']}]",
              "node_vector": f"a vector [{sizes['vector']}] or one vector per node [{sizes['node']}, "
                             f"{sizes['vector']}]",
              "axes": f"the axes of a frame as rows [{sizes['vector']}, {sizes['vector']}]"}[place]
    if path:
        if array.ndim == 0 or array.shape[0] < 1 or array.shape[1:] not in allowed:
            shapes = " or ".join(str(["n_increments", *shape]).replace("'", "") for shape in allowed)
            raise ValueError(f"{what}: the value {key!r} of the path is, at each increment, {wanted}: an array "
                             f"{shapes}, got shape {list(array.shape)}")
    elif array.shape not in allowed:
        raise ValueError(f"{what}: the value {key!r} is {wanted}, got shape {list(array.shape)} (several cases: "
                         "jax.vmap over them)")
    if not isinstance(array, jax.core.Tracer):
        host = np.asarray(array)
        rule = (checks or {}).get(key)
        if not path:
            _check(host, rule, f"{what}: the value {key!r}")
        else:
            for k, piece in enumerate(host):
                _check(piece, rule, f"{what}: the value {key!r} of the path at increment {k}")
    return array


def _check(value: np.ndarray, rule, owner: str) -> None:
    """The checks of a value that is not traced: finite, and ``rule`` (rule, indices) if any."""
    if not np.isfinite(value).all():
        raise ValueError(f"{owner} has values that are not finite")
    if rule is None:
        return
    kind, indices = rule
    if kind == "refusal":              # ``indices``: the function of the value that says why it is refused
        why = indices(value)
        if why is not None:
            raise ValueError(f"{owner}: {why}")
        return
    if kind == "transverse":            # the orientation of beams: ``indices`` (the unit axes of the cells, the cells)
        axes, cells = indices
        parallel = _parallel(value, axes)
        if parallel.size:
            raise ValueError(f"{owner} {value.tolist()} is parallel to the axis of {parallel.size} cells of its beams "
                             f"(its part orthogonal to the axis below {PARALLEL:g} of it), e.g. cell "
                             f"{int(cells[parallel[0]])}: it sets their local plane (x, y), and must leave the axis")
        return
    if kind == "thickness":            # that of shells: ``indices`` (their cells, 2 R of each, infinite for a flat one)
        cells, limits = indices
        _check(value, ("positive", cells), owner)
        thick = np.flatnonzero((value if value.ndim == 0 else value[cells]) >= limits)
        if thick.size:
            raise ValueError(f"{owner} reaches the centre of curvature of {thick.size} curved shells, e.g. cell "
                             f"{int(cells[thick[0]])}, of radius {limits[thick[0]] / 2.0:.3g}: a shell is thin for its "
                             "radius (below about a fifth of it); mesh this part with solid cells")
        return
    if kind == "zero":                   # ``indices``: why (the point of a spin in axisymmetry, task T06.1)
        if np.any(value != 0.0):
            raise ValueError(f"{owner} is zero ({indices}), got {value.tolist()}")
        return
    part = value if value.ndim == 0 or indices is None else value[indices]
    if kind == "positive" and not (part > 0.0).all():
        raise ValueError(f"{owner} is positive, got {part.min():g}")
    if kind == "nonnegative" and (part < 0.0).any():
        raise ValueError(f"{owner} is >= 0, got {part.min():g}")
    if kind == "nonzero" and not np.linalg.norm(part) > 0.0:
        raise ValueError(f"{owner} is a nonzero vector, got {part.tolist()}")


def _parallel(vector: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """The positions of the unit ``axes`` [n, 3] to which ``vector`` [3] is parallel (or zero): |v - (v . e) e| <=
    `elements.beam.PARALLEL` |v| (the orientation of a beam, which sets its local plane (x, y), task T04.6)."""
    v = np.asarray(vector, dtype=np.float64)
    w = v[None, :] - (axes @ v)[:, None] * axes
    return np.flatnonzero(np.linalg.norm(w, axis=1) <= PARALLEL * np.linalg.norm(v))


def take(value, indices: np.ndarray):
    """``value`` at ``indices`` (host integers): a number repeated for each, or a field read there."""
    value = jnp.asarray(value)
    if value.ndim == 0:
        return jnp.broadcast_to(value, (indices.shape[0],))
    return value[indices]


def take_vectors(value, indices: np.ndarray):
    """A value of the place ``"node_vector"`` at ``indices`` (host integers), [len(indices), d]: a vector [d]
    repeated for each, or a field [n_nodes, d] read there."""
    value = jnp.asarray(value)
    if value.ndim == 1:
        return jnp.broadcast_to(value, (indices.shape[0], value.shape[0]))
    return value[indices]
