"""The scene of a model or of its results, and its file: ``Scene``, ``Field``, ``write_scene``, ``read_scene``.

A ``Scene`` holds plain arrays only (no object of ``dyna_jax.model``, so that ``exchange`` keeps no dependency on
it): the nodes, the cells by type, the step values, the fields, the node and cell sets and a JSON document
``meta``. ``dyna_jax.view.scene`` builds it from a mesh, a structure and a result; the viewer draws it;
``write_scene`` writes it to one VTKHDF file that ParaView 5.12 or newer opens, and ``read_scene`` reads it back
with h5py, without VTK (decisions ``2026-11-20-vtkhdf-scene.md``, ``2026-11-20-scene-schema.md`` and
``2026-11-25-scene-schema-2.md``). Its schema is ``dyna_jax-scene/2``: the keys of ``meta`` and the field names
that ``view.scene`` writes and the viewer reads.

    scene = Scene(nodes, mesh.cells, steps=[0.0, 1.0],
                  fields={"displacement": Field(u),                       # [n_steps, n_nodes, 2]
                          "fixed": Field(fixed, static=True)},            # [n_nodes, 2], 0/1
                  sets={"node": mesh.node_sets, "cell": mesh.element_sets},
                  meta={"dimension": 2, "hypothesis": "plane_strain", "steps": {"kind": "case"}})
    write_scene(scene, "disc.vtkhdf", compression="gzip")
    same = read_scene("disc.vtkhdf")

The file (schema ``"dyna_jax-scene/2"``):

* ``/VTKHDF``: VTK's own format, at the smallest version that suffices: 1.0 without steps, 2.0 with steps (the
  version VTK 9.3, that of ParaView 5.12, declares). One partition; the mesh is written once and every step
  points at it; a static field is written once, a field over steps holds its steps one after the other.
  2-component fields are padded to 3 components (a zero z) and tensors [3, 3] written as their 6 components
  ``xx, yy, zz, xy, yz, xz`` (VTK's order of a symmetric tensor). Every set is also a 0/1 field (uint8) named
  ``"set:<name>"``, on the nodes or on the cells, for ParaView's Threshold filter.
* ``/dyna_jax``: attribute ``schema``; dataset ``meta``, a JSON document (the scene's ``meta``, the cell blocks,
  the description of each field with its ranges and maximum norms, the names of the sets); ``sets/node/<i>`` and
  ``sets/cell/<i>``, the indices of the sets in the order of their names. ``read_scene`` reads this group and the
  arrays of ``/VTKHDF``; any other schema is refused: hytwin's ``"dyna-scene/1"``, and ``"dyna_jax-scene/1"`` of an
  earlier dyna_jax (its contact statuses were open and closed only: build the scene again and write it).

h5py (extra ``view``) is imported inside ``write_scene`` and ``read_scene``: ``import dyna_jax`` does not load it.
They write what they did at INFO level to the logger ``dyna_jax.exchange.scene``.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from dyna_jax._version import __version__

#: The schema of the scenes written and read here; any other is refused by `read_scene`.
SCHEMA = "dyna_jax-scene/2"

#: Cell type (those of ``Mesh.cells``, ``DeckData`` and ``dyna_jax.elements``) -> (VTK cell type, number of nodes).
#: The node order of these types is VTK's (``tests/test_scene.py``: VTK's volumes and validity), the wedges
#: included: their triangle 0-1-2 turned towards 3-4-5 and the midside nodes of wedge15 on the edges 0-1, 1-2,
#: 2-0, 3-4, 4-5, 5-3, 0-3, 1-4, 2-5 give a positive Jacobian to the shape functions of VTK's wedges, in every
#: version; VTK 9.7 orients their faces likewise, VTK 9.3 to 9.6 the other way (a negative cell size, "faces
#: oriented incorrectly": decision 2026-11-20-scene-schema.md). ``beam3`` is absent: its node order is not checked.
VTK_CELLS = MappingProxyType({
    "mass": (1, 1), "spring1": (1, 1), "damper1": (1, 1), "bush1": (1, 1),
    "spring": (3, 2), "damper": (3, 2), "bush": (3, 2), "gap": (3, 2), "bar2": (3, 2), "beam2": (3, 2),
    "line2": (3, 2), "line3": (21, 3),
    "tri3": (5, 3), "tri6": (22, 6), "quad4": (9, 4), "quad8": (23, 8),
    "tet4": (10, 4), "tet10": (24, 10), "pyramid5": (14, 5), "wedge6": (13, 6), "wedge15": (26, 15),
    "hex8": (12, 8), "hex20": (25, 20),
})

#: The components of a tensor field [..., 3, 3] as it is written: VTK's order of a symmetric tensor.
TENSOR_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "xz")
_TENSOR_INDEX = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
#: A tensor field is symmetric when max |t - t^T| <= SYMMETRY_ULPS eps max |t| (eps of its dtype: round-off).
SYMMETRY_ULPS = 100
#: Where a field lives: on the nodes (VTK PointData) or on the cells (CellData).
LOCATIONS = ("node", "cell")
_VTK_GROUP = {"node": "PointData", "cell": "CellData"}
#: Prefix of the 0/1 fields of the sets in the VTKHDF part (a field name may not start with it).
SET_PREFIX = "set:"
#: VTKHDF versions written: without steps (VTK 9.1 and newer), with steps (VTK 9.3, ParaView 5.12, and newer).
_VERSION_STATIC, _VERSION_STEPS = (1, 0), (2, 0)
_PRECISIONS = ("float32", "float64")

_log = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class Field:
    """A field of a scene: its values on the nodes or the cells, at every step or once for all.

    Parameters
    ----------
    values : array [n_steps, n, ...], or [n, ...] with ``static=True``
        n the nodes or the cells (global cell order: the blocks of ``Scene.cells`` in their order). The shape of an item
        is ``()`` (a scalar), ``(c,)`` (c components) or ``(3, 3)`` (a symmetric tensor, to `SYMMETRY_ULPS` eps of its
        dtype; its symmetric part is written). Float, integer or bool; a complex mode is given as two fields, its real
        and imaginary parts. Kept as NumPy.
    location : {"node", "cell"}, default "node"
        Where the values are.
    static : bool, default False
        True for a field that does not change over the steps (written once).
    components : tuple of str, optional
        The names of the components. Default: ``("x", "y", "z")[:c]`` for c <= 3 components, ``("0", "1", ...)`` beyond,
        `TENSOR_COMPONENTS` for a tensor (6 names), ``()`` for a scalar.
    unit : str, default ""
        Free text: dyna_jax converts no unit.
    categories : tuple of str, optional
        The names of the integer values 0, 1, ... of a categorical scalar field (integer dtype). A value outside ``[0,
        len(categories))`` has no category.
    """

    values: np.ndarray
    location: str = "node"
    static: bool = False
    components: tuple | None = None
    unit: str = ""
    categories: tuple | None = None

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        if np.iscomplexobj(values):
            raise TypeError("Field: complex values; give the real and imaginary parts as two fields (a phase "
                            "chosen by the caller)")
        if values.dtype.kind not in "biuf":
            raise TypeError(f"Field: values must be float, integer or bool, got dtype {values.dtype}")
        if self.location not in LOCATIONS:
            raise ValueError(f"Field: location must be one of {LOCATIONS}, got {self.location!r}")
        if not isinstance(self.static, (bool, np.bool_)):
            raise TypeError(f"Field: static must be True or False, got {self.static!r}")
        lead = 1 if self.static else 2
        if values.ndim < lead:
            raise ValueError(f"Field: a {'static' if self.static else 'step'} field has shape "
                             f"{'[n, ...]' if self.static else '[n_steps, n, ...]'}, got {list(values.shape)}")
        item = values.shape[lead:]
        if item not in ((), (3, 3)) and not (len(item) == 1 and item[0] >= 1):
            raise ValueError(f"Field: the values of an item are a scalar, a vector [c] or a tensor [3, 3], got "
                             f"{list(item)} (shape {list(values.shape)})")
        if item == (3, 3):
            tensor = values.astype(np.float64)
            scale = float(np.max(np.abs(tensor), initial=0.0))
            skew = float(np.max(np.abs(tensor - np.swapaxes(tensor, -1, -2)), initial=0.0))
            eps = np.finfo(values.dtype if values.dtype.kind == "f" else np.float64).eps
            if skew > SYMMETRY_ULPS * eps * scale:
                raise ValueError(f"Field: a [3, 3] field is a symmetric tensor, written as its 6 components "
                                 f"{TENSOR_COMPONENTS}; this one is not symmetric (max |t - t^T| = {skew:.3g}, "
                                 f"max |t| = {scale:.3g}, beyond {SYMMETRY_ULPS} eps of {values.dtype})")
        components = _components(item, self.components)
        if not isinstance(self.unit, str):
            raise TypeError(f"Field: unit must be a string, got {self.unit!r}")
        categories = self.categories
        if categories is not None:
            if isinstance(categories, str):
                raise TypeError(f"Field: categories must be a sequence of non-empty strings, got {categories!r}")
            categories = tuple(categories)
            if not all(isinstance(c, str) and c for c in categories):
                raise TypeError(f"Field: categories must be a sequence of non-empty strings, got {categories!r}")
            if item != () or values.dtype.kind not in "iu":
                raise ValueError(f"Field: a categorical field is a scalar of integers, got dtype {values.dtype} "
                                 f"and items {list(item)}")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "static", bool(self.static))
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "categories", categories)

    @property
    def n_items(self) -> int:
        """Number of nodes or cells the field covers."""
        return int(self.values.shape[0 if self.static else 1])

    @property
    def item_shape(self) -> tuple:
        """``()``, ``(c,)`` or ``(3, 3)``."""
        return self.values.shape[1 if self.static else 2:]

    def vtk_values(self, step: int | None = None) -> np.ndarray:
        """Return the values of ``step`` as VTK holds them: [n] or [n, c], 2 components padded to 3, a tensor as 6.

        Parameters
        ----------
        step : int, optional
            The step, counted from 0: required for a field over steps, ignored for a static one.

        Returns
        -------
        array [n] or [n, c]
            The values of the step, in the dtype of the field.
        """
        if self.static:
            values = self.values
        else:
            if step is None:
                raise ValueError("Field.vtk_values: a field over steps needs step=")
            values = self.values[step]
        if self.item_shape == (3, 3):
            return np.stack([values[:, i, i] if i == j else (values[:, i, j] + values[:, j, i]) / 2
                             for i, j in _TENSOR_INDEX], axis=1).astype(values.dtype)
        if self.item_shape == (2,):
            return np.concatenate([values, np.zeros((values.shape[0], 1), values.dtype)], axis=1)
        return values


def _components(item: tuple, given) -> tuple:
    """The component names of a field with items of shape ``item``: given (checked) or by default."""
    if item == ():
        count, default = 0, ()
    elif item == (3, 3):
        count, default = 6, TENSOR_COMPONENTS
    else:
        count = item[0]
        default = ("x", "y", "z")[:count] if count <= 3 else tuple(str(i) for i in range(count))
    if given is None:
        return default
    if isinstance(given, str) or not all(isinstance(c, str) for c in given) or len(given) != count:
        raise ValueError(f"Field: components must be {count} names (strings) for items of shape {list(item)}, "
                         f"got {given!r}")
    return tuple(given)


@dataclass(frozen=True, eq=False)
class Scene:
    """A model or its results as plain arrays: what the viewer draws and `write_scene` writes.

    Parameters
    ----------
    nodes : float array [n_nodes, 3] or [n_nodes, 2]
        The coordinates; two columns are completed by z = 0, as ``Mesh`` does.
    cells : dict
        ``{cell type: int array [n_cells_of_type, n_nodes_per_cell]}``, node indices in the node order of ``Mesh.cells``
        (VTK's: `VTK_CELLS` lists the types). The global cell order is the blocks in their order.
    steps : float array [n_steps], optional
        Strictly increasing (ParaView animates them by value): instants, mode numbers, load cases. Default: empty, a
        scene without steps (static fields only).
    fields : dict, optional
        ``{name: Field}``. A name is a non-empty string without "/", not starting with ``"set:"``.
    sets : dict, optional
        ``{"node": {name: node indices}, "cell": {name: cell indices}}``, either key may be left out. Kept sorted and
        unique, as ``Mesh`` keeps its sets. Two names of one location that differ by "/" and "|" only are refused (their
        0/1 fields would share a name in ParaView).
    meta : dict
        A JSON document with string keys, normalised to JSON types; NaN and infinities are refused. ``"dimension"`` (2
        or 3) is required, ``"schema"`` is set to `SCHEMA`. The other keys of the schema: ``"hypothesis"``, ``"title"``,
        ``"steps"``, ``"contacts"`` (the positions of a rigid master per step, ``contacts[i]["master"]["steps"]``, hold
        one dict per step).
    """

    nodes: np.ndarray
    cells: dict
    steps: np.ndarray = ()
    fields: dict = field(default_factory=dict)
    sets: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """The fields in one line each, ``meta`` with its long lists (more than `_REPR_ITEMS` items: the samples of the
        local frames, the facets of a contact) written as their length."""
        return (f"Scene(nodes={self.nodes!r}, cells={self.cells!r}, steps={self.steps!r}, fields={self.fields!r}, "
                f"sets={self.sets!r}, meta={_short(self.meta)!r})")

    def __post_init__(self) -> None:
        nodes = np.array(self.nodes, dtype=np.float64)
        if nodes.ndim == 2 and nodes.shape[1] == 2:
            nodes = np.concatenate([nodes, np.zeros((nodes.shape[0], 1))], axis=1)
        if nodes.ndim != 2 or nodes.shape[1] != 3:
            raise ValueError(f"Scene: nodes must have shape [n_nodes, 3] (or [n_nodes, 2]), got {list(nodes.shape)}")
        if not np.all(np.isfinite(nodes)):
            raise ValueError("Scene: the node coordinates must be finite")
        n_nodes = nodes.shape[0]
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "cells", _cells(self.cells, n_nodes))
        n_cells = sum(conn.shape[0] for conn in self.cells.values())

        steps = np.array(self.steps, dtype=np.float64)
        if steps.ndim != 1 or not np.all(np.isfinite(steps)) or np.any(np.diff(steps) <= 0.0):
            raise ValueError(f"Scene: steps must be finite and strictly increasing [n_steps] (ParaView animates "
                             f"them by value; number decreasing values and put them in meta['steps']['data']), "
                             f"got {steps.tolist() if steps.size <= 8 else list(steps.shape)}")
        object.__setattr__(self, "steps", steps)

        if not isinstance(self.fields, dict):
            raise TypeError(f"Scene: fields must be a dict of Field, got {type(self.fields).__name__}")
        count = {"node": n_nodes, "cell": n_cells}
        for name, f in self.fields.items():
            _check_name(name, "field")
            if name.startswith(SET_PREFIX):
                raise ValueError(f"Scene: field {name!r}: the prefix {SET_PREFIX!r} names the 0/1 fields of the sets")
            if not isinstance(f, Field):
                raise TypeError(f"Scene: field {name!r} must be a Field, got {type(f).__name__}")
            if f.n_items != count[f.location]:
                raise ValueError(f"Scene: field {name!r} has {f.n_items} items for {count[f.location]} "
                                 f"{f.location}s")
            if not f.static and f.values.shape[0] != steps.size:
                raise ValueError(f"Scene: field {name!r} has {f.values.shape[0]} steps for {steps.size} in steps"
                                 + (" (a scene without steps holds static fields only)" if not steps.size else ""))
        object.__setattr__(self, "fields", dict(self.fields))
        object.__setattr__(self, "sets", _sets(self.sets, count))
        object.__setattr__(self, "meta", _meta(self.meta, steps.size))

    @property
    def n_nodes(self) -> int:
        """The number of nodes of the scene."""
        return int(self.nodes.shape[0])

    @property
    def n_cells(self) -> int:
        """The number of cells of the scene, over all the cell types."""
        return sum(int(conn.shape[0]) for conn in self.cells.values())

    @property
    def n_steps(self) -> int:
        """The number of steps of the scene (``steps``: the time or load instants of its fields)."""
        return int(self.steps.size)

    def vtk_cells(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the cells as VTK holds them: ``(types uint8, offsets int64 [n_cells + 1], connectivity int64)``.

        In the global cell order. It is what `write_scene` writes and what the viewer gives to VTK.

        Returns
        -------
        tuple of array
            ``(types [n_cells], offsets [n_cells + 1], connectivity)``.
        """
        types, connectivity, widths = [], [], []
        for cell_type, conn in self.cells.items():
            vtk_type, width = VTK_CELLS[cell_type]
            types.append(np.full(conn.shape[0], vtk_type, dtype=np.uint8))
            connectivity.append(conn.reshape(-1))
            widths.append(np.full(conn.shape[0], width, dtype=np.int64))
        offsets = np.concatenate([[0], np.cumsum(np.concatenate(widths))]).astype(np.int64)
        return np.concatenate(types), offsets, np.concatenate(connectivity)


def _check_name(name, what: str) -> None:
    if not isinstance(name, str) or not name or "/" in name or name == ".":
        raise ValueError(f"Scene: a {what} name is a non-empty string without '/' (an HDF5 path), got {name!r}")


def _cells(cells, n_nodes: int) -> dict:
    """Validated int64 copies of the cell blocks."""
    if not isinstance(cells, dict) or not cells:
        raise ValueError("Scene: cells must be a non-empty dict {cell type: node indices [n, k]}")
    out = {}
    for cell_type, conn in cells.items():
        if cell_type not in VTK_CELLS:
            raise ValueError(f"Scene: cell type {cell_type!r} has no VTK cell here; known types: {sorted(VTK_CELLS)}")
        conn = np.asarray(conn)
        width = VTK_CELLS[cell_type][1]
        if conn.dtype.kind not in "iu" or conn.ndim != 2 or conn.shape[1] != width:
            raise ValueError(f"Scene: {cell_type} cells are integers of shape [n, {width}], got {conn.dtype} "
                             f"{list(conn.shape)}")
        if conn.size and (conn.min() < 0 or conn.max() >= n_nodes):
            raise ValueError(f"Scene: {cell_type} cells refer to node indices outside [0, {n_nodes})")
        out[cell_type] = conn.astype(np.int64)
    return out


def _sets(sets, count: dict) -> dict:
    """``{"node": {name: sorted unique int64}, "cell": {...}}``, validated."""
    if not isinstance(sets, dict) or set(sets) - set(LOCATIONS):
        raise ValueError(f"Scene: sets is a dict with the keys {LOCATIONS} (each {{name: indices}}), got "
                         f"{sorted(sets) if isinstance(sets, dict) else type(sets).__name__}")
    out = {}
    for location in LOCATIONS:
        group = sets.get(location) or {}
        if not isinstance(group, dict):
            raise TypeError(f"Scene: sets[{location!r}] must be a dict {{name: indices}}")
        checked = {}
        for name, ids in group.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Scene: a set name is a non-empty string, got {name!r}")
            ids = np.asarray(ids)
            if ids.dtype == bool:
                raise ValueError(f"Scene: {location} set {name!r} is a boolean mask; give indices (np.flatnonzero)")
            if ids.size and ids.dtype.kind not in "iu":
                raise ValueError(f"Scene: {location} set {name!r}: indices must be integers, got {ids.dtype}")
            ids = np.unique(ids.astype(np.int64).ravel())
            if ids.size and (ids[0] < 0 or ids[-1] >= count[location]):
                raise ValueError(f"Scene: {location} set {name!r} refers to indices outside [0, {count[location]})")
            checked[name] = ids
        shown = {}
        for name in checked:
            other = shown.setdefault(_vtk_set_name(name), name)
            if other != name:
                raise ValueError(f"Scene: the {location} sets {other!r} and {name!r} would both be shown as "
                                 f"{_vtk_set_name(name)!r} in ParaView ('/' is written '|'); rename one")
        out[location] = checked
    return out


def _vtk_set_name(name: str) -> str:
    """The name of the 0/1 field of a set in the VTKHDF part (an HDF5 name has no '/')."""
    return SET_PREFIX + name.replace("/", "|")


#: The longest list of ``meta`` that `Scene.__repr__` writes in full.
_REPR_ITEMS = 8


class _Elided:
    """A long list of ``meta`` in the repr of a scene: ``<list of n items>``."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __repr__(self) -> str:
        return f"<list of {self.n} items>"


def _short(value):
    """``value`` (a JSON document) with each list of more than `_REPR_ITEMS` items replaced by its length."""
    if isinstance(value, dict):
        return {key: _short(item) for key, item in value.items()}
    if isinstance(value, list):
        return _Elided(len(value)) if len(value) > _REPR_ITEMS else [_short(item) for item in value]
    return value


def _plain(value):
    """JSON form of a NumPy or JAX value met in ``meta`` (``json.dumps(default=...)``)."""
    array = np.asarray(value)
    if array.dtype.kind in "biuf":
        return array.tolist()
    raise TypeError(f"Scene: meta must be JSON; {type(value).__name__} is not")


def _check_keys(value, where: str) -> None:
    """Refuse a key that is not a string anywhere in ``meta``: JSON would turn it into one (1 -> "1") silently."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Scene: meta keys are strings (JSON); {where} has the key {key!r}")
            _check_keys(item, f"{where}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_keys(item, f"{where}[{i}]")


def _meta(meta, n_steps: int) -> dict:
    """The meta document normalised to JSON types, with the schema; its keys of the schema checked."""
    if not isinstance(meta, dict):
        raise TypeError(f"Scene: meta must be a dict (a JSON document), got {type(meta).__name__}")
    _check_keys(meta, "meta")
    try:
        meta = json.loads(json.dumps(meta, default=_plain, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Scene: meta must be JSON, without NaN nor infinity ({error})") from None
    schema = meta.setdefault("schema", SCHEMA)
    if schema != SCHEMA:
        raise ValueError(f"Scene: meta['schema'] is {schema!r}; a scene of this dyna_jax is {SCHEMA!r}")
    if meta.get("dimension") not in (2, 3):
        raise ValueError(f"Scene: meta['dimension'] must be 2 (a planar model, in the plane z = 0) or 3, got "
                         f"{meta.get('dimension')!r}")
    steps = meta.get("steps")
    if steps is not None:
        if not isinstance(steps, dict) or not isinstance(steps.get("kind"), str):
            raise ValueError(f"Scene: meta['steps'] is {{'kind': str, 'label': str, 'unit': str, 'data': [one dict "
                             f"per step]}}, got {steps!r}")
        data = steps.get("data")
        if data is not None and (not isinstance(data, list) or len(data) != n_steps
                                 or not all(isinstance(d, dict) for d in data)):
            raise ValueError(f"Scene: meta['steps']['data'] must be a list of {n_steps} dicts, one per step")
    contacts = meta.get("contacts")
    if contacts is not None:
        if not isinstance(contacts, list) or not all(isinstance(c, dict) for c in contacts):
            raise ValueError("Scene: meta['contacts'] is a list of dicts, one per contact")
        for i, contact in enumerate(contacts):
            moves = (contact.get("master") or {}).get("steps") if isinstance(contact.get("master"), dict) else None
            if moves is not None and (not isinstance(moves, list) or len(moves) != n_steps
                                      or not all(isinstance(d, dict) for d in moves)):
                raise ValueError(f"Scene: meta['contacts'][{i}]['master']['steps'] (the rigid master at each step) "
                                 f"must be a list of {n_steps} dicts, one per step")
    supports = meta.get("supports")
    if supports is not None and (not isinstance(supports, dict) or set(supports) != {"nodes", "directions"}
                                 or len(supports["nodes"]) != len(supports["directions"])):
        raise ValueError("Scene: meta['supports'] is {'nodes': [m], 'directions': [m, d]}, the directions that the "
                         "displacements in a frame hold")
    return meta


# --------------------------------------------------------------------------------------------------- the file
def _h5py():
    try:
        import h5py
    except ImportError as error:                                    # pragma: no cover - h5py is installed here
        raise ImportError("write_scene and read_scene need h5py: pip install 'dyna-jax[view]'") from error
    return h5py


def _ascii(text: str) -> np.bytes_:
    """A fixed-length ASCII string attribute: VTK 9.3 does not read a variable-length ``Type`` attribute."""
    return np.bytes_(text.encode("ascii"))


def _write_field(group, name: str, f: Field, n_steps: int, float_type: np.dtype, options: dict) -> dict:
    """Write a field step by step (no stacked copy) and return its ranges and maximum norms, of the values as
    stored (in the precision of the file): the ranges of the finite values, overall and per component (the padded
    z left out); the largest norm of an item (|s|, |v|, the Frobenius norm of a tensor), overall and per step."""
    first = f.vtk_values(None if f.static else 0)
    dtype = float_type if first.dtype.kind == "f" else np.dtype(np.uint8) if first.dtype == bool else first.dtype
    n = f.n_items
    rows = n if f.static else n * n_steps
    dataset = group.create_dataset(name, shape=(rows,) + first.shape[1:], dtype=dtype, **(options if rows else {}))
    width = max(len(f.components), 1)
    low, high, step_norms = np.full(width, np.inf), np.full(width, -np.inf), []
    for k in [None] if f.static else range(n_steps):
        with np.errstate(over="ignore"):                    # beyond float32: inf in the file, left out below
            stored = (first if k in (None, 0) else f.vtk_values(k)).astype(dtype)
        dataset[(0 if k is None else k * n):(0 if k is None else k * n) + n] = stored
        written = stored.astype(np.float64).reshape(n, int(np.prod(stored.shape[1:])))[:, :width]
        finite = np.isfinite(written)
        low = np.minimum(low, np.where(finite, written, np.inf).min(axis=0, initial=np.inf))
        high = np.maximum(high, np.where(finite, written, -np.inf).max(axis=0, initial=-np.inf))
        with np.errstate(over="ignore"):
            item = (f.values if k is None else f.values[k]).astype(dtype).astype(np.float64)
        item = item.reshape(n, int(np.prod(item.shape[1:])))
        with np.errstate(over="ignore"):
            norms = np.sqrt(np.sum(item * item, axis=1))
        norms = norms[np.isfinite(norms)]
        step_norms.append(float(norms.max()) if norms.size else None)
    seen = low <= high
    known = [norm for norm in step_norms if norm is not None]
    out = {"range": [float(low[seen].min()), float(high[seen].max())] if seen.any() else None,
           "component_ranges": [[float(a), float(b)] if s else None for a, b, s in zip(low, high, seen)]
           if f.components else None,
           "max_norm": max(known) if known else None}
    if not f.static:
        out["step_max_norm"] = step_norms
    return out


def write_scene(scene: Scene, path: str | os.PathLike, *, precision: str = "float32",
                compression: str | int | None = None, overwrite: bool = False) -> Path:
    """Write a scene to one VTKHDF file that ParaView 5.12 or newer opens and `read_scene` reads back.

    Parameters
    ----------
    scene : Scene
        The scene, from `view.scene`.
    path : str or Path
        The file, ``.vtkhdf``. Written whole or not at all.
    precision : {"float32", "float64"}, default "float32"
        Coordinates and float fields: ``"float32"`` is enough to look at (half the size), ``"float64"`` is exact.
    compression : {"gzip"} or int, optional
        HDF5 compression: ``"gzip"`` (level 4) or a gzip level 0 to 9. Default: none.
    overwrite : bool, default False
        Replace an existing file (``FileExistsError`` otherwise).

    Returns
    -------
    Path
        The file written.

    Notes
    -----
    See ``docs/guide/exchange.md#write_scene``.

    Examples
    --------
    >>> dj.exchange.write_scene(scene, "result.vtkhdf", precision="float64")
    """
    if not isinstance(scene, Scene):
        raise TypeError(f"write_scene: a Scene expected, got {type(scene).__name__}")
    if precision not in _PRECISIONS:
        raise ValueError(f"write_scene: precision must be one of {_PRECISIONS}, got {precision!r}")
    options = _compression(compression)
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"write_scene: {path} exists; pass overwrite=True to replace it")
    h5py = _h5py()
    began = time.perf_counter()
    float_type = np.dtype(precision)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")    # created by h5py: the umask applies
    try:
        with h5py.File(temporary, "w-") as handle:
            document = _write(handle, scene, float_type, options)
            handle["dyna_jax"].create_dataset("meta", data=json.dumps(document, allow_nan=False),
                                              dtype=h5py.string_dtype("utf-8"))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    if _log.isEnabledFor(logging.INFO):
        _log.info("wrote %s in %.3g s: %d nodes, %d cells (%s), %d steps, %d fields, %d node sets, %d cell sets; "
                  "VTKHDF %d.%d, %s%s, %.3g MB", path, time.perf_counter() - began, scene.n_nodes, scene.n_cells,
                  ", ".join(f"{conn.shape[0]} {t}" for t, conn in scene.cells.items()), scene.n_steps,
                  len(scene.fields), len(scene.sets["node"]), len(scene.sets["cell"]),
                  *(_VERSION_STEPS if scene.n_steps else _VERSION_STATIC), precision,
                  f", gzip {options['compression_opts']}" if options else "", path.stat().st_size / 1e6)
    return path


def _compression(compression) -> dict:
    """h5py dataset options of ``compression``."""
    if compression is None:
        return {}
    if compression == "gzip":
        return {"compression": "gzip", "compression_opts": 4}
    if isinstance(compression, (int, np.integer)) and not isinstance(compression, bool) and 0 <= compression <= 9:
        return {"compression": "gzip", "compression_opts": int(compression)}
    raise ValueError(f"write_scene: compression must be None, 'gzip' or a gzip level 0-9, got {compression!r}")


def _write(handle, scene: Scene, float_type: np.dtype, options: dict) -> dict:
    """The groups ``/VTKHDF`` and ``/dyna_jax`` but the JSON document, which it returns."""
    def data(group, name, values):
        return group.create_dataset(name, data=values, **(options if values.size else {}))

    root = handle.create_group("VTKHDF")
    root.attrs["Version"] = np.array(_VERSION_STEPS if scene.n_steps else _VERSION_STATIC, dtype=np.int64)
    root.attrs["Type"] = _ascii("UnstructuredGrid")
    types, offsets, connectivity = scene.vtk_cells()
    root.create_dataset("NumberOfPoints", data=np.array([scene.n_nodes], np.int64))
    root.create_dataset("NumberOfCells", data=np.array([scene.n_cells], np.int64))
    root.create_dataset("NumberOfConnectivityIds", data=np.array([connectivity.size], np.int64))
    data(root, "Points", scene.nodes.astype(float_type))
    data(root, "Types", types)
    data(root, "Offsets", offsets)
    data(root, "Connectivity", connectivity)
    groups = {location: root.create_group(_VTK_GROUP[location]) for location in LOCATIONS}
    row_offsets = {}                                       # (location, VTK name) -> [n_steps] first row of each step
    described = {}
    for name, f in scene.fields.items():
        summary = _write_field(groups[f.location], name, f, scene.n_steps, float_type, options)
        row_offsets[f.location, name] = np.zeros(scene.n_steps, np.int64) if f.static \
            else f.n_items * np.arange(scene.n_steps, dtype=np.int64)
        described[name] = {"location": f.location, "static": f.static, "components": list(f.components),
                           "unit": f.unit, "categories": None if f.categories is None else list(f.categories),
                           "dtype": f.values.dtype.name, "shape": list(f.item_shape), **summary}
    count = {"node": scene.n_nodes, "cell": scene.n_cells}
    names = {}
    meta_group = handle.create_group("dyna_jax")
    meta_group.attrs["schema"] = _ascii(SCHEMA)
    for location in LOCATIONS:
        index_group = meta_group.create_group(f"sets/{location}")
        names[location] = list(scene.sets[location])
        for i, (name, ids) in enumerate(scene.sets[location].items()):
            data(index_group, str(i), ids)
            vtk_name = _vtk_set_name(name)
            flags = np.zeros(count[location], np.uint8)
            flags[ids] = 1
            data(groups[location], vtk_name, flags)
            row_offsets[location, vtk_name] = np.zeros(scene.n_steps, np.int64)
    if scene.n_steps:
        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = np.int64(scene.n_steps)
        steps.create_dataset("Values", data=scene.steps)
        steps.create_dataset("NumberOfParts", data=np.ones(scene.n_steps, np.int64))
        for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            steps.create_dataset(name, data=np.zeros(scene.n_steps, np.int64))     # one mesh for every step
        step_groups = {"node": steps.create_group("PointDataOffsets"), "cell": steps.create_group("CellDataOffsets")}
        for (location, name), rows in row_offsets.items():
            step_groups[location].create_dataset(name, data=rows)
    return {"meta": scene.meta,
            "producer": {"library": "dyna_jax", "version": __version__},
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "precision": float_type.name,
            "cells": [[cell_type, int(conn.shape[0])] for cell_type, conn in scene.cells.items()],
            "fields": described,
            "sets": names}


def read_scene(path: str | os.PathLike) -> Scene:
    """Read a scene written by `write_scene`, with h5py (no VTK).

    Parameters
    ----------
    path : str or Path
        The ``.vtkhdf`` file. Another schema (an older one, a VTKHDF written elsewhere) raises ``ValueError``.

    Returns
    -------
    Scene
        Coordinates in float64, fields in their stored dtype (exact for a scene written with ``precision="float64"``).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"read_scene: no file {path}")
    h5py = _h5py()
    began = time.perf_counter()
    if not h5py.is_hdf5(path):
        raise ValueError(f"read_scene: {path} is not an HDF5 file (a scene of write_scene is a VTKHDF file)")
    with h5py.File(path, "r") as handle:
        _check_schema(handle, path)
        document = json.loads(handle["dyna_jax/meta"].asstr()[()])
        root = handle["VTKHDF"]
        nodes = root["Points"][()].astype(np.float64)
        cells = _read_cells(root, document["cells"], path)
        steps = root["Steps/Values"][()] if "Steps" in root else np.zeros(0)
        count = {"node": nodes.shape[0], "cell": sum(conn.shape[0] for conn in cells.values())}
        fields = {name: _read_field(root, name, spec, count[spec["location"]])
                  for name, spec in document["fields"].items()}
        sets = {location: {name: handle[f"dyna_jax/sets/{location}/{i}"][()]
                           for i, name in enumerate(document["sets"][location])} for location in LOCATIONS}
    scene = Scene(nodes, cells, steps, fields, sets, document["meta"])
    _log.info("read %s in %.3g s: %d nodes, %d cells, %d steps, %d fields", path, time.perf_counter() - began,
              scene.n_nodes, scene.n_cells, scene.n_steps, len(fields))
    return scene


def _check_schema(handle, path: Path) -> None:
    """Refuse, with the reason, a file that is not a scene of this schema."""
    def text(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    if "dyna_jax" in handle and "schema" in handle["dyna_jax"].attrs:
        schema = text(handle["dyna_jax"].attrs["schema"])
        if schema != SCHEMA:
            raise ValueError(f"read_scene: {path} is a scene of the schema {schema!r}; this dyna_jax reads "
                             f"{SCHEMA!r} only")
        return
    if "DynaSchema" in handle.attrs:
        raise ValueError(f"read_scene: {path} was written by hytwin (schema {text(handle.attrs['DynaSchema'])!r}); "
                         f"dyna_jax reads its own schema {SCHEMA!r} only: write the scene again with dyna_jax")
    kind = "a VTKHDF file" if "VTKHDF" in handle else "an HDF5 file"
    raise ValueError(f"read_scene: {path} is {kind} without the group /dyna_jax of a scene ({SCHEMA!r}): not "
                     f"written by write_scene")


def _read_cells(root, blocks: list, path: Path) -> dict:
    """The cell blocks of the file, in their order (the blocks of /dyna_jax/meta: type and count)."""
    types, offsets, connectivity = root["Types"][()], root["Offsets"][()], root["Connectivity"][()]
    cells, start = {}, 0
    for cell_type, n in blocks:
        vtk_type, width = VTK_CELLS[cell_type]
        if np.any(types[start:start + n] != vtk_type) or np.any(np.diff(offsets[start:start + n + 1]) != width):
            raise ValueError(f"read_scene: {path}: the VTK cells do not match the blocks of /dyna_jax/meta")
        cells[cell_type] = connectivity[offsets[start]:offsets[start + n]].reshape(n, width)
        start += n
    return cells


def _read_field(root, name: str, spec: dict, n: int) -> Field:
    """A field of the file (``n`` nodes or cells), back in the shape and dtype of the scene."""
    dataset = root[_VTK_GROUP[spec["location"]]][name]
    item = tuple(spec["shape"])
    if spec["static"]:
        blocks = [dataset[:n]]
    else:
        rows = root[f"Steps/{'Point' if spec['location'] == 'node' else 'Cell'}DataOffsets/{name}"][()]
        blocks = [dataset[r:r + n] for r in rows]
    out = []
    for block in blocks:
        if item == (3, 3):
            tensor = np.empty((n, 3, 3), block.dtype)
            for c, (i, j) in enumerate(_TENSOR_INDEX):
                tensor[:, i, j] = tensor[:, j, i] = block[:, c]
            block = tensor
        elif item == (2,):
            block = block[:, :2]
        out.append(block.astype(spec["dtype"]))
    return Field(out[0] if spec["static"] else np.stack(out), spec["location"], spec["static"],
                 tuple(spec["components"]), spec["unit"],
                 None if spec["categories"] is None else tuple(spec["categories"]))
