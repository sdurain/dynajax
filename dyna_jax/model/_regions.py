"""The one rule of the regions of the library: what a region names, and what it gives to the argument that takes it.

A region is one of these forms (decision ``docs/decisions/2026-11-21-setup-api.md``):

* **a name**, searched among the part paths (exact, or a prefix up to a ``/``: an assembly takes the cells of its
  parts), the element sets, the node sets and the facet sets. A name found in several of them that give different
  items to the argument is refused: the message lists the explicit forms to give. Found in several that give the
  same items (an instance of a deck, its node set and its element set), it is taken;
* **an explicit form** ``(kind, name)``, the kind among `KINDS`: ``("part", "bench/block")``, ``("cell", "PLATE")``,
  ``("node", "TOP")``, ``("facet", "FACE_JOINT")``;
* **a list** of names and explicit forms: their union;
* **numbers**: an integer array or a list of integers, node indices for ``nodes``, cell indices (global cell order)
  for ``cells``, rows ``(cell, side)`` [n, 2] for ``facets``.

Conditions on the coordinates are no region: ``mesh.nodes_where(...)`` and ``mesh.cells_where(...)`` give numbers.

The skin is that of the whole mesh (``Mesh.boundary()``): the facets of one cell only. A facet between two cells that
share its nodes (two parts bonded by their nodes) is no skin, so it is no facet of either part: name it by a facet set
(``Mesh.with_sets(facet_sets=)``, ``Mesh.boundary(groups=)`` finds them).

What a region gives depends on the argument (`Regions.cells`, `nodes`, `facets`, `items`):

=========  ===========================================  =========================================  =================
argument   a part or an element set                     a node set                                 a facet set
=========  ===========================================  =========================================  =================
cells      its cells                                    refused                                    refused
nodes      the nodes of its cells                       its nodes                                  the nodes of its
                                                                                                   facets
facets     the facets of the skin of its cells          the facets of the skin whose nodes all     its facets
           (``Mesh.boundary``); its shells              belong to it; the shells too
items      its cells                                    its nodes                                  its facets
=========  ===========================================  =========================================  =================

In a 3D model (`Regions.in_3d`) the surface cells (quad4, tri3...) are shells, facets themselves: a part or an element
set gives its shells, their positive face (side -1, pushed by a pressure against the normal of the right-hand rule on
the order of their nodes), and a node set the shells whose nodes all belong to it. A shell laid on a face of a solid
that the same region gives (one item, or several of a list) is not given twice: the face alone, outward of the solid; a
shell named by a facet set is given as it is. The negative face (side -2) is named by a facet set or by rows (cell,
side). In a planar model the same cells give their edges (the skin).

`Regions` reads simple sets and one part label per cell (``ProductTree.part_index``), without ``Mesh`` nor
``ProductTree``: the scene of the viewer, read from a file, feeds it as a mesh does (`regions_of`).
"""
from __future__ import annotations

import copy
import difflib

import numpy as np

from dyna_jax.model.mesh import _SHELL_SIDES, _as_indices, _facet_keys, _facet_nodes, _facet_rows

#: The kinds of the explicit forms ``(kind, name)``: a part path, an element set, a node set, a facet set.
KINDS = ("part", "cell", "node", "facet")
#: The kinds each argument takes (`Regions.cells`, ``nodes``, ``facets``, ``items``).
TAKES = {"cells": ("part", "cell"), "nodes": KINDS, "facets": KINDS, "items": KINDS}
#: The words of the messages for each kind, with their article.
_LABELS = {"part": ("a", "part"), "cell": ("an", "element set"), "node": ("a", "node set"),
           "facet": ("a", "facet set")}
#: The names listed when no close name is found, at most, per kind.
_LISTED = 10


class Regions:
    """The regions of a model: its node, element and facet sets and one part label per cell.

    cells : {cell type: int [n_cells_of_type, n_nodes_per_cell]}, in the global cell order
    n_nodes : the number of nodes
    node_sets, cell_sets : {name: node indices}, {name: cell indices}
    facet_sets : {name: rows (cell, side) [f, 2]}
    parts, part : the part paths and the position of the part of every cell in them [n_cells] (-1: in no part),
        ``ProductTree.part_index``; () and None without a tree
    skin : a function without argument that gives the skin of the mesh (``Mesh.boundary``), called once, when a
        region gives facets from cells or nodes; None when the regions never give facets (a scene)
    """

    def __init__(self, cells: dict, *, n_nodes: int, node_sets=None, cell_sets=None, facet_sets=None, parts=(),
                 part=None, skin=None):
        self.cells_by_type = dict(cells)
        self.n_nodes = int(n_nodes)
        self.n_cells = sum(np.shape(conn)[0] for conn in self.cells_by_type.values())
        self.sets = {"node": {name: np.asarray(ids, dtype=np.int64).reshape(-1)
                              for name, ids in (node_sets or {}).items()},
                     "cell": {name: np.asarray(ids, dtype=np.int64).reshape(-1)
                              for name, ids in (cell_sets or {}).items()},
                     "facet": {name: np.asarray(rows, dtype=np.int64).reshape(-1, 2)
                               for name, rows in (facet_sets or {}).items()}}
        self.parts = tuple(parts) if part is not None else ()
        self.part = None if part is None else np.asarray(part).reshape(-1)
        if self.part is not None and self.part.shape != (self.n_cells,):
            raise ValueError(f"regions: one part label per cell [{self.n_cells}], got shape {list(self.part.shape)}")
        # every path of a part and of the assemblies above it: the names of kind "part"
        self.part_names = tuple(dict.fromkeys(path.rsplit("/", k)[0] for path in self.parts
                                              for k in range(path.count("/"), -1, -1)))
        self._skin_function, self._skin = skin, None
        self._shells = None                                   # the surface cells of a 3D model (`in_3d`)

    def in_3d(self) -> "Regions":
        """These regions for a 3D model: its surface cells are shells, facets themselves (see the module)."""
        out = copy.copy(self)
        sizes = [np.shape(conn)[0] for conn in self.cells_by_type.values()]
        starts = np.cumsum([0] + sizes)
        out._shells = np.concatenate([np.zeros(0, dtype=np.int64)] + [
            np.arange(starts[k], starts[k + 1]) for k, t in enumerate(self.cells_by_type) if t in _SHELL_SIDES])
        out._skin = None
        return out

    # -- the arguments ----------------------------------------------------------------------------------------
    def cells(self, region, what: str = "cells") -> np.ndarray:
        """The cells of ``region`` (global cell order), sorted and unique; a node or facet set is refused."""
        return self._union(self.items(region, "cells", what), "cells")

    def nodes(self, region, what: str = "nodes") -> np.ndarray:
        """The nodes of ``region``, sorted and unique: those of its cells, its nodes, those of its facets."""
        return self._union(self.items(region, "nodes", what), "nodes")

    def facets(self, region, what: str = "facets") -> np.ndarray:
        """The facets of ``region``, rows (cell, side) [f, 2] sorted and unique: those of the skin of its cells, those
        of the skin whose nodes all belong to its nodes, its facets."""
        return self._union(self.items(region, "facets", what), "facets")

    def items(self, region, to: str = "items", what: str = "region") -> tuple:
        """``region`` as explicit items, after its checks for the argument ``to`` (a key of `TAKES`): ``(kind,
        name)`` for every name, ``("numbers", indices)`` for numbers; unique, in their order. ``what`` starts the
        messages (``"elements 'disc': cells"``, ``"view: on"``). With ``to="items"`` (the region as it is: the
        viewer), numbers are refused."""
        if isinstance(region, str):
            return (self._find(region, to, what),)
        if _is_form(region):
            return (self._form(region, to, what),)
        if isinstance(region, list) and region and all(isinstance(r, str) or _is_form(r) for r in region):
            return tuple(dict.fromkeys(self._find(r, to, what) if isinstance(r, str) else self._form(r, to, what)
                                       for r in region))
        if isinstance(region, list) and not region:
            raise ValueError(f"{what}: an empty list names no region")
        numbers = _numbers(region, what)
        if numbers is None:
            raise TypeError(f"{what}: a region is a name, (kind, name) with the kind among {KINDS}, a list of them "
                            f"(their union) or numbers, got {region!r}")
        if to == "items":
            raise TypeError(f"{what}: numbers are no region here (node or cell numbers?): name a set, or give "
                            f"(kind, name) with the kind among {KINDS}")
        return (("numbers", self._numbers(numbers, to, what)),)

    def names(self, kind: str) -> tuple:
        """The names of a kind of `KINDS`: the part paths and the assemblies above them, or the names of the sets."""
        return self.part_names if kind == "part" else tuple(self.sets[kind])

    def has(self, kind: str, name: str) -> bool:
        return name in self.part_names if kind == "part" else name in self.sets[kind]

    # -- one item ---------------------------------------------------------------------------------------------
    def give(self, item: tuple, to: str) -> np.ndarray:
        """What the checked ``item`` gives to ``to`` (see the table of the module); for ``"items"``, its cells,
        nodes or facets as they are."""
        kind, name = item
        if kind == "numbers":
            return name
        if to == "items":
            to = {"part": "cells", "cell": "cells", "node": "nodes", "facet": "facets"}[kind]
        if kind in ("part", "cell"):
            cells = self._part_cells(name) if kind == "part" else self.sets["cell"][name]
            return cells if to == "cells" else self._nodes_of(cells) if to == "nodes" else self._skin_of(cells)
        if kind == "node":
            nodes = self.sets["node"][name]
            return nodes if to == "nodes" else self._skin_within(nodes)
        rows = self.sets["facet"][name]
        return rows if to == "facets" else _facet_nodes(self.cells_by_type, rows)

    def _union(self, items: tuple, to: str) -> np.ndarray:
        pieces = [self.give(item, to) for item in items]
        if to != "facets":
            return np.unique(np.concatenate(pieces)).astype(np.int64)
        rows = np.unique(np.concatenate(pieces).reshape(-1, 2), axis=0)
        if self._shells is None or len(pieces) == 1:
            return rows
        shells = rows[rows[:, 1] == -1, 0]
        for (kind, _), piece in zip(items, pieces):
            if kind in ("facet", "numbers"):                            # the facets given as facets are kept
                shells = np.setdiff1d(shells, piece[piece[:, 1] == -1, 0])
        return self._with_shells(rows[(rows[:, 1] != -1) | ~np.isin(rows[:, 0], shells)], shells)

    def _find(self, name: str, to: str, what: str) -> tuple:
        """The explicit item of a name, after the checks: known, taken by ``to``, not ambiguous."""
        found = [kind for kind in KINDS if self.has(kind, name)]
        taken = [kind for kind in found if kind in TAKES[to]]
        if not found:
            raise ValueError(f"{what}: no {_kinds(self._held(to))} {name!r}{self._close(name, self._held(to))}")
        if not taken:
            raise ValueError(f"{what} takes {_kinds(TAKES[to], article=True)}; {name!r} is "
                             f"{_kinds(found, article=True)}")
        if len(taken) > 1:
            given = [self._signature(kind, name, to) for kind in taken]
            if any(not _same(given[0], other) for other in given[1:]):
                forms = " or ".join(repr((kind, name)) for kind in taken)
                raise ValueError(f"{what}: {name!r} names {' and '.join(_kinds([k], article=True) for k in taken)} "
                                 f"that do not give the same items; give {forms} (or a list of them for the union)")
        return taken[0], name

    def _form(self, form: tuple, to: str, what: str) -> tuple:
        kind, name = form
        if kind not in KINDS:
            raise ValueError(f"{what}: {form!r} is no explicit form: its kind is one of {KINDS}; a list of names "
                             "gives their union")
        if kind not in TAKES[to]:
            raise ValueError(f"{what} takes {_kinds(TAKES[to], article=True)}; {form!r} is "
                             f"{_kinds([kind], article=True)}")
        if not self.has(kind, name):
            raise ValueError(f"{what}: no {_kinds([kind])} {name!r}{self._close(name, [kind])}")
        return form

    def _signature(self, kind: str, name: str, to: str) -> tuple:
        """What a name of one kind gives to ``to``, to compare two kinds: (nature, items)."""
        nature = to if to != "items" else {"part": "cells", "cell": "cells", "node": "nodes", "facet": "facets"}[kind]
        return nature, self.give((kind, name), to)

    def _held(self, to: str) -> list:
        """The kinds that ``to`` takes and that hold names (all of them when none holds any)."""
        held = [kind for kind in TAKES[to] if self.names(kind)]
        return held or list(TAKES[to])

    def _close(self, name: str, kinds) -> str:
        """The end of a message of an unknown name: the close names among those of ``kinds``, else these names."""
        return close_names(name, [n for kind in kinds for n in self.names(kind)],
                           "; ".join(f"{_LABELS[kind][1]}s {_listed(self.names(kind))}" for kind in kinds))

    # -- numbers ----------------------------------------------------------------------------------------------
    def _numbers(self, numbers: np.ndarray, to: str, what: str) -> np.ndarray:
        if to == "facets":
            return _facet_rows(self.cells_by_type, numbers, what)
        if numbers.ndim != 1:
            raise ValueError(f"{what}: {to[:-1]} numbers are a 1-d array, got shape {list(numbers.shape)}")
        n = self.n_cells if to == "cells" else self.n_nodes
        if numbers.size and (numbers.min() < 0 or numbers.max() >= n):
            raise ValueError(f"{what}: {to[:-1]} numbers outside [0, {n})")
        return np.unique(numbers)

    # -- cells, nodes, facets ---------------------------------------------------------------------------------
    def _part_cells(self, name: str) -> np.ndarray:
        codes = [i for i, path in enumerate(self.parts) if path == name or path.startswith(name + "/")]
        return np.flatnonzero(np.isin(self.part, codes))

    def _nodes_of(self, cells: np.ndarray) -> np.ndarray:
        pieces, offset = [np.zeros(0, np.int64)], 0
        for conn in self.cells_by_type.values():
            conn = np.asarray(conn)
            local = cells[(cells >= offset) & (cells < offset + conn.shape[0])] - offset
            pieces.append(conn[local].ravel())
            offset += conn.shape[0]
        return np.unique(np.concatenate(pieces)).astype(np.int64)

    def _skin_rows(self) -> tuple:
        """The skin: ``(rows (cell, side) [f, 2], [(facet nodes [f_t, n_t], their rows [f_t, 2]) per facet type])``."""
        if self._skin is None:
            if self._skin_function is None:
                raise ValueError("regions: the facets of cells or nodes need the skin of the mesh, which these regions "
                                 "do not have")
            skin = self._skin_function()
            rows = np.stack([skin.cell, skin.side], axis=1).astype(np.int64)
            by_type, start = [], 0
            for facet_type, nodes in skin.facets.items():
                if self._shells is None or facet_type in _SHELL_SIDES:     # in 3D, the edges of shells are no facets
                    by_type.append((nodes, rows[start:start + nodes.shape[0]]))
                start += nodes.shape[0]
            rows = np.concatenate([np.zeros((0, 2), np.int64)] + [r for _, r in by_type])
            self._skin = rows, by_type
        return self._skin

    def _skin_of(self, cells: np.ndarray) -> np.ndarray:
        rows, _ = self._skin_rows()
        rows = np.unique(rows[np.isin(rows[:, 0], cells)], axis=0).reshape(-1, 2)
        return rows if self._shells is None else self._with_shells(rows, np.intersect1d(self._shells, cells))

    def _skin_within(self, nodes: np.ndarray) -> np.ndarray:
        _, by_type = self._skin_rows()
        pieces = [rows[np.isin(facets, nodes).all(axis=1)] for facets, rows in by_type]
        rows = np.unique(np.concatenate(pieces or [np.zeros((0, 2), np.int64)]), axis=0).reshape(-1, 2)
        if self._shells is None:
            return rows
        inside = np.concatenate([np.isin(conn, nodes).all(axis=1) for conn in map(np.asarray,
                                                                                  self.cells_by_type.values())])
        return self._with_shells(rows, self._shells[inside[self._shells]])

    def _with_shells(self, rows: np.ndarray, shells: np.ndarray) -> np.ndarray:
        """``rows`` and the positive faces of the cells ``shells``, but those laid on a face of a solid of ``rows``."""
        faces = np.stack([shells, np.full(shells.size, -1, dtype=np.int64)], axis=1)
        solid = rows[rows[:, 1] >= 0]
        if solid.size and faces.size:
            keys = np.concatenate([_facet_keys(self.cells_by_type, solid), _facet_keys(self.cells_by_type, faces)])
            _, label = np.unique(keys, axis=0, return_inverse=True)
            label = label.reshape(-1)
            faces = faces[~np.isin(label[solid.shape[0]:], label[:solid.shape[0]])]
        return np.unique(np.concatenate([rows, faces]), axis=0).reshape(-1, 2)


def regions_of(mesh, tree=None) -> Regions:
    """The regions of a ``model.Mesh`` and of its ``model.ProductTree`` (``tree.part_index``): its sets, its parts, its
    skin (``mesh.boundary``, computed when a region first needs it)."""
    parts, part = tree.part_index(mesh) if tree is not None else ((), None)
    return Regions(mesh.cells, n_nodes=mesh.n_nodes, node_sets=mesh.node_sets, cell_sets=mesh.element_sets,
                   facet_sets=mesh.facet_sets, parts=parts, part=part, skin=mesh.boundary)


def close_names(name: str, names, otherwise: str = "") -> str:
    """The end of a message about an unknown ``name``: ``"; close names: 'A', 'B'"`` among ``names``, else
    ``"; " + otherwise`` (nothing when ``otherwise`` is empty)."""
    by_lower = {}
    for n in names:                                        # the case does not count: "Nu" is close to "nu"
        by_lower.setdefault(n.lower(), []).append(n)
    lowered = difflib.get_close_matches(name.lower(), list(by_lower), n=5, cutoff=0.6)
    close = list(dict.fromkeys(n for low in lowered for n in by_lower[low]))
    if close:
        return "; close names: " + ", ".join(repr(n) for n in close)
    return f"; {otherwise}" if otherwise else ""


def _listed(names) -> str:
    names = list(names)
    return repr(names) if len(names) <= _LISTED else repr(names[:_LISTED])[:-1] + f", ... ({len(names)} in all)]"


def _kinds(kinds, article: bool = False) -> str:
    """``"part, element set or node set"`` (``"a part or an element set"`` with the articles)."""
    words = [f"{_LABELS[k][0]} {_LABELS[k][1]}" if article else _LABELS[k][1] for k in kinds]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]


def _is_form(region) -> bool:
    return isinstance(region, tuple) and len(region) == 2 and all(isinstance(text, str) for text in region)


def _is_region(nodes) -> bool:
    """A named region: a name, ``(kind, name)``, or a non-empty list of them; anything else is node numbers (the
    ``nodes`` of ``doe.Select`` and of ``reduction.ReducedModel.rows``)."""
    one = lambda item: isinstance(item, str) or _is_form(item)
    return one(nodes) or (isinstance(nodes, list) and bool(nodes) and all(one(item) for item in nodes))


def _node_numbers(nodes, what: str) -> np.ndarray:
    """Node numbers [n] (int64, >= 0), in their order, from an integer, a list or an array of integers (integral floats
    accepted, as an array of indices read from a file); a boolean mask, fractions and negative numbers are refused.
    The nodes of ``doe.Select`` and of ``reduction.ReducedModel.rows`` that are no named region."""
    array = np.asarray(nodes)
    if array.dtype.kind not in "iufb" or (array.dtype.kind == "f" and not np.all(np.isfinite(array))):
        raise ValueError(f"{what}: a region (a name, (kind, name), a list of them) or node numbers (integers), got "
                         f"{nodes!r}")
    numbers = _as_indices(array, what).reshape(-1)          # a mask and fractions refused
    if numbers.size and numbers.min() < 0:
        raise ValueError(f"{what}: node numbers >= 0 expected, got {int(numbers.min())} (no counting from the end)")
    return numbers


def _numbers(region, what: str):
    """``region`` as an integer array when it is numbers (an array, a list or a tuple of integers, a range), else
    None; a boolean mask is refused."""
    if isinstance(region, (str, dict)) or region is None:
        return None
    if not isinstance(region, (np.ndarray, list, tuple, range)) and not hasattr(region, "__array__"):
        return None
    try:
        array = np.asarray(region)
    except (TypeError, ValueError):
        return None
    if array.dtype == bool:
        _as_indices(array, what)                           # the message of a mask
    if array.dtype.kind not in "iu" and not (array.size == 0 and array.dtype.kind == "f"):
        return None
    return array.astype(np.int64)


def _same(a: tuple, b: tuple) -> bool:
    return a[0] == b[0] and a[1].shape == b[1].shape and bool(np.array_equal(a[1], b[1]))
