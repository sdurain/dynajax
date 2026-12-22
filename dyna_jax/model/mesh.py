"""Unstructured mesh container.

The mesh lives on the host as NumPy arrays: topology never changes during a computation, so it is
processed once (sparse pattern, degree-of-freedom numbering) and never traced by JAX. The library has
no mesher: meshes come from files (``dyna_jax.exchange.read_deck`` then `Mesh.from_deck`) or from the
caller.

Cells are grouped by type (``{"hex8": [n, 8], "tet4": [m, 4]}``). The global cell order, used by
per-cell parameter fields and element sets, is the blocks in insertion order, cells in their order
within a block. A planar mesh (quad4, quad8, tri3, tri6) lies in the plane z = 0: its nodes may be
given as [n_nodes, 2], completed by z = 0, as the readers do.

Named sets come from the file, or are made in code and added with `Mesh.with_sets`:

    tip = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.2))            # a plane
    root = mesh.cells_where(lambda x, y, z: x < 0.02)                      # a box of cell centres
    mesh = mesh.with_sets(node_sets={"TIP": tip, "ROOT_NODES": mesh.nodes_of(root)},
                          element_sets={"ROOT": root})

Three kinds of sets: node sets (node indices), element sets (cell indices) and facet sets, the named surfaces
(rows ``(cell, side)``: a cell and the number of one of its faces, the index in ``exchange.FACES[cell type]``,
as `Boundary` numbers them). A surface cell (quad4, quad8, tri3, tri6) has two more sides, its faces when it is a shell
of a 3D model: -1 the positive one (the side of its normal, by the right-hand rule on the order of its nodes), -2 the
negative one; its sides 0, 1, 2... are its edges. `Mesh.from_deck` keeps the surfaces of the file
(``DeckData.surfaces``) as facet sets; `with_sets(facet_sets=)` adds others, from the skin for instance:

    skin = mesh.boundary()
    rows = np.stack([skin.cell, skin.side], axis=1)                        # every facet of the skin
    mesh = mesh.with_sets(facet_sets={"OUTER": rows[skin.cell >= 100]})

The skin of the mesh, for the contact surfaces and for display, is `Mesh.boundary`: the facets that one
cell only owns, and with ``groups`` the facets between two groups of cells (parts, an element set):

    skin = mesh.boundary()                                 # Boundary(facets, cell, side)
    inside = np.isin(np.arange(mesh.n_cells), mesh.element_sets["ROOT"])
    skin = mesh.boundary(groups=inside)                    # also the facets between ROOT and the rest

The degree of the cells, `Mesh.with_degree`: 2 makes the linear cells quadratic (hex8 -> hex20, tet4 -> tet10,
quad4 -> quad8, tri3 -> tri6, one node at the middle of every edge), 1 keeps their corners; the sets and the ids of the
file follow:

    quadratic = mesh.with_degree(2)                        # a mesh of mixed degrees is repaired too
    linear = quadratic.with_degree(1)                      # hex20 -> hex8, the middle nodes removed

Springs and point masses (``spring``, ``bush``, ``spring1``, ``bush1``, ``mass``) are cells too: those of a file, or
added by `Mesh.with_cells` (``mesh.with_cells("mass", tip[:, None], element_set="TIP_MASS")``); `with_degree` keeps them
as they are (their nodes are corners).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from dyna_jax.elements import beam, discrete, hex20, quad8, tet10, tri6
from dyna_jax.exchange import ELEMENT_TYPES, FACES
from dyna_jax.exchange._formulations import formulation as _formulation

if TYPE_CHECKING:
    from dyna_jax.exchange import DeckData


_log = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class Boundary:
    """The skin of a mesh, `Mesh.boundary`: its facets, the cell that owns each one and its face number.

    Attributes
    ----------
    facets : dict[str, int array [f, n]]
        Node indices of the facets of each type, the types in their order of first appearance in the cells:
        line2, line3 (edges of planar cells), tri3, quad4, tri6, quad8 (faces of solid cells). The corners
        come first, in the order of ``exchange.FACES`` (outward of a cell of positive Jacobian: the
        right-hand rule in 3D, the tangent turned clockwise in 2D), then the mid-side nodes in the order of
        the corners (from the first corner to the second, and so on): the node order of the VTK type, that of
        `elements.segment.geometry` and `elements.surface`.
    cell : int array [n_facets]
        The cell that owns each facet, in the global cell order. The facets are numbered type by type in the
        order of ``facets``, as `Mesh.cells` numbers the cells; within a type, by cell, then by side.
    side : int array [n_facets]
        The face number of each facet in its cell: the index in ``exchange.FACES[cell type]``, the face
        number of the surfaces of the decks (``DeckData.surfaces``).
    """

    facets: dict
    cell: np.ndarray
    side: np.ndarray

    @property
    def n_facets(self) -> int:
        """The number of facets: the rows of ``cell`` and ``side``."""
        return self.cell.shape[0]


#: Width of the facet keys (sorted corners, padded with -1): the most corners of a facet, those of a quad.
_KEY_WIDTH = 4
#: Number of corners of each facet type.
_CORNERS = {"line2": 2, "line3": 2, "tri3": 3, "tri6": 3, "quad4": 4, "quad8": 4}
#: Quadratic cells whose facets carry the mid-side nodes: number of corners and the corner pairs of their
#: edges (edge k has the mid-side node n_corners + k, the VTK order).
_EDGES = {"tri6": (3, tri6.EDGES), "quad8": (4, quad8.EDGES), "tet10": (4, tet10.EDGES), "hex20": (8, hex20.EDGES)}
#: The linear cell of the corners of each quadratic cell, and the reverse: the cells of `Mesh.with_degree`.
_LINEAR = {"tri6": "tri3", "quad8": "quad4", "tet10": "tet4", "hex20": "hex8"}
_QUADRATIC = {linear: quadratic for quadratic, linear in _LINEAR.items()}
#: The quadrilateral faces of the cells of `Mesh.with_degree` (a quad cell is its own), as local corners: a hex20 or
#: quad8 face has no node at the middle of its diagonals, so no other cell may have one of them as an edge.
_QUADRILATERALS = {"hex8": FACES["hex8"], "hex20": FACES["hex20"], "quad4": ((0, 1, 2, 3),), "quad8": ((0, 1, 2, 3),)}


def _local_facets(cell_type: str) -> tuple:
    """(facet type, local nodes) of each face of ``exchange.FACES[cell_type]``: its corners, then the
    mid-side node of each of its edges for a cell of `_EDGES`."""
    out = []
    for corners in FACES[cell_type]:
        k = len(corners)
        if cell_type not in _EDGES:
            out.append(({2: "line2", 3: "tri3", 4: "quad4"}[k], tuple(corners)))
            continue
        n_corners, edges = _EDGES[cell_type]
        middle = {frozenset(edge): n_corners + i for i, edge in enumerate(edges)}
        ends = [(corners[0], corners[1])] if k == 2 else [(corners[i], corners[(i + 1) % k]) for i in range(k)]
        out.append(({2: "line3", 3: "tri6", 4: "quad8"}[k],
                    tuple(corners) + tuple(middle[frozenset(e)] for e in ends)))
    return tuple(out)


#: Cell type -> (facet type, local nodes) of each of its faces, in the order of ``exchange.FACES``: the one table of
#: the facets of the library (`Mesh.boundary`, the facet sets, the contact surfaces and the pressures read it).
_LOCAL_FACETS = {cell_type: _local_facets(cell_type) for cell_type in FACES}
#: The two faces of a surface cell (a shell), the sides -1 and -2 of the facet sets: its nodes in their order (the
#: positive side, of normal n), and reversed from the same first node (the negative one, of normal -n).
_SHELL_SIDES = {"tri3": ((0, 1, 2), (0, 2, 1)), "quad4": ((0, 1, 2, 3), (0, 3, 2, 1)),
                "tri6": ((0, 1, 2, 3, 4, 5), (0, 2, 1, 5, 4, 3)),
                "quad8": ((0, 1, 2, 3, 4, 5, 6, 7), (0, 3, 2, 1, 7, 6, 5, 4))}
#: The solid cells: their faces have three corners or more.
_SOLID_CELLS = frozenset(t for t, facets in _LOCAL_FACETS.items() if _CORNERS[facets[0][0]] > 2)


@dataclass(frozen=True, eq=False)
class Mesh:
    """Nodes, cells grouped by element type, named node and element sets, ids of the source file.

    Attributes
    ----------
    nodes : float array [n_nodes, 3]
        Node coordinates. Units are those of the source: use a consistent system (m, kg, s, N, Pa,
        or mm, t, s, N, MPa); nothing is converted. Coordinates [n_nodes, 2] (a planar mesh) are
        completed by z = 0.
    cells : dict[str, int array [n_cells_of_type, n_nodes_per_cell]]
        0-based node indices of the cells of each type. Node order is the VTK order of the element
        type, the order of ``dyna_jax.exchange.DeckData`` (see `dyna_jax.elements`).
    node_sets : dict[str, int array]
        Named groups of node indices, used for boundary conditions, loads and sensors.
    element_sets : dict[str, int array]
        Named groups of cell indices in the global cell order: material regions, property groups
        of the file (``PID_7``, ``SECNUM_3``), parts.
    node_ids, cell_ids : int array [n_nodes], int array [n_cells], or None
        Ids of the nodes and cells in the source file (cells in the global cell order), to name a
        node or a cell as the source model does. None for a mesh built by the caller.
    facet_sets : dict[str, int array [n_facets, 2]]
        Named surfaces, keyword only: rows ``(cell, side)``, the cell in the global cell order and the
        number of one of its faces (its index in ``exchange.FACES[cell type]``, the face number of the
        surfaces of the decks and of `Boundary.side`); kept sorted and unique. A cell type without faces
        (masses, springs, beams) has none.

    A mesh read from a file also keeps, privately, the formulation that the file gives its cells
    (``_formulations``, set by `from_deck`), which ``Setup.build`` compares with the declared one.
    """

    nodes: np.ndarray
    cells: dict
    node_sets: dict = field(default_factory=dict)
    element_sets: dict = field(default_factory=dict)
    node_ids: np.ndarray | None = None
    cell_ids: np.ndarray | None = None
    facet_sets: dict = field(default_factory=dict, kw_only=True)
    #: Private, set by `from_deck`: ``(cell type, source, words, integration, cells)`` of the cells whose element
    #: type in the file has a formulation of ``exchange._formulations`` (the source and its option, the words of
    #: the formulation, the ``integration=`` of ``Setup.elements`` that gives it or None, the cell indices). Kept by
    #: `with_sets`, dropped by `with_degree` (its cells are not those of the file any more).
    _formulations: tuple = field(default=(), kw_only=True, repr=False)

    def __post_init__(self) -> None:
        nodes = np.ascontiguousarray(self.nodes, dtype=np.float64)
        if nodes.ndim == 2 and nodes.shape[1] == 2:                  # planar: z = 0
            nodes = np.concatenate([nodes, np.zeros((nodes.shape[0], 1))], axis=1)
        if nodes.ndim != 2 or nodes.shape[1] != 3:
            raise ValueError(f"nodes must have shape [n_nodes, 3] (or [n_nodes, 2], planar), got {nodes.shape}")
        if not self.cells:
            raise ValueError("the mesh has no cells")
        cells = {}
        for cell_type, conn in self.cells.items():
            conn = np.ascontiguousarray(conn, dtype=np.int64)
            if conn.ndim != 2 or conn.shape[0] == 0:
                raise ValueError(f"{cell_type} cells must have shape [n_cells, n_nodes_per_cell], got {conn.shape}")
            if conn.min() < 0 or conn.max() >= len(nodes):
                raise ValueError(f"{cell_type} cells refer to node indices outside [0, n_nodes)")
            cells[cell_type] = conn
        n_cells = sum(conn.shape[0] for conn in cells.values())
        # frozen dataclass: write the validated copies through object.__setattr__
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "node_sets", _index_sets(self.node_sets, len(nodes), "node"))
        object.__setattr__(self, "element_sets", _index_sets(self.element_sets, n_cells, "element"))
        object.__setattr__(self, "node_ids", _file_ids(self.node_ids, len(nodes), "node_ids", "n_nodes"))
        object.__setattr__(self, "cell_ids", _file_ids(self.cell_ids, n_cells, "cell_ids", "n_cells"))
        object.__setattr__(self, "facet_sets", {name: _facet_rows(cells, rows, f"facet set {name!r}")
                                                for name, rows in self.facet_sets.items()})

    @classmethod
    def from_deck(cls, deck: DeckData) -> "Mesh":
        """Build the computational mesh of a file read by ``exchange.read_deck``.

        Parameters
        ----------
        deck : DeckData
            The file, read by ``exchange.read_deck``. Drop unwanted element types there (``skip_elements=``).

        Returns
        -------
        Mesh
            Nodes in file order, blocks of one type merged; file ids kept in ``node_ids`` and ``cell_ids``; node,
            element and surface sets keep their names (surfaces become ``facet_sets``). Nodes in no cell are kept.

        Notes
        -----
        It keeps the hexahedron formulation of the file, which `Setup.build` reports. See
        ``docs/guide/model.md#meshfrom_deck``.

        Examples
        --------
        >>> deck = dj.exchange.read_deck("bolt.inp", units="mm")
        >>> mesh = dj.model.Mesh.from_deck(deck)
        """
        node_ids = np.asarray(deck.node_ids, dtype=np.int64)
        by_type, cell_ids = {}, {}
        for block in deck.elements:
            by_type.setdefault(block.type, []).append(_indices(node_ids, block.connectivity, f"{block.type} cells"))
            cell_ids.setdefault(block.type, []).append(block.ids)
        formulations = _deck_formulations(deck.elements, by_type)
        cells = {cell_type: np.concatenate(conns) for cell_type, conns in by_type.items()}
        cell_ids = np.concatenate([np.concatenate(ids) for ids in cell_ids.values()]) if cell_ids \
            else np.zeros(0, dtype=np.int64)
        node_sets = {name: _indices(node_ids, ids, f"node set {name!r}") for name, ids in deck.node_sets.items()}
        element_sets = {name: _indices(cell_ids, ids, f"element set {name!r}")
                        for name, ids in deck.element_sets.items()}
        facet_sets = {name: _file_facets(cells, cell_ids, faces, f"surface {name!r}")
                      for name, faces in deck.surfaces.items()}
        return cls(np.asarray(deck.coords, dtype=np.float64), cells, node_sets, element_sets, node_ids, cell_ids,
                   facet_sets=facet_sets, _formulations=formulations)

    @property
    def n_nodes(self) -> int:
        """The number of nodes of the mesh."""
        return self.nodes.shape[0]

    @property
    def n_cells(self) -> int:
        """The number of cells of the mesh, over all the cell types."""
        return sum(conn.shape[0] for conn in self.cells.values())

    def used_nodes(self) -> np.ndarray:
        """Indices of the nodes that belong to at least one cell.

        Returns
        -------
        array of int
            Sorted node indices.
        """
        return np.unique(np.concatenate([conn.ravel() for conn in self.cells.values()]))

    def cell_centers(self) -> np.ndarray:
        """Centroid of the nodes of every cell, [n_cells, 3], in the global cell order.

        Returns
        -------
        array [n_cells, 3]
            The mean of the coordinates of the nodes of each cell.
        """
        return np.concatenate([self.nodes[conn].mean(axis=1) for conn in self.cells.values()])

    def nodes_where(self, predicate: Callable) -> np.ndarray:
        """Return the indices of the nodes whose coordinates satisfy ``predicate``.

        Parameters
        ----------
        predicate : callable
            ``predicate(x, y, z) -> bool array`` over the nodes.

        Returns
        -------
        array of int
            Sorted node indices: a region of `Setup`, or a set of `with_sets`.
        """
        return _where(predicate, self.nodes, "nodes")

    def cells_where(self, predicate: Callable) -> np.ndarray:
        """Return the indices of the cells (global order) whose centre satisfies ``predicate``.

        Parameters
        ----------
        predicate : callable
            ``predicate(x, y, z) -> bool array`` over the cell centres.

        Returns
        -------
        array of int
            Sorted cell indices: a region of `Setup`, or a set of `with_sets`.

        Examples
        --------
        >>> cells = mesh.cells_where(lambda x, y, z: x < 0.1)
        """
        return _where(predicate, self.cell_centers(), "cells")

    def nodes_of(self, cells: np.ndarray) -> np.ndarray:
        """Return the sorted, unique indices of the nodes of the cells ``cells``.

        Parameters
        ----------
        cells : array of int
            Cell indices (global order), for example ``tree.cells(path, mesh)``.

        Returns
        -------
        array of int
            Sorted node indices.
        """
        cells = _as_indices(cells, "nodes_of: cells").ravel()
        if cells.size and (cells.min() < 0 or cells.max() >= self.n_cells):
            raise ValueError(f"cell indices outside [0, {self.n_cells})")
        pieces, offset = [np.zeros(0, np.int64)], 0
        for conn in self.cells.values():
            local = cells[(cells >= offset) & (cells < offset + conn.shape[0])] - offset
            pieces.append(conn[local].ravel())
            offset += conn.shape[0]
        return np.unique(np.concatenate(pieces))

    def boundary(self, groups: np.ndarray | None = None) -> "Boundary":
        """Return the skin of the mesh as a `Boundary`: the facets that one cell only owns.

        Parameters
        ----------
        groups : array of int [n_cells], optional
            One label per cell (global order, e.g. the part). The facets between cells of different labels are then kept
            too, once on each side. A boolean mask is two labels.

        Returns
        -------
        Boundary
            ``facets`` {type: nodes [f, n]}, ``cell`` and ``side`` [n_facets] (the owning cell and its face number in
            ``exchange.FACES``). Empty for a mesh without solid or planar cells. Non-manifold facets are dropped.

        Notes
        -----
        Shells and masses give no facets: their faces are the sides -1 and -2 of a facet set. See
        ``docs/guide/model.md#meshboundary``.

        Examples
        --------
        >>> skin = mesh.boundary()
        >>> by_part = mesh.boundary(groups=part_of_cell)
        """
        labels = None if groups is None else _labels(groups, self.n_cells)
        solid = any(cell_type in _SOLID_CELLS for cell_type in self.cells)
        chunks, keys, owners, sides, offset = [], [], [], [], 0       # chunks: (facet type, nodes) per cell side
        for cell_type, conn in self.cells.items():
            cells = offset + np.arange(conn.shape[0])
            offset += conn.shape[0]
            if solid and cell_type not in _SOLID_CELLS:
                continue
            for side, (facet_type, local) in enumerate(_LOCAL_FACETS.get(cell_type, ())):
                nodes = conn[:, local]
                key = np.full((conn.shape[0], _KEY_WIDTH), -1, dtype=np.int64)
                key[:, :_CORNERS[facet_type]] = np.sort(nodes[:, :_CORNERS[facet_type]], axis=1)
                chunks.append((facet_type, nodes))
                keys.append(key)
                owners.append(cells)
                sides.append(np.full(conn.shape[0], side, dtype=np.int64))
        empty = Boundary({}, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
        if not chunks:
            return empty
        owner, side, key = np.concatenate(owners), np.concatenate(sides), np.concatenate(keys)
        repeated = np.zeros(key.shape, dtype=bool)                   # the distinct corners: repeats set to -1
        repeated[:, 1:] = (key[:, 1:] == key[:, :-1]) & (key[:, 1:] >= 0)
        key[repeated] = -1
        key.sort(axis=1)
        flat = np.concatenate([np.full(n.shape[0], _CORNERS[t] == 2) for t, n in chunks])
        degenerate = (key >= 0).sum(axis=1) < np.where(flat, 2, 3)  # no area: fewer corners than a triangle
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        count = counts[inverse.reshape(-1)]
        kept = (count == 1) & ~degenerate
        if labels is not None:                       # the two facets of each key held twice, side by side
            shared = np.flatnonzero(count == 2)
            shared = shared[np.argsort(inverse.reshape(-1)[shared], kind="stable")]
            first, second = shared[0::2], shared[1::2]
            between = (labels[owner[first]] != labels[owner[second]]) & ~degenerate[first]
            kept[first[between]] = kept[second[between]] = True
        by_type, start = {}, 0
        for facet_type, nodes in chunks:
            by_type.setdefault(facet_type, []).append((nodes, np.arange(start, start + nodes.shape[0])))
            start += nodes.shape[0]
        facets, facet_cell, facet_side = {}, [], []
        for facet_type, pieces in by_type.items():
            index = np.concatenate([i for _, i in pieces])
            keep = kept[index]
            if keep.any():
                index = index[keep]
                order = np.lexsort((side[index], owner[index]))           # by cell, then side
                facets[facet_type] = np.concatenate([n for n, _ in pieces])[keep][order]
                facet_cell.append(owner[index][order])
                facet_side.append(side[index][order])
        if not facets:
            return empty
        return Boundary(facets, np.concatenate(facet_cell), np.concatenate(facet_side))

    def with_degree(self, degree: int) -> "Mesh":
        """Return the same mesh with cells of degree 2 (quadratic) or 1 (linear).

        Parameters
        ----------
        degree : {1, 2}
            2: hex8 to hex20, tet4 to tet10, quad4 to quad8, tri3 to tri6, one node at the middle of every edge. 1: the
            reverse. A mesh already of that degree is returned as it is.

        Returns
        -------
        Mesh
            Cells keep their order; the sets and ids follow; new nodes come last. Springs, point masses, trusses and
            beams are refused. Quadratic cells are the choice for bending: linear solid cells lock.

        Notes
        -----
        Middle nodes lie on straight edges: move them onto a curved boundary afterwards. See
        ``docs/guide/model.md#meshwith_degree``.

        Examples
        --------
        >>> quadratic = mesh.with_degree(2)
        """
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree not in (1, 2):
            raise ValueError(f"degree is 1 (linear cells) or 2 (quadratic cells), got {degree!r}")
        other = [cell_type for cell_type in self.cells if cell_type not in _LINEAR and cell_type not in _QUADRATIC
                 and cell_type not in discrete.TYPES and cell_type not in beam.TYPES]
        if other:
            raise ValueError(f"with_degree converts hex8, tet4, quad4, tri3 cells and hex20, tet10, quad8, tri6 cells; "
                             f"this mesh also has {other}")
        if not any(cell_type in (_QUADRATIC if degree == 2 else _LINEAR) for cell_type in self.cells):
            return self
        return _quadratic(self) if degree == 2 else _linear(self)

    def with_cells(self, cell_type: str, connectivity: np.ndarray, *, element_set: str | None = None) -> "Mesh":
        """Return a new mesh with cells added.

        Parameters
        ----------
        cell_type : str
            Type of the new cells, a key of ``exchange.ELEMENT_TYPES`` (``"mass"``, ``"spring1"``, ...).
        connectivity : array of int [n, k]
            Node indices of each cell, k nodes for the type.
        element_set : str, optional
            A new name for an element set that holds the new cells.

        Returns
        -------
        Mesh
            The cells join the block of their type; sets and ids follow; the nodes do not change.

        Notes
        -----
        The way to put a point mass or a spring in a mesh made in code.

        Examples
        --------
        >>> mesh = mesh.with_cells("mass", tip[:, None], element_set="TIP_MASS")
        """
        if not isinstance(cell_type, str) or cell_type not in ELEMENT_TYPES:
            raise ValueError(f"with_cells: cell_type is one of {sorted(ELEMENT_TYPES)}, got {cell_type!r}")
        if element_set is not None and (not isinstance(element_set, str) or element_set in self.element_sets):
            raise ValueError(f"with_cells: element_set= is a new name (a str), got {element_set!r}"
                             + (f"; the element sets are {sorted(self.element_sets)}" if element_set
                                in self.element_sets else ""))
        conn = np.asarray(connectivity)
        k = ELEMENT_TYPES[cell_type]
        if conn.ndim != 2 or conn.shape[0] == 0 or conn.shape[1] != k or not np.issubdtype(conn.dtype, np.integer):
            raise ValueError(f"with_cells: the connectivity of {cell_type} cells is an integer array [n, {k}] with "
                             f"n >= 1, got shape {list(conn.shape)} of {conn.dtype}")
        if conn.min() < 0 or conn.max() >= self.n_nodes:
            raise ValueError(f"with_cells: node indices outside [0, {self.n_nodes})")
        n_new, n_old = conn.shape[0], self.n_cells
        types = list(self.cells)
        end = n_old if cell_type not in types else \
            sum(self.cells[t].shape[0] for t in types[:types.index(cell_type) + 1])      # the end of its block
        position = np.arange(n_old) + n_new * (np.arange(n_old) >= end)        # the new index of each old cell
        added = end + np.arange(n_new)
        cells = {t: c for t, c in self.cells.items()}
        cells[cell_type] = np.concatenate([cells[cell_type], conn]) if cell_type in cells else conn
        sets = {name: position[ids] for name, ids in self.element_sets.items()}
        if element_set is not None:
            sets[element_set] = added
        ids = None
        if self.cell_ids is not None:
            ids = np.empty(n_old + n_new, dtype=self.cell_ids.dtype)
            ids[position], ids[added] = self.cell_ids, self.cell_ids.max() + 1 + np.arange(n_new)
        facets = {name: np.stack([position[rows[:, 0]], rows[:, 1]], axis=1) for name, rows in self.facet_sets.items()}
        formulations = tuple((*key[:4], position[key[4]]) for key in self._formulations)
        return Mesh(self.nodes, cells, self.node_sets, sets, self.node_ids, ids, facet_sets=facets,
                    _formulations=formulations)

    def with_sets(self, node_sets: dict | None = None, element_sets: dict | None = None,
                  facet_sets: dict | None = None) -> "Mesh":
        """Return a new mesh with named sets added (a name already present is replaced).

        Parameters
        ----------
        node_sets : dict, optional
            ``{name: node indices}``.
        element_sets : dict, optional
            ``{name: cell indices}`` in the global cell order (not boolean masks).
        facet_sets : dict, optional
            ``{name: rows (cell, side)}``.

        Returns
        -------
        Mesh
            Frozen; it shares the node and cell arrays of this one.

        Examples
        --------
        >>> mesh = mesh.with_sets(node_sets={"TIP": mesh.nodes_where(lambda x, y, z: x > 0.99)})
        """
        return replace(self, node_sets={**self.node_sets, **(node_sets or {})},
                       element_sets={**self.element_sets, **(element_sets or {})},
                       facet_sets={**self.facet_sets, **(facet_sets or {})})

    def with_points(self, name: str, points: np.ndarray) -> "Mesh":
        """Return a new mesh with points added as its last nodes, in no cell.

        Parameters
        ----------
        name : str
            A new name for the node set that gathers them (refused if the mesh has it).
        points : array [p, 3] or [p, 2]
            Coordinates. [p, 2] is completed by z = 0 when the mesh lies in z = 0. The file ids of the nodes
            (`node_ids`), when the mesh has some, continue from the largest; cells, sets and facets do not change.

        Returns
        -------
        Mesh
            A node of no cell is the reference node of `Setup.connection`, or the end of a `Setup.constraint`; it
            carries dofs only along what a declaration names.

        Examples
        --------
        >>> mesh = mesh.with_points("TIP", [[1.0, 0.05, 0.05]])
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"with_points: the name of the node set is a non-empty str, got {name!r}")
        if name in self.node_sets:
            raise ValueError(f"with_points: the node set {name!r} exists already (its {self.node_sets[name].size} "
                             "nodes): choose another name")
        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 1 and points.size in (2, 3):
            points = points[None]
        if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] not in (2, 3) or not np.isfinite(points).all():
            raise ValueError(f"with_points: points is [p, 3] ([p, 2] in a planar mesh) finite numbers, got an array of "
                             f"shape {list(points.shape)}")
        if points.shape[1] == 2:
            if self.nodes[:, 2].any():
                raise ValueError("with_points: points of two coordinates in a mesh whose nodes are not all in z = 0: "
                                 "their z is not known; give [p, 3] coordinates (x, y, z)")
            points = np.concatenate([points, np.zeros((points.shape[0], 1))], axis=1)
        n = self.nodes.shape[0]
        ids = None if self.node_ids is None else np.concatenate(
            [self.node_ids, self.node_ids.max() + 1 + np.arange(points.shape[0])])
        return replace(self, nodes=np.concatenate([self.nodes, points]), node_ids=ids,
                       node_sets={**self.node_sets, name: n + np.arange(points.shape[0])})


def _deck_formulations(blocks: list, by_type: dict) -> tuple:
    """`Mesh._formulations` of the element blocks of a deck: one ``(cell type, source, words, integration,
    cells)`` per formulation of ``exchange._formulations`` that its blocks have, the cells in the global order of
    `Mesh.from_deck` (the types in their order of first appearance in ``by_type``, the blocks of a type in their
    order)."""
    starts, start = {}, 0
    for cell_type, conns in by_type.items():
        starts[cell_type] = start
        start += sum(conn.shape[0] for conn in conns)
    found: dict = {}
    for block in blocks:
        n = int(block.ids.shape[0])
        first = starts[block.type]
        starts[block.type] += n
        known = _formulation(block.source_type, block.type, block.options)
        if known is not None:
            found.setdefault((block.type,) + known, []).append(np.arange(first, first + n))
    return tuple(key + (np.concatenate(parts),) for key, parts in found.items())


def _edge_keys(conn: np.ndarray, edges, n_nodes: int) -> np.ndarray:
    """The edges ``edges`` (pairs of local corners) of the cells ``conn`` [c, k] as int64 keys ``i n + j`` [c, e], i < j
    the two node indices: one key per pair of nodes, in the lexicographic order of the pairs."""
    pairs = np.sort(conn[:, np.asarray(edges)], axis=-1)
    return pairs[..., 0] * np.int64(n_nodes) + pairs[..., 1]


def _diagonal_keys(mesh: Mesh) -> np.ndarray:
    """The diagonals of the quadrilateral faces of the cells (`_QUADRILATERALS`) whose four corners are distinct (a
    collapsed face has none), as edge keys (`_edge_keys`)."""
    keys = [np.zeros(0, dtype=np.int64)]
    for cell_type, conn in mesh.cells.items():
        for face in _QUADRILATERALS.get(cell_type, ()):
            corners = conn[:, list(face)]
            ordered = np.sort(corners, axis=1)
            distinct = (ordered[:, 1:] != ordered[:, :-1]).all(axis=1)
            keys.append(_edge_keys(corners[distinct], ((0, 2), (1, 3)), mesh.n_nodes).ravel())
    return np.concatenate(keys)


def _quadratic(mesh: Mesh) -> Mesh:
    """`Mesh.with_degree` (2) of a mesh that has linear cells."""
    n = mesh.n_nodes
    known, known_middle, keys = [], [], []
    for cell_type, conn in mesh.cells.items():
        if cell_type in discrete.TYPES or cell_type in beam.TYPES:      # springs, masses, trusses, beams: no edges
            continue
        if cell_type in _LINEAR:                          # quadratic already: its edges keep their middle nodes
            corners, edges = _EDGES[cell_type]
            known.append(_edge_keys(conn, edges, n).ravel())
            known_middle.append(conn[:, corners:].ravel())
        else:
            keys.append(_edge_keys(conn, _EDGES[_QUADRATIC[cell_type]][1], n).ravel())
    # an edge on the diagonal of a quadrilateral face needs triangles beside quadrilaterals (cells or faces)
    mixed = set(mesh.cells) & set(_QUADRILATERALS) and set(mesh.cells) - set(_QUADRILATERALS)
    diagonal = np.intersect1d(np.concatenate(known + keys), _diagonal_keys(mesh)) if mixed else np.zeros(0, np.int64)
    if diagonal.size:
        ends = (int(diagonal[0] // n), int(diagonal[0] % n))
        raise ValueError(f"with_degree(2) refuses a mesh where an edge of a cell is the diagonal of a quadrilateral "
                         f"face of another ({diagonal.size} edge{'s' if diagonal.size > 1 else ''}, e.g. the edge of "
                         f"the nodes {ends[0]} and {ends[1]}), as tetrahedra beside a hexahedron or a triangle on its "
                         "face: a hex20 or quad8 face has no node at the middle of its diagonal")
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    inverse = inverse.reshape(-1)
    middle, new = np.empty(unique.size, dtype=np.int64), np.ones(unique.size, dtype=bool)
    if known:
        known, first = np.unique(np.concatenate(known), return_index=True)
        _, at, of = np.intersect1d(unique, known, assume_unique=True, return_indices=True)
        middle[at], new[at] = np.concatenate(known_middle)[first][of], False
    ends = np.stack([unique[new] // n, unique[new] % n], axis=1)       # the new edges, in lexicographic order
    middle[new] = n + np.arange(ends.shape[0])
    blocks, start = [], 0
    for cell_type, conn in mesh.cells.items():
        if cell_type in _LINEAR or cell_type in discrete.TYPES or cell_type in beam.TYPES:
            blocks.append((cell_type, conn))
            continue
        size = conn.shape[0] * len(_EDGES[_QUADRATIC[cell_type]][1])
        blocks.append((_QUADRATIC[cell_type],
                       np.hstack([conn, middle[inverse[start:start + size]].reshape(conn.shape[0], -1)])))
        start += size
    node_sets = {name: np.concatenate([ids, n + np.flatnonzero(np.isin(ends, ids).all(axis=1))])
                 for name, ids in mesh.node_sets.items()}
    node_ids = None if mesh.node_ids is None else \
        np.concatenate([mesh.node_ids, mesh.node_ids.max() + 1 + np.arange(ends.shape[0])])
    return _regrouped(mesh, blocks, np.vstack([mesh.nodes, mesh.nodes[ends].mean(axis=1)]), node_sets, node_ids)


def _linear(mesh: Mesh) -> Mesh:
    """`Mesh.with_degree` (1) of a mesh that has quadratic cells."""
    blocks, middles = [], []
    for cell_type, conn in mesh.cells.items():
        if cell_type in _LINEAR:
            corners = _EDGES[cell_type][0]
            blocks.append((_LINEAR[cell_type], conn[:, :corners]))
            middles.append(conn[:, corners:].ravel())
        else:
            blocks.append((cell_type, conn))
    used = np.zeros(mesh.n_nodes, dtype=bool)
    for _, conn in blocks:
        used[conn.ravel()] = True
    removed = np.zeros(mesh.n_nodes, dtype=bool)
    removed[np.concatenate(middles)] = True
    removed &= ~used                                      # the middle nodes of no cell now, and only them
    kept = np.flatnonzero(~removed)
    index = np.full(mesh.n_nodes, -1, dtype=np.int64)
    index[kept] = np.arange(kept.size)
    node_sets = {name: index[ids[~removed[ids]]] for name, ids in mesh.node_sets.items()}
    node_ids = None if mesh.node_ids is None else mesh.node_ids[kept]
    return _regrouped(mesh, [(cell_type, index[conn]) for cell_type, conn in blocks], mesh.nodes[kept], node_sets,
                      node_ids)


def _regrouped(mesh: Mesh, blocks: list, nodes: np.ndarray, node_sets: dict, node_ids) -> Mesh:
    """The mesh of ``blocks`` [(cell type, connectivity)], the blocks of ``mesh`` converted, in their order: the blocks
    of one type become one (the types in their order of first appearance), and the element sets, the facet sets and
    the cell ids follow the cells."""
    starts = np.cumsum([0] + [conn.shape[0] for _, conn in blocks])
    groups: dict = {}
    for k, (cell_type, _) in enumerate(blocks):
        groups.setdefault(cell_type, []).append(k)
    cells = {cell_type: np.concatenate([blocks[k][1] for k in ks]) for cell_type, ks in groups.items()}
    order = np.concatenate([np.arange(starts[k], starts[k + 1]) for ks in groups.values() for k in ks])
    position = np.empty_like(order)                       # the new index of each cell
    position[order] = np.arange(order.size)
    return Mesh(nodes, cells, node_sets, {name: position[ids] for name, ids in mesh.element_sets.items()}, node_ids,
                None if mesh.cell_ids is None else mesh.cell_ids[order],
                facet_sets={name: np.stack([position[rows[:, 0]], rows[:, 1]], axis=1)
                            for name, rows in mesh.facet_sets.items()})


def _refuse_mixed_degrees(mesh: Mesh) -> None:
    """Refuse a mesh whose linear and quadratic cells share an edge (a face or an edge alone): the middle node of the
    quadratic cells is free there, and the displacement is not continuous. Skipped for a mesh of one degree; the
    edges are compared by their keys ``i n + j`` (`_edge_keys`). Called by ``Setup(mesh)``, the last of its checks
    of the mesh (its message prefixed by ``"Setup: "``). A corner of a linear cell at the middle node of a quadratic
    cell (a hanging node, no edge shared) is not detected."""
    linear = [cell_type for cell_type in mesh.cells if cell_type in _QUADRATIC]
    quadratic = [cell_type for cell_type in mesh.cells if cell_type in _LINEAR]
    if not linear or not quadratic:
        return
    n = mesh.n_nodes
    shared = np.intersect1d(
        np.concatenate([_edge_keys(mesh.cells[t], _EDGES[_QUADRATIC[t]][1], n).ravel() for t in linear]),
        np.concatenate([_edge_keys(mesh.cells[t], _EDGES[t][1], n).ravel() for t in quadratic]))
    if shared.size:
        ends = [int(shared[0] // n), int(shared[0] % n)]
        named = "" if mesh.node_ids is None else f" (ids {mesh.node_ids[ends[0]]} and {mesh.node_ids[ends[1]]})"
        raise ValueError(f"linear cells ({', '.join(linear)}) and quadratic cells ({', '.join(quadratic)}) share "
                         f"{shared.size} edge{'s' if shared.size > 1 else ''}, e.g. the edge of the nodes {ends[0]} "
                         f"and {ends[1]}{named}: the middle node of the quadratic cells is free there. Make every "
                         "cell quadratic: mesh = mesh.with_degree(2)")


#: The parent coordinates of the corners of the hypercube cells, whose faces are each normal to one parent direction.
_HYPERCUBES = {"hex8": hex20.NODES[:8], "hex20": hex20.NODES[:8], "quad4": quad8.NODES[:4], "quad8": quad8.NODES[:4]}


def _shared_directions(skin: Boundary, cell_type: str, cells: np.ndarray) -> np.ndarray:
    """The number of parent directions (xi, eta, zeta) in which each of ``cells`` (global indices, all of the hypercube
    type ``cell_type``: hex8, hex20, quad4 or quad8) shares a facet with another cell, on one side or the other
    [cells.size]: a facet of the skin ``skin`` (``mesh.boundary()``) is shared by none, the others are. A cell alone,
    or a row or a column one cell across, has fewer than its dimension minus one: under a reduced rule (the 2x2x2 of
    hex20, the 2x2 of quad8) such cells keep spurious zero-energy modes (`model.structure` warns of them)."""
    corners = _HYPERCUBES[cell_type]
    normal = [int(np.flatnonzero(np.ptp(corners[list(face)], axis=0) == 0)[0]) for face in FACES[cell_type]]
    row = np.full(int(max(cells.max(initial=-1), skin.cell.max(initial=-1))) + 1, -1)
    row[cells] = np.arange(cells.size)
    mine = row[skin.cell] >= 0 if skin.cell.size else np.zeros(0, dtype=bool)
    shared = np.ones((cells.size, len(normal)), dtype=bool)
    shared[row[skin.cell[mine]], skin.side[mine]] = False
    across = np.zeros((cells.size, corners.shape[1]), dtype=bool)
    for side, direction in enumerate(normal):
        across[:, direction] |= shared[:, side]
    return across.sum(axis=1)


def _labels(groups, n_cells: int) -> np.ndarray:
    """The labels of `Mesh.boundary`: one integer (or boolean) per cell."""
    labels = np.asarray(groups)
    if labels.shape != (n_cells,) or labels.dtype.kind not in "biu":
        raise ValueError(f"groups: one integer label per cell [{n_cells}] in the global cell order, got "
                         f"{labels.dtype} {list(labels.shape)}")
    return labels


def _as_indices(ids, what: str) -> np.ndarray:
    """Integer indices as int64; a boolean mask or non-integer values are refused (a mask would be read
    as the indices 0 and 1)."""
    ids = np.asarray(ids)
    if ids.dtype == bool:
        raise ValueError(f"{what}: a boolean mask was given; give indices (np.flatnonzero(mask))")
    if ids.size and ids.dtype.kind == "f" and not np.array_equal(ids, np.round(ids)):
        raise ValueError(f"{what}: indices must be integers")
    return ids.astype(np.int64)


def _where(predicate, points: np.ndarray, what: str) -> np.ndarray:
    """Indices of the ``points`` [n, 3] where ``predicate(x, y, z)`` is a true boolean array of shape [n]."""
    x, y, z = points.T
    mask = np.asarray(predicate(x, y, z))
    if mask.dtype != bool or mask.shape != x.shape:
        raise ValueError(f"the predicate must return a boolean array of shape [{x.size}] ({what}), got "
                         f"{mask.dtype} {mask.shape}; combine conditions with & and | (not 'and'/'or')")
    return np.flatnonzero(mask)


def _cell_blocks(cells: dict) -> tuple:
    """``(types, block, local)`` of the cells ``{type: connectivity}``: the types in their order, and for every
    cell of the global cell order the position of its type in ``types`` and its row in that block."""
    types = list(cells)
    sizes = [conn.shape[0] for conn in cells.values()]
    block = np.repeat(np.arange(len(types)), sizes)
    local = np.arange(block.size) - np.repeat(np.cumsum([0] + sizes[:-1]), sizes).astype(np.int64)
    return types, block, local


def _file_facets(cells: dict, cell_ids: np.ndarray, faces, what: str) -> np.ndarray:
    """The facets of file ids, rows (element id, face) -> (cell, side): a surface of a deck, a face zone of a tree;
    without the faces that are no face of a cell of the mesh (said at INFO level, ``what`` first)."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 2)
    known = np.isin(faces[:, 0], cell_ids)
    rows = np.zeros((0, 2), dtype=np.int64)
    if known.any():
        rows = np.stack([_indices(cell_ids, faces[known, 0], what), faces[known, 1]], axis=1)
    valid = _has_side(cells, rows)
    absent, wrong = int((~known).sum()), int((~valid).sum())
    if absent or wrong:
        reasons = [f"{count} {what}" for count, what in ((absent, "faces of elements absent from the mesh"),
                                                         (wrong, "sides that the element does not have")) if count]
        _log.info("%s: %s left out of the facet set: no face of a cell", what, ", ".join(reasons))
    return _facet_rows(cells, rows[valid], what)


def _has_side(cells: dict, rows: np.ndarray) -> np.ndarray:
    """Whether the cell of each row (cell, side) has this side [f]: a face of ``exchange.FACES[cell type]``, or the
    sides -1 and -2 of a surface cell (`_SHELL_SIDES`)."""
    types, block, _ = _cell_blocks(cells)
    of = block[rows[:, 0]]
    lowest = np.array([-2 if t in _SHELL_SIDES else 0 for t in types], dtype=np.int64)[of]
    return (rows[:, 1] >= lowest) & (rows[:, 1] < np.array([len(FACES.get(t, ())) for t in types], dtype=np.int64)[of])


def _facet_rows(cells: dict, rows, what: str) -> np.ndarray:
    """Validated rows ``(cell, side)`` [f, 2] of facets of the cells ``{type: connectivity}``: integers, the
    cell in the global cell order, the side a face of its type (`_has_side`); sorted and unique."""
    rows = _as_indices(rows, what)
    if rows.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError(f"{what}: rows (cell, side) of shape [n, 2] expected, got shape {list(rows.shape)}")
    types, block, _ = _cell_blocks(cells)
    cell = rows[:, 0]
    if cell.min() < 0 or cell.max() >= block.size:
        raise ValueError(f"{what}: cell indices outside [0, {block.size})")
    bad = np.flatnonzero(~_has_side(cells, rows))
    if bad.size:
        cell_type = types[block[cell[bad[0]]]]
        raise ValueError(f"{what}: {bad.size} rows name a side that the cell does not have, e.g. (cell, side) "
                         f"{rows[bad[0]].tolist()} of a {cell_type} cell, which has {len(FACES.get(cell_type, ()))} "
                         "faces (exchange.FACES)" + (", and the sides -1 and -2 of a shell" if cell_type in _SHELL_SIDES
                                                     else ""))
    return np.unique(rows, axis=0)


def _facet_blocks(cells: dict, rows: np.ndarray) -> list:
    """The facets ``rows`` (cell, side) [f, 2], checked by `_facet_rows`, by facet type: ``[(facet type, nodes [f_t,
    n], index [f_t])]``, the types in their order of first appearance in ``rows``, the facets of each in the order of
    ``rows`` (``index``: their rows); the nodes of a facet are its corners, then its mid-side nodes
    (`_LOCAL_FACETS`), in the order of `Boundary.facets`; the sides -1 and -2 of a surface cell are the cell itself,
    of its own type (`_SHELL_SIDES`)."""
    if rows.shape[0] == 0:
        return []
    types, block, local = _cell_blocks(cells)
    conns = list(cells.values())
    kinds = np.stack([block[rows[:, 0]], rows[:, 1]], axis=1)
    groups: dict = {}
    for b, side in np.unique(kinds, axis=0):
        facet_type, nodes = _LOCAL_FACETS[types[b]][side] if side >= 0 else \
            (types[b], _SHELL_SIDES[types[b]][-side - 1])
        chosen = np.flatnonzero((kinds[:, 0] == b) & (kinds[:, 1] == side))
        groups.setdefault(facet_type, []).append((chosen, conns[b][local[rows[chosen, 0]]][:, list(nodes)]))
    out = []
    for facet_type, pieces in sorted(groups.items(), key=lambda item: min(c[0] for c, _ in item[1])):
        index = np.concatenate([c for c, _ in pieces])
        order = np.argsort(index, kind="stable")
        out.append((facet_type, np.concatenate([n for _, n in pieces])[order], index[order]))
    return out


def _facet_keys(cells: dict, rows: np.ndarray) -> np.ndarray:
    """The sorted corners of the facets ``rows`` (cell, side) [f, 2], padded with -1 [f, 4]: equal for two facets at the
    same place (the face of a solid and a shell laid on it)."""
    key = np.full((rows.shape[0], _KEY_WIDTH), -1, dtype=np.int64)
    for facet_type, nodes, index in _facet_blocks(cells, rows):
        k = _CORNERS[facet_type]
        key[index, :k] = np.sort(nodes[:, :k], axis=1)
    return key


def _facet_nodes(cells: dict, rows: np.ndarray) -> np.ndarray:
    """The nodes of the facets ``rows`` (cell, side) [f, 2], checked by `_facet_rows`: the corners and the mid-side
    nodes of each face (`_LOCAL_FACETS`), sorted and unique."""
    return np.unique(np.concatenate([np.zeros(0, np.int64)] + [nodes.ravel() for _, nodes, _ in
                                                                _facet_blocks(cells, rows)]))


def _index_sets(sets: dict, n: int, kind: str) -> dict:
    """Validated copies of named index groups: sorted, unique, inside [0, n)."""
    out = {}
    for name, ids in sets.items():
        ids = np.unique(_as_indices(ids, f"{kind} set {name!r}"))
        if ids.size and (ids.min() < 0 or ids.max() >= n):
            raise ValueError(f"{kind} set {name!r} refers to {kind} indices outside [0, {n})")
        out[name] = ids
    return out


def _file_ids(ids, n: int, name: str, count: str):
    """Validated copy of the file ids of nodes or cells (None stays None)."""
    if ids is None:
        return None
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    if ids.shape != (n,):
        raise ValueError(f"{name} must have shape [{count}] = [{n}], got {ids.shape}")
    if np.unique(ids).size != n:
        raise ValueError(f"{name} contains duplicates")
    return ids


def _indices(file_ids: np.ndarray, ids, what: str) -> np.ndarray:
    """Positions in ``file_ids`` of the file ids ``ids`` (any shape); unknown ids raise."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return ids.copy()
    order = np.argsort(file_ids, kind="stable")
    sorted_ids = file_ids[order]
    position = np.searchsorted(sorted_ids, ids).clip(0, max(file_ids.size - 1, 0))
    found = sorted_ids[position] == ids if file_ids.size else np.zeros(ids.shape, dtype=bool)
    if not found.all():
        missing = np.unique(ids[~found])
        raise ValueError(f"{what} refer to ids absent from the file, e.g. {missing[:5].tolist()}")
    return order[position]
