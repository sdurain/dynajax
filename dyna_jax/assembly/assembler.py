"""Scatter of element matrices into a fixed sparse pattern, built from node pairs.

The pattern is built as in TensorMesh (`build_edges`): the unique (row node, col node) pairs touched
by any cell, each pair carrying a d x d block of dofs (d = `DofMap.dofs_per_node`, 3 for solids, 2 for
planar cells). Deduplication works on node pairs (64 per hex8), not on dof pairs (576 per hex8). The
dof-level CSC structure then follows by a closed formula, with no sort: column node j with neighbours
i_0 < i_1 < ... (its row nodes) gives, for its component b, the rows (d i_0 + 0, ..., d i_0 + d - 1,
d i_1 + 0, ...), so the entry (pair p, b, a) sits at

    position = d^2 ptr[j] + d deg[j] b + d (p - ptr[j]) + a        (ptr, deg: CSC of the node pairs)

Fixed dofs (Dirichlet elimination) are then dropped from the structure and from the scatter.
An assembly is a gather and a ``segment_sum``: no sorting, no format conversion, no loop over cells.

**With linear relations** (`DofMap._relations`, ``Setup.constraint``) the assembled matrix is T^T K T on the free
dofs: each term (a, b) of an element matrix goes to the couples (i, j) of the free dofs that a and b reach through T
(a free dof itself, a slave its masters, a fixed dof none), times the weight T_ai T_bj; the pattern is that of these
couples, and ``weights`` (constants of the host) multiply the gathered terms before the ``segment_sum``. Without
relation ``weights`` is None and the assembly is the one above, bit for bit.

**With rotations** (``DofMap.dofs_per_node`` 6, task T04.3) the node pairs carry 6 x 6 blocks, and a block of cells
gives its matrices on the components that it carries (``components`` of `Assembler.build`: the three translations of
a solid, all six of a spring): the dof-level entries that no block touches (the rotation of a shell node against the
translation of a solid one) are dropped from the pattern with the absent dofs, so that K has the non-zeros of the
elements alone. Without ``components`` the assembly is the one above, bit for bit.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

from dyna_jax.assembly.dofs import DofMap
from dyna_jax.linalg.sparse import _CSCStructure, SparseMatrix, SparsePattern
from collections.abc import Sequence

def _node_pairs(blocks: list[np.ndarray], n_nodes: int):
    """Unique (col node, row node) pairs of all cells, sorted by column then row, and the pair of each term.

    Returns
    -------
    pair_col, pair_row : [n_pairs]
    pair_of_term : list of int arrays [n_cells, n, n], the pair of term (e, a, b) of each block
        (row node conn[e, a], column node conn[e, b])
    """
    keys = [(conn[:, None, :] * n_nodes + conn[:, :, None]).ravel() for conn in blocks]   # col * N + row
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    sizes = np.cumsum([0] + [k.size for k in keys])
    pair_of_term = [inverse[s:e].reshape(conn.shape[0], conn.shape[1], conn.shape[1])
                    for s, e, conn in zip(sizes[:-1], sizes[1:], blocks)]
    return unique // n_nodes, unique % n_nodes, pair_of_term


@register_pytree_node_class
class Assembler:
    """Maps the element matrices of several blocks to the values [nnz] of one sparsity pattern on the free dofs.

    Build it by `Assembler.build`. The attributes are pytree leaves, so that jitted functions receive them as arguments.

    Attributes
    ----------
    pattern : SparsePattern
        The pattern of the free dofs.
    gather : int array [m]
        The positions of the kept terms in the concatenation of the flattened element matrices of all blocks (the terms
        that touch a fixed dof are dropped).
    slots : int array [m]
        The position of each kept term in the values of the pattern.
    weights : float array [m] or None
        The weight T_ai T_bj of each kept term with linear relations. None without (each term taken as it is).
    """

    def __init__(self, pattern: SparsePattern, gather, slots, weights=None):
        self.pattern = pattern
        self.gather = gather
        self.slots = slots
        self.weights = weights

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the pattern, the gather map, the slots and the weights are the children.

        """
        return (self.pattern, self.gather, self.slots, self.weights), None

    @classmethod
    def tree_unflatten(cls, _: None, children: tuple) -> Assembler:
        """Rebuild the assembler from its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        _ : None
            The static data: none here.
        children : tuple
            As `tree_flatten` gave them.
        """
        return cls(*children)

    @classmethod
    def build(cls, blocks: list[np.ndarray], dofmap: DofMap, components: Sequence | None = None) -> "Assembler":
        """Build the sparse pattern and the scatter map of the cells ``blocks``, numbered by ``dofmap``.

        Parameters
        ----------
        blocks : list of array
            Node connectivities, one array per cell type.
        dofmap : DofMap
            The numbering of the dofs.
        components : sequence of tuple, optional
            Per block, the components that its element matrices carry, node-major. A tuple of tuples gives groups
            coupled within themselves only, for a spring. Default: all ``dofs_per_node``.

        Returns
        -------
        Assembler
            Its pattern is that of the free dofs; `assemble` fills it.
        """
        pair_col, pair_row, pair_of_term = _node_pairs(blocks, dofmap.n_nodes)
        ptr = np.searchsorted(pair_col, np.arange(dofmap.n_nodes + 1))
        deg = np.diff(ptr)
        d = dofmap.dofs_per_node

        groups = None if components is None else [_groups(c) for c in components]
        carried = None if groups is None else [tuple(i for g in group for i in g) for group in groups]
        if carried is not None and all(c == tuple(range(d)) and len(g) == 1 for c, g in zip(carried, groups)):
            carried = groups = None
        layout = None

        # dof-level entries, all dofs (fixed included), in CSC order by construction
        if carried is None:
            p = np.arange(pair_col.size)
            b, a = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")             # [d, d]: column comp, row comp
            j = pair_col[:, None, None]
            position = d * d * ptr[j] + d * deg[j] * b + d * (p[:, None, None] - ptr[j]) + a
            entry_row = np.empty(d * d * p.size, dtype=np.int64)
            entry_col = np.empty(d * d * p.size, dtype=np.int64)
            entry_row[position.ravel()] = (d * pair_row[:, None, None] + a).ravel()
            entry_col[position.ravel()] = (d * j + b).ravel()
        else:                  # nodes of two widths: the translations, and with the rotations the nodes that turn
            turning = np.zeros(dofmap.n_nodes, dtype=bool)
            for conn, comps in zip(blocks, carried):
                if max(comps) >= dofmap.dimension:
                    turning[conn.ravel()] = True
            width = np.where(turning, d, dofmap.dimension)
            layout, entry_row, entry_col = _mixed_entries(pair_col, pair_row, ptr, width, d)

        if dofmap._relations is not None:
            return cls._related(blocks, dofmap, pair_of_term, ptr, deg, entry_row, entry_col, carried, layout)

        # Dirichlet elimination: keep the entries whose row and column dofs are both free
        row_free, col_free = dofmap.index[entry_row], dofmap.index[entry_col]
        kept = (row_free >= 0) & (col_free >= 0)
        if carried is not None:                                   # and touched by a block (by its groups of components)
            touched = np.zeros(kept.size, dtype=bool)
            for terms, group in zip(pair_of_term, groups):
                pairs = np.unique(terms)                          # the node pairs of the block, once each
                base = layout[0][pair_col[pairs]] + layout[2][pairs]
                stride = layout[1][pair_col[pairs]]
                for g in group:                                   # the groups of components that it couples
                    g = np.asarray(g)
                    touched[(base[:, None, None] + stride[:, None, None] * g[None, :, None]
                             + g[None, None, :]).ravel()] = True
            kept &= touched
        slot_of_position = np.where(kept, np.cumsum(kept) - 1, -1)
        indices, columns = row_free[kept], col_free[kept]
        indptr = np.searchsorted(columns, np.arange(dofmap.n_free + 1))
        if np.any(np.diff(indptr) == 0):
            empty = dofmap.free[np.flatnonzero(np.diff(indptr) == 0)]
            name = ("x", "y", "z", "rx", "ry", "rz")[int(empty[0] % d)]
            raise ValueError(f"the pattern has an empty column: {empty.size} free dofs are connected to no cell, "
                             f"e.g. node {int(empty[0] // d)} component {name}")
        pattern = SparsePattern._on_host(indices, columns, _CSCStructure(dofmap.n_free, indptr, indices))

        # scatter of each element-matrix term (e, d a_n + a, d b_n + b) to its slot
        positions = (pos.ravel() for pos in _positions(blocks, pair_of_term, ptr, deg, d, carried, layout))
        slots = np.concatenate([slot_of_position[pos] for pos in positions])
        index_type = np.int32 if slots.size < 2**31 else np.int64
        gather = np.flatnonzero(slots >= 0).astype(index_type)
        return cls(pattern, jnp.asarray(gather), jnp.asarray(slots[gather].astype(index_type)))

    @classmethod
    def _related(cls, blocks, dofmap: DofMap, pair_of_term, ptr, deg, entry_row, entry_col,
                 carried=None, layout=None) -> "Assembler":
        """`build` with linear relations: the pattern of T^T K T and the scatter of each term to the couples of free
        dofs that its row and column dofs reach (see the module). The dof-level entries (one per position of the
        pattern of every dof) are expanded once, then each term takes the expansion of its entry."""
        T = dofmap._transform()                                     # [n_dofs, n_free] CSR: the reach of each dof
        reach = np.diff(T.indptr)
        n_row, n_col = reach[entry_row], reach[entry_col]
        count = n_row * n_col                                       # the couples of each entry (0 on a fixed dof)
        start = np.concatenate([[0], np.cumsum(count)])
        entry = np.repeat(np.arange(entry_row.size), count)
        k = np.arange(start[-1]) - start[entry]
        cols_of = n_col[entry]
        at_row = T.indptr[entry_row[entry]] + k // cols_of
        at_col = T.indptr[entry_col[entry]] + k % cols_of
        rows, columns = T.indices[at_row], T.indices[at_col]
        weight = T.data[at_row] * T.data[at_col]
        n = dofmap.n_free
        keys, slot = np.unique(columns.astype(np.int64) * n + rows, return_inverse=True)
        indices, columns = keys % n, keys // n
        indptr = np.searchsorted(columns, np.arange(n + 1))
        if np.any(np.diff(indptr) == 0):
            empty = dofmap.free[np.flatnonzero(np.diff(indptr) == 0)]
            d = dofmap.dofs_per_node
            raise ValueError(f"the pattern has an empty column: {empty.size} free dofs are connected to no cell, "
                             f"directly or through the relations, e.g. node {int(empty[0] // d)} component "
                             f"{('x', 'y', 'z', 'rx', 'ry', 'rz')[int(empty[0] % d)]}")
        pattern = SparsePattern._on_host(indices, columns, _CSCStructure(n, indptr, indices))
        positions = np.concatenate([pos.ravel() for pos in _positions(blocks, pair_of_term, ptr, deg,
                                                                      dofmap.dofs_per_node, carried, layout)])
        per_term = count[positions]
        index_type = np.int32 if max(positions.size, per_term.sum()) < 2**31 else np.int64
        gather = np.repeat(np.arange(positions.size), per_term)
        expansion = start[positions][gather] + (np.arange(gather.size) - np.repeat(np.cumsum(per_term) - per_term,
                                                                                    per_term))
        return cls(pattern, jnp.asarray(gather.astype(index_type)), jnp.asarray(slot[expansion].astype(index_type)),
                   jnp.asarray(weight[expansion]))

    def assemble(self, element_matrices: list) -> SparseMatrix:
        """Sum the element matrices of every block into a `SparseMatrix` (``T^T (sum) T`` with linear relations).

        Parameters
        ----------
        element_matrices : list of array
            One [n_cells, d, d] array per block, in block order.

        Returns
        -------
        SparseMatrix
            [n_free, n_free], differentiable in the element matrices.
        """
        terms = jnp.concatenate([m.reshape(-1) for m in element_matrices])[self.gather]
        if self.weights is not None:
            terms = terms * self.weights
        values = jax.ops.segment_sum(terms, self.slots, num_segments=self.pattern.nnz, indices_are_sorted=False)
        return SparseMatrix(values, self.pattern)


def _groups(components) -> tuple:
    """The groups of components of a block (`Assembler.build`): a tuple of ints is one group, a tuple of tuples the
    groups that its element matrices couple within themselves only (the translations of a spring or a point mass, and
    each of its rotations: the rotational stiffnesses and inertias are diagonal in the global axes)."""
    components = tuple(components)
    if components and isinstance(components[0], (tuple, list)):
        return tuple(tuple(int(i) for i in g) for g in components)
    return (tuple(int(i) for i in components),)


def _mixed_entries(pair_col, pair_row, ptr, width, d: int):
    """The dof-level entries of the node pairs of a model whose nodes have two widths (``width`` [n_nodes], the
    translations or all ``d`` dofs of a node that turns): the pair (row node i, column node j) holds width_i x width_j
    entries, the column dof (j, b) of a column node the rows of its pairs one after the other, so that the position
    of the entry (pair p, b, a) is closed: D[j] + R[j] b + O[p] + a, with R[j] the rows of the column node j (the sum
    of the widths of its row nodes), D[j] the entries before its column dofs and O[p] the rows of the pairs of its
    column before p. Returns ``((D, R, O), entry_row, entry_col)``, the global dofs (d node + component) of every
    entry, in that order (the CSC order by construction, no sort)."""
    n = width.size
    wr, wc = width[pair_row], width[pair_col]
    R = np.bincount(pair_col, weights=wr, minlength=n).astype(np.int64)
    D = np.concatenate([[0], np.cumsum(width * R)])[:-1]
    before = np.cumsum(wr) - wr
    O = before - before[np.minimum(ptr[pair_col], pair_col.size - 1)]
    count = wr * wc
    start = np.cumsum(count) - count
    pair = np.repeat(np.arange(pair_col.size), count)
    k = np.arange(pair.size) - start[pair]
    b = k // wr[pair]
    a = k - b * wr[pair]
    position = D[pair_col[pair]] + R[pair_col[pair]] * b + O[pair] + a
    entry_row = np.empty(pair.size, dtype=np.int64)
    entry_col = np.empty(pair.size, dtype=np.int64)
    entry_row[position] = d * pair_row[pair] + a
    entry_col[position] = d * pair_col[pair] + b
    return (D, R, O), entry_row, entry_col


def _positions(blocks, pair_of_term, ptr, deg, d: int, carried=None, layout=None):
    """Per block, the position [n_cells, (k n)^2] of each element-matrix term (e, k a_n + a, k b_n + b) among the
    dof-level entries of the pattern of every dof (the closed formula of the module), one block at a time (a
    generator: the memory of one block). ``carried``: the components of each block (k of them, node-major), None:
    the d of the dofs of a node. ``layout`` (D, R, O) of nodes of two widths (`_mixed_entries`), None: d for all."""
    for k, (conn, pairs) in enumerate(zip(blocks, pair_of_term)):
        n = conn.shape[1]
        comps = np.arange(d) if carried is None else np.asarray(carried[k], dtype=np.int64)
        m = comps.size
        col_node = np.broadcast_to(conn[:, None, :], pairs.shape)                 # column node of (e, a, b)
        if layout is None:
            base = (d * d - d) * ptr[col_node] + d * pairs                          # d^2 ptr + d (p - ptr)
            stride = d * deg[col_node]
        else:
            base = layout[0][col_node] + layout[2][pairs]
            stride = layout[1][col_node]
        # [n_cells, n (row node), m (row comp), n (col node), m (col comp)]: broadcasting only
        pos = (base[:, :, None, :, None] + stride[:, :, None, :, None] * comps[None, None, None, None, :]
               + comps[None, None, :, None, None])
        yield pos.reshape(conn.shape[0], (m * n) ** 2)
