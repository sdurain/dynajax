"""Algebraic multigrid by smoothed aggregation (private): the preconditioner ``"multigrid"`` of the conjugate gradients
of `analysis.static_analysis` and of the implicit steps of `analysis.transient_analysis` (decision
``docs/decisions/2026-11-28-multigrid-preconditioner.md``).

    levels = hierarchy(K.pattern.csc, inputs, key=dofmap, platform="gpu")   # host, once per pattern (cached)
    values = built(levels, K, message)          # a host callback: P_l, A_l+1, rho_l; the coarsest Cholesky in JAX
    z = cycle(levels, values, K, r)             # V r, JAX, on the device of r (also under jit, vmap, grad)

The module is generic: it takes a symmetric positive definite matrix on a fixed pattern (`linalg.SparseMatrix`), the
node of each of its unknowns and its near-null space (`rigid_modes`: the rigid modes of the free dofs); it knows no
model. T01.4 (LOBPCG) can take it as the preconditioner of K. The near-null space of the analyses is
`near_null_space`: the rigid modes, and in axisymmetry the radial translation besides.

**The method** (P. Vanek, J. Mandel, M. Brezina, "Algebraic multigrid by smoothed aggregation for second and fourth
order elliptic problems", Computing 56 (1996) 179-196; the cycle of W. Briggs, V. Henson, S. McCormick, "A Multigrid
Tutorial", SIAM 2000; the smoother of M. Adams, M. Brezina, J. Hu, R. Tuminaro, "Parallel multigrid smoothing:
polynomial versus Gauss-Seidel", J. Comput. Phys. 188 (2003) 593-610). Each level l has a matrix A_l (A_0 the matrix
itself) on n_l unknowns, each unknown on a node of the level (level 0: the nodes of the mesh; level l + 1: the
aggregates of level l). From level l to l + 1:

1. the graph of the nodes: two nodes are neighbours when A_l has a term between one of their unknowns (level 0), or
   when one of their nodes are neighbours (the aggregates, the next levels); no filter of the strength of the
   connections (it would depend on the values, and the shapes must not);
2. the aggregation in three phases, in the order of the nodes (deterministic): (1) each node whose neighbours are all
   free becomes an aggregate with them; (2) each node left joins the aggregate of the first phase to which most of its
   neighbours belong (the first such aggregate on a tie); (3) the nodes still left form aggregates with their
   neighbours still left;
3. the tentative prolongator T_l: per aggregate a, the rows B_a of the near-null space B_l of its unknowns, B_a = U S
   V^T (a thin SVD) kept to the singular values above `RANK` times the largest (Q_a = U, R_a = S V^T); T_l holds the
   blocks Q_a (T^T T = I, T R = B), and B_l+1 stacks the R_a (each aggregate a node of the next level, its unknowns
   the columns of its Q_a; an aggregate of rank 0 gives none);
4. the prolongator P_l = (I - omega_l D_l^-1 A_l) T_l, omega_l = 4 / (3 rho_l), rho_l = `MARGIN` times the largest
   eigenvalue of D_l^-1 A_l (D_l its diagonal; ARPACK's Lanczos on D^-1/2 A D^-1/2, at 1e-3, from a fixed start), and
   A_l+1 = P_l^T A_l P_l (Galerkin), made exactly symmetric;
5. until n_l+1 <= `COARSEST`, `MAX_LEVELS` levels, or a coarsening ratio n_l / n_l+1 below `RATIO` (that level is
   then not added).

The patterns of T_l, P_l (that of |A_l| |T_l|) and A_l+1 (P^T |A| P) come from the pattern of A_0 and the mesh alone,
never from the values: they are built once per pattern on the host (`hierarchy`, cached on the CSC structure), and
the shapes are static under ``jit``. The values (rho_l, P_l, A_l+1) are made by SciPy in a host callback
(``jax.pure_callback``, ``vmap_method="expand_dims"``: one call for the cases of a ``jax.vmap``), each product read
on its fixed pattern; the coarsest matrix A_L is made dense and factorized by Cholesky in JAX, on the device
(`built`). A coarsest matrix that is not positive definite (a structure left free by its supports: its rigid
modes are in the coarse space exactly) raises at run time with the ``message`` of the caller.

**The V-cycle** (`cycle`), symmetric so that the conjugate gradient stays valid: at level l for a right-hand side b,
x1 = S_l b, x2 = x1 + P_l V_l+1(P_l^T (b - A_l x1)), V_l(b) = x2 + S_l (b - A_l x2), and V_L the Cholesky solve; S_l
the Chebyshev smoother of degree `CHEBYSHEV_DEGREE` on D_l^-1 A_l from a zero start, over [rho_l /
`CHEBYSHEV_RATIO`, rho_l]: S_l = p(D^-1 A) D^-1 is symmetric, and positive (its residual polynomial in (-1, 1) on
the spectrum, rho_l above the largest eigenvalue). One cycle costs 2 (CHEBYSHEV_DEGREE - 1) + 2 products by A_l, one
by P_l and one by P_l^T at each level but the last, and two triangular solves of the coarsest. The products are
``segment_sum``; A_0 is the matrix itself (its own product, no copy).

**Limits**: no filter of strength, so materials of very different stiffnesses (E in a ratio 1e3) or bodies joined
only by contact springs coarsen as if they were one (the convergence degrades: measured in the decision); the
coordinates of the near-null space are those of the build (a structure moved by ``with_nodes`` keeps the hierarchy
of the build, still a valid preconditioner); the hierarchy of each case of a ``jax.vmap`` over values that change A
is built in one host call, one after the other.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from dyna_jax.linalg import _devices
from dyna_jax.linalg.sparse import _CSCStructure, SparseMatrix, SparsePattern

#: A level of at most this many unknowns is the coarsest, factorized densely (a level is added beyond it).
COARSEST = 2000
#: At most this many levels, the matrix itself included.
MAX_LEVELS = 10
#: A coarsest level of more than this many unknowns is refused (`hierarchy`): the coarsening stopped above `COARSEST`
#: (a ratio below `RATIO`, or `MAX_LEVELS`), and its dense matrix and Cholesky factor (288 MB each at 6000) would not
#: fit.
COARSEST_MAX = 6000
#: The degree of the Chebyshev smoother (each smoothing costs CHEBYSHEV_DEGREE - 1 products by A_l).
CHEBYSHEV_DEGREE = 2
#: The Chebyshev smoother acts on [rho / CHEBYSHEV_RATIO, rho] of the spectrum of D^-1 A (Adams et al. 2003).
CHEBYSHEV_RATIO = 30.0
#: rho_l is this times the estimate of the largest eigenvalue of D^-1 A (an estimate below it makes the smoother
#: indefinite, and the conjugate gradient breaks down).
MARGIN = 1.1
#: A level that divides the unknowns by less than this is not added (the previous one is the coarsest).
RATIO = 1.5
#: The columns of the tentative prolongator of an aggregate: the singular values of its near-null space above this
#: times the largest.
RANK = 1e-10
#: The coarsest matrix is taken as not positive definite when a pivot of its Cholesky factor (L_ii^2) is below this
#: times its largest diagonal entry, or not finite.
SINGULAR = 1e-14
#: The levels of at most this many unknowns take their largest eigenvalue densely (ARPACK above).
_DENSE_EIGEN = 300
#: The sparse products of the host (SciPy, which releases the GIL) are split in this many blocks of rows, computed in
#: as many threads, beyond `_THREADED` rows: measured at 69 360 dofs, K P in 0.39 s on one thread, 0.17 s on 4 and
#: 0.11 s on 8, the same values to the bit (each row is computed alone).
THREADS = 8
_THREADED = 20000
#: The host callbacks that built values of a hierarchy (one per call, whatever the cases of a ``jax.vmap``): the
#: tests count the constructions with it.
_BUILDS = [0]


# ------------------------------------------------------------------------------------------- the near-null space
def rigid_modes(points: np.ndarray, node: np.ndarray, component: np.ndarray, *, axisymmetric: bool = False):
    """The rigid modes [n, k] of the unknowns (``node`` [n] and ``component`` [n] of each, the nodes' ``points``
    [n_nodes, d], d the dimension of the unknowns: 3 for solids, 2 for planar cells), about the centre of their
    nodes: in 3D (k = 6) the three translations and the three rotations e_k x (x - x0); in plane (k = 3) the two
    translations and the rotation (-y, x); in axisymmetry (``axisymmetric``, (r, z), k = 1) the translation along z.
    Host, NumPy."""
    points = np.asarray(points, dtype=np.float64)
    node, component = np.asarray(node), np.asarray(component)
    d = points.shape[1]
    if axisymmetric:
        return (component == 1).astype(np.float64)[:, None]
    x = points[node] - points[np.unique(node)].mean(axis=0)
    translations = [(component == k).astype(np.float64) for k in range(d)]
    if d == 2:
        rotation = np.where(component == 0, -x[:, 1], x[:, 0])
        return np.stack(translations + [rotation], axis=1)
    # e_k x (x - x0): about x (0, -z, y), about y (z, 0, -x), about z (-y, x, 0)
    rotations = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        rotations.append(np.where(component == i, -x[:, j], 0.0) + np.where(component == j, x[:, i], 0.0))
    return np.stack(translations + rotations, axis=1)


def near_null_space(points: np.ndarray, node: np.ndarray, component: np.ndarray, *, axisymmetric: bool = False):
    """The near-null space [n, k] of the hierarchy: the `rigid_modes`, and in axisymmetry the radial translation u_r =
    1 besides the translation along z (k = 2): its energy is that of the hoop strain u_r / r alone, low against the
    stiffness of a cell where r is large against its size (measured on a cylinder in quad8, r from 0.2 to 0.5: 45 and
    47 iterations of the conjugate gradient on 2581 and 22 141 free dofs, against 123 and 345 with the translation
    along z alone). Host, NumPy."""
    modes = rigid_modes(points, node, component, axisymmetric=axisymmetric)
    if not axisymmetric:
        return modes
    return np.concatenate([modes, (np.asarray(component) == 0).astype(np.float64)[:, None]], axis=1)


# ------------------------------------------------------------------------------------------------- the patterns
class _Pattern(NamedTuple):
    """A fixed pattern (host): ``shape``, its CSC ``indptr`` and ``indices`` (sorted), and its ``keys`` (column times
    the rows plus row, int64, increasing): where a product with these entries or fewer is read (`_onto`)."""

    shape: tuple
    indptr: np.ndarray
    indices: np.ndarray
    keys: np.ndarray

    @property
    def nnz(self) -> int:
        return int(self.indices.size)

    def columns(self) -> np.ndarray:
        return np.repeat(np.arange(self.shape[1]), np.diff(self.indptr))


def _pattern(matrix: sp.spmatrix) -> _Pattern:
    m = sp.csc_matrix(matrix)
    m.sum_duplicates()
    m.sort_indices()
    indptr, indices = m.indptr.astype(np.int64), m.indices.astype(np.int64)
    keys = np.repeat(np.arange(m.shape[1], dtype=np.int64), np.diff(indptr)) * m.shape[0] + indices
    return _Pattern(m.shape, indptr, indices, keys)


def _product(a: sp.spmatrix, b: sp.spmatrix) -> sp.csr_matrix:
    """``a @ b`` (CSR) by SciPy, its rows in `THREADS` blocks computed in threads when ``a`` has more than
    `_THREADED` rows."""
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    n = a.shape[0]
    if THREADS <= 1 or n <= _THREADED:
        return a @ b
    cuts = np.linspace(0, n, THREADS + 1).astype(np.int64)
    with ThreadPoolExecutor(THREADS) as pool:
        blocks = list(pool.map(lambda ends: a[ends[0]:ends[1]] @ b, zip(cuts[:-1], cuts[1:])))
    return sp.vstack(blocks, format="csr")


def _ones(p: _Pattern) -> sp.csc_matrix:
    return sp.csc_matrix((np.ones(p.nnz), p.indices, p.indptr), shape=p.shape)


def _onto(product: sp.spmatrix, p: _Pattern) -> np.ndarray:
    """The values [nnz] of ``product`` on the pattern ``p`` (which holds its entries: SciPy drops the zeros and the
    cancellations of a product, the pattern never), zero where it has none."""
    m = sp.csc_matrix(product)
    m.sum_duplicates()
    m.sort_indices()
    if m.nnz == p.nnz and np.array_equal(m.indptr, p.indptr) and np.array_equal(m.indices, p.indices):
        return np.asarray(m.data, dtype=np.float64)
    keys = np.repeat(np.arange(m.shape[1], dtype=np.int64), np.diff(m.indptr)) * m.shape[0] + m.indices
    where = np.searchsorted(p.keys, keys)
    if np.any(where >= p.nnz) or not np.array_equal(p.keys[np.minimum(where, p.nnz - 1)], keys):
        raise AssertionError("a product of the multigrid has an entry outside its pattern")
    out = np.zeros(p.nnz)
    out[where] = m.data
    return out


def _transposed(p: _Pattern) -> np.ndarray:
    """For each entry (i, j) of the square symmetric pattern ``p``, the position of (j, i)."""
    rows, cols = p.indices, p.columns()
    return np.searchsorted(p.keys, rows * p.shape[0] + cols)


def _graph(rows: np.ndarray, cols: np.ndarray, n: int) -> sp.csr_matrix:
    """The adjacency of ``n`` nodes from the pairs (rows, cols), symmetric, without the diagonal (host)."""
    keep = rows != cols
    g = sp.csr_matrix((np.ones(int(keep.sum())), (rows[keep], cols[keep])), shape=(n, n))
    g = ((g + g.T) > 0).astype(np.float64).tocsr()
    g.sort_indices()
    return g


def _aggregated(graph: sp.csr_matrix) -> np.ndarray:
    """The aggregate [n] of each node of ``graph`` (Vanek's three phases, in the order of the nodes; see the
    module)."""
    n = graph.shape[0]
    indptr, indices = graph.indptr, graph.indices
    aggregate = np.full(n, -1, dtype=np.int64)
    count = 0
    for i in range(n):                                                   # (1) a node and all its neighbours free
        if aggregate[i] >= 0:
            continue
        neighbours = indices[indptr[i]:indptr[i + 1]]
        if np.all(aggregate[neighbours] < 0):
            aggregate[i] = count
            aggregate[neighbours] = count
            count += 1
    first = aggregate.copy()
    left = np.flatnonzero(first < 0)
    if left.size:                                                        # (2) to the most connected first aggregate
        rows = graph[left]
        owner = np.repeat(left, np.diff(rows.indptr))
        target = first[rows.indices]
        keep = target >= 0
        owner, target = owner[keep], target[keep]
        if owner.size:
            pairs, counts = np.unique(owner * count + target, return_counts=True)
            who, which = pairs // count, pairs % count
            order = np.lexsort((which, -counts, who))                    # the most connected, then the first
            who, which = who[order], which[order]
            head = np.concatenate([[True], who[1:] != who[:-1]])
            aggregate[who[head]] = which[head]
    for i in np.flatnonzero(aggregate < 0):                              # (3) the rest with their free neighbours
        if aggregate[i] >= 0:
            continue
        neighbours = indices[indptr[i]:indptr[i + 1]]
        neighbours = neighbours[aggregate[neighbours] < 0]
        aggregate[i] = count
        aggregate[neighbours] = count
        count += 1
    return aggregate


def _tentative(node: np.ndarray, aggregate: np.ndarray, B: np.ndarray) -> tuple:
    """The tentative prolongator of the unknowns (``node`` [n], their node's ``aggregate``) and their near-null space
    ``B`` [n, k]: ``(T [n, n_c] CSR, B_c [n_c, k], node_c [n_c])``, node_c the aggregate of each coarse unknown
    renumbered over the aggregates of rank >= 1 (see the module, step 3)."""
    n, k = B.shape
    of = aggregate[node]
    order = np.argsort(of, kind="stable")
    n_agg = int(aggregate.max()) + 1
    sizes = np.bincount(of, minlength=n_agg)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rank = np.zeros(n_agg, dtype=np.int64)
    Q_rows, Q_aggs, Q_cols, Q_vals = [], [], [], []
    R_blocks = {}
    for m in np.unique(sizes[sizes > 0]):                               # the aggregates of m unknowns, together
        group = np.flatnonzero(sizes == m)
        rows = order[starts[group][:, None] + np.arange(m)]              # [g, m] the unknowns of each
        U, s, Vt = np.linalg.svd(B[rows], full_matrices=False)          # [g, m, r], [g, r], [g, r, k]
        kept = s > RANK * s[:, :1]
        kept &= s[:, :1] > 0
        rank[group] = kept.sum(axis=1)
        g_idx, row_idx, col_idx = np.nonzero(np.broadcast_to(kept[:, None, :], U.shape))
        Q_rows.append(rows[g_idx, row_idx])
        Q_aggs.append(group[g_idx])
        Q_cols.append(col_idx)
        Q_vals.append(U[g_idx, row_idx, col_idx])
        for a, mask, si, vt in zip(group, kept, s, Vt):
            R_blocks[int(a)] = (si[mask][:, None] * vt[mask])
    offset = np.concatenate([[0], np.cumsum(rank)[:-1]])
    n_c = int(rank.sum())
    rows = np.concatenate(Q_rows)
    cols = offset[np.concatenate(Q_aggs)] + np.concatenate(Q_cols)
    T = sp.csr_matrix((np.concatenate(Q_vals), (rows, cols)), shape=(n, n_c))
    T.sort_indices()
    held = np.flatnonzero(rank > 0)
    B_c = np.concatenate([R_blocks[int(a)] for a in held], axis=0) if n_c else np.zeros((0, k))
    renumber = np.full(n_agg, -1, dtype=np.int64)
    renumber[held] = np.arange(held.size)
    node_c = np.repeat(renumber[held], rank[held])
    return T, B_c, node_c, renumber


class _HostLevel(NamedTuple):
    """A level that is not the coarsest (host): its tentative prolongator ``T`` [n, n_c] (CSR, constant), the
    pattern ``P`` of its prolongator, the pattern ``A`` of the matrix of the next level and ``transpose`` (the
    position of the transposed entry of each of its entries); ``node`` [n] the node of each of its unknowns (numbered
    from 0 at the level), ``aggregate`` the aggregate of each of its nodes, ``modes`` its near-null space [n, k] and
    ``coarse`` that of the next level [n_c, k] (T coarse = modes, to the rank kept)."""

    T: sp.csr_matrix
    P: _Pattern
    A: _Pattern
    transpose: np.ndarray
    node: np.ndarray
    aggregate: np.ndarray
    modes: np.ndarray
    coarse: np.ndarray


class _Host:
    """The host part of a hierarchy (compared by identity, static data for JAX): ``levels`` (`_HostLevel`, every
    level but the coarsest), ``sizes`` (the unknowns of every level, the matrix itself first), ``csc`` (the CSC
    structure of A_0), ``coarse`` (the `_CSCStructure` of A_1..A_L) and its device arrays per platform."""

    def __init__(self, csc: _CSCStructure, levels: list, sizes: list):
        self.csc = csc
        self.levels = tuple(levels)
        self.sizes = tuple(int(s) for s in sizes)
        self.coarse = tuple(_CSCStructure(level.A.shape[0], level.A.indptr, level.A.indices) for level in levels)
        self._arrays: dict = {}


def _host_hierarchy(csc: _CSCStructure, node: np.ndarray, B: np.ndarray, coarsest: int, max_levels: int) -> _Host:
    """The levels of the hierarchy of the pattern ``csc`` (see the module), host."""
    node = np.asarray(node, dtype=np.int64)
    nodes, node = np.unique(node, return_inverse=True)                # the nodes of the unknowns, numbered 0..
    rows, cols = csc.indices, csc.column_of_entries()
    graph = _graph(node[rows], node[cols], nodes.size)
    A = _pattern(sp.csc_matrix((np.ones(csc.nnz), csc.indices, csc.indptr), shape=(csc.n, csc.n)))
    B = np.asarray(B, dtype=np.float64)
    levels, sizes = [], [csc.n]
    while len(sizes) < max_levels and sizes[-1] > coarsest:
        aggregate = _aggregated(graph)
        T, B_c, node_c, renumber = _tentative(node, aggregate, B)
        n_c = T.shape[1]
        if n_c == 0 or sizes[-1] / n_c < RATIO:
            break
        P = _pattern(_product(_ones(A), abs(T).astype(bool).astype(np.float64)))
        A_c = _pattern(_product(_ones(P).T, _product(_ones(A), _ones(P))))
        levels.append(_HostLevel(T, P, A_c, _transposed(A_c), node, aggregate, B, B_c))
        sizes.append(n_c)
        # the graph of the aggregates of rank >= 1: neighbours when one of their nodes are
        a_rows, a_cols = renumber[aggregate[graph.indices]], renumber[aggregate[np.repeat(np.arange(graph.shape[0]),
                                                                                         np.diff(graph.indptr))]]
        keep = (a_rows >= 0) & (a_cols >= 0)
        graph = _graph(a_rows[keep], a_cols[keep], int(renumber.max()) + 1)
        node, B, A = node_c, B_c, A_c
    return _Host(csc, levels, sizes)


class Levels(eqx.Module):
    """The patterns of a hierarchy on the device (a pytree: its index arrays are leaves, so that a compiled function
    takes them as arguments instead of constants): ``prolongations`` per level but the coarsest ``(rows, cols)``
    int32 of P_l (CSC order), ``patterns`` the `SparsePattern` of A_1..A_L, ``host`` the `_Host` (static)."""

    prolongations: tuple
    patterns: tuple
    host: _Host = eqx.field(static=True)

    @property
    def sizes(self) -> tuple:
        return self.host.sizes

    def described(self) -> str:
        """``"3 levels of 69360, 5832 and 216 unknowns, built on the host"``, for an INFO message (the cycles run on
        the device of the computation, which its end names)."""
        sizes = [str(s) for s in self.sizes]
        if len(sizes) == 1:
            return f"1 level of {sizes[0]} unknowns, factorized densely"
        return f"{len(sizes)} levels of {', '.join(sizes[:-1])} and {sizes[-1]} unknowns, built on the host"


def hierarchy(csc: _CSCStructure, inputs, *, key, platform: str, coarsest: int | None = None,
              max_levels: int | None = None, entry: str = "multigrid") -> Levels:
    """The patterns of the hierarchy of the pattern ``csc`` (host, built once per ``key`` and pattern, cached on
    ``csc``), as device arrays of ``platform`` (``"cpu"`` or ``"gpu"``, made once per platform: uncommitted, so that
    they follow the inputs, and concrete whatever the context of that first call, a `jax.jit` of the caller included,
    so that every later trace takes them). ``inputs()`` gives ``(node [n], B [n, k])``: the node of each unknown and
    the near-null space (`near_null_space`), called only when the hierarchy is built. ``coarsest``, ``max_levels``:
    `COARSEST` and `MAX_LEVELS` by default (read at each call). Raises ValueError, its message starting with
    ``entry``, when the coarsest level has more than `COARSEST_MAX` unknowns."""
    coarsest = COARSEST if coarsest is None else int(coarsest)
    max_levels = MAX_LEVELS if max_levels is None else int(max_levels)
    host = csc.derived(("multigrid", key, coarsest, max_levels),
                       lambda csc: _host_hierarchy(csc, *inputs(), coarsest, max_levels))
    if host.sizes[-1] > COARSEST_MAX:
        raise ValueError(f"{entry}: the multigrid of this model stops coarsening at {host.sizes[-1]} unknowns (its "
                         f"levels {list(host.sizes)}), more than {COARSEST_MAX} for the dense factorization of its "
                         "coarsest level; take preconditioner='jacobi' or 'factorization'")
    if platform not in host._arrays:
        # kept with the structure for every later call: concrete even when the first call is traced (under a jax.jit
        # of the caller, jnp.asarray of a NumPy array is a tracer of that trace, which a second trace cannot use)
        with jax.ensure_compile_time_eval(), jax.default_device(jax.devices(platform)[0]):
            prolongations = tuple((jnp.asarray(level.P.indices, jnp.int32), jnp.asarray(level.P.columns(), jnp.int32))
                                  for level in host.levels)
            patterns = tuple(SparsePattern(jnp.asarray(level.A.indices, jnp.int32),
                                           jnp.asarray(level.A.columns(), jnp.int32), coarse)
                             for level, coarse in zip(host.levels, host.coarse))
        host._arrays[platform] = Levels(prolongations, patterns, host)
    return host._arrays[platform]


# ------------------------------------------------------------------------------------------------- the values
class Values(NamedTuple):
    """The values of a hierarchy for one matrix (a pytree of arrays, the cache of a time step): ``prolongations`` the
    values of P_l, ``matrices`` those of A_1..A_L, ``rho`` [L] the bounds rho_l, ``inverses`` 1 / diag(A_l) of the
    levels but the coarsest, ``cholesky`` the lower Cholesky factor [n_L, n_L] of the coarsest."""

    prolongations: tuple
    matrices: tuple
    rho: jax.Array
    inverses: tuple
    cholesky: jax.Array


def _largest(A: sp.csr_matrix, d: np.ndarray) -> float:
    """The largest eigenvalue of D^-1 A (that of the symmetric D^-1/2 A D^-1/2): dense on a small level, else
    ARPACK's Lanczos at 1e-3 from a fixed start."""
    s = 1.0 / np.sqrt(d)
    scaled = sp.csr_matrix(sp.diags(s) @ A @ sp.diags(s))
    n = A.shape[0]
    if n <= _DENSE_EIGEN:
        return float(np.linalg.eigvalsh(scaled.toarray())[-1])
    start = np.random.default_rng(0).standard_normal(n)
    if THREADS <= 1 or n <= _THREADED:
        return float(spla.eigsh(scaled, k=1, which="LA", tol=1e-3, v0=start, return_eigenvectors=False)[0])
    cuts = np.linspace(0, n, THREADS + 1).astype(np.int64)
    blocks = [scaled[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    with ThreadPoolExecutor(THREADS) as pool:                       # its products by blocks of rows, in threads
        def product(x):
            return np.concatenate(list(pool.map(lambda block: block @ np.ravel(x), blocks)))
        operator = spla.LinearOperator((n, n), matvec=product, dtype=np.float64)
        return float(spla.eigsh(operator, k=1, which="LA", tol=1e-3, v0=start, return_eigenvectors=False)[0])


def _case_values(host: _Host, values: np.ndarray) -> list:
    """The values of the hierarchy of one matrix (its values [nnz] on ``host.csc``): per level, the values of P_l and
    A_l+1 and rho_l (see the module); NaN everywhere when the values are not finite or a diagonal entry of a level is
    not positive (the device then raises: the coarsest is not positive definite)."""
    csc = host.csc
    # A symmetric: its CSC arrays read as CSR are A^T = A
    A = sp.csr_matrix((np.asarray(values, dtype=np.float64), csc.indices, csc.indptr), shape=(csc.n, csc.n))
    out = []
    failed = not np.all(np.isfinite(A.data))
    for level in host.levels:
        d = A.diagonal()
        if failed or not np.all(d > 0):
            failed = True
            out += [np.full(level.P.nnz, np.nan), np.full(level.A.nnz, np.nan), np.nan]
            continue
        rho = MARGIN * _largest(A, d)
        omega = 4.0 / (3.0 * rho)
        P = level.T - sp.diags(omega / d) @ _product(A, level.T)
        p = _onto(P, level.P)
        P = sp.csc_matrix((p, level.P.indices, level.P.indptr), shape=level.P.shape)
        a = _onto(_product(P.T, _product(A, P)), level.A)
        a = 0.5 * (a + a[level.transpose])
        out += [p, a, rho]
        A = sp.csc_matrix((a, level.A.indices, level.A.indptr), shape=level.A.shape).tocsr()
        failed = not np.all(np.isfinite(a))
    return out


def _host_values(host: _Host, values: np.ndarray):
    """The host callback of `built`: ``values`` [..., nnz] (the leading axes those of a ``jax.vmap``), its outputs
    with the same leading axes."""
    _BUILDS[0] += 1
    values = np.asarray(values)
    lead = values.shape[:-1]
    cases = [_case_values(host, v) for v in values.reshape(-1, values.shape[-1])]
    outputs = []
    for i in range(3 * len(host.levels)):
        stacked = np.stack([np.asarray(case[i], dtype=np.float64) for case in cases])
        outputs.append(stacked.reshape(lead + stacked.shape[1:]))
    return tuple(outputs)


def built(levels: Levels, A: SparseMatrix, message: str) -> Values:
    """The `Values` of the hierarchy ``levels`` of the matrix ``A`` (symmetric positive definite, on the pattern of
    the hierarchy), without gradient: rho_l, P_l and A_l+1 by a host callback (none for a single level), the inverse
    diagonals and the Cholesky factor of the coarsest in JAX. Raises at run time with ``message`` when the coarsest
    matrix is not positive definite (`SINGULAR`)."""
    host = levels.host
    if A.pattern.csc is not host.csc:
        raise ValueError("the matrix of a multigrid must be on the pattern of its hierarchy")
    A = jax.lax.stop_gradient(A)
    lead = A.values.shape[:-1]
    if host.levels:
        shapes = []
        for level in host.levels:
            shapes += [jax.ShapeDtypeStruct(lead + (level.P.nnz,), jnp.float64),
                       jax.ShapeDtypeStruct(lead + (level.A.nnz,), jnp.float64),
                       jax.ShapeDtypeStruct(lead, jnp.float64)]
        out = _devices.callback("the values of the multigrid (its prolongations and coarse matrices)",
                                partial(_host_values, host), tuple(shapes), A.values, vmap_method="expand_dims")
        prolongations, matrices, rho = out[0::3], out[1::3], jnp.stack(out[2::3], axis=-1)
    else:
        prolongations, matrices, rho = (), (), jnp.zeros(lead + (0,))
    mats = [A] + [SparseMatrix(m, p) for m, p in zip(matrices, levels.patterns)]
    inverses = tuple(1.0 / m.diagonal() for m in mats[:-1])
    dense = mats[-1].todense()
    chol = jnp.linalg.cholesky(dense)
    pivots = jnp.diagonal(chol) ** 2
    bad = ~jnp.all(jnp.isfinite(chol)) | (jnp.min(pivots) <= SINGULAR * jnp.max(jnp.abs(jnp.diagonal(dense))))
    chol = eqx.error_if(chol, bad, message)
    return Values(tuple(prolongations), tuple(matrices), rho, inverses, chol)


def placeholder(levels: Levels) -> Values:
    """`Values` of zeros, of the shapes of those of ``levels`` (the cache of a time step before its first
    construction)."""
    host = levels.host
    return Values(tuple(jnp.zeros(level.P.nnz) for level in host.levels),
                  tuple(jnp.zeros(level.A.nnz) for level in host.levels), jnp.zeros(len(host.levels)),
                  tuple(jnp.zeros(n) for n in host.sizes[:-1]), jnp.zeros((host.sizes[-1],) * 2))


# ------------------------------------------------------------------------------------------------- the V-cycle
def _smoothed(A: SparseMatrix, inverse, rho, b):
    """S b: `CHEBYSHEV_DEGREE` steps of Chebyshev's iteration on D^-1 A x = D^-1 b from x = 0, over [rho /
    `CHEBYSHEV_RATIO`, rho] (Saad, "Iterative Methods for Sparse Linear Systems", algorithm 12.1)."""
    upper = rho
    lower = rho / CHEBYSHEV_RATIO
    theta, delta = 0.5 * (upper + lower), 0.5 * (upper - lower)
    sigma = theta / delta
    previous = 1.0 / sigma
    d = inverse * b / theta
    x, r = d, b
    for _ in range(CHEBYSHEV_DEGREE - 1):
        r = r - A @ d
        current = 1.0 / (2.0 * sigma - previous)
        d = current * previous * d + (2.0 * current / delta) * (inverse * r)
        x = x + d
        previous = current
    return x


def _prolonged(values, pattern, n: int, x):
    """P x, P [n, m] on ``pattern`` = (rows, cols)."""
    rows, cols = pattern
    return jax.ops.segment_sum(values * x[cols], rows, num_segments=n)


def _restricted(values, pattern, m: int, y):
    """P^T y, P on ``pattern`` = (rows, cols) in CSC order (cols increasing), m its columns."""
    rows, cols = pattern
    return jax.ops.segment_sum(values * y[rows], cols, num_segments=m, indices_are_sorted=True)


def cycle(levels: Levels, values: Values, A: SparseMatrix, b):
    """V b, the V-cycle of the hierarchy (``values`` of the matrix ``A``, which is its level 0) for the right-hand
    side ``b`` [n] (see the module): symmetric positive definite, linear in b, JAX."""
    sizes = levels.sizes
    mats = [A] + [SparseMatrix(m, p) for m, p in zip(values.matrices, levels.patterns)]
    last = len(sizes) - 1

    def at(level, rhs):
        if level == last:
            return jsl.cho_solve((values.cholesky, True), rhs)
        M, inverse, rho = mats[level], values.inverses[level], values.rho[level]
        P, pattern = values.prolongations[level], levels.prolongations[level]
        x = _smoothed(M, inverse, rho, rhs)
        coarse = _restricted(P, pattern, sizes[level + 1], rhs - M @ x)
        x = x + _prolonged(P, pattern, sizes[level], at(level + 1, coarse))
        return x + _smoothed(M, inverse, rho, rhs - M @ x)

    return at(0, b)

