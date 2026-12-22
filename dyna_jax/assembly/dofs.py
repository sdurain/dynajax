"""Degrees of freedom, Dirichlet conditions by elimination, and linear relations between dofs.

Global numbering is node-major: dof ``d * node + component``, with ``d = dofs_per_node``: the dimension of
the cells (3 for solids, components 0, 1, 2 for x, y, z; 2 for planar cells, x, y, which are r, z in
axisymmetry), or 6 for a model with rotations (task T04.3, decision ``docs/decisions/2026-12-11-rotational-dofs.md``:
the components x, y, z, rx, ry, rz; the rotations of the nodes that no cell turns are absent: fixed, no unknown, no
reaction). ``DofMap.dimension`` is the number of translations (2 or 3), what the geometry reads. Fixed dofs (their
displacement imposed: prescribed, or on a node of no cell) are removed from the system; the remaining "free" dofs
are numbered 0..n_free-1 in increasing global order. Every matrix and vector of an analysis lives on free dofs.

**Linear relations** (``Setup.constraint``, decision ``docs/decisions/2026-12-03-linear-constraints.md``): the
equations C u = v, one dependent (slave) dof per equation, are eliminated master-slave (Felippa, *Introduction to
Finite Element Methods*, ch. 8-9). With the slaves S, the fixed dofs P and the retained ones F (the free dofs, the
unknowns q), C = [C_S, C_F, C_P] and

    u_S = T_S u_F + B_S u_P + V_S v,   T_S = -C_S^-1 C_F,  B_S = -C_S^-1 C_P,  V_S = C_S^-1,

so that u = T q + u_0, T = [I ; T_S] on F and S (zero on P), u_0 the lifting (u_P on P, B_S u_P + V_S v on S). The
slaves are removed from the free dofs too (``index`` -1, ``_dependent`` True); `expand` gives T q, `_project` the
transpose T^T f (a force or a cotangent on every dof to the free dofs). T_S, B_S and V_S are computed once on the
host (`_Dependent`) and are constants of the compiled programs, as the other arrays of a `DofMap`; without relation
every method computes as before, bit for bit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from collections.abc import Sequence
import jax

#: Component names accepted in boundary conditions and sensors (the first ``dofs_per_node`` of them): the
#: translations, then the small rotations about the global axes (task T04.3), in the order of the dofs of a node.
COMPONENTS = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5}
#: Columns of C_S^-1 solved at once by the factorization of C_S (a cycle of slaves: `_cycle_inverse`).
_CHUNK = 512
#: The condition number of C_S (1-norm, its rows then its columns scaled to a largest entry of 1) above which
#: `_cycle_inverse` takes it as singular to round-off.
_CONDITION = 1e12


def _components(spec, dofs_per_node: int) -> list[int]:
    """The sorted components of ``spec``: letters (``"xyz"``) or a tuple of names (``("x", "rz")``); the rotations
    (``"rx"``, ``"ry"``, ``"rz"``) only with 6 dofs per node."""
    given = (spec,) if isinstance(spec, str) and len(spec) > 1 and spec in COMPONENTS else tuple(spec)
    if dofs_per_node == 6:
        if any(c not in COMPONENTS for c in given):
            raise ValueError(f"components must be names among {list(COMPONENTS)!r} (letters or a tuple), got {spec!r}")
    else:
        letters = "xyz"[:dofs_per_node]
        if any(c not in tuple(letters) for c in given):
            planar = " (planar cells: x, y; r, z in axisymmetry)" if dofs_per_node == 2 else ""
            raise ValueError(f"components must be letters among {letters!r}{planar}, got {spec!r}")
    return sorted({COMPONENTS[c] for c in given})


class _SingularRelations(ValueError):
    """The slaves of the relations are not determined by them: C_S singular (dependent equations, or a cycle of
    slaves); ``equations`` the equations whose slaves are involved (their positions)."""

    def __init__(self, message: str, equations: np.ndarray):
        super().__init__(message)
        self.equations = equations


@dataclass(frozen=True, eq=False)
class _Dependent:
    """The slave dofs of the linear relations C u = v and their elimination (host, NumPy; see the module).

    Attributes
    ----------
    slaves : int [s], the global dof of the slave of each equation (in the order of the equations)
    rows, cols, vals : T_S [s, n_free] by entries (the slave position, the free index of a master, the weight),
        sorted by row
    held_rows, held_cols, held_vals : B_S [s, n_dofs] by entries (the slave position, a fixed global dof, the weight)
    value_rows, value_cols, value_vals : V_S = C_S^-1 [s, m] by entries (the slave position, an equation)
    """

    slaves: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    held_rows: np.ndarray
    held_cols: np.ndarray
    held_vals: np.ndarray
    value_rows: np.ndarray
    value_cols: np.ndarray
    value_vals: np.ndarray

    @property
    def size(self) -> int:
        return self.slaves.size

    @classmethod
    def solved(cls, C: sp.csr_matrix, slaves: np.ndarray, fixed: np.ndarray, index: np.ndarray) -> "_Dependent":
        """The elimination of ``C`` [m, n_dofs] (one equation per row), ``slaves`` [m] the global dof of the slave of
        each row (distinct, none fixed), ``fixed`` bool [n_dofs], ``index`` the free index of each global dof (-1 for
        the fixed and the slaves). Raises `_SingularRelations` when C_S is singular."""
        C = sp.csr_matrix(C, dtype=np.float64, copy=True)                  # packed in place below: not the caller's
        C.sum_duplicates()
        m = C.shape[0]
        C.eliminate_zeros()
        C_S = C[:, slaves].tocsc()
        C_S.sort_indices()
        coo = C.tocoo()
        is_slave = np.zeros(C.shape[1], dtype=bool)
        is_slave[slaves] = True
        other = ~is_slave[coo.col]                                         # C_F and C_P together
        rest = sp.coo_matrix((coo.data[other], (coo.row[other], coo.col[other])), shape=C.shape)
        diagonal = C_S.nnz == m and np.array_equal(C_S.indptr, np.arange(m + 1)) and \
            np.array_equal(C_S.indices, np.arange(m))
        if diagonal:
            pivots = C_S.data
            inverse = sp.diags(1.0 / pivots).tocsr()
            solved = -sp.csr_matrix((rest.data / pivots[rest.row], (rest.row, rest.col)), shape=rest.shape)
        else:
            inverse = _chained_inverse(C_S) if _acyclic(C_S) else _cycle_inverse(C_S)
            solved = -(inverse @ rest.tocsc()).tocsr()
        solved = solved.tocoo()
        is_fixed = fixed[solved.col]
        free = ~is_fixed
        T = sp.csr_matrix((solved.data[free], (solved.row[free], index[solved.col[free]])),
                          shape=(m, int((index >= 0).sum())))
        T.sort_indices()
        T = T.tocoo()
        B = sp.coo_matrix((solved.data[is_fixed], (solved.row[is_fixed], solved.col[is_fixed])), shape=rest.shape)
        V = sp.coo_matrix(inverse)
        V.eliminate_zeros()
        order = np.lexsort((T.col, T.row))
        return cls(np.asarray(slaves, dtype=np.int64), T.row[order].astype(np.int64),
                   T.col[order].astype(np.int64), T.data[order],
                   B.row.astype(np.int64), B.col.astype(np.int64), B.data,
                   V.row.astype(np.int64), V.col.astype(np.int64), V.data)


def _acyclic(C_S: sp.csc_matrix) -> bool:
    """Whether no slave is, through the other equations, its own master: the directed graph of the entries of C_S off
    its diagonal (equation i -> the slave of equation j that it names) has no cycle, its strongly connected components
    are single equations."""
    coo = C_S.tocoo()
    off = coo.row != coo.col
    graph = sp.csr_matrix((np.ones(int(off.sum())), (coo.row[off], coo.col[off])), shape=C_S.shape)
    return connected_components(graph, directed=True, connection="strong")[0] == C_S.shape[0]


def _involved(C_S: sp.csc_matrix) -> np.ndarray:
    """The equations of C_S that name the slave of another (those of the chains and the cycles)."""
    coo = C_S.tocoo()
    return np.unique(coo.row[coo.row != coo.col])


def _chained_inverse(C_S: sp.csc_matrix) -> sp.csr_matrix:
    """C_S^-1 of chains of slaves without cycle (`_acyclic`: a slave whose master is the slave of another equation):
    C_S = D (I - A), D its diagonal, A = -D^-1 (C_S - D) nilpotent, so that C_S^-1 = (sum_k A^k) D^-1, the sum
    stopping at the depth of the chains, whatever it is (sparse products: the entries of C_S^-1 alone, none of a dense
    block; C_S is triangular in the order of the chains, its pivots the nonzero coefficients of the slaves). Raises
    `_SingularRelations` when the sum overflows (coefficients of the slaves tiny against those of their masters)."""
    pivots = C_S.diagonal()
    scale = sp.diags(1.0 / pivots, format="csr")
    A = (-(scale @ (C_S - sp.diags(pivots)))).tocsr()
    A.eliminate_zeros()
    total = term = sp.identity(pivots.size, format="csr")
    while True:                                          # A^k = 0 for k above the depth of the chains (no cycle)
        term = (A @ term).tocsr()
        term.eliminate_zeros()
        if term.nnz == 0:
            break
        total = total + term
    inverse = (total @ scale).tocsr()
    if not np.all(np.isfinite(inverse.data)):
        raise _SingularRelations("the relations do not determine their slave dofs in floating point: along a chain "
                                 "of slaves (a slave whose master is the slave of another equation) the products of "
                                 "their coefficients overflow", _involved(C_S))
    return inverse


def _cycle_inverse(C_S: sp.csc_matrix) -> sp.csr_matrix:
    """C_S^-1 by the LU of C_S (SuperLU, natural order), by blocks of `_CHUNK` columns, the exact zeros dropped: a cycle
    of slaves. Above `_CHUNK` equations, those that share no slave are solved in one column (`_apart`: the equations of
    each node held in a frame, by thousands, name its dofs alone). Raises `_SingularRelations` when C_S is singular, to
    round-off too: the condition number in the 1-norm of C_S scaled (its rows, then its columns, to a largest entry of
    1: the units of the dofs and of the equations aside) above `_CONDITION`."""
    m = C_S.shape[0]
    involved = _involved(C_S)
    why = ("the relations do not determine their slave dofs: C_S, the coefficients of the slaves in the equations, is "
           "singular{} (dependent equations, or a cycle of slaves: a slave that is, through other equations, its own "
           "master)")
    try:
        lu = splu(C_S, permc_spec="NATURAL")
    except RuntimeError:                                                   # "Factor is exactly singular"
        raise _SingularRelations(why.format(""), involved) from None
    of, place = _apart(C_S) if m > _CHUNK else (np.zeros(m, dtype=np.int64), np.arange(m))
    count = int(place.max()) + 1
    equation = np.zeros((int(of.max()) + 1, count), dtype=np.int64)            # the one at each place of each component
    equation[of, place] = np.arange(m)
    out = []
    for start in range(0, count, _CHUNK):
        mine = np.flatnonzero((place >= start) & (place < start + _CHUNK))
        columns = np.zeros((m, min(_CHUNK, count - start)))
        columns[mine, place[mine] - start] = 1.0
        solved = sp.coo_matrix(lu.solve(columns))
        out.append((solved.data, solved.row, equation[of[solved.row], start + solved.col]))
    inverse = sp.csr_matrix((np.concatenate([x for x, *_ in out]), tuple(np.concatenate(x) for x in zip(
        *((i, j) for _, i, j in out)))), shape=(m, m))
    inverse.eliminate_zeros()
    rows = 1.0 / abs(C_S).max(axis=1).toarray().ravel()
    scaled = sp.diags(rows) @ C_S
    columns = 1.0 / abs(scaled).max(axis=0).toarray().ravel()
    scaled = scaled @ sp.diags(columns)
    scaled_inverse = sp.diags(1.0 / columns) @ inverse @ sp.diags(1.0 / rows)        # (D_r C_S D_c)^-1
    condition = abs(scaled).sum(axis=0).max() * abs(scaled_inverse).sum(axis=0).max()
    if not np.all(np.isfinite(inverse.data)) or not condition < _CONDITION:
        raise _SingularRelations(why.format(f" to round-off (its condition number, scaled, {condition:.1e})"),
                                 involved)
    return inverse


def _apart(C_S: sp.csc_matrix) -> tuple:
    """``(of, place)`` [m], for each equation: its connected component in C_S (the equations linked by the slaves that
    they name) and its place in it."""
    of = connected_components(C_S, directed=False)[1]
    order = np.argsort(of, kind="stable")
    first = np.searchsorted(of[order], of[order])
    place = np.empty(of.size, dtype=np.int64)
    place[order] = np.arange(of.size) - first
    return of, place


@dataclass(frozen=True, eq=False)
class DofMap:
    """Numbering of the free dofs of a mesh (static data, compared by identity). Build it by `DofMap.build`.

    Attributes
    ----------
    n_nodes : int
        The number of nodes.
    fixed : bool array [n_dofs]
        True for an eliminated dof whose displacement is imposed (prescribed, or on a node of no cell). The slaves of
        the relations are not fixed.
    free : int array [n_free]
        The global index of each free dof.
    index : int array [n_dofs]
        The free index of each global dof, -1 when fixed or dependent.
    dofs_per_node : int
        3 (solids), 2 (planar cells) or 6 (a model with rotations, whose `dimension` is 3).
    """

    n_nodes: int
    fixed: np.ndarray
    free: np.ndarray
    index: np.ndarray
    dofs_per_node: int = 3
    _relations: _Dependent | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, n_nodes: int, fixed: Sequence = (), dofs_per_node: int = 3, *,
              relations: tuple | None = None) -> "DofMap":
        """Number ``n_nodes`` nodes, with zero displacements imposed on ``fixed``.

        Parameters
        ----------
        n_nodes : int
            Number of nodes.
        fixed : sequence of tuple, default ()
            Pairs ``(node_indices, "xyz")`` of the components held (letters among ``"xy"`` when ``dofs_per_node`` is 2),
            or ``(nodes, ("x", "rz"))``; rotations ``"rx"``, ``"ry"``, ``"rz"`` need ``dofs_per_node`` 6.
        dofs_per_node : int, default 3
            2, 3 or 6.
        relations : tuple, optional
            Private (`Setup.constraint`): ``(C, slaves)``, eliminated master-slave.

        Returns
        -------
        DofMap
            The numbering: ``free`` [n_free] and ``index`` [n_dofs].
        """
        if dofs_per_node not in (2, 3, 6):
            raise ValueError(f"dofs_per_node must be 2 (planar cells), 3 (solids) or 6 (with rotations), "
                             f"got {dofs_per_node!r}")
        mask = np.zeros(n_nodes * dofs_per_node, dtype=bool)
        for nodes, spec in fixed:
            nodes = np.asarray(nodes, dtype=np.int64)
            if nodes.size and (nodes.min() < 0 or nodes.max() >= n_nodes):
                raise ValueError("fixed nodes outside [0, n_nodes)")
            for c in _components(spec, dofs_per_node):
                mask[dofs_per_node * nodes + c] = True
        dependent = np.zeros(mask.shape, dtype=bool)
        if relations is not None:
            C, slaves = relations
            slaves = np.asarray(slaves, dtype=np.int64)
            if np.unique(slaves).size != slaves.size or mask[slaves].any():
                raise ValueError("the slaves of the relations are distinct dofs, none of them fixed")
            dependent[slaves] = True
        free = np.flatnonzero(~mask & ~dependent)
        index = np.full(mask.shape, -1, dtype=np.int64)
        index[free] = np.arange(free.size)
        solved = None
        if relations is not None and slaves.size:
            solved = _Dependent.solved(C, slaves, mask, index)
        return cls(n_nodes, mask, free, index, dofs_per_node, solved)

    @property
    def dimension(self) -> int:
        """Return the number of translations of a node, 2 or 3 (3 for the 6 dofs of a model with rotations).

        """
        return min(self.dofs_per_node, 3)

    @property
    def n_dofs(self) -> int:
        """The number of dofs of the mesh, the fixed and the eliminated ones included."""
        return self.n_nodes * self.dofs_per_node

    @property
    def n_free(self) -> int:
        """The number of free dofs: the unknowns of the solves."""
        return self.free.size

    @property
    def _dependent(self) -> np.ndarray:
        """bool [n_dofs], True for the slave of a relation (eliminated: it follows its masters, `expand`)."""
        out = np.zeros(self.n_dofs, dtype=bool)
        if self._relations is not None:
            out[self._relations.slaves] = True
        return out

    def _global_dofs(self, nodes, component: str) -> np.ndarray:
        """Global dof indices of ``nodes`` along one component: a letter, or a name of `COMPONENTS` (``"rx"``)."""
        if not isinstance(component, str) or not (len(component) == 1 or component in COMPONENTS):
            raise ValueError(f"one component letter expected, got {component!r}")
        c, = _components((component,), self.dofs_per_node)
        return self.dofs_per_node * np.asarray(nodes, dtype=np.int64) + c

    def free_dofs(self, nodes: Sequence, component: str) -> np.ndarray:
        """Return the free dof indices of ``nodes`` along ``component``.

        Parameters
        ----------
        nodes : array of int
            Node indices.
        component : str
            A letter, or ``"rx"``, ... with rotations. Raises if a dof is fixed or the slave of a relation.

        Returns
        -------
        array of int [n]
            Positions among the free dofs, in the order of ``nodes``.
        """
        idx = self.index[self._global_dofs(nodes, component)]
        if np.any(idx < 0):
            raise ValueError(f"some of these dofs are fixed or slaves of a relation: {np.asarray(nodes)[idx < 0][:5]} "
                             f"({component})")
        return idx

    def expand(self, u_free: jax.Array) -> jax.Array:
        """Expand free-dof vectors into nodal fields, zero on the fixed dofs.

        Parameters
        ----------
        u_free : array [..., n_free]
            Values on the free dofs. The slaves of relations follow their masters.

        Returns
        -------
        jax.Array
            [..., n_nodes, dofs_per_node].
        """
        return self._expand(u_free)

    def _expand(self, u_free, absolute: bool = False):
        """`expand`, with ``absolute`` |T| u_free on the slaves (a bound: `analysis.static`)."""
        u_free = jnp.asarray(u_free)
        # the free dofs are distinct (and ascending): said, so that the derivative of the scatter is a scatter again;
        # without it JAX counts the writes by a scatter-add of constants that XLA folds at the compilation (MD3)
        full = jnp.zeros(u_free.shape[:-1] + (self.n_dofs,), u_free.dtype).at[..., self.free].set(
            u_free, unique_indices=True, indices_are_sorted=True)
        r = self._relations
        if r is not None:
            weights = np.abs(r.vals) if absolute else r.vals
            slaves = jnp.zeros(u_free.shape[:-1] + (r.size,), u_free.dtype).at[..., r.rows].add(
                u_free[..., r.cols] * weights)
            full = full.at[..., r.slaves].set(slaves, unique_indices=True)
        return full.reshape(u_free.shape[:-1] + (self.n_nodes, self.dofs_per_node))

    def restrict(self, field: jax.Array) -> jax.Array:
        """Restrict a nodal field to the free dofs.

        Parameters
        ----------
        field : array [n_nodes, dofs_per_node] or [n_dofs]
            A displacement-like field.

        Returns
        -------
        jax.Array
            [n_free].
        """
        field = jnp.asarray(field)
        if field.size != self.n_dofs:
            raise ValueError(f"a nodal field [{self.n_nodes}, {self.dofs_per_node}] or [{self.n_dofs}] expected, "
                             f"got shape {list(field.shape)}")
        return jnp.reshape(field, (-1,))[self.free]

    def _project(self, field, absolute: bool = False):
        """T^T f: a force (or a cotangent) on every dof, a nodal field [n_nodes, d] or [n_dofs], to the free dofs
        [n_free]: its free entries plus T_S^T of its entries on the slaves (the force of a slave goes to its masters,
        by their weights); with ``absolute`` |T|^T f (a bound). Without relation, `restrict`."""
        out = self.restrict(field)
        r = self._relations
        if r is None:
            return out
        flat = jnp.reshape(jnp.asarray(field), (-1,))
        weights = np.abs(r.vals) if absolute else r.vals
        return out.at[r.cols].add(weights * flat[r.slaves][r.rows])

    def _reacted(self, r):
        """The reactions of the fixed dofs [n_dofs] from the residual ``r`` on every dof (the internal and contact
        forces minus the external ones, [n_nodes, d] or [n_dofs], the shape kept): r_P + B_S^T r_S on the fixed dofs
        (the relations bring the forces of their slaves to the fixed dofs of their equations), the rest unchanged;
        without relation ``r`` itself."""
        rel = self._relations
        if rel is None or not rel.held_rows.size:
            return r
        shape = jnp.shape(r)
        flat = jnp.reshape(jnp.asarray(r), (-1,))
        flat = flat.at[rel.held_cols].add(rel.held_vals * flat[rel.slaves][rel.held_rows])
        return flat.reshape(shape)

    def _relation_forces(self, r):
        """The force of each equation lambda [m] (its multiplier) from the residual ``r`` on every dof at an
        equilibrium: r_S + C_S^T lambda = 0, so lambda = -V_S^T r_S; zero-sized without relation."""
        rel = self._relations
        if rel is None:
            return jnp.zeros(0)
        flat = jnp.reshape(jnp.asarray(r), (-1,))
        forces = -rel.value_vals * flat[rel.slaves][rel.value_rows]
        return jnp.zeros(rel.size, flat.dtype).at[rel.value_cols].add(forces)

    def _transform(self) -> sp.csr_matrix:
        """T [n_dofs, n_free] (host, SciPy CSR): the identity on the free dofs, T_S on the slaves, zero rows on the
        fixed dofs; u = T q + u_0."""
        cache = self._cache
        if "T" not in cache:
            rows = [self.free]
            cols = [np.arange(self.n_free)]
            vals = [np.ones(self.n_free)]
            r = self._relations
            if r is not None:
                rows.append(r.slaves[r.rows])
                cols.append(r.cols)
                vals.append(r.vals)
            T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(self.n_dofs, self.n_free))
            T.sort_indices()
            cache["T"] = T
        return cache["T"]

    def _reached(self, global_dofs) -> np.ndarray:
        """The free dofs (sorted, unique) that the global dofs ``global_dofs`` reach through T: a free dof itself, a
        slave its masters, a fixed dof none (host)."""
        global_dofs = np.asarray(global_dofs, dtype=np.int64).ravel()
        if self._relations is None:
            free = self.index[global_dofs]
            return np.unique(free[free >= 0])
        return np.unique(self._transform()[global_dofs].indices)

    @property
    def _related(self) -> np.ndarray:
        """bool [n_dofs], True for the dofs of the equations of the relations once solved: their slaves, the free
        dofs of T_S and the fixed dofs of B_S (host; all False without relation)."""
        out = np.zeros(self.n_dofs, dtype=bool)
        r = self._relations
        if r is not None:
            out[r.slaves] = True
            out[self.free[r.cols]] = True
            out[r.held_cols] = True
        return out

    @property
    def _diagonal_lumping(self) -> bool:
        """Whether T^T M T is diagonal for every diagonal M (a lumped mass): no slave has two masters (host)."""
        r = self._relations
        return r is None or np.unique(r.rows).size == r.rows.size
