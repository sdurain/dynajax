"""The equations of the connections (`Setup.connection`), written on the host at the build from the coordinates.

A connection ties the nodes of a region to a reference node by linear relations (`Setup.constraint`, decision
``docs/decisions/2026-12-03-linear-constraints.md``); this module gives their rows, ``(nodes [equations, terms],
columns [terms], coefficients [equations, terms])``, the first term of each equation being its slave. The coefficients
(offsets x_i - x_r, weights, the inverse of the inertia tensor J of the weights) are numbers of the host: their
derivative with respect to the coordinates is zero (``Structure.with_nodes`` does not move them).

Small rotations about the global axes, ``theta`` the rotation vector of the reference node:

- ``"rigid"``: u_i = u_r + theta x (x_i - x_r) on each translation of each node i of the region, and theta_i = theta_r
  on the rotations of the nodes that turn (`rigid`);
- ``"mean"``: with the weights w_i, W = sum w_i, the centre c = sum w_i x_i / W, d_i = x_i - c and J = sum w_i
  (|d_i|^2 I - d_i d_i^T): the mean motion u = sum w_i u_i / W, the rotation theta = J^-1 sum w_i d_i x u_i
  (least squares of the rigid motion of the weighted cloud of points), and the reference node follows
  u_r = u + theta x (x_r - c), theta_r = theta (`mean`). The force F and the moment M of the reference node go to
  the node i through the transpose, f_i = w_i / W F + w_i (J^-1 (M + (x_r - c) x F)) x d_i. In plane the rotation is
  the scalar theta = sum w_i (d_i x u_i) / J, J = sum w_i |d_i|^2. Where a dof of the reference node is prescribed (the
  mean motion imposed to the region) or already the slave of another relation, its equation takes a dof of the nodes
  as its slave: these slaves are chosen together, and knowing those of the earlier relations (`_slaves`, `_reduced`).

The module also holds what the linearized relations do not give, refused where it would be needed: a motion of the
reference node that the nodes leave free (`determined`, at the build), the arms and weights of a mesh whose nodes move
(`moved`).

Manual: C. A. Felippa, *Introduction to Finite Element Methods*, ch. 8-9 (multifreedom constraints); the least squares
rotation of a weighted cloud: the inertia tensor of the weights, any rigid-body mechanics text.
"""
from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from dyna_jax.elements import reference_element, segment, surface
from dyna_jax.model.mesh import _facet_blocks

_log = logging.getLogger(__name__)

#: J whose smallest eigenvalue is below this fraction of the largest is singular; so is the pivot of a slave.
_CONDITION = 1e-9
#: A motion of the reference nodes (each dof scaled to move the tied nodes by 1) that moves them by less than this is
#: free: K, quadratic in it, would be singular to round-off (`determined`).
_FREE = 1e-7
#: The nonzeros that a mean connection adds to K (the square of the dofs it ties together) above which the build warns.
FILL = 5_000_000
_NAMES = ("x", "y", "z", "rx", "ry", "rz")


def skew(v: np.ndarray) -> np.ndarray:
    """The matrices [v]x [..., 3, 3] of the vectors ``v`` [..., 3], with [v]x u = v x u."""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rigid(x: np.ndarray, nodes: np.ndarray, reference: int, translations, rotations, turning: np.ndarray,
          axisymmetric: bool = False) -> list:
    """The rows of a rigid connection: ``[(nodes, columns, coefficients), ...]``, one group per translation of
    ``translations`` (the columns 0, 1, 2), then one per rotation of ``rotations`` (3, 4, 5) on the nodes ``turning``
    (bool [n_nodes]: those that have rotations). u_i - u_r - (theta_r x d)_k = 0 with d = x_i - x_r; in axisymmetry
    (``axisymmetric``) only the axial translation (column 1) is a rigid motion: u_i - u_r = 0."""
    d = x[nodes] - x[reference]
    r = np.full(nodes.size, reference)
    groups = []
    for k in translations:
        if axisymmetric:
            groups.append((np.stack([nodes, r], 1), np.asarray([k, k]), np.broadcast_to([1.0, -1.0], (nodes.size, 2))))
            continue
        a, b = (k + 1) % 3, (k + 2) % 3                  # (theta x d)_k = theta_a d_b - theta_b d_a
        groups.append((np.stack([nodes, r, r, r], 1), np.asarray([k, k, 3 + a, 3 + b]),
                       np.stack([np.ones(nodes.size), -np.ones(nodes.size), -d[:, b], d[:, a]], 1)))
    for k in rotations:
        mine = nodes[turning[nodes]]
        if mine.size:
            groups.append((np.stack([mine, np.full(mine.size, reference)], 1), np.asarray([k, k]),
                           np.broadcast_to([1.0, -1.0], (mine.size, 2))))
    return groups


def _cloud(x: np.ndarray, nodes: np.ndarray, reference: int, weights: np.ndarray) -> tuple:
    """``(d, e, extent, tiny)`` of the weighted nodes: the offsets d_i of the nodes and e of the reference node from the
    centre of the weights (from differences of coordinates: exact for one node, whatever its weight), the largest of
    them and the length under which an offset is the round-off of the coordinates."""
    from_first = x[nodes] - x[nodes[0]]
    centre = (weights[:, None] * from_first).sum(0) / weights.sum()
    d, e = from_first - centre, x[reference] - x[nodes[0]] - centre
    extent = max(float(np.abs(d).max()), float(np.abs(e).max()))
    round_off = 8 * np.finfo(np.float64).eps * float(np.abs(x[np.append(nodes, reference)]).max())
    return d, e, extent, max(1e-12 * extent, round_off)


def mean(x: np.ndarray, nodes: np.ndarray, reference: int, translations, rotations, weights: np.ndarray, *,
         planar: bool = False, axisymmetric: bool = False, busy=None, earlier=None) -> tuple:
    """``(groups, singular)`` for a mean connection: the groups of rows ``(nodes, columns, coefficients)`` (one
    equation each: the translations of the reference node, then its rotations) and ``singular`` None, or the text
    that says why the rotation that the connection needs is undetermined (nodes aligned or at one point).

    ``busy`` (bool [n_nodes, width]): the dofs that can be no slave, prescribed by a displacement or the slaves of
    other relations. The equation of a dof of the reference node that is busy takes as slave a dof of the nodes
    (`_slaves`: the dof of the reference node is then a master, prescribed or not). ``earlier``: ``(C, slaves)``, the
    equations of the relations that have their slaves already (C [m, n_dofs] CSR, ``slaves`` [m]), None without. Where
    they tie dofs of ``nodes`` (two faces with a common edge), the slaves are chosen in the equations of this connection
    with the earlier ones put in (`_reduced`), among every dof that these then name: the equations are refused only
    where they are dependent, whatever the order of the connections."""
    w = np.asarray(weights, dtype=np.float64)
    total = w.sum()
    d, e, _, tiny = _cloud(x, nodes, reference, w)
    dim = x.shape[1]
    turning = bool(rotations) or float(np.abs(e).max()) > tiny
    n = nodes.size
    eye = np.eye(dim)
    theta = np.zeros((n, 3 if not planar else 1, dim))                 # theta_m = sum_i theta[i, m, l] u_i,l
    if axisymmetric or not turning:
        B = w[:, None, None] / total * eye                              # [n, dim, dim]
    elif float(np.abs(d).max()) <= tiny:
        return [], "the nodes are at one point"
    elif planar:
        J = float((w * (d[:, :2] ** 2).sum(1)).sum())
        if J <= 1e-12 * total * float(np.abs(d).max()) ** 2:
            return [], "the nodes are at one point"
        theta = (w / J)[:, None, None] * np.stack([-d[:, 1], d[:, 0]], 1)[:, None, :]
        B = w[:, None, None] / total * eye + np.stack([-e[1] * np.ones(n), e[0] * np.ones(n)], 1)[:, :, None] \
            * theta[:, 0, None, :]
    else:
        J = (w[:, None, None] * ((d ** 2).sum(1)[:, None, None] * np.eye(3) - d[:, :, None] * d[:, None, :])).sum(0)
        eigenvalues = np.linalg.eigvalsh(J)
        if eigenvalues[-1] <= 1e-12 * total * float(np.abs(d).max()) ** 2:
            return [], "the nodes are at one point"
        if eigenvalues[0] <= _CONDITION * eigenvalues[-1]:
            return [], "the nodes are aligned (a rotation about their line is undetermined)"
        theta = w[:, None, None] * np.einsum("ab,nbc->nac", np.linalg.inv(J), skew(d))
        B = w[:, None, None] / total * eye - np.einsum("ab,nbc->nac", skew(e), theta)

    columns = np.asarray([*translations, *rotations], dtype=np.int64)
    A = np.stack([B[:, k] if k < 3 else theta[:, k - 3] for k in columns]).reshape(columns.size, -1)  # u_r = A u_nodes
    region = np.repeat(nodes, dim), np.tile(np.arange(dim), n)
    other = np.zeros(columns.size, dtype=bool) if busy is None else busy[reference, columns]
    groups = []
    for column, row in zip(columns[~other], A[~other]):
        groups.append(_equation((np.asarray([reference]), np.asarray([column]), np.ones(1)), (*region, -row)))
    if other.any():
        A, available = A[other], ~busy[region]
        left = A
        if earlier is not None:
            dofs = busy.shape[1] * region[0] + region[1]
            left, more = _reduced(A, dofs, *earlier)
            A = np.concatenate([A, np.zeros((A.shape[0], more.size))], axis=1)
            available = np.concatenate([available, ~busy.reshape(-1)[more]])
            region = np.divmod(np.concatenate([dofs, more]), busy.shape[1])
        chosen = _slaves(left, available, columns[other] >= 3, np.abs(A).max(axis=1))
        inverse = np.linalg.inv(left[:, chosen])              # u_S = inverse (u_r - A_rest u_rest), S the slaves
        rest = inverse @ A
        plain = (left[:, chosen] == A[:, chosen]).all(axis=0)           # the slaves that no earlier equation names
        rest[:, chosen[plain]] = np.eye(chosen.size)[:, plain]                # (the identity, to round-off)
        held = np.full(chosen.size, reference), columns[other]
        for k, dof in enumerate(chosen):
            own = region[0][[dof]], region[1][[dof]], rest[k, [dof]]
            rest[k, dof] = 0.0
            groups.append(_equation(own, (*held, -inverse[k]), (*region, rest[k])))
    return groups, None


def _equation(slave: tuple, *masters) -> tuple:
    """One equation as a group ``(nodes [1, t], columns [t], coefficients [1, t])``: the term of the slave, then those
    of the ``masters`` (each ``(nodes, columns, coefficients)``) that are not zero (a term names its dof)."""
    nodes, columns, coefficients = (np.concatenate(parts) for parts in zip(*masters))
    kept = coefficients != 0.0
    return (np.concatenate([slave[0], nodes[kept]])[None], np.concatenate([slave[1], columns[kept]]),
            np.concatenate([slave[2], coefficients[kept]])[None])


def _reduced(A: np.ndarray, dofs: np.ndarray, C, slaves: np.ndarray) -> tuple:
    """``(left, more)``: the equations ``A`` [m, dofs.size] on the global ``dofs`` with the slaves of the earlier
    equations ``C`` [e, n_dofs] (CSR, ``slaves`` [e]) replaced by their masters, A - Y C with Y C_S = A_S, on ``dofs``
    then on ``more``, the other dofs that these equations name (on the slaves: zero). A and no more dofs where none of
    its dofs is one of these slaves, or where C does not determine them (the build refuses C:
    `assembly.dofs.DofMap.build`)."""
    none = np.zeros(0, dtype=np.int64)
    position = np.full(C.shape[1], -1, dtype=np.int64)
    position[slaves] = np.arange(slaves.size)
    at = position[dofs] >= 0
    if not at.any():
        return A, none
    right = np.zeros((slaves.size, A.shape[0]))
    right[position[dofs[at]]] = A[:, at].T
    try:
        Y = splu(C[:, slaves].T.tocsc()).solve(right)
    except RuntimeError:                                                                # "exactly singular"
        return A, none
    involved = np.flatnonzero((Y != 0.0).any(axis=1))
    more = np.setdiff1d(C[involved].indices, dofs)
    every = np.concatenate([dofs, more])
    left = -(C[involved][:, every].T @ Y[involved]).T
    left[:, :dofs.size] += A
    return left, more


def _slaves(A: np.ndarray, available: np.ndarray, turning: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The columns of ``A`` [m, dofs of the nodes], among the ``available`` ones, that are the slaves of its m
    equations: those of a QR factorization with column pivoting, so that A restricted to them is invertible and well
    conditioned (one after the other, the largest coefficient of each equation could be the same dof, or give dependent
    ones). ``turning``: the equations of a rotation, whose coefficients are the inverse of a length: each equation is
    scaled by ``size`` [m], its largest coefficient before the earlier relations are put in it (`_reduced`: what is left
    of an equation that they give is its round-off). Raises ValueError when fewer than m of these dofs are
    independent."""
    candidates = np.flatnonzero(available)
    scaled = A[:, candidates] / size[:, None]
    m, rank = A.shape[0], 0
    if candidates.size:
        _, R, order = scipy.linalg.qr(scaled, mode="economic", pivoting=True)
        pivots = np.abs(np.diag(R))
        rank = int((pivots > _CONDITION * max(pivots[0], 1.0)).sum())
    if rank < m:
        what = " and ".join(text for text, any_ in (("translations", (~turning).any()), ("rotations", turning.any()))
                            if any_)
        raise ValueError(f"{m} of the {what} of its reference node are prescribed or tied by another relation, so that "
                         f"its nodes must follow them, and {rank} independent dofs only are free to do so (the others "
                         "are prescribed, or given by other relations: a rigid connection, the mean motion that "
                         "another connection imposes to the same nodes): take more nodes, free some of them, or free "
                         "the reference node")
    return candidates[order[:m]]


def determined(dofmap, stiff: np.ndarray, used: np.ndarray, relations, owners, x: np.ndarray) -> np.ndarray:
    """The global dofs that only the connections determine, checked: the free dofs of the reference nodes without a
    stiffness of their own (a node of no cell or of a point mass, the rotations of a node that no cell turns; ``stiff``
    bool [n_nodes, d] the dofs that a cell stiffens, ``used`` bool [n_nodes] the nodes of the cells) get that of the
    tied nodes through u = T q. Where a motion of them moves no node of a cell (T without its full rank on these
    columns: nodes aligned, along an axis or not, a single node, components left out), K is singular: refused, naming
    the connections and the motion. ``relations`` the `model.setup._Relation`s, ``owners`` the declaration of each
    equation, ``x`` [n_nodes, d] the coordinates.

    The rank is that of the singular values of T above `_FREE`, for each set of reference nodes that the tied nodes
    link, its columns scaled to 1; that of a rotation by the largest arm x_i - x_r of its reference node when it is
    larger (the rotation about the line of aligned nodes moves them by their distance to this line, the round-off of
    the coordinates, 1e-16 to 1e-9 of their arms: no stiffness, whatever the column is scaled to)."""
    references, arms = {}, np.zeros(dofmap.n_nodes)
    for r in relations:
        if r.reference is not None:
            references.setdefault(r.reference, []).append(r.owner)
            arms[r.reference] = max(arms[r.reference], float(np.abs(x[r.nodes.ravel()] - x[r.reference]).max()))
    if not references:
        return np.zeros(0, dtype=np.int64)
    width, flat = dofmap.dofs_per_node, stiff.reshape(-1)
    free = dofmap.free
    loose = np.flatnonzero(~flat[free])                                                       # free indices
    if not loose.size:
        return np.zeros(0, dtype=np.int64)
    position = np.full(dofmap.n_free, -1, dtype=np.int64)
    position[loose] = np.arange(loose.size)
    r = dofmap._relations
    rows, cols, vals = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    if r is not None:
        moving = flat[r.slaves] | (used[r.slaves // width] & (r.slaves % width < 3))     # the slaves of the cells
        kept = moving[r.rows] & (position[r.cols] >= 0)
        rows, cols, vals = r.rows[kept], position[r.cols[kept]], r.vals[kept]
    nodes = free[loose] // width
    n, links = loose.size, np.searchsorted(np.unique(nodes), nodes)
    m = dofmap.n_dofs if r is None else r.size
    size = n + m + links.max() + 1                        # the dofs, the equations, the nodes: one graph
    graph = sp.coo_matrix((np.ones(rows.size + n), (np.concatenate([cols, np.arange(n)]),
                                                   np.concatenate([n + rows, n + m + links]))), shape=(size, size))
    _, group = connected_components(graph, directed=False)
    checked = []
    for g in np.unique(group[:n]):
        mine = np.flatnonzero(group[:n] == g)
        inside = group[cols] == g
        equations, row = np.unique(rows[inside], return_inverse=True)
        names = [owner for node in np.unique(nodes[mine]) for owner in references.get(int(node), [])] + \
            [owners[k] for k in equations]
        names = [name for name in dict.fromkeys(names) if name.startswith("connection")]
        if not names:
            continue                                         # relations alone (`Setup.constraint`): not looked at here
        T = np.zeros((max(equations.size, 1), mine.size))
        T[row, np.searchsorted(mine, cols[inside])] = vals[inside]
        norms = np.linalg.norm(T, axis=0)
        norms = np.where(free[loose[mine]] % width >= 3, np.maximum(norms, arms[nodes[mine]]), norms)
        scale = np.where(norms > 0.0, norms, 1.0)
        _, values, right = np.linalg.svd(T / scale, full_matrices=T.shape[0] < T.shape[1])     # every right vector
        missing = mine.size - int((values > _FREE).sum())
        if missing:
            motion = right[-1] / scale
            motion = motion / motion[np.argmax(np.abs(motion))]
            shown = [f"node {nodes[mine[k]]} {_NAMES[free[loose[mine[k]]] % width]} {motion[k]:.3g}"
                     for k in np.flatnonzero(np.abs(motion) > 1e-6)]
            raise ValueError(f"{', '.join(names)}: the tied nodes leave {missing} motion{'s' * (missing > 1)} of the "
                             f"reference node free, e.g. {', '.join(shown[:6])}{', ...' * (len(shown) > 6)}: the "
                             "system would be singular. The nodes are aligned (a rotation about their line), or a "
                             "single node, or a component is left out of components=; tie more nodes, not on one "
                             "line, add the component, or hold this motion by a displacement of the reference node")
        checked.append(free[loose[mine]])
    return np.concatenate(checked) if checked else np.zeros(0, dtype=np.int64)


def moved(topology, nodes) -> None:
    """Refuse the coordinates ``nodes`` [n_nodes, 2 or 3] that change the offsets x_i - x_r of a connection of
    ``topology`` (`Structure.with_nodes`): its arms, its weights ``"area"`` and its relations are those of the build,
    the displacements themselves would be wrong. Traced coordinates (``jax.grad``, ``jax.jit``) cannot be compared:
    said at WARNING level. The translation along the axis of an axisymmetric model has no arm."""
    tied = [d for d in (topology.declarations or {}).values() if d.kind == "connection"]
    if not tied or "axisymmetric" in topology.hypotheses:
        return
    names = [d.name for d in tied]
    if isinstance(nodes, jax.core.Tracer):
        _log.warning("with_nodes: the arms and the weights of the connections %s stay those of the build: the result "
                     "and its derivative are right only for coordinates that leave their nodes at the same place from "
                     "their reference node; else build the model again on the moved mesh", names)
        return
    dim = topology.dofmap.dimension
    old, new = np.asarray(topology.mesh.nodes)[:, :dim], np.asarray(nodes, dtype=np.float64)[:, :dim]
    changed = []
    for d in tied:
        mine, reference = d.found["nodes"], d.found["reference"]
        before, after = old[mine] - old[reference], new[mine] - new[reference]
        scale = max(float(np.abs(old[mine]).max()), float(np.abs(new[mine]).max()), float(np.abs(before).max()))
        if np.abs(after - before).max() > 1e-12 * scale:
            changed.append(d.name)
    if changed:
        raise ValueError(f"with_nodes: the nodes of the connections {changed} move from their reference nodes, and "
                         "their arms and weights are those of the build: the relations would be those of the former "
                         "shape; build the model again on the moved mesh (dataclasses.replace(mesh, nodes=...), "
                         "Setup.from_mapping(setup.to_mapping(), mesh).build()), or move only the other nodes")


def area(mesh, facets: np.ndarray, nodes: np.ndarray, dim: int) -> np.ndarray:
    """The weights ``int N_a dS`` of ``nodes`` over the facets ``facets`` (rows (cell, side) [f, 2]) of ``mesh``, [n]:
    the consistent share of the area of each node (a uniform pressure loads node a with ``-p int N_a n dS``; here
    the scalar measure). In plane, the length per unit thickness. Computed once on the host (JAX on the CPU), in a
    traced function too (a setup declared under ``jax.jit``)."""
    weights = np.zeros(mesh.n_nodes)
    with jax.ensure_compile_time_eval():
        for facet_type, conn, _ in _facet_blocks(mesh.cells, facets):
            ref = reference_element(facet_type)
            coords = jnp.asarray(mesh.nodes[conn][..., :dim])
            geometry = segment.geometry if ref.dim == 1 else surface.geometry
            measure = jax.vmap(lambda x, g=geometry, r=ref: g(r, x, None)[0] if r.dim == 1 else g(r, x)[0])(coords)
            np.add.at(weights, conn.ravel(), np.asarray(jnp.einsum("qa,fq->fa", ref.N, measure)).ravel())
    return weights[nodes]
