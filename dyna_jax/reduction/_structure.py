"""What a reduction takes of a `model.Structure`, on the host (NumPy and SciPy, without derivative): the rows of the
pairs on the free dofs, the loads per unit value and the couplings of the imposed displacements, the projections of
the initial velocities, the kept nodes, the masters held of the supports driven by a force, the refusals of the
contacts, and the products by blocks of columns (task RB1: the parts of ``analysis.reduced_model`` that
`reduction.static_basis` and `reduction.reduce` share)."""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from dyna_jax.linalg.backends import _BACKENDS, _host_default, _where, get_backend
from dyna_jax.model import contact as _contact
from dyna_jax.model._regions import regions_of
from dyna_jax.model.structure import _LOADS, _amplitudes

#: Right-hand sides per block of the solves of `reduction.static_basis` (the memory of a block, n x CHUNK floats).
CHUNK = 256
#: Columns per block of `products` (X^T A X): A X of a block is computed by a thread (SciPy's sparse product releases
#: the GIL, but runs on one core), at most `THREADS` blocks at once (the memory of THREADS x n x COLUMNS floats), and
#: the upper triangle of its block of X^T A X by BLAS. On a matrix of the pin-disc's size (332 000 dofs, 78 terms per
#: row) and 1379 columns, on one socket of 20 cores (03/12): 23.4 s by blocks of 256 in series, 7.4 s so.
COLUMNS = 128
THREADS = 8


def concrete(trees, message: str) -> None:
    """Raise ValueError(``message``) when a leaf of ``trees`` is traced by JAX (``jax.jit``, ``jax.vmap``,
    ``jax.grad``): what is computed on the host takes concrete values (the steps of a reduction, ``cache=``)."""
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(trees)):
        raise ValueError(message)


def check_contacts(structure, what: str, names=None) -> None:
    """Refuse the contacts (those named in ``names``, or all) that a reduction does not take: not rows of the
    displacements (large sliding, quadratic facets), or of method ``"lagrange"``; and a structure with rotational dofs
    (task T04.3; its beams, T04.6, and shells, T04.4, too), whose static modes and projections read the dofs of a node
    as its translations."""
    if structure.dofmap.dofs_per_node == 6:
        raise ValueError(f"{what}: this structure has rotational dofs (springs with rx=, ry=, rz=, masses with "
                         "inertia_x=, inertia_y=, inertia_z=, beams or shells), which a reduced model does not take "
                         "yet: project on the modes yourself (analysis.modal_analysis, then Phi^T K Phi) or analyse "
                         "the structure")
    for p in structure.topology.contacts:
        if names is not None and p.contact not in names:
            continue
        if p.rows is None:
            why = "sliding='large'" if p.sliding == "large" else \
                f"facets {p.segment.name} against {p.master_type or 'a rigid'}"
            raise ValueError(f"{what}: the contact {p.contact!r} ({why}): a reduced model takes the contacts whose "
                             "relative motion is constant rows of the displacements, small sliding on the linear "
                             f"facets {list(_contact._LINEAR)} (the static modes K^-1 G^T)")
        if p.method == "lagrange":
            raise ValueError(f"{what}: the contact {p.contact!r} is of method 'lagrange': the Lagrange multipliers of "
                             "a reduced model are deferred by the decision docs/decisions/2026-11-27-pin-disc.md; take "
                             "method='penalty' or 'augmented'")


def held(structure, what: str) -> None:
    """Refuse a structure left free by its supports (K singular), unless the forces of its supports driven
    by a force hold it with the contact (``Structure.topology.drive_holds``: their masters held, `masters`)."""
    if structure.topology.unheld is not None and not structure.topology.drive_holds:
        raise ValueError(f"{what}: {structure.topology.unheld}: the static modes need K invertible")


def host_backend(backend, what: str):
    """The backend given to the factorization on the host (`linalg.get_backend`), refused when it runs on the GPU;
    None for ``backend=None`` (the default of the host for the size, `linalg.backends._host_default`; a backend of the
    GPU named by ``DYNA_JAX_SOLVER`` refused here, before the computation)."""
    if backend is None:
        _host_default(0)
        return None
    impl = get_backend(backend)
    if _where(impl) == "device":
        hosts = [name for name, b in sorted(_BACKENDS.items()) if _where(b) == "host"]
        raise ValueError(f"{what}: backend={backend!r} is a backend of the GPU, but the static modes are computed on "
                         f"the host (one factorization of K, its solves): take a backend of the host, {hosts}")
    return impl


def rows(structure, names=None) -> sp.csc_matrix:
    """G on the free dofs [n_pairs d, n_free] (SciPy CSC): the rows of the relative motion of the pairs
    (`model.contact._relative_rows`) of the contacts named in ``names`` (all for None), in their order, on the free
    dofs (with linear relations, G T: those of the independent dofs); the zeros of the master nodes of a shape function
    0 at the pair dropped."""
    dofmap, d = structure.dofmap, structure.dofmap.dofs_per_node
    if not structure.topology.contacts or (names is not None and not names):      # none named: none read
        return sp.csc_matrix((0, dofmap.n_free))
    G = _contact._relative_rows(structure).tocsr()
    if names is not None:
        chosen, first = [], 0
        for p in structure.topology.contacts:
            if p.contact in names:
                chosen.append(np.arange(d * first, d * (first + p.slave.size)))
            first += p.slave.size
        G = G[np.concatenate(chosen)] if chosen else G[:0]
    G = (G[:, dofmap.free] if dofmap._relations is None else G @ dofmap._transform()).tocsc()
    G.eliminate_zeros()
    return G


def load_keys(structure, params: dict, what: str) -> tuple:
    """``(loads, lifts)``: the keys of the values of the declarations that load the model (`model.structure._LOADS`,
    linear in their values: one static response per value), in their order, and those of the imposed displacements
    among them (the values x, y, z of the displacements and the second members of the linear relations: liftings; the
    forces of a support driven by a force are loads); each one a number (refused otherwise)."""
    loads, lifts = [], []
    for d in (structure.topology.declarations or {}).values():
        if d.kind not in _LOADS:
            continue
        for keyword in _amplitudes(d):                    # the phase of a load: a value of a harmonic analysis
            key = f"{d.name}.{keyword}"
            if np.ndim(params[key]) != 0:
                raise ValueError(f"{what}: the load value {key!r} is a field: a reduced model holds one static "
                                 "response per load value, which is then a number (declare one load per region whose "
                                 "value is a number)")
            loads.append(key)
            if (d.kind == "displacement" and keyword in "xyz") or d.kind == "constraint":
                lifts.append(key)                   # not a force of a support driven by a force: x_force, ...
    return tuple(loads), tuple(lifts)


def velocity_keys(structure, params: dict) -> tuple:
    """The keys of the values of the initial velocities (``Setup.initial_velocity``) that are numbers, in their order
    (one projection on the basis per value); a field is not projected (its transient refuses it)."""
    return tuple(dict.fromkeys(key for key, _ in structure.topology.velocities if np.ndim(params[key]) == 0))


def load_columns(structure, params: dict, loads: tuple) -> np.ndarray:
    """F [n_free, n_loads] (NumPy): the load on the free dofs per unit value of each load value (`model.Structure.load`
    is linear in them: its derivative), -K_fp L for an imposed displacement (L its lifting)."""
    if not loads:
        return np.zeros((structure.dofmap.n_free, 0))
    at = jnp.stack([jnp.asarray(params[key], jnp.float64) for key in loads])

    def load(v):
        return structure._load({**params, **dict(zip(loads, v))})

    return np.asarray(jax.jacfwd(load)(at))


def units(structure, params: dict, keys: tuple, field) -> jax.Array:
    """[len(keys), n_nodes, d]: the nodal field ``field(params)`` (linear in the values of ``keys``) of each value of
    ``keys`` at 1, the others at 0 (its derivative)."""
    at = jnp.stack([jnp.asarray(params[key], jnp.float64) for key in keys])
    unit = jax.jacfwd(lambda v: field({**params, **dict(zip(keys, v))}))(at)        # [n_nodes, d, n_keys]
    return jnp.moveaxis(unit, -1, 0)


def couplings(structure, params: dict, lifts: tuple, damping: bool) -> tuple:
    """``(inertia, damped)`` [n_free, n_lifts] (NumPy): the inertia and the damping force of the lifting of each imposed
    displacement at 1 on the free dofs, M L and C L (the coupling of the accelerations and velocities of the
    prescribed dofs; None without lifting, ``damped`` None without damping)."""
    if not lifts:
        return None, None
    dofmap = structure.dofmap
    unit = units(structure, params, lifts, structure._lifting)          # [n_lifts, n_nodes, d]
    inertia = np.asarray(jax.vmap(lambda L: dofmap._project(structure._inertia(params, L)))(unit)).T
    damped = None
    if damping:
        damped = np.asarray(jax.vmap(lambda L: dofmap._project(structure._damping_force(params, L)))(unit)).T
    return inertia, damped


def momenta(structure, params: dict, velocities: tuple):
    """M V on the free dofs [n_free, n_velocities] (NumPy), V the initial velocity of each value of ``velocities`` at 1
    (`model.Structure._velocity`, linear in them; the consistent mass): its projection on a basis B is B^T M V; None
    without initial velocity."""
    if not velocities:
        return None
    unit = units(structure, params, velocities, structure._velocity)
    dofmap = structure.dofmap
    return np.asarray(jax.vmap(lambda V: dofmap._project(structure._inertia(params, V)))(unit)).T


def starts(structure, params: dict, lifts: tuple):
    """M S on the free dofs [n_free, n_lifts] (NumPy), S what the free dofs take at the start of a transient at rest
    when each imposed displacement is at 1 (`model.Structure._free`: a node held along one direction of a frame starts
    moved along it, without a motion across it): its projection on a basis B is B^T M S; None without imposed
    displacement or without support in a frame."""
    if not lifts or structure.topology.tangents is None:
        return None
    dofmap = structure.dofmap

    def start(L):
        return dofmap._project(structure._inertia(params, dofmap.expand(structure._free(jnp.zeros_like(L), L))))

    return np.asarray(jax.vmap(start)(units(structure, params, lifts, structure._lifting))).T


def lifted(structure, params: dict, lifts: tuple, damping: bool):
    """``(L^T K L, L^T M L, L^T C L)`` [n_lifts, n_lifts] (NumPy; the last None without damping), L the lifting of each
    imposed displacement at 1 on every dof (the consistent mass): with the couplings B^T K L, B^T M L and B^T C L, the
    energy of the reduced motion u = sum_j v_j L_j + B q and the work of the supports that move; None without imposed
    displacement."""
    if not lifts:
        return None
    unit = units(structure, params, lifts, structure._lifting)

    def gram(apply):
        applied = jax.vmap(apply)(unit)                                    # [n_lifts, n_nodes, d]
        out = np.asarray(jnp.einsum("inc,jnc->ij", unit, applied))
        return 0.5 * (out + out.T)

    return (gram(lambda L: structure._internal_force(params, L)),
            gram(lambda L: structure._inertia(params, L)),
            gram(lambda L: structure._damping_force(params, L)) if damping else None)


def masters(structure) -> np.ndarray:
    """The free dofs of the masters of the supports driven by a force when those forces and the contact alone hold a
    body (``Structure.topology.drive_holds``; a master that is the slave of another relation: the free dofs it
    reaches), sorted; none otherwise (int64 [k])."""
    t, dofmap = structure.topology, structure.dofmap
    if not t.drive_holds:
        return np.zeros(0, dtype=np.int64)
    d = dofmap.dofs_per_node
    return np.unique(np.concatenate([dofmap._reached([d * master + column]) for _, _, column, master in t.driven]))


def kept(structure, keep, what: str) -> tuple:
    """``(nodes, dofs, slots, mixing)``: the kept nodes (sorted: the support of the contacts, the nodes of the forces,
    of the pressures and of the supports driven by a force, and ``keep``: a region, or ``"all"``), their free dofs
    (free indices, in the order of the nodes) and the positions of these in the flat field [n_kept * d] of the kept
    nodes; ``mixing`` None. With linear relations, ``dofs`` the free dofs that the dofs of the kept nodes reach
    (sorted: a slave reaches its masters), ``slots`` the positions of the dofs that reach one, and ``mixing`` their
    rows of T on ``dofs`` (SciPy CSR [n_slots, n_dofs]): the rows kept of the basis are ``mixing`` times those of
    ``dofs``."""
    t, dofmap = structure.topology, structure.dofmap
    if isinstance(keep, str) and keep == "all":
        nodes = np.arange(dofmap.n_nodes)
    else:
        pieces = [p.support.ravel() for p in t.contacts]
        pieces += [np.asarray(nodes).ravel() for _, nodes, _ in t.forces]
        pieces += [np.asarray(nodes).ravel() for _, _, nodes, _ in t.pressures]
        pieces += [np.asarray(nodes).ravel() for _, nodes, _, _ in t.driven]
        if keep is not None:
            pieces.append(regions_of(structure.mesh, structure.tree).nodes(keep, f"{what}: keep"))
        nodes = np.unique(np.concatenate(pieces)) if pieces else np.zeros(0, dtype=np.int64)
        nodes = nodes[nodes >= 0]
    d = dofmap.dofs_per_node
    dofs = (d * nodes[:, None] + np.arange(d)).ravel()
    if dofmap._relations is None:
        index = dofmap.index[dofs]
        slots = np.flatnonzero(index >= 0)
        return nodes.astype(np.int64), index[slots], slots, None
    rows_of_T = dofmap._transform()[dofs].tocsr()          # with linear relations, the rows of T there
    slots = np.flatnonzero(np.diff(rows_of_T.indptr))
    free = np.unique(rows_of_T.indices)
    mixing = rows_of_T[slots][:, free].tocsr()
    return nodes.astype(np.int64), free, slots, mixing


def products(A, X) -> np.ndarray:
    """X^T A X [c, c], exactly symmetric (A a symmetric matrix [n, n], SciPy sparse or NumPy; X [n, c]), by blocks of
    `COLUMNS` columns: A X of a block on a thread (a sparse A; at most `THREADS` blocks at once), its rows of the upper
    triangle X[:, :stop]^T (A X), the lower triangle its transpose (the diagonal block symmetrized)."""
    c = X.shape[1]
    out = np.empty((c, c))
    starts = range(0, c, COLUMNS)
    threads = max(1, min(THREADS, len(os.sched_getaffinity(0)), len(starts))) if sp.issparse(A) else 1

    def product(start):
        return np.asarray(A @ X[:, start:start + COLUMNS])

    def triangle(start, AX):
        stop = min(start + COLUMNS, c)
        out[:stop, start:stop] = X[:, :stop].T @ AX
        out[start:stop, :start] = out[:start, start:stop].T
        diagonal = out[start:stop, start:stop]
        out[start:stop, start:stop] = 0.5 * (diagonal + diagonal.T)

    if threads == 1:
        for start in starts:
            triangle(start, product(start))
        return out
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for start in starts:
            pending.append((start, pool.submit(product, start)))
            if len(pending) == threads:
                first, future = pending.popleft()
                triangle(first, future.result())
        while pending:
            first, future = pending.popleft()
            triangle(first, future.result())
    return out
