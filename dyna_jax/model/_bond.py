"""The equations of the bonds (`Setup.bond`): two surfaces meshed apart tied node to surface, written on the host at
the build as linear relations between dofs (decisions ``docs/decisions/2026-12-03-linear-constraints.md``,
``2026-12-13-bond.md``, ``2026-12-13-bond-shells.md`` and ``2026-12-14-bond-picked.md``).

**The projection** is that of the contact (`model.contact._nearest_points`): each node s of the slave facets on the
nearest facet of the master, at the parent coordinates xi_s. A node just beyond a free edge of the master (the circle
meshed twice: less than `_EDGE` of the facet of the master and less than half a cell of the slave, `_HALF`) is tied to
the nearest point of that edge, a farther one is not tied.

**The equations.** The node follows the point of the master that it projects on, u_s = sum_a N_a(xi_s) u_a on each
component tied. Where it is at an offset e = x_s - sum_a N_a x_a from that point (two surfaces apart, or a curved one
meshed twice), a rigid arm joins them and turns, at the first order:

    u_s = sum_a N_a u_a + theta x e + n sum_ij P_ij (theta_i - theta_j) . ((x_j - x_i) x n) / 8

**theta, the rotation of the arm**, must not jump from one facet of the master to the next: a jump times e, between two
slave nodes, stretches the slave cell between them, and the interface stays too stiff however fine the meshes (two quad4
shells one thickness apart: 40 % with 1.6 slave cells per facet, 85 % with 5). The gradient of a linear facet jumps.
So (`_arms`):

- **shells** give the rotations of their nodes: (sum_a N_a theta_a + theta_s) / 2 between two shells, each turning its
  half of the arm, as the fibres of their thickness; sum_a N_a theta_a for the nodes of a solid on a shell, theta_s for
  those of a shell on a solid (the arm is then the fibre of the one shell);
- **between solids, a master of linear facets** gives to each node the mean of the rotations of its facets there
  (`_smoothed`), interpolated by N_a;
- **between solids, a master of quadratic facets** gives the gradient of the facet at xi_s, whose jumps vanish with the
  mesh (`_blocks`): theta = w - n (n . w) / 2, w = sum_alpha a^alpha x u_,alpha, a^alpha the dual tangents of the
  facet, u_,alpha = sum_a N_a,alpha u_a, n its normal (in plane theta = w, along z).

In the first two the component of theta along n is always that of the facet in its plane, n (n . w) / 2 (that of the
nodes of a shell is held by the drilling penalty alone).

**The last term** is there when one side is a shell and the facets of the master are linear: the deflection of a facet
between its nodes, from their rotations (P_ij = 1 at the middle of the edge ij, 0 on the others: the beam whose ends
turn, the linked interpolation). Without it a slave finer than its master is bent along the polygon of the facets: the
two shells above 4 % too stiff (1.6), 24 % (3 and more), and one on a hex8 of its thickness, without any offset, 23 %.

**What remains**: the deflection of a slave shell is given by the master, and a thin cell asks no shear strain, its mean
rotation equal to the slope of its nodes: between two clamped ends, one equation more than the slave has rotations. A
slave finer than a few cells of the master locks there (10 on 6 cells, t = 0.001: 0.07 of the work), a coarser one, up
to 1.7 times, does not.

Every form is exact for a rigid motion: the six rigid motions of two bonded bodies have no energy, and the forces that
the nodes give the master (the transpose) have their resultant and their moment. Without offset and without shell the
relation is sum_a N_a u_a alone.

**Which equations hold, and the dof that each one eliminates** (`relations`). The dof of the slave node, when it is free
to be one. It is not when a displacement prescribes it, when another relation or another bond has it as its slave
already, or when the bonds close a cycle (four blocks around one edge): these equations fall on the masters, and
eliminate dofs of them. Which ones hold is decided on the surfaces in contact, u_s = sum_a N_a u_a alone (`_picked`): an
equation that the others give there (0 = 0: the fourth of a cycle, a support that crosses the bond) is left out, what it
asks of the values checked. Where several equations are linked, and any of them could be left out (more slave nodes held
than their masters have dofs, a face that a rigid connection carries), those that hold are combinations of them that the
choice does not change (`_balanced`): the round-off, the numbering of the nodes and the axes of the model would make
another one; apart, where these combinations would read many more free dofs, the choice stays (`_kept`). Two faces on
one rigid connection are the same case, read e apart (`_joined`). With that term it would read theta x e = 0 as soon as
e is above the round-off, which holds the slope of the first row of facets of the master: the interface of a clamped
model would be locked by an offset of 1e-3 of a cell. The equations that hold are written with the term: the rigid
motions stay exact, and the result continuous in e. The bonds are taken in the order of their names: that of the
declarations changes nothing, and no displacement is lost.

**Refused** (`_keeping`): masters whose meshes differ where the same slave nodes follow them, directly, around a cycle
or through a periodicity: the equations would lock their common edge (`_LOCKED`).
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import NamedTuple

import jax
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from dyna_jax.assembly.dofs import _Dependent, _SingularRelations
from dyna_jax.elements import reference_element
from dyna_jax.elements.reference import hypercube_linear, simplex_linear
from dyna_jax.model import _connections
from dyna_jax.model import contact as _contact

_log = logging.getLogger(__name__)

#: An offset below this fraction of the size of the slave facets is none (the round-off of the coordinates).
_NO_OFFSET = 1e-6
#: A node tied farther from the master than this fraction of the size of its facets is said at WARNING level...
_FAR = 0.5
#: ... and, with shells, than this number of times their half thicknesses, the distance of their middle surfaces when
#: their faces touch.
_THICK = 1.5
#: Two shells are said at WARNING level when the facets of the slave are longer than this number of times the distance
#: between the nodes of the master (the first; the second when both have quadratic facets): the nodes of the master in
#: between are tied to nothing. A panel of two skins of t = 0.02, clamped all around, its work over the exact one: quad4
#: on quad4, 1.71 times 1.004, 1.85 times 1.02, twice 1.17 and 1.27; quad8 on quad4, 1.85 times 1.006, twice 1.15; quad4
#: on quad8, 1.78 times 1.01, twice 1.23; quad8 on quad8, 2.7 times 1.009, 3 times 1.03 and 1.11, 4 times 1.33.
_COARSE = (1.75, 2.8)
#: A node beyond a free edge of the master by less than this fraction of the size of its facet there is tied to that
#: edge (the node of a circle meshed twice, outside the chord of the other mesh by h^2 / 8 R).
_EDGE = 0.1
#: ... and by less than this fraction of the distance to its nearest neighbour on the slave facets (`_spacing`): the
#: edge of the master is read at the nearest row of slave nodes. Without it, the support of a fine plate that
#: overhangs a coarse pad moves by several rows. Just below a half: at half a cell every node is free, whatever the
#: round-off.
_HALF = 0.499
#: A dof of a master that weighs less than this in what the other relations leave of an equation is not eliminated by it
#: (`_picked`): the support of a slave node just off a held edge of the master would hold the next row of nodes. (A
#: corner in L held by two bonds e apart passes it at e = 0.07 of a cell: a jump of 1 % at 4 cells, 0.16 % at 8.)
_WEAK = 0.1
#: A coefficient between two linked equations below this one is the round-off of a zero (`_balanced`).
_LINKED = 1e-10
#: A combination of linked equations that changes what those picked impose on the free dofs by more than this fraction
#: of their coefficients (their offsets make them differ: `_kept`)...
_SAME = 1e-9
#: ... is taken when it reads at most this many times the free dofs that they read. Two lengths of a tube of 12 and 18
#: sides in a frame, 1.2 to 1.33: the bond open by 2.9 % of their interference, 13 % with those picked; a face carried
#: by a rigid connection 0.05 cell apart, 1.7, 4.2 and 12 with 20, 63 and 221 nodes (2.6 GB to build the last, 80 GB
#: with 825 nodes); a skin whose corners meet held nodes of the master, 8.8 (it would open there).
_WIDER = 1.5
#: The residual, per unit of motion, above which equations hold a motion of a master (`_keeping`): 0.24 for two
#: masters of 2 and 3 cells along their common edge, twice the shift of their nodes, in cells, for masters almost alike.
_LOCK = 0.05
#: The values that an equation left out asks of two faces agree when they differ by less than this fraction of them.
_JUMP = 1e-3
#: ... plus this fraction of what is given along any other direction (the digits of a file), plus this one of what the
#: equation may read on the free dofs that the ends given do not determine (`_parted`): two lengths of a tube of 12 and
#: 18 sides, one interference on both, are refused at a quarter; with 2 % more on one, accepted at 1.
_ROUND, _LOOSE = 1e-6, 0.5
#: A motion that the values given give by less than this fraction (squared) of the largest is not given (`_ends`).
_FITTED = 1e-8
#: The entries (equations times dofs) of the largest dense block factorized (`_picked`): 2 025 equations on 1 681 dofs
#: (one component of a slave face of 2 025 nodes, all prescribed) are below, the whole build 8 to 13 s.
_DENSE = 4_000_000
#: The condition number (norm 1) of the equations that fall on the masters above which their offsets are refused
#: (`_inverse`).
_CONDITION = 1e6
_LOCKED = ("would lock the edge where their masters meet, whose meshes differ there (it could move as a straight line "
           "only); declare one bond for both, slave=[...] and master=[...]: each node then follows the nearest master "
           "alone, or give these masters the same nodes along that edge")


#: The fields of `Bond` with one entry per node tied.
_PER_NODE = ("slave", "master", "N", "dN", "offset", "size", "span", "blocks", "over", "joint", "facet", "skin",
             "hinge", "coarse")


class Bond(NamedTuple):
    """What the pairing of one bond gives, on the host: its ``name``, the ``components`` that it ties (letters of
    "xyz"), the nodes tied ``slave`` [s], the nodes of their master facets ``master`` [s, n], the weights ``N`` [s, n]
    and their parent derivatives ``dN`` [s, n, k], their ``offset`` [s, D] (zero below `_NO_OFFSET`), the ``size`` [s]
    of the facets of each and ``span`` [s] of its master facet, the coefficients ``blocks`` [s, D, n, D] of the master
    nodes (the motion of the point of the facet, `_blocks`; without the rotation of the offset where ``arms`` has
    it), ``over`` [s] how far each is beyond a free edge of the master (zero inside), the slave nodes ``beyond`` the
    master, not tied by this bond, and how many of them are tied ``elsewhere``, by another one (`settled`), the
    ``facets`` [m, n] of the master and their ``kind``, and how many of the nodes tied lie on the ``joint`` of several
    pieces of the master (facets that share no node).

    With a shell, or on linear facets (`_arms`): the ``facet`` [s] that each node follows, the facets that are
    ``shells`` (bool [m]), ``arms`` the CSR matrix [s D, 6 n_nodes] of what the rotations add to sum_a N_a u_a, on the
    columns 6 node + (0, 1, 2 the translations; 3, 4, 5 the rotations), None where they add nothing or where ``blocks``
    has it (solids on quadratic facets). ``skin`` [s]:
    the slave nodes of shells; ``hinge`` [s]: those whose shells have no facet tied by all its nodes; ``coarse`` [s]:
    how many times longer than the distance between the nodes of the master shell the facets of the slave shell are,
    zero below `_COARSE`."""

    name: str
    components: str
    slave: np.ndarray
    master: np.ndarray
    N: np.ndarray
    dN: np.ndarray
    offset: np.ndarray
    size: np.ndarray
    span: np.ndarray
    blocks: np.ndarray
    over: np.ndarray
    beyond: np.ndarray
    elsewhere: int
    facets: np.ndarray
    kind: str
    joint: np.ndarray
    facet: np.ndarray
    shells: np.ndarray
    arms: sp.csr_matrix | None
    skin: np.ndarray
    hinge: np.ndarray
    coarse: np.ndarray


# ------------------------------------------------------------------------------------------- the pairing
def projected(declaration, cells: dict, nodes: np.ndarray, scale: float, reference) -> Bond:
    """The pairing of the bond ``declaration`` of a ``Setup`` (its slave and master facets, rows (cell, side)) on the
    initial coordinates ``nodes`` [n_nodes, D], ``scale`` the size of the mesh, ``reference(type)`` the reference
    element of a facet type. A node beyond a free edge of the master is tied to the nearest point of this edge when it
    is at less than `_EDGE` of the size of the master's facet and at less than `_HALF` of its distance to the next node.
    Refused: no node that projects on the master, a facet without size or area."""
    label = f"bond {declaration.name!r}"
    kind, facets, _ = _contact._facet_surface(cells, declaration.found["slave"], label, "slave")
    m_kind, m_facets, _ = _contact._facet_surface(cells, declaration.found["master"], label, "master")
    tolerance = _contact.GAP_TOLERANCE * scale
    ref, m_ref = reference(kind), reference(m_kind)
    _contact._check_sizes(label, "slave", facets, nodes, tolerance, ref)
    held = np.unique(facets)
    found = _contact._nearest_points(label, nodes[held], m_ref, m_facets, nodes, scale)
    if not found.kept.any():
        raise ValueError(f"{label}: no node of its slave facets projects on the master surface: the two surfaces face "
                         "each other at the start (each node is tied to the point of the master it projects on)")
    size = _node_sizes(ref, facets, nodes)[held]
    chosen = m_facets[found.facet]
    span = _sizes(m_ref, chosen, nodes)
    offset = nodes[held] - found.point
    over = np.linalg.norm(offset - np.sum(offset * found.normal, axis=1)[:, None] * found.normal, axis=1)
    over[found.kept] = 0.0
    kept = found.kept | (over <= np.minimum(_EDGE * span, _HALF * _spacing(facets, nodes, tolerance)[held]))
    offset[found.distance <= np.maximum(_NO_OFFSET * size, tolerance)] = 0.0
    piece = _pieces(m_facets, nodes.shape[0])[m_facets[:, 0]][found.candidates]                        # [s, k]
    first = np.take_along_axis(piece, np.argmax(found.near, axis=1)[:, None], axis=1)
    joint = (found.near & (piece != first)).any(axis=1)
    components = declaration.given.get("components") or "xyz"[:nodes.shape[1]]
    ours, shells = (_of_shells(cells, declaration.found[which]) for which in ("slave", "master"))
    skin, area = (np.isin(held, facets[of]) for of in (ours, ours & np.isin(facets, held[kept]).all(axis=1)))
    coarse = size / span * (1.0 if _linear(m_ref) else 2.0)
    coarse[~(skin & shells[found.facet]) | (coarse <= _COARSE[0 if _linear(ref) or _linear(m_ref) else 1])] = 0.0
    bond = Bond(declaration.name, components, held[kept], chosen[kept], found.N[kept], found.dN[kept], offset[kept],
                size[kept], span[kept], None, over[kept], held[~kept], 0, m_facets, m_kind, joint[kept],
                found.facet[kept], shells, None, skin[kept], (skin & ~area)[kept], coarse[kept])
    blocks, arms = _turned(bond, nodes, bond.offset)
    return bond._replace(blocks=blocks, arms=arms)


def _of_shells(cells: dict, rows: np.ndarray) -> np.ndarray:
    """bool [f]: the facets ``rows`` (cell, side) that are shells, a face of which is the cell itself (its sides -1 and
    -2), in the order of `contact._facet_surface`."""
    (_, _, index), = _contact._facet_blocks(cells, rows)
    return rows[index, 1] < 0


def settled(bonds: tuple) -> tuple:
    """The ``bonds`` knowing each other: a node beyond the edge of a master (``over``) is tied to this edge only when no
    other bond ties it along one of the same components, to a facet that it projects on or to a nearer edge (two bonds
    side by side: the node follows the master that it faces, the edge of the other one stays free); the nodes beyond a
    master that another bond ties are counted (``elsewhere``)."""
    out = []
    for k, bond in enumerate(bonds):
        others = [b for j, b in enumerate(bonds) if j != k and set(b.components) & set(bond.components)]
        nearer = np.zeros(bond.slave.size, dtype=bool)
        for b in others:
            _, mine, theirs = np.intersect1d(bond.slave, b.slave, return_indices=True)
            ours, its = bond.over[mine], b.over[theirs]
            nearer[mine] |= (ours > its) | ((ours == its) & (ours > 0.0) & (b.name < bond.name))
        kept = ~nearer
        beyond = np.union1d(bond.beyond, bond.slave[nearer])
        mine = {name: getattr(bond, name)[kept] for name in _PER_NODE}
        arms = None if bond.arms is None else bond.arms[np.repeat(kept, bond.offset.shape[1])]
        out.append(bond._replace(**mine, beyond=beyond, arms=arms))
    tied = [(b.components, b.slave) for b in out]
    return tuple(b._replace(elsewhere=int(np.isin(b.beyond, np.concatenate(
        [np.zeros(0, dtype=np.int64), *(slave for j, (components, slave) in enumerate(tied)
                                        if j != k and set(components) & set(b.components))])).sum()))
        for k, b in enumerate(out))


def _sizes(ref, facets: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """[m]: the size of each of the ``facets`` [m, n] of type ``ref``, the mean length of its edges."""
    x = nodes[facets[:, :2 if ref.dim == 1 else 3 if _contact._simplex(ref) else 4]]
    return np.linalg.norm(x - np.roll(x, 1, axis=1), axis=-1).mean(axis=1)


def _node_sizes(ref, facets: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """[n_nodes]: the size of the smallest facet of each node (`_sizes`; inf off the facets)."""
    out = np.full(nodes.shape[0], np.inf)
    np.minimum.at(out, facets.ravel(), np.repeat(_sizes(ref, facets, nodes), facets.shape[1]))
    return out


def _spacing(facets: np.ndarray, nodes: np.ndarray, tolerance: float) -> np.ndarray:
    """[n_nodes]: the distance of each node to the nearest other one (beyond ``tolerance``) of its ``facets`` [m, n]:
    the shortest edge at the node, half of it where the edges have a middle node (inf off the facets)."""
    x = nodes[facets]
    apart = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)                                        # [m, n, n]
    out = np.full(nodes.shape[0], np.inf)
    np.minimum.at(out, facets, np.where(apart > tolerance, apart, np.inf).min(axis=2))
    return out


def _pieces(facets: np.ndarray, n: int) -> np.ndarray:
    """[n]: the label of the piece of surface (facets connected by their nodes) of each node; a node of no facet is a
    piece of its own."""
    rows = np.repeat(facets[:, :1], facets.shape[1], axis=1).ravel()
    return connected_components(sp.coo_matrix((np.ones(rows.size), (rows, facets.ravel())), shape=(n, n)),
                                directed=False)[1]


def _blocks(N: np.ndarray, dN: np.ndarray, y: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """[s, D, n, D]: the coefficients of the motion of a point attached to a facet of nodes ``y`` [s, n, D] at
    ``offset`` [s, D] from its point of shape functions ``N`` [s, n] and derivatives ``dN`` [s, n, k]: u = sum_a N_a u_a
    + theta x offset, theta the rotation of the facet (see the module)."""
    s, n, D = y.shape
    out = N[:, None, :, None] * np.eye(D)[None, :, None, :]
    turning = np.flatnonzero(offset.any(axis=1))
    if not turning.size:
        return out
    e = offset[turning]
    b, normal = _gradients(dN[turning], y[turning])                                    # w = sum_a b_a x u_a
    if D == 2:                                                      # theta (along z) x e = theta (-e_y, e_x)
        out[turning] += np.einsum("si,saj->siaj", np.stack([-e[:, 1], e[:, 0]], 1), np.stack([-b[..., 1], b[..., 0]],
                                                                                            -1))
        return out
    half, skew = np.eye(3) - 0.5 * normal[:, :, None] * normal[:, None, :], _connections.skew           # theta = half w
    out[turning] -= np.einsum("sij,sjk,sakl->sial", skew(e), half, skew(b))                     # theta x e = -e x theta
    return out


def _gradients(dN: np.ndarray, y: np.ndarray) -> tuple:
    """``(b, normal)``: the gradients b_a = sum_alpha a^alpha N_a,alpha [s, n, D] of the shape functions along facets of
    nodes ``y`` [s, n, D], from their parent derivatives ``dN`` [s, n, k] (a^alpha the dual tangents: w = sum_a b_a x
    u_a), and the unit normals [s, 3] (None in plane)."""
    tangents = np.einsum("sak,sai->ski", dN, y)                                                       # [s, k, D]
    metric = np.einsum("ski,sli->skl", tangents, tangents)
    dual = np.einsum("skl,sli->ski", np.linalg.inv(metric), tangents)                                 # a^alpha
    b = np.einsum("sak,ski->sai", dN, dual)
    if y.shape[2] == 2:
        return b, None
    normal = np.cross(tangents[:, 0], tangents[:, 1])
    return b, normal / np.linalg.norm(normal, axis=1)[:, None]


def _turned(bond: Bond, nodes: np.ndarray, offset: np.ndarray) -> tuple:
    """``(blocks, arms)`` of the ``bond`` at the coordinates ``nodes`` [n_nodes, D] and the ``offset`` [s, D] of its
    slave nodes: where no shell is tied and the facets of the master are quadratic, the rotation of the offset is that
    of the facet (`_blocks`); elsewhere it is read at nodes (`_arms`), and ``blocks`` hold sum_a N_a u_a alone."""
    at_nodes = bond.skin | bond.shells[bond.facet] | _linear(reference_element(bond.kind))
    blocks = _blocks(bond.N, bond.dN, nodes[bond.master], np.where(at_nodes[:, None], 0.0, offset))
    return blocks, _arms(bond, nodes, offset * at_nodes[:, None]) if at_nodes.any() else None


def _linear(ref) -> bool:
    """Whether the facet type ``ref`` has its corners as only nodes (two-node segment, tri3, quad4)."""
    return ref.family in (hypercube_linear, simplex_linear)


def _arms(bond: Bond, nodes: np.ndarray, offset: np.ndarray) -> sp.csr_matrix | None:
    """[s D, 6 n_nodes]: what the rotations of the two surfaces add to sum_a N_a u_a (see the module), on the columns 6
    node + (0, 1, 2 the translations; 3, 4, 5 the rotations): theta x e, e the ``offset`` [s, D], and where one side is
    a shell the deflection of the linear facets of the master between their nodes. None where there is nothing to
    add."""
    ref, own = reference_element(bond.kind), bond.shells[bond.facet]
    bent = (bond.skin | own) & _linear(ref)
    if not (bent.any() or offset.any()):
        return None
    N, count, y = bond.N, nodes.shape[0], nodes[bond.master]
    if nodes.shape[1] == 2:                                                         # theta_z x e = theta (-e_y, e_x)
        turning = np.einsum("si,sa->sia", np.stack([-offset[:, 1], offset[:, 0]], axis=1), N)[..., None]
        return (_entries(turning, bond.master, [5], count) @ _smoothed(ref, bond.facets, nodes)).tocsr()
    b, normal = _gradients(bond.dN, y)
    skew, across = _connections.skew, normal[:, :, None] * normal[:, None, :]                              # n n^T
    lever = -np.einsum("sij,sjk->sik", skew(offset), np.eye(3) - across)                    # theta x e = -e x theta
    share = np.where(bond.skin, np.where(own, 0.5, 1.0), 0.0)[:, None, None]        # the part that the slave turns
    turning = np.einsum("sik,sa->siak", lever * (1.0 - share), N)
    if bent.any():
        k = N.shape[1]
        for i, j in zip(range(k), np.roll(range(k), -1)):
            # 1 at the middle of the edge ij, 0 on the others
            bubble = 4.0 * N[:, i] * N[:, j] / (1.0 if k == 3 else np.maximum(N[:, i] + N[:, j], 1e-300))
            arc = np.cross(y[:, j] - y[:, i], normal) * (bent * bubble / 8.0)[:, None]
            turning[:, :, i] += normal[:, :, None] * arc[:, None, :]
            turning[:, :, j] -= normal[:, :, None] * arc[:, None, :]
    out = _entries(lever[:, :, None] * share[..., None], bond.slave[:, None], [3, 4, 5], count)
    out = out + _entries(turning * own[:, None, None, None], bond.master, [3, 4, 5], count)
    if not own.all() and turning[~own].any():
        rotations = _smoothed(ref, bond.facets[~bond.shells], nodes)
        out = out + _entries(turning * ~own[:, None, None, None], bond.master, [3, 4, 5], count) @ rotations
    about = -0.5 * np.einsum("sij,sjk,sakl->sial", skew(offset), across, skew(b))            # the part n (n . w) / 2
    return (out + _entries(about, bond.master, [0, 1, 2], count)).tocsr()


def _smoothed(ref, facets: np.ndarray, nodes: np.ndarray) -> sp.csr_matrix:
    """[6 n_nodes, 6 n_nodes]: the rotation of a surface at each of its nodes (the rows 6 node + (3, 4, 5)), from its
    translations: the mean of those that its linear ``facets`` [m, n] have there, with the inverse of their sizes as
    weights (the slope of a chord is that of its middle: on a line, exact for a uniform curvature)."""
    n, D = nodes.shape
    weight = np.repeat(1.0 / _sizes(ref, facets, nodes)[:, None], facets.shape[1], axis=1)
    total = np.zeros(n)
    np.add.at(total, facets, weight)
    weight = weight / total[facets]
    y, corners = nodes[facets], ref.shape_gradients(ref.nodes)                                            # [n, n, k]
    centre = ref.shape_gradients(ref.nodes.mean(axis=0)[None])[0]

    def area(dN):
        return np.linalg.norm(_contact._normals(np.einsum("ak,mai->mki", dN, y), unit=False), axis=-1)

    out = sp.csr_matrix((6 * n, 6 * n))
    for a in range(facets.shape[1]):
        flat = area(corners[a]) <= _contact._COLLAPSED * area(centre)               # a corner where two nodes coincide
        b, normal = _gradients(np.where(flat[:, None, None], centre, corners[a]), y)
        if D == 2:
            turn = np.stack([-b[..., 1], b[..., 0]], axis=-1)[:, None]                              # [m, 1, n, 2]
        else:
            turn = np.einsum("mij,majl->mial", np.eye(3) - 0.5 * normal[:, :, None] * normal[:, None, :],
                             _connections.skew(b))
        rows = 6 * facets[:, a, None] + np.arange(3 if D == 3 else 5, 6)
        out = out + _entries(turn * weight[:, a, None, None, None], facets, range(D), n, rows, 6 * n)
    return out.tocsr()


def _entries(blocks: np.ndarray, nodes: np.ndarray, columns, n: int, rows=None, count=None) -> sp.csr_matrix:
    """[count, 6 n]: the coefficients ``blocks`` [s, d, a, c] on the ``columns`` [c] of the ``nodes`` [s, a], in the
    rows ``rows`` [s, d] (default: d s + i, one after the other)."""
    s, d = blocks.shape[:2]
    rows = np.arange(s * d).reshape(s, d) if rows is None else rows
    at = np.broadcast_to(rows[:, :, None, None], blocks.shape)
    columns = np.broadcast_to((6 * nodes[:, :, None] + np.asarray(columns))[:, None], blocks.shape)
    return sp.csr_matrix((blocks.ravel(), (at.ravel(), columns.ravel())), shape=(count or s * d, 6 * n))


def said(bond: Bond, rotating: np.ndarray, half: np.ndarray) -> None:
    """The messages of the pairing of ``bond``: what it took at INFO level (`summary`), and at WARNING level the nodes
    beyond the master that no bond ties, the nodes tied from far (`_FAR`, `_THICK`: ``half`` [n_nodes] is half the
    thickness of the shells at each node, zero without), the shells much coarser than their master (`_COARSE`), those
    tied along a line and the nodes whose rotations (``rotating`` bool [n_nodes]) are not those of shells that the bond
    ties."""
    _log.info("%s", summary(bond))
    free = bond.beyond.size - bond.elsewhere
    if free:
        _log.warning("bond %r: %d of its %d slave nodes are beyond the edges of the master and stay free, among nodes "
                     "%s: they project on none of its facets, and no other bond ties them", bond.name, free,
                     bond.slave.size + bond.beyond.size, bond.beyond[:5].tolist())
    distance, own = np.linalg.norm(bond.offset, axis=1), bond.shells[bond.facet]
    thick = bond.skin * half[bond.slave] + own * half[bond.master].max(axis=1)              # the arm of one section
    far = np.flatnonzero((distance > _FAR * bond.size) & (distance > _THICK * thick))
    if far.size:
        worst = far[np.argmax(distance[far])]
        _log.warning("bond %r: %d nodes are tied from farther than half the size of their facets, up to %.3g (node "
                     "%d): does the slave region hold the facets that face the master alone?", bond.name, far.size,
                     distance[worst], int(bond.slave[worst]))
    coarse = np.median(bond.coarse[bond.skin & own]) if (bond.skin & own).any() else 0.0              # most of them
    if coarse:
        _log.warning("bond %r: the facets of its slave shells are %.3g times as long as the distance between the nodes "
                     "of its master shells: the nodes of the master in between are tied to nothing, and the two bend "
                     "too much; exchange slave= and master=", bond.name, coarse)
    if bond.hinge.any():
        _log.warning("bond %r: %d of the nodes it ties are of shells none of whose facets is tied by all its nodes, "
                     "e.g. nodes %s: a shell tied along a line turns freely about it, a hinge; tie it over an area",
                     bond.name, int(bond.hinge.sum()), bond.slave[bond.hinge][:5].tolist())
    ours = bond.shells[bond.facet][:, None] & (bond.N != 0.0)                      # the rotations that the bond reads
    turned = np.union1d(bond.slave, bond.master[bond.N != 0.0])
    turned = np.setdiff1d(turned[rotating[turned]], np.union1d(bond.slave[bond.skin], bond.master[ours]))
    if turned.size:
        _log.warning("bond %r: %d of the nodes it ties have rotations that are not those of its shells (beams, "
                     "springs, masses, a skin on a solid), e.g. nodes %s: it does not tie these rotations, an element "
                     "held by such a node alone is on a hinge", bond.name, turned.size, turned[:5].tolist())


def summary(bond: Bond) -> str:
    """One line: what the pairing of ``bond`` took."""
    used = np.unique(np.sort(bond.master, axis=1), axis=0).shape[0]
    distance, edge = np.linalg.norm(bond.offset, axis=1).max(initial=0.0), int((bond.over > 0.0).sum())
    text = (f"bond {bond.name!r}: {bond.slave.size} nodes tied to {used} {bond.kind} facets of the master along "
            f"{', '.join(bond.components)}, at most {distance:.3g} from it")
    if edge:
        text += f"; {edge} of them beyond its edges by {bond.over.max():.3g} at most, tied to these edges"
    if bond.beyond.size:
        text += f"; {bond.beyond.size} slave nodes beyond the master, not tied by it"
    if bond.elsewhere:
        text += f" ({bond.elsewhere} tied by another bond)"
    if bond.joint.any():
        text += (f"; {int(bond.joint.sum())} nodes on the joint of several pieces of the master, each following one of "
                 "them (one bond per piece ties them to all)")
    return text


# ------------------------------------------------------------------------------------------- the equations
def relations(bonds: tuple, others: tuple, held: np.ndarray, width: int, mesh: tuple, local=None) -> tuple:
    """``(groups, conditions)``: the equations of the ``bonds`` with the dof that each one eliminates, as the groups
    ``(owner, nodes [m, t], columns [m, t], coefficients [m, t], follows)`` (the first term the slave, the terms that an
    equation lacks of coefficient zero; ``follows`` whether the slaves are those of the bond, not dofs of its master),
    and what they ask of the values (`Conditions`, None: nothing).

    ``others = (C, slaves, owners, valued)``: the other relations (`model.structure._equations`: the equations, the dof
    each eliminates, their declarations) and whether each has a second member (bool [m]); ``held`` bool [n_nodes, width]
    the prescribed dofs; ``width`` the dofs of a node; ``mesh = (nodes [n_nodes, D], cells {type: [c, n]})``, where the
    ends given to the two faces are read (`_ends`). ``local``: the directions of the supports in a frame, ``local(C,
    own, of, partial, others, held, width)`` a `model._frames.Local`, on whose components everything below is then
    decided (None: no such support).

    The equations whose slave dof is free to be eliminated keep it. The others fall on the masters: `_picked` says, on
    the bonds without the rotation of their offsets, which of them hold and the dofs that they eliminate. These are
    written with the rotation, the slaves that the bonds keep replaced by their masters (the other relations are not
    put in: the multiplier of each of them stays the force that it gives). What the equations left out ask of the
    values is read with the rotation too."""
    bonds = tuple(sorted(bonds, key=lambda bond: bond.name))            # whatever the order of the declarations
    n, held = held.size, held.reshape(-1)
    C, own, of, root = _equations(bonds, n, width)
    if local is not None:
        partial = np.asarray([len(bond.components) < bond.blocks.shape[3] for bond in bonds])
        local = local(C, own, of, partial, others, held, width)
        C, others, held = _cleaned(local.equations(C)), local.others, local.held
    C_o, slaves_o, owners_o, valued = others
    taken = held.copy()
    taken[slaves_o] = True
    first = np.zeros(own.size, dtype=bool)
    first[np.unique(own, return_index=True)[1]] = True
    kept = first & ~taken[own]
    kept[_cyclic(C, own, np.flatnonzero(kept), C_o, slaves_o)] = False
    names = np.asarray([f"bond {bond.name!r}" for bond in bonds], dtype=object)
    pieces = [(name, C[mine], own[mine]) for k, name in enumerate(names)
              if (mine := np.flatnonzero(kept & (of == k))).size]
    if kept.all():
        return _grouped(pieces, len(pieces), C[:0], local, width), None

    chosen, rest = np.flatnonzero(kept), np.flatnonzero(~kept)
    slaves, owners = np.concatenate([slaves_o, own[chosen]]), [*owners_o, *names[of[chosen]]]
    turned = any(bond.offset.any() or bond.arms is not None for bond in bonds)
    flat = _equations(bonds, n, width, turning=False)[0] if turned else C
    if turned and local is not None:
        flat = _cleaned(local.equations(flat))
    rows, K, S = _picked(flat, own, root, chosen, rest, (C_o, slaves_o, owners_o), held, bonds, width, names[of],
                         local)
    W, free = _substituted(sp.vstack([C_o, C[chosen]], format="csr"), slaves, held, owners,
                           np.concatenate([valued, np.zeros(chosen.size, dtype=bool)]))
    q = free.size
    R, at = (C[rest] @ W).tocsr(), np.searchsorted(free, S)
    K, moving = _kept(K, R[:, :q], rows, names[of[rest]])
    added = (K @ R - R[rows]).tocsr()                                         # what the combinations change
    added = sp.hstack([sp.diags(moving.astype(float)) @ added[:, :q], added[:, q:]], format="csr")
    R_k = R[rows] + added                                                                       # those that hold
    M = _inverse(R_k[:, at], names[of[rest[rows]]], own[rest[rows]] // width)
    none = np.zeros(chosen.size, dtype=bool)
    W_b, free_b = _substituted(C[chosen], own[chosen], np.zeros(n, dtype=bool), names[of[chosen]], none)
    back = sp.csr_matrix((np.ones(free_b.size), (np.arange(free_b.size), free_b)), shape=(W_b.shape[1], n))
    added = (added[:, :q] @ sp.csr_matrix((np.ones(q), (np.arange(q), free)), shape=(q, n)) + added[:, q:q + n]
             + added[:, q + n:q + n + C_o.shape[0]] @ sp.csr_matrix(C_o))     # a second member v as its equation C u
    written = _cleaned(M @ (C[rest[rows]] @ W_b @ back + added))
    by_owners, following = {}, len(pieces)
    bond_of = sp.csr_matrix((np.ones(rest.size), (np.arange(rest.size), of[rest])), shape=(rest.size, len(bonds)))
    by_bond = abs(K) @ bond_of                                                          # the bonds that each combines
    for j, put in enumerate((abs(M) @ by_bond).toarray() > 0.0):
        by_owners.setdefault(", ".join(names[put]), []).append(j)
    pieces += [(text, written[mine], S[mine]) for text, mine in by_owners.items()]

    read = np.setdiff1d(np.arange(rest.size), rows[np.diff(K.indptr) == 1])            # those that hold mixed, or not
    mix = _cleaned(R[read][:, at] @ M)
    left = (R[read] - mix @ R_k).tocsr()
    shared = own[rest]
    holders = ["a displacement"] * bool(held[shared].any()) + [
        *dict.fromkeys(owner for owner, dof in zip(owners_o, np.isin(slaves_o, shared)) if dof),
        *dict.fromkeys(names[of[kept & np.isin(own, shared)]])]
    _log.info("%s: %d equations on dofs that are already determined (%s) fall on the masters: %d eliminate dofs of "
              "them, %d are given by the others", ", ".join(dict.fromkeys(names[of[rest]])), shared.size,
              ", ".join(holders) or "a cycle of bonds", rows.size, rest.size - rows.size)
    of_read = [", ".join(names[put]) for put in (abs(mix) @ by_bond + bond_of[read]).toarray() > 0.0]
    reduced = (M @ R_k[:, :q]).tocoo()                         # the equations on the dofs that the others leave
    reduced = sp.csr_matrix((reduced.data, (reduced.row, free[reduced.col])), shape=(rows.size, n))
    order = [j for mine in by_owners.values() for j in mine]
    groups = _grouped(pieces, following, reduced[order], local, width)
    values = None if local is None else local.values
    left = _on_values(left, q, values)
    asking = np.unique(left[:, q:].tocoo().row)                                  # those that read a value
    if not asking.size:
        return groups, None
    alone = own[rest[np.setdiff1d(read[asking], K[np.diff(K.indptr) > 1].indices)]]               # left out whole
    spread = np.flatnonzero(np.isin(slaves_o, alone))         # ... on the slave of a relation between several nodes
    spread = spread[(abs(C_o[spread]) > 0) @ np.isin(np.arange(n), own[chosen]).astype(float) > 1]
    if spread.size:
        _log.warning("%s: the supports of the two faces hold the same motion of the nodes that %s ties together: the "
                     "displacements are determined, the share of each support in the reactions is not (it depends on "
                     "the node that this relation eliminates, hence on the numbers of the nodes); hold this motion on "
                     "one side alone to read them", ", ".join(dict.fromkeys(of_read[k] for k in asking)),
                     ", ".join(dict.fromkeys(owners_o[k] for k in spread)))
    left, read, of_read = left[asking], rest[read[asking]], tuple(of_read[k] for k in asking)
    motions = _motions(mesh[0], width)
    motions = motions if local is None else local.Q.T @ motions
    known, ends = _ends(bonds, left[:, :q], own[read], of[read], free, motions, mesh, width,
                        lambda dofs: _on_values(W[dofs] - (W[dofs][:, at] @ M) @ R_k, q, values))
    terms = sp.vstack([left[:, q:], known], format="csr").tocoo()
    return groups, Conditions(terms.row, terms.col.astype(np.int64), terms.data, np.zeros(asking.size), of_read, ends)


def _on_values(X: sp.spmatrix, q: int, values) -> sp.csr_matrix:
    """``X`` [k, q + m] on the q free dofs then on the values, without its round-off (`_LINKED`); ``values`` [m', m'']
    (`model._frames.Local`): the values along the directions of the supports from those given (None: the same)."""
    X = sp.csr_matrix(X)
    if values is not None:                                                # (the chosen ones have no second member)
        X = sp.hstack([X[:, :q], X[:, q:q + values.shape[0]] @ values], format="csr")
    X.sum_duplicates()
    X.data[np.abs(X.data) < _LINKED] = 0.0
    X.eliminate_zeros()
    return X


def _grouped(pieces: list, following: int, reduced: sp.csr_matrix, local, width: int) -> list:
    """The groups (`_group`) of the ``pieces`` [(owner, C, slaves)], the ``following`` first those that eliminate the
    slaves of their bond, on the global components when they are on those of the supports (``local``, its ``back``:
    `relations`); ``reduced`` the last equations, the others put in."""
    return [(*_group(*piece, width), k < following)
            for k, piece in enumerate(pieces if local is None else local.back(pieces, reduced))]


def _equations(bonds: tuple, n: int, width: int, *, turning: bool = True) -> tuple:
    """``(C, own, of, root)``: the equations u_s,c - sum_a,d blocks u_a,d - arms u = 0 of the bonds (CSR [m, n]; not
    ``turning``: without the rotation of the master, u_s,c - sum_a N_a u_a,c = 0), the dof of the slave node of each
    [m], its bond [m] and a node of its master facet [m]."""
    rows, cols, vals, own, of, root, m = [], [], [], [], [], [], 0
    for k, bond in enumerate(bonds):
        s, _, nodes, D = bond.blocks.shape
        blocks = bond.blocks if turning else bond.N[:, None, :, None] * np.eye(D)[None, :, None, :]
        for c in map("xyz".index, bond.components):
            first = m + np.arange(s)
            slaves = width * bond.slave + c
            masters = width * bond.master[:, :, None] + np.arange(D)                          # [s, n, D]
            rows += [first, np.repeat(first, nodes * D)]
            cols += [slaves, masters.ravel()]
            vals += [np.ones(s), -blocks[:, c].ravel()]
            own.append(slaves)
            of.append(np.full(s, k))
            root.append(bond.master[:, 0])
            if turning and bond.arms is not None:
                arms = bond.arms[D * np.arange(s) + c].tocoo()
                rows.append(m + arms.row)
                cols.append(width * (arms.col // 6) + arms.col % 6)
                vals.append(-arms.data)
            m += s
    C = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, n))
    return _cleaned(C), np.concatenate(own), np.concatenate(of), np.concatenate(root)


def _cleaned(C: sp.spmatrix) -> sp.csr_matrix:
    """A copy of ``C`` (CSR) without the entries of the round-off of weights of order 1. A copy: ``sp.csr_matrix(C)``
    shares the arrays of C, which `eliminate_zeros` packs in place (C then reads shifted rows)."""
    C = sp.csr_matrix(C, copy=True)
    C.sum_duplicates()
    C.data[np.abs(C.data) < 1e-14] = 0.0
    C.eliminate_zeros()
    return C


def _group(owner: str, C: sp.csr_matrix, slaves: np.ndarray, width: int) -> tuple:
    """The equations ``C`` [m, n] as ``(owner, nodes, columns, coefficients)`` [m, t], the term of the dof
    ``slaves`` [m] first, the rows shorter than t filled by this dof with a coefficient of zero."""
    coo = C.tocoo()
    first = coo.col == slaves[coo.row]
    row, col, val = coo.row[~first], coo.col[~first], coo.data[~first]
    order = np.argsort(row, kind="stable")
    row, col, val = row[order], col[order], val[order]
    count = np.bincount(row, minlength=slaves.size)
    at = np.arange(row.size) - np.repeat(np.cumsum(count) - count, count)
    dofs = np.repeat(slaves[:, None], 1 + int(count.max(initial=0)), axis=1)
    coefficients = np.zeros(dofs.shape)
    coefficients[coo.row[first], 0] = coo.data[first]
    dofs[row, 1 + at], coefficients[row, 1 + at] = col, val
    return owner, dofs // width, dofs % width, coefficients


def _cyclic(C: sp.csr_matrix, own: np.ndarray, kept: np.ndarray, C_o: sp.csr_matrix, slaves_o: np.ndarray):
    """The equations among ``kept`` (positions in C) whose slave is, through the others, its own master."""
    slaves = np.concatenate([own[kept], slaves_o])
    graph = sp.vstack([C[kept], C_o], format="csr")[:, slaves]
    count, label = connected_components(graph, directed=True, connection="strong")
    return kept[np.bincount(label, minlength=count)[label[:kept.size]] > 1]


def _substituted(C: sp.csr_matrix, slaves: np.ndarray, held: np.ndarray, owners: list, valued: np.ndarray) -> tuple:
    """``(W, free)``: every dof u = W [q; u_P; v] [n, q + n + m] from the equations C u = v [m], which eliminate their
    ``slaves``: q the dofs ``free`` that they leave, u_P the prescribed values (``held`` bool [n], on every dof), v the
    second members of the equations ``valued`` (bool [m]; zero for the others). ``owners``: the declarations of the
    first equations, those that a message names when they do not determine their slaves."""
    n, m = held.size, slaves.size
    index = np.full(n, -1, dtype=np.int64)
    dependent = held.copy()
    dependent[slaves] = True
    free = np.flatnonzero(~dependent)
    index[free] = np.arange(free.size)
    try:
        r = _Dependent.solved(C, slaves, held, index)
    except _SingularRelations as error:
        names = list(dict.fromkeys(owners[k] for k in error.equations if k < len(owners))) or \
            list(dict.fromkeys(owners))
        raise ValueError(f"{', '.join(names)}: {error}; check these declarations") from None
    prescribed, seconds = np.flatnonzero(held), valued[r.value_cols]
    q = free.size
    rows = [free, prescribed, slaves[r.rows], slaves[r.held_rows], slaves[r.value_rows[seconds]]]
    cols = [np.arange(q), q + prescribed, r.cols, q + r.held_cols, q + n + r.value_cols[seconds]]
    vals = [np.ones(q), np.ones(prescribed.size), r.vals, r.held_vals, r.value_vals[seconds]]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, q + n + m))
    return W.tocsr(), free


def _blocks_of(A: sp.spmatrix) -> list:
    """The blocks of ``A`` (the rows linked by a column that they share): ``[(rows, columns), ...]``; a row of zeros is
    in none."""
    A = A.tocoo()
    m, n = A.shape
    _, label = connected_components(sp.coo_matrix((np.ones(A.nnz), (A.row, m + A.col)), shape=(m + n, m + n)),
                                    directed=False)
    order = np.argsort(label[A.row], kind="stable")
    cuts = np.flatnonzero(np.diff(label[A.row[order]])) + 1
    return [(np.unique(A.row[part]), np.unique(A.col[part])) for part in np.split(order, cuts)] if A.nnz else []


def _picked(C: sp.csr_matrix, own: np.ndarray, root: np.ndarray, chosen: np.ndarray, rest: np.ndarray, others: tuple,
            held: np.ndarray, bonds: tuple, width: int, names: np.ndarray, local=None) -> tuple:
    """``(rows, K, S)``: among the equations ``rest`` of ``C`` (those that fall on the masters), the ones that hold
    (positions in ``rest``), the combination that holds for each (`_balanced`) and the dof that it eliminates. ``C``
    are the equations without the rotation of the offsets (`_equations`, with ``own`` and ``root``), ``chosen`` those
    that eliminate their slave, ``others = (C, slaves, owners)`` the other relations, ``names`` the bond of each
    equation, ``local`` that of `relations`.

    The decision is that of two surfaces in contact, whatever their offset: an equation that the others give there (a
    cycle of matching meshes, a support that crosses the bond: 0 = 0) is left out. With the rotation theta x e, it would
    hold the slope of a row of facets of the master to zero, as soon as e is not the round-off. For the same reason a
    dof that weighs less than `_WEAK` in what the others leave of an equation is not eliminated by it, and an equation
    between two faces that one rigid connection ties, read e apart, is left out (`_joined`): it would hold its
    rotation.

    Refused: an edge that would be locked (`_keeping`)."""
    C_o, slaves_o, owners_o = others
    n, e = held.size, C_o.shape[0]
    slaves, owners = np.concatenate([slaves_o, own[chosen]]), [*owners_o, *names[chosen]]
    W, free = _substituted(sp.vstack([C_o, C[chosen]], format="csr"), slaves, held, owners,
                           np.ones(slaves.size, dtype=bool))
    q = free.size
    R = _cleaned(C[rest] @ W)
    if width == 6:                                                                             # there are rotations
        of_free = R.indices < q
        row = np.repeat(np.arange(rest.size), np.diff(R.indptr))
        R.data[of_free & _joined(R, np.concatenate([free, np.arange(n)]), bonds, chosen, rest, e, local)[row]] = 0.0
        R.eliminate_zeros()
    put = R[:, q + n:].tocoo()                                                  # the relations put in each equation
    ours = put.col >= e
    through = sp.csr_matrix((np.ones(rest.size + int(ours.sum())), (
        np.concatenate([np.arange(rest.size), put.row[ours]]), np.concatenate([rest, chosen[put.col[ours] - e]]))),
        shape=(rest.size, C.shape[0]))
    facets = np.concatenate([np.pad(b.facets, ((0, 0), (0, 8 - b.facets.shape[1])), mode="edge") for b in bonds])
    piece, surface = _pieces(facets, n // width), np.zeros(n // width, dtype=bool)
    surface[facets.ravel()] = True
    if ours.all():
        alone = sp.eye(n, format="csr")[:, np.flatnonzero(~held)]
    else:
        W_o, free_o = _substituted(C_o, slaves_o, held, owners_o, np.zeros(e, dtype=bool))
        alone = W_o[:, :free_o.size]
    shared = _shared(C_o if local is None else local.tied, width)
    keeping = _keeping(R[:, :q], free, C, own, piece[root], through, own[rest], held, alone,
                       shared if local is None else (local.Q.T @ shared).tocsr(), names, width)
    rows, S, weight, mixed = [], [], np.zeros(rest.size), []
    for equations, columns in _blocks_of(R[:, :q]):
        dofs = free[columns]
        nodes = dofs // width
        if equations.size * columns.size > _DENSE:
            raise _too_many(equations.size, columns.size, names[rest[equations]])
        A = R[equations][:, columns].toarray()
        itself, off = np.isin(dofs, own[rest[equations]]), ~keeping[dofs]
        ranked = np.select([off & itself, off & surface[nodes], off], [0, 1, 2], 3)
        unit = surface[nodes] & (dofs % width < 3)                         # a weight of a facet: its size has a sense
        largest = np.abs(A).max(axis=0)
        A = A / np.where(unit, np.maximum(largest, 1.0), largest)
        mine, picked = _chosen(A, ranked)
        rows.append(equations[mine])
        S.append(dofs[picked])
        if mine.size < equations.size:
            out = np.setdiff1d(np.arange(equations.size), mine)
            X = np.linalg.solve(A[np.ix_(mine, picked)].T, A[np.ix_(out, picked)].T).T
            mixed.append((equations[mine], equations[out], X))
            weight[equations[out]] = np.abs(A[out] - X @ A[mine]).max(axis=1)
    if local is not None:
        local.said(C[rest], own[rest], names[rest], weight)
    empty = np.zeros(0, dtype=np.int64)
    rows = np.concatenate([empty, *rows])
    return rows, _balanced(rows, mixed, rest.size), np.concatenate([empty, *S])


def _balanced(rows: np.ndarray, mixed: list, m: int) -> sp.csr_matrix:
    """K [k, m]: the combinations of the ``m`` equations that hold, one for each of the ``rows`` [k] that `_chosen`
    picked; ``mixed`` [(rows picked, rows left out, X)], block by block, the equations left out X times those picked.

    Among equations that are linked (more slave nodes held than the master has dofs, a face that a rigid connection
    carries), which ones are left out is arbitrary, and on a symmetric mesh the round-off of the pivots says it. With
    an offset each choice ties other nodes; in contact each gives the supports other reactions. So none is left out:
    those that hold are the combinations (I + X^T X)^-1 [I, X^T], the same equations whatever the choice. The faces
    follow each other in the least squares, and the multipliers of these equations, the forces of the bond on their
    slave nodes, are those of the smallest sum of squares that balance the model. An equation linked to no other one
    stays as it is."""
    place = np.full(m, -1, dtype=np.int64)
    place[rows] = np.arange(rows.size)
    alone = np.ones(rows.size, dtype=bool)
    row, col, val = [], [], []
    for picked, out, X in mixed:
        X = np.where(np.abs(X) < _LINKED, 0.0, X)
        linked = X.any(axis=0)
        if not linked.any():
            continue
        picked, X = picked[linked], X[:, linked]
        out, X = out[X.any(axis=1)], X[X.any(axis=1)]
        K = np.linalg.solve(np.eye(picked.size) + X.T @ X, np.concatenate([np.eye(picked.size), X.T], axis=1))
        alone[place[picked]] = False
        row.append(np.repeat(place[picked], picked.size + out.size))
        col.append(np.tile(np.concatenate([picked, out]), picked.size))
        val.append(K.ravel())
    kept = np.flatnonzero(alone)
    at = np.concatenate([kept, *row]), np.concatenate([rows[kept], *col])
    return _cleaned(sp.csr_matrix((np.concatenate([np.ones(kept.size), *val]), at), shape=(rows.size, m)))


def _kept(K: sp.csr_matrix, R: sp.csr_matrix, rows: np.ndarray, names: np.ndarray) -> tuple:
    """``(K, moving)``: K [k, m] (`_balanced`) but the combinations that would read many more free dofs than the
    equations ``rows`` picked by `_chosen` (R [m, q], the equations with the rotation of their offsets, the other
    relations put in; ``names`` [m] the bond of each), which are then picked alone, as the round-off of their
    factorization says (WARNING); ``moving`` bool [k] whether the combination changes what is imposed on the free dofs.

    In contact the linked equations are combinations of those picked on the free dofs: combined, they change what
    the values give alone, the share of each support in the reactions, and are written as those picked on the free
    dofs (`relations`: neither round-off nor a term more there). Apart, or beside the arms of a shell, their offsets
    make them differ: each stays open a little in the least squares, less than those left out by a pick, but every
    combination reads every free dof that one of them reads (`_WIDER`)."""
    many = np.flatnonzero(np.diff(K.indptr) > 1)
    alone, moving = np.zeros(K.shape[0], dtype=bool), np.zeros(K.shape[0], dtype=bool)
    for mine, _ in _blocks_of(K[many]):
        j = many[mine]
        combined, size = sp.csr_matrix(K[j] @ R), _SAME * abs(R[K[j].indices]).max()
        moved = abs(combined - R[rows[j]])
        moving[j] = moved.nnz > 0 and moved.max() > size
        read = np.unique(combined.indices[np.abs(combined.data) > size]).size
        alone[j] = moving[j[0]] and read > _WIDER * np.unique(R[rows[j]].indices).size
    moving &= ~alone
    if not alone.any():
        return K, moving
    _log.warning("%s: %d equations of slave nodes held on both sides (a face that a connection carries, supports of "
                 "the other face) differ by the offsets of their nodes, too many to be combined: those that hold are "
                 "chosen by the round-off, and the displacements may change with the numbers of the nodes and the "
                 "place of the model; bond the faces in contact, or hold that motion on one side alone",
                 ", ".join(dict.fromkeys(names[K[alone].indices])), int((abs(K[alone]).sum(axis=0) > 0).sum()))
    K = K.tocoo()
    stay = ~alone[K.row]
    single = np.flatnonzero(alone)
    return sp.csr_matrix((np.concatenate([K.data[stay], np.ones(single.size)]),
                          (np.concatenate([K.row[stay], single]), np.concatenate([K.col[stay], rows[single]]))),
                         shape=K.shape), moving


def _joined(R: sp.csr_matrix, dofs: np.ndarray, bonds: tuple, chosen: np.ndarray, rest: np.ndarray,
            others: int, local=None) -> np.ndarray:
    """bool [m]: the equations of ``R`` (those of the bonds without the rotation of their offsets, the other relations
    put in: `_picked`) that would read 0 = 0 in contact, their slave and their master rigidly tied to one node: what is
    left is theta x e alone, theta the rotation of that node and e the offset of the slave (with those of the equations
    ``chosen`` put in). An arm other than e is that of a node held across the bond, however short: its equation holds
    the rotation. ``dofs`` the dofs of the first columns of R (free, then prescribed), the ``others`` relations then
    the ``chosen`` ones in the last; ``local`` that of `relations`."""
    turn, size = [], []
    for bond in bonds:
        offset = np.zeros((bond.slave.size, 3))
        offset[:, :bond.offset.shape[1]] = bond.offset
        arm = -_connections.skew(offset)                                                    # theta x e = arm theta
        turn += [arm[:, c] for c in map("xyz".index, bond.components)]
        size += [bond.size] * len(bond.components)
    turn, size = np.concatenate(turn), np.concatenate(size)
    motion, put = R[:, :dofs.size].tocoo(), R[:, dofs.size + others:]
    if local is not None:                                                        # on the global components of theta
        turn, n = local.rows @ turn, local.Q.shape[0]
        motion = (sp.csr_matrix((motion.data, (motion.row, dofs[motion.col])), shape=(rest.size, n)) @ local.Q.T)
        motion, dofs = _cleaned(motion).tocoo(), np.arange(n)
    node, component = dofs[motion.col] // 6, dofs[motion.col] % 6 - 3
    lowest, highest = np.full(rest.size, np.iinfo(np.int64).max), np.full(rest.size, -1)
    np.minimum.at(lowest, motion.row, np.where(component < 0, -2, node))                        # -2: a translation left
    np.maximum.at(highest, motion.row, node)
    alone = lowest == highest                                                              # the rotations of one node
    left = turn[rest] - put @ turn[chosen]
    mine = alone[motion.row]
    np.subtract.at(left, (motion.row[mine], component[mine]), motion.data[mine])
    return alone & (np.abs(left).max(axis=1) <= 10 * _NO_OFFSET * size[rest])


def _chosen(A: np.ndarray, ranked: np.ndarray) -> tuple:
    """``(rows, columns)``: the independent equations of ``A`` [m, k] and as many unknowns that they determine, those of
    the lowest rank ``ranked`` [k] first: for each rank, QR factorizations with pivoting of what the ones before leave,
    the rows whose pivot is above `_WEAK`, then their columns."""
    left, free = A.copy(), np.arange(A.shape[0])
    rows, columns = [], []
    for rank in np.unique(ranked):
        mine = np.flatnonzero(ranked == rank)
        if not free.size:
            break
        pivots, order = scipy.linalg.qr(left[np.ix_(free, mine)].T, mode="r", pivoting=True)
        count = int((np.abs(np.diag(pivots)) > _WEAK).sum())
        if not count:
            continue
        picked = free[order[:count]]
        free = free[np.sort(order[count:])]
        _, order = scipy.linalg.qr(left[np.ix_(picked, mine)], mode="r", pivoting=True)
        taken = mine[order[:count]]
        left[free] -= left[np.ix_(free, taken)] @ np.linalg.solve(left[np.ix_(picked, taken)], left[picked])
        rows.append(picked)
        columns.append(taken)
    empty = np.zeros(0, dtype=np.int64)
    return np.concatenate([empty, *rows]), np.concatenate([empty, *columns])


def _shared(C: sp.csr_matrix, width: int) -> sp.csr_matrix:
    """[n, k]: the dofs that the relations ``C`` [m, n] tie node to node (u_i,c = u_j,c, with a jump or not: a
    periodicity) made one, the others alone: what they would be on one mesh that shares these nodes."""
    largest = np.asarray(abs(sp.csr_matrix(C)).sum(axis=1)).ravel()
    C = _cleaned(sp.diags(1.0 / np.where(largest > 0.0, largest, 1.0)) @ C)                 # whatever the unit of a row
    pairs = C[np.flatnonzero(np.diff(C.indptr) == 2)]
    i, j = pairs.indices.reshape(-1, 2).T
    same = (i % width == j % width) & (np.abs(pairs.data.reshape(-1, 2).sum(axis=1)) < 1e-12)
    n = C.shape[1]
    count, label = connected_components(sp.coo_matrix((np.ones(same.sum()), (i[same], j[same])), shape=(n, n)),
                                        directed=False)
    return sp.csr_matrix((np.ones(n), (np.arange(n), label)), shape=(n, count))


def _keeping(A: sp.csr_matrix, free: np.ndarray, C: sp.csr_matrix, own: np.ndarray, root: np.ndarray,
             through: sp.csr_matrix, slaves: np.ndarray, held: np.ndarray, alone: sp.csr_matrix, shared: sp.csr_matrix,
             names: np.ndarray, width: int) -> np.ndarray:
    """bool [n]: the dofs of the masters that the other masters follow, where slave nodes follow several pieces of
    master surface. At each joint (the equations linked by the dofs that they read, which follow the same pieces), one
    piece at least keeps, under every equation that touches it, each motion that it has when it is the only master:
    these are its dofs. When none does, the joint is read again on the meshes alone (``shared``, `_shared`: no support,
    no relation but node to node): a piece that keeps its motions there lost them to the supports and the relations of
    the other ones, as it should. When none does there either, the meshes of the masters differ and their common edge
    could move as a straight line only: refused (`_LOCKED`).

    ``A`` [m, q] are the equations that fall on the masters, every other one put in, on the dofs ``free`` [q] that these
    leave; ``through`` [m, all] the equations of ``C`` that each of them comes from (itself and the bonds put in it),
    ``own`` and ``root`` the slave dof and the piece of the master of each equation of C, ``slaves`` [m] the slave dofs
    of those of A; ``alone`` [n, k] the dofs on those that the relations other than the bonds leave: they hold for every
    piece, the motions of each are compared among those that they allow. Slaves that these relations join (the two
    lines of a periodicity) follow the pieces of each other."""
    follow = _cleaned(abs(alone[slaves]))
    reads = _cleaned(through @ abs(C) @ sp.diags((~held).astype(float)))
    pieces = [frozenset(of.tolist()) for of in np.split(root[through.indices], through.indptr[1:-1])]
    for joined, _ in _blocks_of(follow):
        union = frozenset().union(*(pieces[i] for i in joined))
        for i in joined:
            pieces[i] = union
    linked = sp.hstack([reads, follow], format="csr")
    keeping = np.zeros(held.size, dtype=bool)

    def masters(at, held):                             # the dofs of each piece that the equations ``at`` read
        entries = C[at].tocoo()
        entries = np.unique(entries.col[(entries.col != own[at][entries.row]) & ~held[entries.col]])
        return {p: entries[np.isin(entries, C[at[root[at] == p]].indices)] for p in np.unique(root[at])}

    for together, _ in _blocks_of(_cleaned(reads @ abs(alone))):
        if A[together].nnz == 0 or max(len(pieces[i]) for i in together) == 1:
            continue
        every = np.unique(through[together].indices)
        on = [(C[every] @ dofs).tocsr() for dofs in (alone, shared)]
        if max(R.shape[0] * np.unique(R.indices).size for R in on) > 4 * _DENSE:
            raise _too_many(every.size, np.unique(on[0].indices).size, names[every])
        for followed in dict.fromkeys(pieces[i] for i in together if len(pieces[i]) > 1):
            mine = np.asarray([i for i in together if pieces[i] == followed])
            for part, _ in _blocks_of(linked[mine]):
                at = np.unique(through[mine[part]].indices)
                of = masters(at, held)
                kept = next((p for p, D in of.items() if _read_free(A[together], free, D)), None)
                for R, dofs, read in zip(on, (alone, shared), (of, masters(at, np.zeros_like(held)))):
                    if kept is None:
                        kept = next((p for p, D in read.items()
                                     if _strength(R, dofs[D], R[root[every] == p]) < _LOCK), None)
                if kept is None:
                    where = np.unique(own[at] // width)
                    sharing = dict.fromkeys(names[np.isin(own // width, where)])
                    raise ValueError(f"{', '.join(sharing)}: {where.size} nodes (e.g. {where[:5].tolist()}) follow "
                                     f"several masters at once, and their equations {_LOCKED}")
                keeping[of[kept]] = True
    return keeping


def _read_free(A: sp.csr_matrix, free: np.ndarray, D: np.ndarray) -> bool:
    """Whether the equations ``A`` [m, q] leave the dofs ``D`` free, all of them among their unknowns ``free`` [q]: the
    short way of `_strength`, without the equations that they come from."""
    if not D.size:
        return True
    at = np.searchsorted(free, D)
    if not (free[np.minimum(at, free.size - 1)] == D).all():
        return False
    columns = np.unique(A.indices)
    return _strength(A[:, columns], sp.csr_matrix(np.eye(columns.size)[np.isin(columns, at)]), A[:0, columns]) < _LOCK


def _strength(R: sp.csr_matrix, G: sp.csr_matrix, alone: sp.csr_matrix) -> float:
    """How far the equations ``R`` [m, k] hold the motions ``G`` x [d, k] that the equations ``alone`` [p, k] leave:
    their largest residual for a motion of norm 1, the unknowns that G does not read free to follow (the singular values
    below 1e-2 of the largest count as none: the round-off, a motion that the unknowns hardly give)."""
    columns = np.unique(np.concatenate([R.indices, G.indices]))
    R, G, alone = (X[:, columns].toarray() for X in (R, G, alone))
    size = np.maximum(np.abs(np.concatenate([R, G])).max(axis=0, initial=0.0), 1.0)
    R, G, alone = R / size, G / size, alone / size
    Z = scipy.linalg.null_space(alone, rcond=1e-2) if alone.size else np.eye(columns.size)
    _, sizes, right = np.linalg.svd(G @ Z, full_matrices=False)
    count = int((sizes > 1e-2 * max(sizes.max(initial=0.0), 1e-300)).sum())
    if not count:
        return 0.0
    residual = R @ (Z @ (right[:count].T / sizes[:count]))
    others, sizes, _ = np.linalg.svd(R @ scipy.linalg.null_space(G), full_matrices=False)
    others = others[:, sizes > 1e-2]
    return float(np.linalg.norm(residual - others @ (others.T @ residual), 2))


def _inverse(A: sp.csr_matrix, names: np.ndarray, nodes: np.ndarray) -> sp.csr_matrix:
    """The inverse of ``A`` [k, k] (the equations that hold on the dofs that they eliminate), block by block; ``names``
    and ``nodes`` [k] the bond and the slave node of each equation, for the refusals: a block above `_DENSE`, a block
    that the rotation of large offsets makes singular."""
    rows, cols, vals = [], [], []
    for mine, _ in _blocks_of(abs(A) + sp.eye(A.shape[0])):
        if mine.size ** 2 > 9 * _DENSE:                     # the rotation couples the three components
            raise _too_many(mine.size, mine.size, names[mine])
        block = A[mine][:, mine].toarray()
        size = 1.0 / np.maximum(np.abs(block).max(axis=0), 1e-300)
        try:
            inverse = np.linalg.inv(block * size)
        except np.linalg.LinAlgError:
            inverse = np.full(block.shape, np.inf)
        if not np.linalg.norm(block * size, 1) * np.linalg.norm(inverse, 1) < _CONDITION:
            raise ValueError(f"{', '.join(dict.fromkeys(names[mine]))}: the offsets of the nodes (e.g. "
                             f"{np.unique(nodes[mine])[:5].tolist()}) that follow a prescribed displacement or several "
                             "masters are too large for their facets: the rotation of the facets does not determine "
                             "them; mesh the layer between the surfaces, or bring them together")
        rows.append(np.repeat(mine, mine.size))
        cols.append(np.tile(mine, mine.size))
        vals.append((size[:, None] * inverse).ravel())
    empty = np.zeros(0, dtype=np.int64)
    places = np.concatenate([empty, *rows]), np.concatenate([empty, *cols])
    return _cleaned(sp.csr_matrix((np.concatenate([np.zeros(0), *vals]), places), shape=A.shape))


def _too_many(equations: int, unknowns: int, names) -> ValueError:
    return ValueError(f"{', '.join(dict.fromkeys(names))}: {equations} equations on {unknowns} dofs of the masters "
                      "fall together on dofs that a displacement prescribes or that another relation determines, too "
                      "many for their dense factorization (about 2 000 slave nodes): exchange the slave and the "
                      "master, or prescribe the master")


# ------------------------------------------------------------------------------------- what they ask of the values
class Ends(NamedTuple):
    """The slave nodes g whose equations read the values (`_ends`): ``group`` [z] the slave node of each equation,
    ``place`` [z] its component, along ``axis`` [z, 3], and ``slave`` [z] the row of the `Conditions` that gives the
    displacement of the node along it; ``turning`` [g, 3, 6] what its equations weigh on the free dofs for each rigid
    motion of these, ``spread`` [g, 3, 3] the sum of the squares of what they weigh on each. The motions known beside
    its master facet: ``of`` [p] the slave node, ``row`` [p] the row of the `Conditions` that gives the motion,
    ``unit`` [p] its unit, ``motion`` [p, 6] what each rigid motion gives to it, and ``fit`` [g, 6, 6] the inverse of
    the normal equations of the rigid motion the closest to them. The rigid motions are about the slave node, the
    rotations times the size of its facet."""

    group: np.ndarray
    place: np.ndarray
    axis: np.ndarray
    slave: np.ndarray
    turning: np.ndarray
    spread: np.ndarray
    of: np.ndarray
    row: np.ndarray
    unit: np.ndarray
    motion: np.ndarray
    fit: np.ndarray


class Conditions(NamedTuple):
    """What the equations left out ask of the values (two faces prescribed, a face prescribed on more nodes than the
    master has): sum over the entries of ``row`` r of ``coefficients`` times the prescribed displacement of the dof
    ``dofs`` (or the second member of the equation ``dofs`` - n of the other relations, above the n dofs) is zero, to
    ``slack`` [r] near; ``owners`` the bonds of each row. Those of the bonds have their ``ends``, and after their rows
    those that give the motions known beside them."""

    row: np.ndarray
    dofs: np.ndarray
    coefficients: np.ndarray
    slack: np.ndarray
    owners: tuple
    ends: Ends | None = None


def _motions(nodes: np.ndarray, width: int) -> np.ndarray:
    """[n, 6]: what the rigid motions of the whole, the translations along x, y and z then the rotations about the axes
    through the middle of the ``nodes`` [n_nodes, D], give to each dof (``width`` per node)."""
    x = np.zeros((nodes.shape[0], 3))
    x[:, :nodes.shape[1]] = nodes - nodes.mean(axis=0)
    unit = np.tile(np.eye(3), (x.shape[0], 1, 1))
    rows = [np.concatenate([unit, -_connections.skew(x)], axis=2), np.concatenate([0.0 * unit, unit], axis=2)]
    return np.concatenate(rows, axis=1)[:, :width].reshape(-1, 6)


def _ends(bonds: tuple, weight: sp.csr_matrix, own: np.ndarray, of: np.ndarray, free: np.ndarray, motions: np.ndarray,
          mesh: tuple, width: int, known) -> tuple:
    """``(motions known [u, m], Ends)`` of the equations that weigh ``weight`` [z, q] on the dofs ``free`` [q], of slave
    dofs ``own`` [z] and bonds ``of`` [z]; ``motions`` [n, 6] those of `_motions`; ``known(dofs)`` [u, q + m] each dof
    from the free dofs and the values.

    An equation left out by an offset reads the rotation of the arm: the dofs of the master that stay free beside the
    end held. Their motion is not known, but that of this end is: the dofs of the cells that touch the master facet
    which the values determine. The free ones move as they do when the end moves as a rigid body."""
    nodes = np.zeros((mesh[0].shape[0], 3))
    nodes[:, :mesh[0].shape[1]] = mesh[0] - mesh[0].mean(axis=0)
    (bond, node), group = np.unique(np.stack([of, own // width]), axis=1, return_inverse=True)
    group, place, count, q = group.ravel(), own % width, node.size, free.size
    reading = np.unique(group[np.diff(weight.indptr) > 0])
    size, near = np.ones(count), sp.lil_matrix((count, nodes.shape[0]))                  # the nodes of its master facet
    for k in np.unique(bond[reading]):
        mine = reading[bond[reading] == k]
        s = np.searchsorted(bonds[k].slave, node[mine])
        size[mine] = np.maximum(bonds[k].size[s], bonds[k].span[s])
        near[mine[:, None], bonds[k].master[s]] = np.abs(bonds[k].N[s]) > _LINKED
    near = near.tocsr()
    around, reached = sp.csr_matrix(near.shape), np.diff(near.tocsc().indptr) > 0        # those of the cells they touch
    for cells in mesh[1].values():
        cells = cells[reached[cells].any(axis=1)]
        its = sp.csr_matrix((np.ones(cells.size), cells.ravel(), np.arange(cells.shape[0] + 1) * cells.shape[1]),
                            shape=(cells.shape[0], nodes.shape[0]))
        around = around + near @ its.T @ its
    around = around.tocoo()
    g, dofs = np.repeat(around.row, width), (width * around.col[:, None] + np.arange(width)).ravel()
    used, dof = np.unique(np.concatenate([own, dofs]), return_inverse=True)
    slave, dof = np.split(own.size + dof, [own.size])
    its = known(used)
    about = np.zeros((count, 6, 6))                              # the rigid motions about each slave node, from those
    about[:, :3, :3], about[:, :3, 3:] = np.eye(3), _connections.skew(nodes[node]) / size[:, None, None]
    about[:, 3:, 3:] = np.eye(3) / size[:, None, None]
    unit = np.where(dofs % width < 3, 1.0, size[g])                                     # a rotation, as a displacement
    motion = (motions[used] - its[:, :q] @ motions[free])[dof - own.size]              # zero for a dof that stays free
    motion = unit[:, None] * np.einsum("pi,pij->pj", motion, about[g])
    kept = np.abs(motion).max(axis=1) > 1e-9
    g, dof, unit, motion = g[kept], dof[kept], unit[kept], motion[kept]
    used, dof = np.unique(np.concatenate([slave, dof]), return_inverse=True)            # the others say nothing here
    slave, dof = np.split(own.size + dof, [own.size])
    normal = np.zeros((count, 6, 6))
    np.add.at(normal, g, motion[:, :, None] * motion[:, None, :])

    coo, turning, spread = weight.tocoo(), np.zeros((count, 3, 6)), np.zeros((count, 3, 3))
    turning[group, place] = np.einsum("zi,zij->zj", weight @ motions[free], about[group])
    data = coo.data / np.where(free[coo.col] % width < 3, 1.0, size[group[coo.row]])
    table = sp.csr_matrix((data, (3 * group[coo.row] + place[coo.row], coo.col)), shape=(3 * count, q))
    for i in range(3):
        for j in range(3):
            spread[:, i, j] = np.asarray(table[i::3].multiply(table[j::3]).sum(axis=1)).ravel()
    spread *= np.minimum(1.0, 0.25 / np.maximum(np.trace(spread, axis1=1, axis2=2), 1e-300))[:, None, None]
    fit = np.linalg.pinv(normal, rcond=_FITTED, hermitian=True)
    return its[used - own.size, q:], Ends(group, place, motions[own, :3], slave, turning, spread, g, dof, unit, motion,
                                          fit)


class Asked(NamedTuple):
    """The `Conditions` on the named values: per entry its row, the position of its key in ``keys``, the node where the
    value is read and its coefficient; ``slack`` and ``owners`` those of each row; ``declared`` whether the declared
    values agree, by their amplitudes and with their phases (`agreed`); ``supports``: those of the displacements of
    one node in several frames (`model._frames`), not of the two faces of a bond; ``ends`` the `Ends` of the latter
    (None: the first)."""

    row: np.ndarray
    key: np.ndarray
    node: np.ndarray
    coefficients: np.ndarray
    slack: np.ndarray
    keys: tuple
    owners: tuple
    declared: tuple = (False, False)
    supports: bool = False
    ends: Ends | None = None

    def reads(self, values: Mapping) -> bool:
        """Whether a value that these conditions read (a phase too) is among ``values``."""
        return any(key in values or f"{key.rpartition('.')[0]}.phase" in values for key in self.keys)


def named(conditions: Conditions | None, sources, declared: Mapping, *, supports: bool = False) -> Asked | None:
    """``conditions`` on the named values: ``sources(dof)`` the (key, node) that gives the dof or second member, None
    for one that is zero; ``declared`` the values of the model, refused when the two faces of a bond cannot take them
    in any analysis (neither their amplitudes nor, in a harmonic one, their complex amplitudes)."""
    if conditions is None:
        return None
    dofs, entry = np.unique(conditions.dofs, return_inverse=True)
    found, keys = [sources(dof) for dof in dofs.tolist()], {}
    for k in entry[np.sort(np.unique(entry, return_index=True)[1])]:                    # in the order of the entries
        if found[k] is not None:
            keys.setdefault(found[k][0], len(keys))
    key = np.asarray([-1 if source is None else keys[source[0]] for source in found])[entry]
    node = np.asarray([-1 if source is None else source[1] for source in found])[entry]
    kept = key >= 0
    asked = Asked(conditions.row[kept], key[kept], node[kept], conditions.coefficients[kept], conditions.slack,
                  tuple(keys), conditions.owners, supports=supports, ends=conditions.ends)
    jumps = [_jump(asked, declared, (), phased) for phased in (False, True)]
    if all(jumps):
        raise ValueError(f"Setup: {jumps[0]}")
    return asked._replace(declared=tuple(jump is None for jump in jumps))


def agreed(asked: Asked | None, values: Mapping, given, what: str, *, stepped=(), phased: bool = False) -> None:
    """Refuse the ``values`` {key: number or field} that the two faces of a bond cannot both take (`Asked`), when one
    of the keys ``given`` is among them, or when the declared ones do not agree; those of the keys ``stepped`` have a
    leading axis (a path). ``phased``: in a harmonic analysis, whose displacements are amplitudes times e^(i phase).
    Traced values are not checked, as the other rules of the values (`model._values.merged`): under ``jax.jit`` and
    ``jax.vmap`` the equations left out are then those that do not hold."""
    if asked is None or (asked.declared[phased] and not any(key in given for key in _read(asked, values, phased))):
        return
    jump = _jump(asked, values, stepped, phased)
    if jump:
        raise ValueError(f"{what}: {jump}")


def _read(asked: Asked, values: Mapping, phased: bool) -> list:
    """The keys of the values that ``asked`` reads: the displacements and the second members, their phases too when
    ``phased``."""
    phases = [f"{key.rpartition('.')[0]}.phase" for key in asked.keys] if phased else []
    return [*asked.keys, *(key for key in dict.fromkeys(phases) if key in values)]


def _jump(asked: Asked, values: Mapping, stepped, phased: bool) -> str | None:
    """Why the two faces of a bond cannot both take ``values`` (`agreed`), as a text; None when they can, or when a
    value that the equations read is traced (where one beside them is, the slave nodes near it are not compared)."""
    phases = [f"{key.rpartition('.')[0]}.phase" for key in asked.keys]
    traced = {key for key in _read(asked, values, phased) if isinstance(values[key], jax.core.Tracer)}
    unknown = np.asarray([not traced.isdisjoint(names) for names in zip(asked.keys, phases)], dtype=bool)
    hidden = np.unique(asked.row[unknown[asked.key]])
    if hidden.size and hidden[0] < len(asked.owners):
        return None

    def taken(names):    # the values ``names`` of the keys, at the entries [steps or 1, e]; 0 where traced or not given
        out = []
        for k, name in enumerate(names):
            nodes = asked.node[asked.key == k]
            known = name in values and name not in traced
            value = np.asarray(values[name] if known else 0.0, dtype=np.float64)
            value = value if known and name in stepped else value[None]
            out.append(np.broadcast_to(value[:, nodes] if value.ndim == 2 else value[:, None],
                                       (value.shape[0], nodes.size)))
        count = max(piece.shape[0] for piece in out)
        return np.concatenate([np.broadcast_to(piece, (count, piece.shape[1])) for piece in out], axis=1)

    order = np.argsort(asked.key, kind="stable")                                # the entries, key by key
    given, row = taken(asked.keys), asked.row[order]
    if phased:
        given = given * np.exp(1j * taken(phases))
    given = (asked.coefficients[order] * given).T                                                   # [entries, steps]
    turning = False                                  # the values do not say how the ends turn (shells held on a line)
    if isinstance(asked.ends, Ends):
        step, gap, rows = _parted(asked.ends, row, asked.node[order], given, hidden)
        fit = asked.ends.fit[asked.ends.group[rows[0]]] if step is not None else np.eye(6)
        turning = bool(np.linalg.matrix_rank(fit, hermitian=True) < 6)
    else:
        summed = sp.csr_matrix((np.ones(row.size), (row, np.arange(row.size))), shape=(len(asked.owners), row.size))
        total, size = summed @ given, summed @ np.abs(given)                                            # [rows, steps]
        wrong = np.argwhere((np.abs(total) > (_JUMP + asked.slack[:, None]) * size).T)
        step, rows = wrong[0] if wrong.size else (None, None)
        gap = None if step is None else np.abs(total[rows, step])
    if step is None:
        return None
    mine = np.isin(asked.row, rows)
    owner, node = asked.owners[np.min(rows)], int(asked.node[mine][0])
    keys = [asked.keys[k] for k in np.unique(asked.key[mine])]
    at = f" at increment {step}" if given.shape[1] > 1 else ""
    if asked.supports:
        return (f"{owner}: the values {keys}{at} do not agree at node {node} (a gap of {gap:.3g}): the other "
                f"displacements hold this direction there already; give them values{' and phases' * phased} that "
                "agree, or leave the node out of one of them")
    return (f"{owner}: the values {keys}{at} impose on its slave and on its master displacements that it cannot join "
            f"(a jump of {gap:.3g} near node {node}): "
            + "the values given to the ends do not say how they turn: give the rotations of their nodes too, "
            * turning + f"prescribe one of the two faces, or give them values{' and phases' * phased} that agree")


def _parted(ends: Ends, row: np.ndarray, node: np.ndarray, given: np.ndarray, hidden: np.ndarray) -> tuple:
    """``(step, jump, rows)``: the first step at which two bonded faces cannot take the values ``given`` [e, steps]
    (times their coefficients in the ``row`` [e], read at ``node`` [e]), the largest jump left at a slave node and the
    equations of this node that read it; all None when they can. The slave nodes beside which a row of ``hidden`` gives
    the motion are not compared.

    The jump of a slave node is the vector of what its equations read, on the values given and on the dofs that stay
    free: the same along any axes. The motion of these is not known, and two of them are tried: the rigid motion the
    closest to that of the end of the master (`_ends`; none is left when the two ends have one motion, translation or
    rotation), then the displacement given to the slave node, the arm not turned (the rule that left the equations
    out). The two faces can take the values when one of them leaves no jump. Tolerated: `_JUMP` of what is given along
    the jump, `_ROUND` of what is given, and in the first, where the end does not move as a rigid body, `_LOOSE` of its
    largest deviation from it times what the equations weigh on the free dofs (``spread``)."""
    z, count, steps = ends.group.size, ends.fit.shape[0], given.shape[1]
    total = sp.csr_matrix((np.ones(row.size), (row, np.arange(row.size))),
                          shape=(max(ends.slave.max(), ends.row.max(initial=0)) + 1, row.size)) @ given
    read, own, load = (np.zeros((count, k, steps), total.dtype) for k in (3, 3, 6))
    read[ends.group, ends.place] = total[:z]
    np.add.at(own, ends.group, ends.axis[:, :, None] * total[ends.slave][:, None, :])
    moved = ends.unit[:, None] * total[ends.row]                                                # the motions known
    np.add.at(load, ends.of, ends.motion[:, :, None] * moved[:, None, :])
    rigid, apart = np.einsum("gij,gjs->gis", ends.fit, load), np.zeros((count, steps))
    np.maximum.at(apart, ends.of, np.abs(moved - np.einsum("pi,pis->ps", ends.motion, rigid[ends.of])))
    followed = [np.einsum("gci,gis->gcs", ends.turning[:, :, :motion.shape[1]], motion) for motion in (rigid, own)]

    mine = np.flatnonzero(row < z)
    group, place = ends.group[row[mine]], ends.place[row[mine]]
    amplitude = np.abs(followed[0]).sum(axis=1) + sp.csr_matrix((np.ones(mine.size), (group, mine)),
                                                                shape=(count, row.size)) @ np.abs(given)
    nodes = node.max(initial=0) + 1
    pairs, pair = np.unique(group * nodes + node[mine], return_inverse=True)      # what each node gives to each of them
    gives = sp.csr_matrix((np.ones(mine.size), (3 * pair + place, mine)), shape=(3 * pairs.size, row.size))
    suspect = np.all([np.linalg.norm(read + more, axis=1) > _ROUND * amplitude for more in followed], axis=0)
    suspect[ends.of[np.isin(ends.row, hidden)]] = suspect[ends.group[np.isin(ends.slave, hidden)]] = False
    for step in np.flatnonzero(suspect.any(axis=0)):
        wrong, values = suspect[:, step].copy(), (gives @ given[:, step]).reshape(-1, 3)
        for more, loose in zip(followed[::-1], (0.0, _LOOSE * apart[:, step])):
            jump = (read + more)[:, :, step]
            size = np.linalg.norm(jump, axis=1)
            unit = jump / np.maximum(size, 1e-300)[:, None]
            along = np.abs(np.sum(unit[pairs // nodes].conj() * values, axis=1))
            free = np.sqrt(np.maximum(np.einsum("gi,gij,gj->g", unit.conj(), ends.spread, unit).real, 0.0))
            wrong &= size > (_JUMP * np.bincount(pairs // nodes, along, count) + _ROUND * amplitude[:, step]
                             + loose * free)
        if wrong.any():
            g = int(np.argmax(np.where(wrong, size, 0.0)))
            reads = (ends.group == g) & (np.abs(unit[g, ends.place]) > _ROUND)
            return int(step), float(size[g]), np.flatnonzero(reads)
    return None, None, None


# ------------------------------------------------------------------------------------------- the limits of the bonds
def moved(bonds: tuple, nodes) -> None:
    """Refuse the coordinates ``nodes`` [n_nodes, 2 or 3] (`Structure.with_nodes`) whose bonds are not those of the
    build: a slave node away from the point of the master of weights N(xi), or the coefficients of the rotations (the
    offset and the tangents of the facets: `_turned`) changed. The displacements themselves would be those of another
    bond. Traced coordinates cannot be compared: said at WARNING level."""
    if not bonds:
        return
    names = [bond.name for bond in bonds]
    if isinstance(nodes, jax.core.Tracer):
        _log.warning("with_nodes: the bonds %s keep the weights and the offsets of the build: the result and its "
                     "derivative are right only for coordinates that leave each slave node at the same place from the "
                     "facet that it follows; else build the model again on the moved mesh", names)
        return
    changed = []
    for bond in bonds:
        x = np.asarray(nodes, dtype=np.float64)[:, :bond.offset.shape[1]]
        y = x[bond.master]
        offset = x[bond.slave] - np.einsum("sa,sai->si", bond.N, y)
        extent = np.linalg.norm(np.ptp(y, axis=1), axis=1)
        offset[np.linalg.norm(offset, axis=1) <= 10 * _NO_OFFSET * extent] = 0.0
        blocks, arms = _turned(bond, x, offset)
        change = np.abs(blocks - bond.blocks).max(initial=0.0)
        if arms is not None or bond.arms is not None:
            none = sp.csr_matrix((offset.size, 6 * x.shape[0]))
            apart = ((none if arms is None else arms) - (none if bond.arms is None else bond.arms)).tocoo()
            length = np.where(apart.col % 6 >= 3, extent[apart.row // x.shape[1]], 1.0)          # those of a rotation
            change = max(change, np.abs(apart.data / length).max(initial=0.0))
        if change > 10 * _NO_OFFSET:
            changed.append(bond.name)
    if changed:
        raise ValueError(f"with_nodes: the coordinates move slave nodes of the bonds {changed} from the facets that "
                         "they follow, or change these facets under their offset, and the weights and the offsets of "
                         "their relations are those of the build: build the model again on the moved mesh "
                         "(dataclasses.replace(mesh, nodes=...), Setup.from_mapping(setup.to_mapping(), mesh).build())")
