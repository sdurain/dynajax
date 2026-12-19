"""The local frames of the nodes (`Setup.frame`), on the host: their axes, and the linear relations of the supports
given in them (decision ``docs/decisions/2026-12-13-local-frames.md``).

A frame gives each node n its axes e_1', e_2' (and e_3' in 3D), unit vectors in global components, the rows of
`axes_at`: the same at every node, one set per node, or the radial, tangential and axial directions about an axis. A
force or a velocity given in a frame is the vector sum_c v_c' e_c'. A displacement given in a frame is one equation per
node and component given,

    e_c' . u_n = v_c',

a linear relation of `Setup.constraint` whose slave is a dof of the node n (`eliminated`), in every analysis. The
rotations rx, ry, rz of a node (small) and its moments have the components of a vector: the same axes.

**The equations that hold at a node, and the dof that each one eliminates.** The displacements of a node that the global
ones prescribe are known first; then the equations of its frames, in the order of their declarations. One whose
direction the earlier ones give already (the sine of its angle to them below `_PARALLEL`) is left out: the values must
agree (`model._bond.agreed`, the rule of two bonded faces prescribed). The others eliminate the dofs of the node of the
largest determinant, none that a displacement prescribes or that another relation has as its slave.

**The admissible motions of a node** (`Held.tangent`): the projector P on the directions that its equations and its
prescribed dofs leave free. A velocity at the start, declared or given, goes to the free dofs by P: the result does not
depend on the dof eliminated. With other relations in the model, which can carry a support onto other nodes, it goes to
the closest motion that all of them admit (`settling`).

**The bonds** (`Setup.bond`) are written on the components along these directions at the nodes held in a frame, and at
those tied to them (`Local`), where a support is a component held, as one along x, y or z is in a model without frame.

The axes are those of the coordinates of the build: they do not follow the nodes (`moved`).

**The axes of a material** (``Setup.assign(material, cells, frame=)``, task T03.4, decision
``docs/decisions/2026-12-15-material-frames.md``) are another use of the same frames, in JAX: `material_axes` gives R
[3, 3] (or one per point), its columns the axes x_m, y_m, z_m of the material in the global axes, from the named values
of the frame (``"<frame>.axes"``; ``"<frame>.origin"`` and ``"<frame>.axis"``) and, for a cylindrical one, the points
of the stiffness rule of the cells (`Structure.frame_points`), so that they are derived and swept (``jax.grad``,
``jax.vmap``) and follow the nodes. One frame can serve the materials and the nodes (a cylinder, a disc and its radial
supports, `Setup._material_frames`): its axes are then the numbers of its declaration, not a named value, since those
of a support are numbers of the build."""
from __future__ import annotations

import itertools
import logging
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from dyna_jax.model import _bond

_log = logging.getLogger(__name__)

#: The shapes of `Setup.frame`.
SHAPES = ("rectangular", "cylindrical")
#: The largest deviation of the axes given, |A A^T - I|, entry by entry.
_ORTHONORMAL = 1e-10
#: A node nearer to the axis of a cylindrical frame than this fraction of the size of the mesh has no radial direction
#: (the round-off of its coordinates over this distance: 1e-10 rad).
_ON_AXIS = 1e-6
#: The sine of the angle between a direction and those held already at its node below which it is one of them (0.06
#: degree: the coordinates of a file written with few digits). The equation would hold the other directions by the
#: round-off.
_PARALLEL = 1e-3
#: ... and below which a direction kept is said at WARNING level: what it holds is not what its frame shows.
_SLANTED = 0.02
#: A coefficient below this one is the round-off of a zero (the cosine of a right angle).
_ZERO = 1e-14
#: Two directions given to the velocity of a node are the same, or at right angles, to this round-off.
_SAME = 1e-8
#: The change of the axes of a cylindrical frame that `moved` refuses (radians; the round-off of coordinates far from
#: the origin is below).
_TURNED = 1e-9


class Support(NamedTuple):
    """One component of a displacement in a frame: the ``owner`` of its messages, the ``key`` of its named value, the
    first column ``block`` of its dofs (0 the translations, 3 the rotations), its ``nodes`` [m], the ``directions``
    e [m, d] of its equations e . u = v and the ``axes`` [m, d, d] of its frame there."""

    owner: str
    key: str
    block: int
    nodes: np.ndarray
    directions: np.ndarray
    axes: np.ndarray


class Held(NamedTuple):
    """What `eliminated` gives: ``equations``, per support with at least one that holds, ``(support, nodes [k], columns
    [k, d], coefficients [k, d])``, the slave of each first; ``tangent`` ``(dofs [n, d], P [n, d, d])``, the projector
    on the admissible motions of each node with such an equation; ``asked``, what the directions left out ask of the
    values, ``(conditions, sources)``: the `model._bond.Conditions` and the (key, node) of each of their entries (None:
    nothing); ``supports`` those given, the directions left out included; ``local`` ``(axes [n, d, d], held bool
    [n, d])``, for the same dofs as ``tangent``, orthonormal directions (rows), each held or free (`Local`)."""

    equations: list
    tangent: tuple | None
    asked: tuple | None
    supports: list
    local: tuple | None = None


# ------------------------------------------------------------------------------------------- the axes
def checked_axes(owner: str, axes, dim: int, n_nodes: int) -> np.ndarray:
    """``axes=`` of a rectangular frame as a float64 array, [d, d] or [n_nodes, d, d], checked: numbers, finite, and
    for one set of axes orthonormal and right-handed (the sets of the nodes are checked where they are used, by the
    build: `axes_at`)."""
    if axes is None or isinstance(axes, (str, bool)):
        raise TypeError(f"{owner}: axes= is an array of numbers, the axes of the frame as rows, got {axes!r}")
    try:
        array = np.array(axes, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{owner}: axes= is an array of numbers [{dim}, {dim}], one axis per row, or one per node "
                        f"[{n_nodes}, {dim}, {dim}], got {type(axes).__name__} (a setup is on the host: the axes are "
                        "numbers of the build, never traced)") from None
    if array.shape not in ((dim, dim), (n_nodes, dim, dim)):
        raise ValueError(f"{owner}: axes= has the axes of the frame as rows, [{dim}, {dim}], or [{n_nodes}, {dim}, "
                         f"{dim}] with one set per node of the mesh, got shape {list(array.shape)}")
    if not np.isfinite(array).all():
        raise ValueError(f"{owner}: axes= has values that are not finite")
    if array.ndim == 2:
        _refuse_skewed(owner, array[None], None)
    array.setflags(write=False)
    return array


def _refuse_skewed(owner: str, axes: np.ndarray, nodes) -> None:
    """Refuse ``axes`` [m, d, d] (those of ``nodes`` [m], None: of the frame) that are not orthonormal to `_ORTHONORMAL`
    or that are left-handed (`_skew`)."""
    why = _skew(axes, nodes)
    if why is not None:
        raise ValueError(f"{owner}: {why}")


def skewed(axes) -> str | None:
    """Why the axes [d, d] (rows) of a frame given as a named value (``"<frame>.axes"``, the axes of a material: task
    T03.4) are refused, or None: the rule of the declaration (`_skew`). The rule ``"refusal"`` of `model._values`."""
    return _skew(np.asarray(axes, dtype=np.float64)[None], None)


def _skew(axes: np.ndarray, nodes) -> str | None:
    """Why ``axes`` [m, d, d] (those of ``nodes`` [m], None: of the frame) are refused, or None: not orthonormal to
    `_ORTHONORMAL`, or left-handed."""
    d = axes.shape[-1]
    deviation = np.abs(np.einsum("nij,nkj->nik", axes, axes) - np.eye(d)).max(axis=(1, 2), initial=0.0)
    k = int(np.argmax(deviation)) if deviation.size else 0
    at = "" if nodes is None else f" at node {int(nodes[k])}" if deviation.size else ""
    if deviation.size and deviation[k] > _ORTHONORMAL:
        return (f"its axes{at} are not orthonormal, |A A^T - I| = {deviation[k]:.3g} (at most {_ORTHONORMAL:g}): the "
                "rows of axes= are unit vectors at right angles; np.linalg.qr of the transpose orthonormalizes them "
                "(check the signs)")
    left = np.flatnonzero(np.linalg.det(axes) < 0.0)
    if left.size:
        at = "" if nodes is None else f" at node {int(nodes[left[0]])}"
        last = "y' = z x x'" if d == 2 else "z' = x' x y'"
        return (f"its axes{at} are left-handed (their determinant is -1): the rotations and the moments of a "
                f"left-handed frame have no common sign; take {last}, and the opposite value along that axis")
    return None


# ------------------------------------------------------------------------------------------- the axes of a material
#: The axes of a material in a cylindrical frame of an axisymmetric model (task T03.4): x_m the radius (x of the
#: mesh), y_m the hoop direction (the third direction of its strains), z_m the axis of revolution (y of the mesh), as
#: columns: a permutation of determinant -1 in the components of the model, whose (radius, axis, hoop) are
#: left-handed in space; (x_m, y_m, z_m) = (radius, hoop, axis) are the right-handed axes of the cylindrical frame of a
#: 3D model of the same body, so that a law not invariant by a reflection has the same signs in both.
_REVOLUTION = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def material_axes(shape: str, mode: str, values: tuple, points=None):
    """R, the axes x_m, y_m, z_m of a material as columns in the global axes (JAX, differentiable in ``values`` and
    ``points``): [3, 3], or [..., 3, 3] for a cylindrical frame (one per point), from the named values of a frame
    (`Setup.frame`; ``values`` in the order of ``model.structure._MaterialFrame.keys``) in a model of ``mode``
    (``"solid"``, ``"planar"`` or ``"axisymmetric"``):

    * ``"rectangular"``, ``values = (axes,)``, the axes as rows [d, d]: x_m the first row normalized, y_m the part of
      the second orthogonal to it, normalized, z_m = x_m x y_m (Gram-Schmidt); in plane and in axisymmetry x_m the
      first row (in the plane) normalized, y_m = z x x_m, z_m the third direction (the normal to the plane, the hoop
      direction). Orthonormal axes are kept to the round-off, the identity exactly;
    * ``"cylindrical"``, ``values = (origin, axis)`` in 3D, ``(origin,)`` in plane: at each point p (``points``
      [..., d], those of the rule of the stiffness of the cells: `Structure.frame_points`), x_m the radial direction
      (p - origin without its part along the axis, normalized), y_m = axis x x_m the tangential one, z_m the axis (z in
      plane). A point on the axis has no radial direction (refused at the build, `off_axis`): exactly on it, NaN; on it
      to the round-off, the direction of the round-off, finite and arbitrary. In axisymmetry, ``values = ()``: the
      permutation of `_REVOLUTION` (x_m the radius, y_m the hoop direction, z_m the axis).

    Traced values are not checked: zero or parallel rows, a zero axis, give NaN."""
    if shape == "cylindrical":
        if mode == "axisymmetric":
            return jnp.asarray(_REVOLUTION)
        arm = points - values[0]
        if mode == "solid":
            axis = values[1] / jnp.linalg.norm(values[1])
            arm = arm - (arm @ axis)[..., None] * axis
            radial = arm / jnp.linalg.norm(arm, axis=-1)[..., None]
            return jnp.stack([radial, jnp.cross(axis, radial), jnp.broadcast_to(axis, radial.shape)], axis=-1)
        radial = arm / jnp.linalg.norm(arm, axis=-1)[..., None]
        return _planar(radial)
    axes = values[0]
    x = axes[0] / jnp.linalg.norm(axes[0])
    if mode != "solid":
        return _planar(x)
    y = axes[1] - (axes[1] @ x) * x
    y = y / jnp.linalg.norm(y)
    return jnp.stack([x, y, jnp.cross(x, y)], axis=-1)


def _planar(x):
    """R [..., 3, 3] of the unit vectors ``x`` [..., 2] of a plane: the columns x, z x x and z."""
    zero, one = jnp.zeros_like(x[..., 0]), jnp.ones_like(x[..., 0])
    return jnp.stack([jnp.stack([x[..., 0], -x[..., 1], zero], axis=-1),
                      jnp.stack([x[..., 1], x[..., 0], zero], axis=-1),
                      jnp.stack([zero, zero, one], axis=-1)], axis=-2)


def off_axis(points: np.ndarray, cells: np.ndarray, scale: float, origin, axis=None) -> str | None:
    """Why the cylindrical frame of ``origin`` [d] and ``axis`` [3] (3D; None in plane, z) cannot give the axes of the
    material at the points ``points`` [n, d] (those of the rule of the stiffness of the cells, `Structure.frame_points`)
    of the cells ``cells`` [n] (the cell of each point), or None: a point on its axis (nearer than `_ON_AXIS` of the
    size ``scale`` of the mesh) has no radial direction. The message gives the number of such cells and the nearest
    point."""
    arm = np.asarray(points) - np.asarray(origin, dtype=np.float64)
    if axis is not None:
        unit = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
        for _ in range(2):                                          # twice: exact to the round-off of the radius
            arm = arm - (arm @ unit)[:, None] * unit
    radius = np.linalg.norm(arm, axis=1)
    on = np.flatnonzero(radius <= _ON_AXIS * scale)
    if not on.size:
        return None
    k = on[np.argmin(radius[on])]
    held = np.unique(cells[on])
    return (f"{held.size} of its cells have a point of their rule on its axis (within {_ON_AXIS:g} of the size of the "
            f"mesh), where the radial direction of the material does not exist, e.g. cells {held[:5].tolist()}, the "
            f"nearest point that of cell {int(cells[k])}, at {radius[k]:.3g} from the axis; give these cells an "
            "assignment without frame or with a rectangular one, or move the axis")


def axes_at(declaration, nodes: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """[n, d, d]: the axes (rows) of the frame ``declaration`` (a ``frame`` declaration of a ``Setup``) at ``nodes``
    [n], of the ``coordinates`` [n_nodes, d] of the mesh. Cylindrical: x' radial, y' = axis x x' tangential, z' the axis
    (in plane x', and y' = z x x'); NaN in x' and y' for a node on the axis (`_ON_AXIS`), which has none."""
    dim = coordinates.shape[1]
    given = declaration.given
    if given["shape"] == "rectangular":
        axes = np.asarray(given["axes"], dtype=np.float64)
        if axes.ndim == 2:
            return np.broadcast_to(axes, (nodes.size, dim, dim))
        _refuse_skewed(f"frame {declaration.name!r}", axes[nodes], nodes)
        return axes[nodes]
    arm = coordinates[nodes] - np.asarray(given["origin"], dtype=np.float64)
    scale = float(np.ptp(coordinates, axis=0).max())
    if dim == 3:
        axis = _unit(given["axis"])
        for _ in range(2):                                          # twice: exact to the round-off of the radius
            arm = arm - (arm @ axis)[:, None] * axis
    radius = np.linalg.norm(arm, axis=1)
    none = radius <= _ON_AXIS * scale
    radial = arm / np.where(none, 1.0, radius)[:, None]
    radial[none] = np.nan
    if dim == 2:
        return np.stack([radial, np.stack([-radial[:, 1], radial[:, 0]], axis=1)], axis=1)
    return np.stack([radial, np.cross(axis, radial), np.broadcast_to(axis, radial.shape)], axis=1)


def _unit(axis) -> np.ndarray:
    """The unit vector of an ``axis`` of `Setup.frame`: a letter or a vector [3]."""
    if isinstance(axis, str):
        return np.eye(3)["xyz".index(axis)]
    axis = np.asarray(axis, dtype=np.float64)
    return axis / np.linalg.norm(axis)


def directions(axes: np.ndarray, component: int) -> np.ndarray:
    """[n, d]: the direction of the ``component`` (0, 1, 2, or 3, 4, 5 the rotations) in ``axes`` [n, d, d], the
    round-off of its zeros set to zero (`_ZERO`)."""
    out = axes[:, component % 3].copy()
    out[np.abs(out) < _ZERO] = 0.0
    return out


# ------------------------------------------------------------------------------------------- the supports
def eliminated(supports: list, held: np.ndarray, taken: np.ndarray, global_key, holder) -> Held:
    """The equations of the `Support`s ``supports`` (in the order of their declarations) that hold, with their slaves
    (see the module). ``held`` bool [n_nodes, width]: the dofs that a global displacement prescribes;
    ``taken`` bool [n_nodes, width]: the slaves of the other relations; ``global_key(node, column)`` the key of the
    value of a prescribed dof, ``holder(node, column)`` the owner of the relation of a slave. Refused: a direction that
    falls on slaves of other relations alone. The directions nearly held already are said at WARNING level."""
    d = supports[0].directions.shape[1]
    width = held.shape[1]
    chosen = [np.zeros((0, 2 + d), dtype=np.int64) for _ in supports]     # (the row of the support, node, columns)
    dofs, projectors, left, aligned = [], [], [], []
    for block in sorted({s.block for s in supports}):
        mine = [k for k, s in enumerate(supports) if s.block == block]
        sizes = [supports[k].nodes.size for k in mine]
        of = np.repeat(mine, sizes)                                                     # the support of each row
        local = np.concatenate([np.arange(size) for size in sizes])                     # its row in the support
        e, axes = (np.concatenate([getattr(supports[k], name) for k in mine]) for name in ("directions", "axes"))
        nodes, at = np.unique(np.concatenate([supports[k].nodes for k in mine]), return_inverse=True)
        n, columns = nodes.size, block + np.arange(d)
        fixed = held[nodes][:, columns]
        P = np.eye(d) * ~fixed[:, None, :]                                              # [n, d, d]
        E, kept, count = np.zeros((n, d, d)), np.full((n, d), -1, dtype=np.int64), np.zeros(n, dtype=np.int64)
        order = np.argsort(at, kind="stable")                             # by node, then by declaration
        rank = np.empty(at.size, dtype=np.int64)
        rank[order] = np.arange(at.size) - np.searchsorted(at[order], at[order])
        out = []
        for k in range(int(rank.max()) + 1):                              # one row per node at a time
            rows = np.flatnonzero(rank == k)
            i = at[rows]
            apart = np.einsum("nij,nj->ni", P[i], np.einsum("nij,nj->ni", P[i], e[rows]))
            sine = np.linalg.norm(apart, axis=1)
            new = sine > _PARALLEL
            i, q = i[new], apart[new] / sine[new][:, None]
            P[i] -= q[:, :, None] * q[:, None, :]
            E[i, count[i]], kept[i, count[i]] = e[rows[new]], rows[new]
            count[i] += 1
            out.append(rows[~new])
            near = new & (sine < _SLANTED)
            if near.any():
                r = rows[near][0]
                _log.warning("%s: at %d nodes, e.g. node %d, its direction is at %.2g rad from those that other "
                             "displacements hold there: it holds what is left, a direction across it; take the same "
                             "direction if they are meant to be one", supports[of[r]].owner, int(near.sum()),
                             int(nodes[at[r]]), float(sine[near][0]))
        slaves = _slaves(E, count, fixed, taken[nodes][:, columns], lambda i, c: (
            supports[of[kept[i, count[i] - 1]]].owner, int(nodes[i]), holder(int(nodes[i]), block + c)))
        for k in range(d):                                                # the slave of each row first, then the others
            i = np.flatnonzero(count > k)
            rows, slave = kept[i, k], slaves[i, k]
            rest = np.argsort(np.arange(d) != slave[:, None], axis=1, kind="stable")
            table = np.concatenate([local[rows][:, None], nodes[i][:, None], rest], axis=1)
            for g in np.unique(of[rows]):
                chosen[g] = np.concatenate([chosen[g], table[of[rows] == g]])
        some = count > 0
        dofs.append(width * nodes[some][:, None] + columns)
        projectors.append(P[some])
        aligned.append(_aligned(axes[kept[some, 0]], P[some]))
        left.append((np.concatenate(out), block, nodes, at, of, e, E, kept, fixed))
    equations = []
    for support, table in zip(supports, chosen):
        table = table[np.argsort(table[:, 0], kind="stable")]
        if table.shape[0]:
            coefficients = np.take_along_axis(support.directions[table[:, 0]], table[:, 2:], axis=1)
            equations.append((support, table[:, 1], support.block + table[:, 2:], coefficients))
    tangent = (np.concatenate(dofs), np.concatenate(projectors))
    return Held(equations, tangent if tangent[0].shape[0] else None, _asked(supports, left, global_key),
                supports, tuple(np.concatenate(x) for x in zip(*aligned)))


def _aligned(axes: np.ndarray, P: np.ndarray) -> tuple:
    """``(axes, held)``: for each node, orthonormal directions (rows [n, d, d]) that are each held or free (bool
    [n, d]), ``P`` [n, d, d] the projector on the free ones: the ``axes`` of its first frame when they are such, as of a
    node held in one frame, else the eigenvectors of P."""
    d = P.shape[1]
    inside = np.einsum("nij,njk,nlk->nil", axes, P, axes)                         # NaN: a node on the axis of its frame
    diagonal = np.einsum("nii->ni", inside)
    its = (np.abs(inside - np.eye(d) * diagonal[:, :, None]).max(axis=(1, 2)) < _SAME) & (
        np.minimum(np.abs(diagonal), np.abs(1.0 - diagonal)).max(axis=1) < _SAME)
    values, vectors = np.linalg.eigh(P)
    return (np.where(its[:, None, None], axes, vectors.transpose(0, 2, 1)),
            np.where(its[:, None], diagonal < 0.5, values < 0.5))


def _slaves(E: np.ndarray, count: np.ndarray, fixed: np.ndarray, taken: np.ndarray, named) -> np.ndarray:
    """[n, d]: the column of the slave of each of the ``count`` [n] equations ``E`` [n, d, d] (rows) of each node, -1
    beyond: the columns of the largest determinant among those neither ``fixed`` nor ``taken`` (bool [n, d]), each given
    to the equation where it weighs most. Refused: equations that only the dofs ``taken`` could give (``named(node
    index, column)`` the owner, the node and the other relation)."""
    n, d = count.size, E.shape[1]
    out = np.full((n, d), -1, dtype=np.int64)
    for m in range(1, d + 1):
        i = np.flatnonzero(count == m)
        if not i.size:
            continue
        subsets = [list(s) for s in itertools.combinations(range(d), m)]
        sizes = np.stack([np.abs(np.linalg.det(E[i][:, :m][:, :, s])) for s in subsets], axis=1)       # [i, subsets]
        free = np.stack([~fixed[i][:, s].any(axis=1) for s in subsets], axis=1)
        open_ = free & np.stack([~taken[i][:, s].any(axis=1) for s in subsets], axis=1)
        best = np.argmax(np.where(open_, sizes, -1.0), axis=1)
        size = np.where(open_, sizes, 0.0)[np.arange(i.size), best]
        lost = size <= _PARALLEL * np.where(free, sizes, 0.0).max(axis=1)
        if lost.any():
            k = int(np.flatnonzero(lost)[0])
            held = np.flatnonzero(taken[i[k]] & ~fixed[i[k]])
            owner, node, other = named(int(i[k]), int(held[np.argmax(np.abs(E[i[k], m - 1, held]))]))
            raise ValueError(f"{owner}: its node {node} follows other dofs by the {other}, which leaves no dof of the "
                             "node to hold along this direction: leave the node out of one of the two (np.setdiff1d), "
                             "or hold the dofs that it follows (the reference node of a rigid connection, the masters "
                             "of a constraint)")
        for k, subset in enumerate(subsets):
            j = i[best == k]
            orders = np.asarray(list(itertools.permutations(subset)))                                  # [p, m]
            weakest = np.stack([np.abs(E[j][:, np.arange(m), o]).min(axis=1) for o in orders], axis=1)
            out[j, :m] = orders[np.argmax(weakest, axis=1)]
    return out


def _asked(supports: list, left: list, global_key):
    """What the directions left out ask of the values: each one, a combination of those that hold at its node and of its
    prescribed dofs, gives the same combination of their values (`Held.asked`). Each support with such directions says
    how many at INFO level."""
    sources, row, coefficients, slack, owners = [], [], [], [], []
    first = 0
    for rows, block, nodes, at, of, e, E, kept, fixed in left:
        if not rows.size:
            continue
        d = E.shape[1]
        i = at[rows]
        basis = np.concatenate([E[i], np.eye(d) * fixed[i][:, :, None]], axis=1)                        # [z, 2d, d]
        a = np.einsum("zj,zjk->zk", e[rows], np.linalg.pinv(basis))                                     # [z, 2d]
        rest = np.abs(e[rows] - np.einsum("zk,zkj->zj", a, basis)).sum(axis=1)
        for z, (r, weights) in enumerate(zip(rows, a)):
            node = int(nodes[i[z]])
            terms = [(supports[of[r]].key, 1.0)]
            terms += [(supports[of[kept[i[z], k]]].key, -weights[k]) for k in range(d) if kept[i[z], k] >= 0]
            terms += [(global_key(node, block + c), -weights[d + c]) for c in range(d) if fixed[i[z], c]]
            for key, weight in terms:
                if abs(weight) > _ZERO:
                    sources.append((key, node))
                    row.append(first + z)
                    coefficients.append(weight)
        slack.append(np.minimum(rest, 0.5))
        owners += [supports[of[r]].owner for r in rows]
        first += rows.size
        for g in np.unique(of[rows]):
            mine = rows[of[rows] == g]
            _log.info("%s: %d of its %d nodes are held along this direction by other displacements, with which its "
                      "values must agree, e.g. node %d", supports[g].owner, mine.size, supports[g].nodes.size,
                      int(nodes[at[mine[0]]]))
    if not owners:
        return None
    return _bond.Conditions(np.asarray(row, dtype=np.int64), np.arange(len(row)), np.asarray(coefficients),
                            np.concatenate(slack), tuple(owners)), sources


class Local:
    """The unknowns of the equations of the bonds (`model._bond.relations`) in the directions of the supports: at each
    node held in a frame, its components w along its axes (`Held.local`), u = Q w, each held or free, where its global
    ones are tied by the equations e . u = v. A bond then meets a support in a frame as one along the global axes: the
    equations of a slave node are written along the same axes, and the one along a direction held on both sides is left
    out whole. Written along x, y and z, all three would have a part of it: what the rotation of an offset leaves there
    would move the others, and the supports of both sides would carry a force that the bond need not.

    The other nodes, free or held along every direction, take the axes of the nodes held that the bonds and the
    relations tie them to (`_spread`): the equations of a slave node that is free fall on its masters as those of one
    held do. So do those that other relations carry whole (a rigid connection, a periodicity along x, y and z), whose
    equations turn with them. The nodes of which the relations eliminate some dofs only, and the slave nodes of a bond
    of some components only (letters of the global axes), keep their global components: their supports stay among the
    relations.

    ``C`` [m, n], ``own`` and ``of`` the equations of the bonds (`_bond._equations`), ``partial`` bool the bonds of some
    components only, ``others = (C, slaves, owners, valued)`` the other relations, ``held`` bool [n] the dofs
    prescribed, ``width`` the dofs of a node; ``support`` bool the supports in a frame among the relations, ``dofs``
    [k, d], ``axes`` and ``holds`` from `Held`."""

    def __init__(self, C, own, of, partial, others, held, width, *, support, dofs, axes, holds):
        C_o, slaves, owners, valued = others
        n, d = held.size, dofs.shape[1]
        carried = _carried(C_o, slaves, support, d)                    # the equations of the nodes carried whole
        outside = np.zeros(n, dtype=bool)                              # the dofs that keep their global components
        outside[slaves[~support]] = True
        outside.reshape(-1, d)[(carried >= 0).all(axis=1)] = False
        outside[own[partial[of]]] = True
        read = np.zeros(n, dtype=bool)                          # by the bonds, or by the relations (a reference node)
        read[C.indices] = read[C_o[np.flatnonzero(~support)].indices] = True
        mine = read[dofs].any(axis=1) & ~outside[dofs].any(axis=1)
        self.framed = dofs[mine]                                       # held in a frame
        tied, given = np.flatnonzero(~support), (dofs[mine], axes[mine], holds[mine])
        dofs, axes, holds = _spread(C, own, C_o[tied], slaves[tied], given, held, outside, read, width)
        self.width, self.dofs, self.global_held = width, dofs, held
        row = np.full(n, -1, dtype=np.int64)
        row[dofs] = np.arange(dofs.shape[0])[:, None]
        turned = row >= 0
        self.Q = _turning(dofs, axes.transpose(0, 2, 1), n)
        self.held = held.copy()
        self.held[dofs] = holds
        # the equations of each slave node along its axes
        along = np.flatnonzero(turned[own])
        along = along[np.lexsort((own[along], of[along]))].reshape(-1, d)
        self.rows = _turning(along, axes[row[own[along[:, 0]]]], own.size)
        # the supports of these nodes, held directions now; their values from those of the equations
        gone = support & turned[slaves]
        self.kept = np.flatnonzero(~gone)
        self.tied = C_o[self.kept]                                     # on the global components
        turn = _turn(C_o, slaves, carried[dofs[:, 0] // d], axes)
        self.turn = turn[self.kept][:, self.kept]
        self.others = (_rounded(turn @ C_o @ self.Q)[self.kept], slaves[self.kept], [owners[k] for k in self.kept],
                       abs(self.turn) @ valued[self.kept].astype(float) > 0.0)
        self.slaves, self.E = np.full(dofs.shape, -1, dtype=np.int64), np.zeros((dofs.shape[0], d, d))
        gone = np.flatnonzero(gone)
        at, column = row[slaves[gone]], np.argmax(dofs[row[slaves[gone]]] == slaves[gone][:, None], axis=1)
        self.slaves[at, column] = gone                                 # the equation whose slave is this dof
        self.E[at, column] = np.asarray(C_o[gone].tocsr()[np.arange(gone.size)[:, None], dofs[at]].todense()) \
            if gone.size else 0.0
        self._values(axes, held, n, slaves.size)

    def _values(self, axes, held, n, m) -> None:
        """``values`` [n + m', n + m]: the prescribed components w (those held, then the second members of the relations
        ``others``) from the prescribed dofs u and the second members of all the relations."""
        dofs, d = self.dofs, self.dofs.shape[1]
        fixed = held[dofs]
        E = self.E + np.eye(d) * fixed[:, :, None]                     # e . u = v, or u_c, by its column
        weights = np.einsum("kij,kjl->kil", axes * self.held[dofs][:, :, None], np.linalg.pinv(E))
        weights[np.abs(weights) < _ZERO] = 0.0
        place = np.where(fixed, dofs, n + self.slaves)
        known = fixed | (self.slaves >= 0)
        i, j, value = (np.broadcast_to(x, weights.shape)[np.broadcast_to(known[:, None, :], weights.shape)]
                       for x in (dofs[:, :, None], place[:, None, :], weights))
        same = np.setdiff1d(np.arange(n), dofs)
        turn = self.turn.tocoo()
        rows = np.concatenate([i, same, n + turn.row])
        cols = np.concatenate([j, same, n + self.kept[turn.col]])
        self.values = sp.csr_matrix((np.concatenate([value, np.ones(same.size), turn.data]), (rows, cols)),
                                    shape=(n + self.kept.size, n + m))

    def equations(self, C):
        """The equations ``C`` of the bonds, on u, as those on w of each slave node along its axes."""
        return self.rows @ C @ self.Q

    def said(self, C, own, names, weight) -> None:
        """The message on the equations left out (``C`` [m, n], their slave dofs ``own``, their bonds ``names``) that
        still weigh ``weight`` [m] on free dofs: the two faces are held in directions that are nearly the same, not the
        same (a cylinder in two lengths whose meshes differ, held radially)."""
        at_frame = np.zeros(C.shape[1])
        at_frame[self.framed] = 1.0
        mine = np.flatnonzero((weight > _PARALLEL) & (abs(C) @ at_frame > 0.0))
        if mine.size:
            worst = mine[np.argmax(weight[mine])]
            _log.log(logging.WARNING if weight[worst] > _SLANTED else logging.INFO,
                     "%s: at %d slave nodes, e.g. node %d, the supports in a frame hold the two faces in directions "
                     "that differ a little: the bond does not tie them along these directions, where they can move "
                     "apart by up to %.2g of their displacement across these; give both faces the same nodes, or the "
                     "same directions", ", ".join(dict.fromkeys(names[mine])), np.unique(own[mine] // self.width).size,
                     own[worst] // self.width, weight[worst])

    def back(self, pieces: list, reduced) -> list:
        """``pieces`` [(owner, C on w, slaves)] on u: the slaves at a turned node are the global components of the
        largest determinant that its supports leave (`_slaves`), in what the equations are when the other relations are
        put in: ``reduced`` for the last ones (a slave may be there alone, the reference node of a rigid connection that
        ties the nodes of the equation), those of the pieces for the first."""
        if not pieces:
            return pieces
        C = sp.csr_matrix(sp.vstack([C for _, C, _ in pieces]) @ self.Q.T)
        C.data[np.abs(C.data) < _ZERO] = 0.0
        C.eliminate_zeros()
        first = C.shape[0] - reduced.shape[0]
        inner = sp.vstack([C[:first], reduced @ self.Q.T], format="csr")
        slaves = np.concatenate([S for *_, S in pieces])
        row = np.full(C.shape[1], -1, dtype=np.int64)
        row[self.dofs] = np.arange(self.dofs.shape[0])[:, None]
        mine = np.flatnonzero(row[slaves] >= 0)
        if mine.size:
            mine = mine[np.argsort(row[slaves[mine]], kind="stable")]
            at, first, count = np.unique(row[slaves[mine]], return_index=True, return_counts=True)
            d = self.dofs.shape[1]
            rank = np.arange(mine.size) - np.repeat(first, count)
            of = np.repeat(np.arange(at.size), count)
            E = np.zeros((at.size, d, d))
            E[of, rank] = np.asarray(inner[mine][np.arange(mine.size)[:, None], self.dofs[at[of]]].todense())
            fixed, taken = self.global_held[self.dofs[at]], self.slaves[at] >= 0
            own = self.E[at] + np.eye(d) * ~taken[:, :, None]          # the supports put in: the other columns alone
            inside = E - np.einsum("kij,kjl->kil", E * taken[:, None, :], np.linalg.solve(own, self.E[at]))
            inside *= ~taken[:, None, :]
            columns = _slaves(inside, count, fixed | taken, np.zeros_like(taken), None)
            slaves[mine] = self.dofs[at[of], columns[of, rank]]
        out, start = [], 0
        for owner, part, _ in pieces:
            end = start + part.shape[0]
            out.append((owner, C[start:end], slaves[start:end]))
            start = end
        return out


def _carried(C: sp.csr_matrix, slaves: np.ndarray, support: np.ndarray, d: int) -> np.ndarray:
    """[n / d, d]: the equation of ``C`` [m, n] that eliminates each dof of the translations, or of the rotations, of a
    node (a row), where relations that are no ``support`` (bool [m]) eliminate them all, none of them reading another
    dof of the row: these equations can be written along any axes. -1 elsewhere. ``slaves`` [m] the dof of each."""
    at, tied = np.full(C.shape[1], -1, dtype=np.int64), np.flatnonzero(~support)
    at[slaves[tied]] = tied
    at, terms = at.reshape(-1, d), C.tocoo()
    slave = slaves[terms.row]
    at[slave[(terms.data != 0.0) & (terms.col != slave) & (terms.col // d == slave // d)] // d] = -1
    at[(at < 0).any(axis=1)] = -1
    return at


def _turn(C: sp.csr_matrix, slaves: np.ndarray, carried: np.ndarray, axes: np.ndarray) -> sp.csr_matrix:
    """[m, m]: the combinations of the equations ``C`` [m, n] that write those of each node carried whole (the rows of
    ``carried`` [k, d], `_carried`, without -1) along its ``axes`` [k, d, d], the others alone."""
    whole = (carried >= 0).all(axis=1)
    if not whole.any():
        return sp.eye(C.shape[0], format="csr")
    rows, axes = carried[whole], axes[whole]
    weight = np.asarray(C[rows.ravel(), slaves[rows.ravel()]]).reshape(rows.shape)        # of each slave: one after
    return _turning(rows, axes / weight[:, None, :], C.shape[0])


def _rounded(C: sp.spmatrix) -> sp.csr_matrix:
    """``C`` without the entries of the round-off, each row to its largest."""
    C = sp.csr_matrix(C)
    row = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
    largest = np.zeros(C.shape[0])
    np.maximum.at(largest, row, np.abs(C.data))
    C.data[np.abs(C.data) < _ZERO * largest[row]] = 0.0
    C.eliminate_zeros()
    return C


def _spread(C, own: np.ndarray, C_o, slaves: np.ndarray, turned: tuple, held: np.ndarray, outside: np.ndarray,
            read: np.ndarray, width: int) -> tuple:
    """``(dofs [k, d], axes [k, d, d], holds bool [k, d])``, the dofs (the translations, or the rotations, of a node) on
    the components along ``axes``: those ``turned`` of the nodes held in a frame, and those that a bond reads beside
    them. Which equations of a bond hold is decided component by component, so that its nodes have to share their axes
    as they do along x, y and z.

    The directions are those of the dofs held along some of them only: held along all or none, they have none of their
    own. Where those of a set of nodes that the equations ``C`` (the slave dofs ``own``) and the relations ``C_o`` (the
    dofs ``slaves``) join are along the same lines, every one takes them (x, y and z without any). Else (a cylindrical
    frame, two frames), a slave node takes those of the node held that weighs the most in its equations, or in those of
    the slave nodes that it follows. ``held`` bool [n] the dofs prescribed, ``outside`` those that keep their global
    components, ``read`` those of the equations."""
    d = turned[0].shape[1]
    n, per = held.size // width, width // d
    held, inside, read = held.reshape(-1, d), ~outside.reshape(-1, d).any(axis=1), read.reshape(-1, d).any(axis=1)
    axes = np.tile(np.eye(d), (held.shape[0], 1, 1))
    holds, mine = held.copy(), turned[0][:, 0] // d
    axes[mine], holds[mine] = turned[1], turned[2]
    some = read & holds.any(axis=1) & ~holds.all(axis=1)               # the dofs that have directions
    group = np.argmax(some.reshape(n, per), axis=1) + per * np.arange(n)          # its translations first
    known, its = some[group], axes[group]                                                   # of each node

    terms, slaves = sp.vstack([C, C_o]).tocoo(), np.concatenate([own, slaves])
    slave, other = slaves[terms.row] // width, terms.col // width
    weight = np.abs(terms.data) * (terms.col % width < d)
    _, part = connected_components(sp.coo_matrix((np.ones(slave.size), (slave, other)), shape=(n, n)), directed=False)
    at = np.flatnonzero(known)
    model = np.full(part.max(initial=-1) + 1, -1)
    model[part[at[::-1]]] = at[::-1]                                              # the first node held of each set
    at = part[np.flatnonzero(some) // per]
    crossed = np.zeros(model.size, dtype=bool)
    crossed[at[~_along(axes[some], its[model[at]])]] = True
    alike = ~crossed[part]
    its[alike] = np.where((model[part] >= 0)[:, None, None], its[model[part]], np.eye(d))[alike]
    known |= alike
    while True:
        new = np.flatnonzero(known[other] & ~known[slave])
        if not new.size:
            break
        new = new[np.lexsort((weight[new], slave[new]))]
        new = new[np.append(slave[new][1:] != slave[new][:-1], True)]             # the largest weight of each
        its[slave[new]] = its[other[new]]
        known[slave[new]] = True

    node = np.arange(held.shape[0]) // per
    takes = np.flatnonzero(read & inside & ~some & known[node])
    axes[takes] = its[node[takes]]
    oblique = np.abs(axes - np.eye(d)).max(axis=(1, 2)) > 0.0
    oblique[mine] = True
    mine = np.flatnonzero(oblique)
    return d * mine[:, None] + np.arange(d), axes[mine], holds[mine]


def _turning(rows: np.ndarray, blocks: np.ndarray, n: int) -> sp.csr_matrix:
    """[n, n]: the ``blocks`` [k, d, d] on the ``rows`` [k, d] (and these columns), their round-off left out; the
    identity on the others."""
    i, j = np.broadcast_to(rows[:, :, None], blocks.shape), np.broadcast_to(rows[:, None, :], blocks.shape)
    kept, alone = np.abs(blocks) > _ZERO, np.setdiff1d(np.arange(n), rows)
    return sp.csr_matrix((np.append(blocks[kept], np.ones(alone.size)),
                          (np.append(i[kept], alone), np.append(j[kept], alone))), shape=(n, n))


def _along(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """bool [k]: whether the axes ``a`` and ``b`` [k, d, d] are along the same lines, in any order."""
    lines = np.abs(np.einsum("kij,klj->kil", a, b))                                                        # 0 or 1
    return (np.minimum(lines, np.abs(1.0 - lines)) <= _SAME).all(axis=(1, 2))


# ------------------------------------------------------------------------------------------- the initial velocities
class Given(NamedTuple):
    """One component of an initial velocity: the position of its declaration, the ``owner`` of its messages, the ``key``
    of its named value, its ``block`` (as `Support`), its ``nodes`` [m] and the ``directions`` [m, d] of its value."""

    declaration: int
    owner: str
    key: str
    block: int
    nodes: np.ndarray
    directions: np.ndarray


class Started(NamedTuple):
    """The initial velocities of the nodes where one is given in a frame, or that are held in a frame: ``nodes`` bool
    [n_nodes]; ``entries`` (key, nodes [k], dofs [k], weights [k]): the velocity of each dof is the sum of the weights
    times the values; ``given`` ((declaration, dofs), ...) and the declarations ``moving`` that give a free motion."""

    nodes: np.ndarray
    entries: tuple
    given: tuple
    moving: frozenset

    def marked(self, velocity: np.ndarray) -> np.ndarray:
        """``velocity`` [n_nodes, width] (the declaration that gives each dof, -1: none) with those of these nodes."""
        out = velocity.copy()
        for declaration, dofs in reversed(self.given):
            out.reshape(-1)[dofs] = declaration
        return out


def _motions(held: np.ndarray, tangent) -> np.ndarray:
    """[n_nodes, blocks, d, d]: the projector on the admissible motions of every node (its translations, then its
    rotations when there are some), of the dofs prescribed ``held`` bool [n_nodes, width] and of the supports in a
    frame (``tangent``: that of `Held`, None without any)."""
    n, width = held.shape
    d = min(width, 3)
    motions = np.eye(d) * ~held.reshape(n, -1, d)[:, :, :, None]
    if tangent is not None:
        dofs, P = tangent
        motions[dofs[:, 0] // width, dofs[:, 0] % width // d] = P
    return motions


def started(given: list, special: np.ndarray, held: np.ndarray, slave: np.ndarray, tangent) -> Started:
    """The `Started` of the components ``given`` (`Given`, in the order of the declarations) at the nodes ``special``
    (bool [n_nodes]). ``held`` and ``slave`` bool [n_nodes, width]: the dofs prescribed, the slaves of the relations;
    ``tangent`` that of `Held` (None: no support in a frame). At a node the directions add up at right angles; one that
    the earlier ones give already stays with them (said at INFO level); another is refused. The part of a direction
    along a prescribed dof is left out: that dof moves as its displacement imposes."""
    width = held.shape[1]
    moves = _motions(held, tangent)
    d = moves.shape[2]
    follows = slave.copy()
    if tangent is not None:
        follows.reshape(-1)[tangent[0]] = False                        # the slave of a support: P knows it
    entries, marked, moving = [], [], set()
    E = np.zeros((held.shape[0], moves.shape[1], d, d))                # the directions given at each node
    count = np.zeros(E.shape[:2], dtype=np.int64)
    for g in given:
        if not g.nodes.size:
            continue
        b = g.block // 3
        inside = np.einsum("nij,nj->ni", E[g.nodes, b], g.directions)
        apart = np.linalg.norm(g.directions - np.einsum("ni,nij->nj", inside, E[g.nodes, b]), axis=1)
        known, across = apart < _SAME, np.abs(inside).max(axis=1) < _SAME
        oblique = np.flatnonzero(~known & ~across)
        if oblique.size:
            raise ValueError(f"{g.owner}: at {oblique.size} of its nodes, e.g. node {int(g.nodes[oblique[0]])}, the "
                             f"direction of {g.key!r} is neither one that an earlier initial velocity gives nor at "
                             "right angles to them: their sum has no meaning; give the velocity of a node in one "
                             "declaration, or along the axes of one frame")
        if known.any():
            _log.info("%s: %d nodes have the velocity of %r already given by earlier initial velocities, which hold it",
                      g.owner, int(known.sum()), g.key)
        nodes, e = g.nodes[~known], g.directions[~known]
        E[nodes, b, count[nodes, b]] = e
        count[nodes, b] += 1
        free = np.einsum("nij,nj->ni", moves[nodes, b], e)
        columns = width * nodes[:, None] + g.block + np.arange(d)
        if ((np.abs(free) > _SAME) & ~follows.reshape(-1)[columns]).any():
            moving.add(g.declaration)
        row, c = np.nonzero((e != 0.0) & ~held.reshape(-1)[columns])
        entries.append((g.key, nodes[row], columns[row, c], e[row, c]))
        marked.append((g.declaration, columns[row, c]))
    return Started(special, tuple(e for e in entries if e[1].size), tuple(marked), frozenset(moving))


def settling(relations, slaves: np.ndarray, dofmap, length: float) -> tuple | None:
    """``(weights [n_nodes, width], scale [n_free])`` of the projection of a start on the motions that every relation of
    a model with supports in a frame admits (`model.structure.Structure._free`), ``scale`` the inverse of its diagonal;
    None when these supports are the only relations: each node has its own projector then (`Held.tangent`).

    The motion given goes to the closest one, sum over the dofs of w (T q - u)^2. The translations of a node have one
    weight, its rotations another: 0 where their declaration makes them follow others (the slaves of a constraint, the
    nodes of a rigid connection, the reference node of a mean one that its nodes carry, the slave nodes of a bond) and
    none of them stays free: they follow, as in a model without frame, where the masters keep what they are given. 1
    for the others (``length``^2 for the rotations, whatever the unit), so for a node of which some dofs follow and
    another stays free: which ones depends on the axes, and a weight per dof would too. Where a bond carries a support
    of the slave onto the master, the master then moves as the support asks, and no more.

    ``relations`` the `model.setup._Relation` (``follows``), ``slaves`` [m] the dof of each equation, ``dofmap`` the
    `assembly.DofMap`, ``length`` the size of the model (that of no axis)."""
    if all(r.support for r in relations):
        return None
    n, width = dofmap.n_nodes, dofmap.dofs_per_node
    of = np.concatenate([np.full(r.nodes.shape[0], r.follows) for r in relations])
    follows, free = np.zeros(n * width, dtype=bool), np.zeros(n * width, dtype=bool)
    follows[slaves[of]] = free[dofmap.free] = True
    weights, d = np.ones((n, width)), min(width, 3)
    for part, weight in ((slice(0, d), 1.0), (slice(d, width), length**2)):
        follow, stay = (x.reshape(n, width)[:, part].any(axis=1) for x in (follows, free))
        weights[:, part] = np.where(follow & ~stay, 0.0, weight)[:, None]
    T = dofmap._transform()
    diagonal = T.multiply(T).T @ weights.ravel()
    return weights, 1.0 / np.where(diagonal > 0.0, diagonal, 1.0)


# ------------------------------------------------------------------------------------------- the directions that stay
def moved(turned, nodes) -> None:
    """Refuse the coordinates ``nodes`` [n_nodes, 2 or 3] (`Structure.with_nodes`) that turn the directions of a
    cylindrical frame at the nodes of a declaration: ``turned`` ((owner, frame declaration, nodes, axes), ...), whose
    axes are those of the build. A move along the radius or the axis turns nothing. Traced coordinates (``jax.grad``,
    ``jax.jit``) cannot be compared: said at WARNING level."""
    if not turned:
        return
    names = [owner for owner, *_ in turned]
    if isinstance(nodes, jax.core.Tracer):
        _log.warning("with_nodes: the directions of the cylindrical frames of %s stay those of the build: the result "
                     "and its derivative are right only for coordinates that move their nodes along the radius or the "
                     "axis; else build the model again on the moved mesh", names)
        return
    dim = turned[0][3].shape[-1]
    new = np.asarray(nodes, dtype=np.float64)[:, :dim]
    changed = []
    for owner, frame, mine, axes in turned:
        difference = np.abs(axes_at(frame, mine, new) - axes)[~np.isnan(axes[:, 0, 0])]
        if not (difference <= _TURNED).all():                                            # (NaN: a node now on the axis)
            changed.append(owner)
    if changed:
        raise ValueError(f"with_nodes: the nodes of {changed} turn about the axis of their cylindrical frame, whose "
                         "directions are those of the build: the radial and tangential directions would be those of "
                         "the former shape; build the model again on the moved mesh (dataclasses.replace(mesh, "
                         "nodes=...), Setup.from_mapping(setup.to_mapping(), mesh).build()), or move these nodes "
                         "along the radius and the axis only")
