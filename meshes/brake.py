"""The simplified brake of Sadet et al. (MSSP 153, 2021, Fig. 2 and Table 1): a disc and two pads, each a back
plate and a lining split by a slanted slot through its thickness (`two_pad_brake`).

The disc is the annulus of `box.ring`, its faces at z = -thickness / 2 and +thickness / 2. Each pad is a sector of
the annulus centred on the +y axis, one on each face of the disc. Its face is three Coons patches of
`disc._coons`: the part of the pad on one side of the slot, the slot, and the part on the other side. Their edges are
the arcs, the radial sides and the two straight edges of the slot, so the slot keeps its width exactly. The face
is extruded along z: the back plate under the whole face, the lining under both parts but not under the slot. The
back plate and the lining share their nodes (bonded); the lining and the disc have their own nodes (a contact).

Not part of the library, which has no mesher. Import with ``sys.path`` pointing at this folder, as for `box`.
"""
from __future__ import annotations

import numpy as np

from box import ring
from disc import _coons, _segment, combine
from dyna_jax.model import Mesh

#: The dimensions of Table 1 (m, rad): the disc, then the back plate and the lining (the same radii and angle).
DISC = {"thickness": 0.025, "inner": 0.0955, "outer": 0.1525}
PAD = {"inner": 0.0965, "outer": 0.1515, "angle": 2.0 * np.pi / 7.0, "plate": 0.007, "lining": 0.010,
       "slot": 0.005}
#: Angle of the slot to the radius through the middle of the pad (rad): about 25 degrees, read on Fig. 2 (the
#: paper gives only "a centered diagonal slot").
SLOT_ANGLE = np.radians(25.0)


def two_pad_brake(disc=(9, 216, 6), pad=(14, 15, 3, 5), slot_angle: float = SLOT_ANGLE, ground: bool = False) -> Mesh:
    """The mesh of the disc and its two pads, hex8.

    ``disc = (nr, nt, nz)``: cells along the radius, the turn and the thickness of the disc. ``pad = (nr, nt, nz_plate,
    nz_lining)``: cells of a pad along the radius, along the arc on each side of the slot (the slot is one cell
    wide), and across the back plate and the lining. The defaults give 18 468 cells and 23 760 nodes, the size of the
    paper's mesh (19 104 and 23 302).

    Parts: ``"DISC"``, ``"PAD_IN"`` (z < 0) and ``"PAD_OUT"`` (z > 0). Node sets: ``"DISC.inner"``, ``"DISC.z0"``,
    ``"DISC.z1"`` (the faces), ``"PAD_*.face"`` (the face of the lining against the disc) and ``"PAD_*.back"`` (the
    outer face of the back plate, under the pressure). Element sets: ``"PAD_*.plate"`` and ``"PAD_*.lining"``.
    ``ground=True`` adds a ``spring1`` cell on each node of the back faces, the element set ``"GROUND"``: the
    springs to the ground that hold the pads along z in a static analysis, which the contact alone does not
    (`Setup.elements(..., formulation="spring", z=...)`).
    """
    nr, nt, nz = disc
    ring_mesh = ring(nr, nt, nz, DISC["inner"], DISC["outer"], DISC["thickness"])
    ring_mesh = Mesh(ring_mesh.nodes - [0.0, 0.0, DISC["thickness"] / 2], ring_mesh.cells, ring_mesh.node_sets)
    face = _pad_face(pad[0], pad[1], slot_angle)
    mesh = combine({"DISC": ring_mesh, "PAD_IN": _pad(face, pad[2], pad[3], -1.0),
                    "PAD_OUT": _pad(face, pad[2], pad[3], 1.0)})
    if not ground:
        return mesh
    back = np.concatenate([mesh.node_sets["PAD_IN.back"], mesh.node_sets["PAD_OUT.back"]])
    return Mesh(mesh.nodes, {**mesh.cells, "spring1": back[:, None]}, mesh.node_sets,
                {**mesh.element_sets, "GROUND": mesh.n_cells + np.arange(back.size)})


def _pad_face(nr: int, nt: int, slot_angle: float) -> np.ndarray:
    """Nodes [2 nt + 2, nr + 1, 2] of the face of a pad, by column from -x to +x then along the radius: the part of
    the pad before the slot (nt cells), the slot (one cell), the part after it (nt cells)."""
    inner, outer, half = PAD["inner"], PAD["outer"], PAD["angle"] / 2
    middle = 0.5 * (inner + outer) * np.array([0.0, 1.0])                 # the centre of the pad, on +y
    along = np.array([np.sin(slot_angle), np.cos(slot_angle)])            # the slot, turned from the radius (+y)
    across = np.array([along[1], -along[0]])                              # toward +x
    t = np.linspace(0.0, 1.0, nr + 1)
    unit = lambda theta: np.array([np.sin(theta), np.cos(theta)])         # theta from +y, positive toward +x
    lines = [_segment(inner * unit(-half), outer * unit(-half), t)]       # the sides of the patches, inner to outer
    for side in (-1.0, 1.0):                                              # the edges of the slot
        point = middle + side * PAD["slot"] / 2 * across
        lines.append(_segment(_on_circle(point, along, inner), _on_circle(point, along, outer), t))
    lines.append(_segment(inner * unit(half), outer * unit(half), t))
    angle = lambda p: np.arctan2(p[0], p[1])
    patches = []
    for left, right, n in zip(lines[:-1], lines[1:], (nt, 1, nt)):
        arcs = []
        for end, radius in ((0, inner), (-1, outer)):
            theta = np.linspace(angle(left[end]), angle(right[end]), n + 1)
            arc = radius * np.stack([np.sin(theta), np.cos(theta)], axis=1)
            arc[0], arc[-1] = left[end], right[end]
            arcs.append(arc)
        patches.append(_coons(arcs[0], arcs[1], left, right))
    return np.concatenate([patches[0], patches[1][1:], patches[2][1:]])


def _on_circle(point: np.ndarray, direction: np.ndarray, radius: float) -> np.ndarray:
    """The point of the line ``point + s direction`` (unit direction) on the circle of ``radius``, the root s
    closer to 0."""
    s = np.roots([1.0, 2.0 * (point @ direction), point @ point - radius ** 2]).real
    return point + s[np.argmin(np.abs(s))] * direction


def _pad(face: np.ndarray, nz_plate: int, nz_lining: int, side: float) -> Mesh:
    """The pad of ``face`` on the side ``side`` (+1: z > 0) of the disc: the lining from the face of the disc
    outward, then the back plate; the column of the slot only in the back plate."""
    na, nb = face.shape[0] - 1, face.shape[1] - 1
    heights = DISC["thickness"] / 2 + np.concatenate([np.linspace(0.0, PAD["lining"], nz_lining + 1),
                                                      PAD["lining"] + np.linspace(0.0, PAD["plate"],
                                                                                  nz_plate + 1)[1:]])
    nk = heights.size                                                     # level k from the disc outward
    ids = np.arange((na + 1) * (nb + 1) * nk).reshape(na + 1, nb + 1, nk)
    nodes = np.concatenate([np.broadcast_to(face[:, :, None, :], (na + 1, nb + 1, nk, 2)),
                            np.broadcast_to(side * heights[None, None, :, None], (na + 1, nb + 1, nk, 1))],
                           axis=-1).reshape(-1, 3)
    a, b, k = (g.ravel() for g in np.meshgrid(np.arange(na), np.arange(nb), np.arange(nk - 1), indexing="ij"))
    quad = lambda level: np.stack([ids[a, b, level], ids[a + 1, b, level], ids[a + 1, b + 1, level],
                                   ids[a, b + 1, level]], axis=1)
    low, high = (quad(k), quad(k + 1)) if side > 0 else (quad(k + 1), quad(k))   # z increasing
    corners = face[np.stack([a, a + 1, a + 1, a], axis=1), np.stack([b, b, b + 1, b + 1], axis=1)]
    x, y = corners[..., 0], corners[..., 1]
    clockwise = ((x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1) < 0)[:, None]
    cells = np.concatenate([np.where(clockwise, low[:, ::-1], low), np.where(clockwise, high[:, ::-1], high)],
                           axis=1)
    lining = k < nz_lining
    keep = ~(lining & (a == na // 2))                                     # no lining in the slot
    cells, lining = cells[keep], lining[keep]
    used = np.unique(cells)
    renumber = np.full(ids.size, -1)
    renumber[used] = np.arange(used.size)
    return Mesh(nodes[used], {"hex8": renumber[cells]},
                {"face": renumber[ids[:, :, 0].ravel()], "back": renumber[ids[:, :, -1].ravel()]},
                {"lining": np.flatnonzero(lining), "plate": np.flatnonzero(~lining)})
