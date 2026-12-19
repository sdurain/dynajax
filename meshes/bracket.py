"""A bracket, written as the Abaqus deck that a pre-processor would give.

An aluminium plate of 96 x 48 x 8 mm (x, y, z), clamped on its edge x = 0, carries four steel
screws of 8 x 8 mm that stand 16 mm high on its top face, near its free end. One conforming mesh
of hex20 cells, 8 mm in the plane and 4 mm high by default (the screws share the nodes of the
plate where they stand), with

* the element sets ``PLATE`` and ``SCREW_1`` to ``SCREW_4``;
* the node sets ``BASE`` (the edge x = 0) and ``SCREW_HEADS`` (the top faces of the screws);
* the surface ``FACE_JOINT``: the band 32 <= x <= 48 of the top face of the plate, where a mating
  part presses it.

Not part of the library, which reads decks and writes none: a test mesher, like `box` and `disc`.
Import with ``sys.path`` pointing at this folder (tests/conftest.py does it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from box import box
from dyna_jax.model import Mesh

#: Length, width and thickness of the plate [mm].
PLATE = (96.0, 48.0, 8.0)
#: Height of the screws above the plate and the side of their square section [mm].
SCREW_HEIGHT, SCREW_SIDE = 16.0, 8.0
#: The corner (smallest x, y) of each screw on the plate [mm], SCREW_1 first.
SCREWS = ((64.0, 8.0), (64.0, 32.0), (80.0, 8.0), (80.0, 32.0))
#: The band of the top face of the plate where the surface FACE_JOINT lies, in x [mm].
JOINT = (32.0, 48.0)
#: Abaqus face labels of a hexahedron by their corners (0-based positions in the cell).
_ABAQUS_FACES = {"S1": (0, 1, 2, 3), "S2": (4, 5, 6, 7), "S3": (0, 1, 5, 4),
                 "S4": (1, 2, 6, 5), "S5": (2, 3, 7, 6), "S6": (3, 0, 4, 7)}


def bracket(cell: float = 8.0, layers: int = 2) -> Mesh:
    """The mesh of the bracket, its sets and its facet set: hex20 cells of ``cell`` mm in the plane
    (8 or a divisor of it, the size of the screws) and ``layers`` cells across the plate."""
    length, width, thickness = PLATE
    if not (cell > 0 and (8.0 / cell).is_integer()) or not (isinstance(layers, int) and layers >= 1):
        raise ValueError(f"cell is a positive divisor of 8 mm and layers an integer >= 1, got {cell!r} and "
                         f"{layers!r}")
    height = thickness + SCREW_HEIGHT
    counts = (round(length / cell), round(width / cell), round(height * layers / thickness))
    grid = box(*counts, length, width, height)
    x, y, z = grid.cell_centers().T
    plate = z < thickness
    screws = [(z > thickness) & (x > x0) & (x < x0 + SCREW_SIDE) & (y > y0)
              & (y < y0 + SCREW_SIDE) for x0, y0 in SCREWS]
    keep = plate | np.any(screws, axis=0)
    used, conn = np.unique(grid.cells["hex8"][keep], return_inverse=True)
    mesh = Mesh(grid.nodes[used], {"hex8": conn.reshape(-1, 8)}).with_degree(2)

    skin = mesh.boundary()
    (faces,) = skin.facets.values()
    corners = mesh.nodes[faces[:, :4]]
    joint = (np.isclose(corners[..., 2], thickness).all(axis=1)
             & (corners[..., 0] >= JOINT[0]).all(axis=1)
             & (corners[..., 0] <= JOINT[1]).all(axis=1))
    return mesh.with_sets(
        node_sets={"BASE": mesh.nodes_where(lambda x, y, z: x == 0.0),
                   "SCREW_HEADS": mesh.nodes_where(lambda x, y, z: np.isclose(z, height))},
        element_sets={"PLATE": np.flatnonzero(plate[keep]),
                      **{f"SCREW_{k}": np.flatnonzero(s[keep])
                         for k, s in enumerate(screws, start=1)}},
        facet_sets={"FACE_JOINT": np.stack([skin.cell[joint], skin.side[joint]], axis=1)})


def write_abaqus(mesh: Mesh, path) -> Path:
    """Write a hex20 mesh as a flat Abaqus deck (ids from 1): its nodes, its C3D20 elements, its
    node and element sets, and its facet sets as element-based surfaces."""
    (cell_type, conn), = mesh.cells.items()
    if cell_type != "hex20":
        raise ValueError(f"write_abaqus writes hex20 cells, got {cell_type!r}")
    from dyna_jax.exchange import FACES
    label = {side: next(name for name, corners in _ABAQUS_FACES.items()
                        if set(corners) == set(face))
             for side, face in enumerate(FACES["hex20"])}

    def rows(ids):                                # 16 numbers per line at most
        ids = [str(i + 1) for i in np.asarray(ids).tolist()]
        return [", ".join(ids[k:k + 16]) for k in range(0, len(ids), 16)]

    lines = ["** a bracket: an aluminium plate and four steel screws (mm)", "*Node"]
    lines += [f"{k + 1}, {x!r}, {y!r}, {z!r}" for k, (x, y, z) in enumerate(mesh.nodes.tolist())]
    lines += ["*Element, type=C3D20"]
    for k, cell in enumerate(conn.tolist()):  # an element on two lines: 16 numbers, then 5
        numbers = [str(k + 1)] + [str(n + 1) for n in cell]
        lines += [", ".join(numbers[:16]) + ",", ", ".join(numbers[16:])]
    for name, ids in mesh.element_sets.items():
        lines += [f"*Elset, elset={name}"] + rows(ids)
    for name, ids in mesh.node_sets.items():
        lines += [f"*Nset, nset={name}"] + rows(ids)
    for name, facets in mesh.facet_sets.items():
        lines += [f"*Surface, type=ELEMENT, name={name}"]
        lines += [f"{cell + 1}, {label[side]}" for cell, side in facets.tolist()]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_bracket(path, cell: float = 8.0, layers: int = 2) -> Path:
    """Write the deck of the bracket (`bracket`) to ``path`` and return the path."""
    return write_abaqus(bracket(cell, layers), path)
