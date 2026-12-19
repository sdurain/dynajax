"""Matching of the facets of a boundary group with the faces of the elements (meshio reader).

A facet (cell of a group of dimension ``dim - 1``) designates the face of an element that has
the same corner nodes. The face keys (sorted corners, padded with 0) are encoded by rank, the
faces with the same code are sorted (stable sort) and ``np.searchsorted`` bounds, for each
facet, the range of the faces with the same key. No loop over the elements.
"""

from __future__ import annotations

import numpy as np

from dyna_jax.exchange.deck import FACES

__all__ = ["KEY_WIDTH", "FACET_CORNERS", "MESHIO_ELEMENTS", "codes", "face_table",
           "facet_keys", "match"]

#: Width of the face keys: the largest number of corners of a face (quad4, hex8).
KEY_WIDTH = 4

#: meshio type of a facet (cell of a group of dimension ``dim - 1``) -> number of its corner
#: nodes.
FACET_CORNERS = {"line": 2, "line3": 2, "triangle": 3, "triangle6": 3, "quad": 4, "quad9": 4}

#: meshio cell type -> neutral type of ``dyna_jax.exchange.deck.ELEMENT_TYPES``.
#: ``"vertex"`` -> None: a point cell is never an element. The node order of meshio is that
#: of ``DeckData`` (VTK).
MESHIO_ELEMENTS = {"vertex": None, "line": "bar2", "line3": "beam3", "triangle": "tri3",
                   "triangle6": "tri6", "quad": "quad4", "quad8": "quad8", "tetra": "tet4",
                   "tetra10": "tet10", "pyramid": "pyramid5", "wedge": "wedge6",
                   "wedge15": "wedge15", "hexahedron": "hex8", "hexahedron20": "hex20"}


def codes(rows: np.ndarray, base: int) -> np.ndarray:
    """Rank of each row among the distinct rows of ``rows [F, W]`` (integers in
    ``[0, base)``): two equal rows have the same code, two different rows do not.

    One column at a time (1-d ``np.unique``, ``code`` in ``[0, F)``); exact as long as
    ``F * base < 2**63``. The encoding is the same for all the rows passed together: this is
    what makes face keys and facet keys comparable.
    """
    code = np.zeros(rows.shape[0], dtype=np.int64)
    for j in range(rows.shape[1]):
        code = np.unique(code * base + rows[:, j], return_inverse=True)[1].reshape(-1)
    return code.astype(np.int64)


def facet_keys(nodes: np.ndarray, corners: int) -> np.ndarray:
    """Facet keys ``[n, KEY_WIDTH]``: their first ``corners`` nodes, sorted, padded with 0.

    Parameters
    ----------
    nodes : int64 [n, k]
        Node ids (>= 1) of each facet; the first ``corners`` columns are the corners.
    corners : int
        Number of corners (2 to :data:`KEY_WIDTH`).
    """
    ends = np.sort(np.asarray(nodes, dtype=np.int64)[:, :corners], axis=1)
    padding = np.zeros((ends.shape[0], KEY_WIDTH - corners), dtype=np.int64)
    return np.concatenate([ends, padding], axis=1)


def face_table(blocks) -> tuple:
    """Keys and ``(element id, face)`` pairs of the faces of all the elements of ``blocks``.

    For each block (``ElementBlock``) and each face ``f`` of ``FACES[block.type]``: one key
    row (corner nodes of the face, sorted, padded with 0 up to :data:`KEY_WIDTH`) and the pair
    ``(id, f)``. Order: block, then face, then element.

    Returns
    -------
    (int64 [F, KEY_WIDTH], int64 [F, 2]) (empty without element).
    """
    keys, pairs = [], []
    for b in blocks:
        for f, local in enumerate(FACES[b.type]):
            keys.append(facet_keys(b.connectivity[:, list(local)], len(local)))
            pairs.append(np.stack([b.ids, np.full_like(b.ids, f)], axis=1))
    if not keys:
        return (np.zeros((0, KEY_WIDTH), dtype=np.int64), np.zeros((0, 2), dtype=np.int64))
    return np.concatenate(keys), np.concatenate(pairs)


def match(face_rows: np.ndarray, facet_rows: np.ndarray, base: int) -> tuple:
    """Faces with the same key as each facet: ``(order, left, counts)``.

    The faces of facet ``i`` are ``order[left[i] : left[i] + counts[i]]`` (row indices of
    ``face_rows``); ``counts[i] == 0``: facet without a face. Faces with the same key keep
    their input order (stable sort): sort the faces by element id before the call so that the
    first one is that of the smallest id.

    Parameters
    ----------
    face_rows, facet_rows : int64 [., KEY_WIDTH]
        Keys of the faces and of the facets (:func:`face_table`, :func:`facet_keys`).
    base : int
        Largest node id + 1.
    """
    code = codes(np.concatenate([face_rows, facet_rows]), base)
    n_faces = face_rows.shape[0]
    face_codes, facet_codes = code[:n_faces], code[n_faces:]
    order = np.argsort(face_codes, kind="stable")
    sorted_codes = face_codes[order]
    left = np.searchsorted(sorted_codes, facet_codes, side="left")
    right = np.searchsorted(sorted_codes, facet_codes, side="right")
    return order, left, right - left
