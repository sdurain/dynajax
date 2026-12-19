"""The bracket of ``meshes/bracket.py``, the assembly read by the oracle and the cross-code verification
(``oracle/export_hytwin_reference.py``, ``verification/cases_cross_code.py``).

* It refuses a geometry it cannot mesh.
* Its deck, read by `exchange.read_deck` without a card left aside, gives back its mesh: the nodes, the hex20
  cells, the node and element sets, and its surface as the same facet set, on the top face of the plate in the
  band of the joint.
"""
import numpy as np
import pytest

import dyna_jax as dj
from bracket import JOINT, PLATE, bracket, write_bracket


def test_the_bracket_refuses_a_geometry_it_cannot_mesh():
    """The screws and the band of the joint lie on a grid of 8 mm: a cell that does not divide it, or a number of
    layers that is not a positive integer, would give another plate without error."""
    for cell, layers in ((3.0, 2), (-8.0, 2), (0.0, 2), (8.0, 1.5), (8.0, 0)):
        with pytest.raises(ValueError, match="a positive divisor of 8 mm and layers an integer >= 1"):
            bracket(cell, layers)
    assert bracket(4.0, 1).n_cells == 24 * 12 * 1 + 4 * 2 * 2 * 2          # the plate, the screws


def test_the_deck_of_the_bracket_gives_back_its_mesh(tmp_path):
    """The deck read back: the same nodes and cells (Abaqus C3D20 order = VTK hex20 order), the same
    sets, and its *SURFACE the facet set it was written from, through the face labels of the reader; the facets of
    the joint are top faces (side 5 of a hex, normal +z) at z = the thickness of the plate, in its band."""
    mesh = bracket()
    deck = dj.exchange.read_deck(write_bracket(tmp_path / "bracket.inp"), units="mm")
    assert deck.unsupported == []
    read = dj.model.Mesh.from_deck(deck)
    np.testing.assert_array_equal(read.nodes, mesh.nodes)
    assert list(read.cells) == ["hex20"]
    np.testing.assert_array_equal(read.cells["hex20"], mesh.cells["hex20"])
    for kind in ("node_sets", "element_sets"):
        written, back = getattr(mesh, kind), getattr(read, kind)
        assert sorted(back) == sorted(written)
        for name, ids in written.items():
            np.testing.assert_array_equal(np.sort(back[name]), np.sort(ids))
    np.testing.assert_array_equal(read.facet_sets["FACE_JOINT"], mesh.facet_sets["FACE_JOINT"])
    rows = read.facet_sets["FACE_JOINT"]
    assert rows.shape == (12, 2) and set(rows[:, 1]) == {5}               # 2 x 6 cells of 8 mm, their tops
    corners = read.nodes[read.cells["hex20"][rows[:, 0]][:, 4:8]]
    assert np.allclose(corners[..., 2], PLATE[2])
    assert corners[..., 0].min() == JOINT[0] and corners[..., 0].max() == JOINT[1]
    assert np.isclose(read.nodes[read.node_sets["SCREW_HEADS"], 2], 24.0).all()
    assert (read.nodes[read.node_sets["BASE"], 0] == 0.0).all()
