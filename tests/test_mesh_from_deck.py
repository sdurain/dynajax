"""Mesh.from_deck: a model read back from a file computes like the mesh it was written from.

The meshes are written with shuffled, non-contiguous file ids (Nastran) or through meshio (VTU), read
by ``dyna_jax.exchange.read_deck`` and compared with the mesh built directly: same frequencies, same
static response, same per-group material fields. The real EX3 decks (Abaqus, tet10) check the id and
set bookkeeping on a real model when ``HYTWIN_USECASES`` points at the use cases.
"""
import os
import zipfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from dyna_jax.exchange import DeckData, ElementBlock, read_deck
from dyna_jax.model import Mesh, Setup

STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
LX, LY, LZ = 1.0, 0.25, 0.5           # dyadic lengths: coordinates written exactly in text
NASTRAN_CARD = {"hex8": "CHEXA", "tet4": "CTETRA"}


def free_field(name, *fields):
    """Nastran free-field card, continued every 8 fields (as in the hytwin reader tests)."""
    text = [str(f) if not isinstance(f, float) else repr(f) for f in fields]
    lines = [",".join([name] + text[:8])]
    for k in range(8, len(text), 8):
        lines[-1] += ",+"
        lines.append(",".join(["+"] + text[k:k + 8]))
    return lines


def write_nastran(path, mesh, rng, clamped):
    """Bulk data of ``mesh``: shuffled GRID ids, cells with PID 1 (x < LX/2) or 2, SET1 10 = clamped."""
    node_ids = rng.permutation(np.arange(1, 5 * mesh.n_nodes))[:mesh.n_nodes]
    cell_ids = rng.permutation(np.arange(1, 5 * mesh.n_cells))[:mesh.n_cells]
    pids = np.where(mesh.cell_centers()[:, 0] < LX / 2, 1, 2)
    cards = [free_field("GRID", int(i), "", *map(float, x)) for i, x in zip(node_ids, mesh.nodes)]
    k = 0
    for cell_type, conn in mesh.cells.items():
        for cell in conn:
            cards.append(free_field(NASTRAN_CARD[cell_type], int(cell_ids[k]), int(pids[k]),
                                    *(int(n) for n in node_ids[cell])))
            k += 1
    cards.append(free_field("SET1", 10, *(int(n) for n in node_ids[clamped])))
    order = rng.permutation(len(cards))                         # card order does not matter
    lines = ["SOL 103", "CEND", "BEGIN BULK"] + [line for j in order for line in cards[j]] + ["ENDDATA"]
    path.write_text("\n".join(lines) + "\n")
    return node_ids, cell_ids, pids


def clamped(mesh, fixed, E=STEEL["E"]):
    """The setup of ``mesh`` of steel (``E``: a number or one value per cell), clamped on the nodes ``fixed``."""
    setup = Setup(mesh)
    setup.material("steel", **{**STEEL, "E": E})
    setup.displacement("clamp", nodes=fixed, x=0.0, y=0.0, z=0.0)
    return setup


def frequencies(mesh, fixed, E=STEEL["E"], n_modes=6):
    structure = clamped(mesh, fixed, E).build()
    return np.asarray(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), n_modes).frequencies)


def tip_deflection(mesh, fixed):
    """Vertical displacement of the corner (LX, 0, 0) under a total tip load on the face x = LX."""
    setup = clamped(mesh, fixed)
    setup.force("tip", nodes=mesh.nodes_where(lambda x, y, z: x == LX), z=-1000.0, total=True)
    structure = setup.build()
    u = dj.linalg.factorize(structure.stiffness()).solve(structure.load())
    corner = mesh.nodes_where(lambda x, y, z: (x == LX) & (y == 0.0) & (z == 0.0))
    return float(u[structure.dofmap.free_dofs(corner, "z")[0]])


def test_nastran_round_trip_computes_the_same(tmp_path):
    """Mixed hex8 + tet4 cantilever written to Nastran with shuffled ids and card order: ids, sets and
    coordinates map back to the written mesh; frequencies, static deflection and a two-material field
    built from the PID groups equal those of the direct mesh."""
    direct = box(4, 2, 2, LX, LY, LZ, tet_from_x=LX / 2)
    held = direct.node_sets["x0"]
    node_ids, cell_ids, pids = write_nastran(tmp_path / "beam.bdf", direct, np.random.default_rng(3), held)
    deck = read_deck(tmp_path / "beam.bdf", units="m")
    mesh = Mesh.from_deck(deck)

    # bookkeeping: file ids, node order (sorted ids), cells by type, sets
    order = np.argsort(node_ids)
    assert np.array_equal(mesh.node_ids, node_ids[order])
    assert np.array_equal(mesh.nodes, direct.nodes[order])
    assert sorted(mesh.cells) == ["hex8", "tet4"] and mesh.n_cells == direct.n_cells
    assert np.array_equal(np.sort(mesh.cell_ids), np.sort(cell_ids))
    assert np.array_equal(mesh.node_ids[mesh.node_sets["SET1_10"]], np.sort(node_ids[held]))
    centres = mesh.cell_centers()
    assert (centres[mesh.element_sets["PID_1"], 0] < LX / 2).all()
    assert (centres[mesh.element_sets["PID_2"], 0] > LX / 2).all()
    assert mesh.element_sets["PID_1"].size == (pids == 1).sum()

    # computation: the mesh read back is the same model
    f_direct = frequencies(direct, held)
    f_read = frequencies(mesh, "SET1_10")
    assert np.allclose(f_read, f_direct, rtol=1e-10, atol=0.0)
    assert tip_deflection(mesh, "SET1_10") == pytest.approx(tip_deflection(direct, held), rel=1e-10)

    # a material per property group: E from the PID sets equals E from the cell positions
    E_read = jnp.full(mesh.n_cells, 210e9).at[mesh.element_sets["PID_2"]].set(70e9)
    E_direct = jnp.where(jnp.asarray(direct.cell_centers()[:, 0]) < LX / 2, 210e9, 70e9)
    f_read = frequencies(mesh, "SET1_10", E_read)
    f_direct = frequencies(direct, held, E_direct)
    assert np.allclose(f_read, f_direct, rtol=1e-10, atol=0.0)


def test_meshio_round_trip_computes_the_same(tmp_path):
    """The same mixed mesh written by meshio (VTU, ids 1..n in the file order) gives the same
    frequencies; node and cell ids are the file order."""
    meshio = pytest.importorskip("meshio")
    direct = box(4, 2, 2, LX, LY, LZ, tet_from_x=LX / 2)
    meshio.write(tmp_path / "beam.vtu", meshio.Mesh(direct.nodes, [("hexahedron", direct.cells["hex8"]),
                                                                  ("tetra", direct.cells["tet4"])]))
    mesh = Mesh.from_deck(read_deck(tmp_path / "beam.vtu", units="m"))
    assert np.array_equal(mesh.nodes, direct.nodes)
    assert np.array_equal(mesh.node_ids, np.arange(1, direct.n_nodes + 1))
    assert all(np.array_equal(mesh.cells[t], direct.cells[t]) for t in ("hex8", "tet4"))
    held = mesh.nodes_where(lambda x, y, z: x == 0.0)
    assert np.allclose(frequencies(mesh, held), frequencies(direct, "x0"), rtol=1e-10, atol=0.0)


#: VTK order -> Nastran order of the 20-node CHEXA: Nastran puts the vertical edges (VTK 16-19) before the
#: top ones (VTK 12-15). The 10-node CTETRA has the VTK order.
NASTRAN_FROM_VTK = {"hex20": [*range(12), 16, 17, 18, 19, 12, 13, 14, 15], "tet10": list(range(10))}
QUADRATIC_CARD = {"hex20": "CHEXA", "tet10": "CTETRA"}
MESHIO_TYPE = {"hex20": "hexahedron20", "tet10": "tetra10"}


@pytest.mark.parametrize("cell_type", ["hex20", "tet10"])
@pytest.mark.parametrize("file_format", ["nastran", "gmsh", "vtu"])
def test_quadratic_cells_read_back_compute_the_same(tmp_path, cell_type, file_format):
    """A hex20 or tet10 cantilever written in each format's own node order (Nastran CHEXA puts the
    vertical edges first; gmsh numbers tet10 and hex20 differently from VTK, through meshio) and read
    back: same frequencies as the direct mesh, so every cell came back in the VTK order."""

    direct = box(4, 1, 2, LX, LY, LZ, cell_type={"hex20": "hex8", "tet10": "tet4"}[cell_type]).with_degree(2)
    conn = direct.cells[cell_type]
    if file_format == "nastran":
        cards = [free_field("GRID", i + 1, "", *map(float, x)) for i, x in enumerate(direct.nodes)]
        cards += [free_field(QUADRATIC_CARD[cell_type], k + 1, 1,
                             *(int(n) + 1 for n in cell[NASTRAN_FROM_VTK[cell_type]]))
                  for k, cell in enumerate(conn)]
        path = tmp_path / "beam.bdf"
        path.write_text("\n".join(["BEGIN BULK"] + [line for c in cards for line in c] + ["ENDDATA"]) + "\n")
    else:
        meshio = pytest.importorskip("meshio")
        path = tmp_path / ("beam.msh" if file_format == "gmsh" else "beam.vtu")
        options = {"file_format": "gmsh22", "binary": False} if file_format == "gmsh" else {}
        meshio.write(path, meshio.Mesh(direct.nodes, [(MESHIO_TYPE[cell_type], conn)]), **options)
    mesh = Mesh.from_deck(read_deck(path, units="m"))
    assert list(mesh.cells) == [cell_type] and np.array_equal(mesh.nodes, direct.nodes)
    held = mesh.nodes_where(lambda x, y, z: x == 0.0)
    np.testing.assert_allclose(frequencies(mesh, held), frequencies(direct, "x0"), rtol=1e-10)


def test_unsupported_types_are_kept_then_skipped_at_reading(tmp_path):
    """A shell on a face of a solid is kept by from_deck (quad4 cells) and refused by the build without its elements
    declaration (every cell enters the model), with the type named; read_deck(skip_elements=...) drops it and reports
    it."""
    cards = [free_field("GRID", i + 1, "", *map(float, p)) for i, p in enumerate(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])]
    cards += [free_field("CHEXA", 1, 1, *range(1, 9)), free_field("CQUAD4", 2, 2, 5, 6, 7, 8)]
    path = tmp_path / "skin.bdf"
    path.write_text("\n".join(["BEGIN BULK"] + [l for c in cards for l in c] + ["ENDDATA"]) + "\n")
    mesh = Mesh.from_deck(read_deck(path, units="m"))
    assert list(mesh.cells) == ["hex8", "quad4"] and mesh.cell_ids.tolist() == [1, 2]
    with pytest.raises(ValueError, match="1 quad4 cells of a 3D model"):
        clamped(mesh, mesh.nodes_where(lambda x, y, z: z == 0.0)).build()
    deck = read_deck(path, units="m", skip_elements={"CQUAD4"})
    assert [c.card for c in deck.unsupported if c.card == "CQUAD4"] == ["CQUAD4"]
    mesh = Mesh.from_deck(deck)
    assert list(mesh.cells) == ["hex8"] and "PID_2" not in mesh.element_sets
    clamped(mesh, mesh.nodes_where(lambda x, y, z: z == 0.0)).build()


def test_ids_absent_from_the_file_raise():
    """A set that names an id the file does not define (DeckData.check reports it) cannot become
    indices: from_deck raises and names the set."""
    block = ElementBlock("tet4", np.array([7]), np.array([[1, 2, 3, 4]]))
    coords = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    deck = DeckData(np.array([1, 2, 3, 4]), coords, elements=[block], node_sets={"bad": np.array([4, 99])})
    assert deck.check() != []
    with pytest.raises(ValueError, match="node set 'bad'.*99"):
        Mesh.from_deck(deck)
    deck = DeckData(np.array([1, 2, 3, 4]), coords, elements=[block], element_sets={"E": np.array([8])})
    with pytest.raises(ValueError, match="element set 'E'.*8"):
        Mesh.from_deck(deck)


def test_mesh_validates_ids_and_element_sets():
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    cells = {"tet4": np.array([[0, 1, 2, 3]])}
    with pytest.raises(ValueError, match="element set 'E'"):
        Mesh(nodes, cells, element_sets={"E": [1]})
    with pytest.raises(ValueError, match=r"node_ids must have shape \[n_nodes\]"):
        Mesh(nodes, cells, node_ids=[1, 2, 3])
    with pytest.raises(ValueError, match="cell_ids contains duplicates"):
        Mesh(nodes, {"tet4": np.array([[0, 1, 2, 3], [0, 2, 1, 3]])}, cell_ids=[5, 5])
    mesh = Mesh(nodes, cells)
    assert mesh.node_ids is None and mesh.cell_ids is None and mesh.element_sets == {}


def _usecases():
    root = os.environ.get("HYTWIN_USECASES")
    if not root or not (Path(root) / "static_bolt" / "04_Abaqus_INPUTS.zip").is_file():
        pytest.skip("real data absent: set HYTWIN_USECASES to the folder holding static_bolt/")
    return Path(root)


def _ex3_deck(tmp_path, name):
    with zipfile.ZipFile(_usecases() / "static_bolt" / "04_Abaqus_INPUTS.zip") as archive:
        archive.extract(name, tmp_path)
    return tmp_path / name


def test_ex3_abaqus_deck(tmp_path):
    """EX3 (ETH bolted connections, Abaqus, tet10 + rigid R3D4 surfaces): every element block becomes
    cells, every node and element set keeps its file ids through the indices; the rigid surfaces
    (quad4 cells that no elements declares as shells) are refused by the build, which names them."""
    with zipfile.ZipFile(_usecases() / "static_bolt" / "04_Abaqus_INPUTS.zip") as archive:
        name = sorted(n for n in archive.namelist() if n.lower().endswith(".inp"))[0]
    deck = read_deck(_ex3_deck(tmp_path, name), units="mm")
    mesh = Mesh.from_deck(deck)
    assert mesh.n_nodes == deck.n_nodes and mesh.n_cells == deck.n_elements
    assert set(mesh.cells) == {"tet10", "quad4"}
    for name, ids in deck.node_sets.items():
        assert np.array_equal(mesh.node_ids[mesh.node_sets[name]], np.unique(ids)), name
    for name, ids in deck.element_sets.items():
        assert np.array_equal(np.sort(mesh.cell_ids[mesh.element_sets[name]]), np.unique(ids)), name
    setup = Setup(mesh)
    setup.material("steel", E=1.0, nu=0.3)
    with pytest.raises(ValueError, match="quad4 cells of a 3D model"):
        setup.build()


def test_ex3_free_specimen_matches_hytwin(tmp_path):
    """Real real mesh, end to end: the smallest EX3 deck read without its rigid surfaces is one tet10
    specimen (one connected component, counted from the connectivity); every Jacobian is positive
    (the build checks the 14 points of every cell); the nodes of the skipped rigid surfaces are in no cell, dropped
    by the build; the free-free analysis in mm-t-s-N-MPa gives
    exactly 6 rigid modes, then the elastic frequencies that hytwin_solver computes in SI on the same
    deck (oracle/export_hytwin_reference.py ex3), to 1e-9."""
    import hashlib

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    reference = np.load(Path(__file__).parent / "data" / "hytwin_ex3_reference.npz")
    path = _ex3_deck(tmp_path, str(reference["deck"]))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == str(reference["sha256"])
    mesh = Mesh.from_deck(read_deck(path, units="mm", skip_elements={"R3D4"}))
    conn = mesh.cells["tet10"]
    used = mesh.used_nodes()
    incidence = csr_matrix((np.ones(conn.size),
                            (np.repeat(np.arange(len(conn)), 10), np.searchsorted(used, conn.ravel()))))
    assert connected_components(incidence.T @ incidence, directed=False)[0] == 1

    setup = Setup(mesh)
    setup.material("steel", E=float(reference["E"]) / 1e6, nu=float(reference["nu"]),
                   rho=float(reference["rho"]) * 1e-12)
    structure = setup.build()
    assert structure.dofmap.n_free == 3 * used.size                    # the nodes of the skipped rigid surfaces
    modal = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 18)
    lam, freqs = np.asarray(modal.eigenvalues), np.asarray(modal.frequencies)
    assert np.abs(lam[:6]).max() < 1e-8 * lam[6]
    np.testing.assert_allclose(freqs[6:], reference["freqs"][6:], rtol=1e-9)


# ----------------------------------------------------------------- sets made in code (15/11/2026)
def test_sets_made_in_code_are_checked_and_added_to_a_copy():
    """cells_where (cell centres), nodes_of (nodes of cells, across the blocks of a mixed mesh) and
    with_sets (a checked copy; the mesh is frozen, a name already present is replaced)."""
    mesh = box(4, 2, 2, 0.4, 0.2, 0.2, tet_from_x=0.2)                    # hex8 then tet4 blocks
    assert list(mesh.cells) == ["hex8", "tet4"]
    left = mesh.cells_where(lambda x, y, z: x < 0.2)
    np.testing.assert_array_equal(left, np.flatnonzero(mesh.cell_centers()[:, 0] < 0.2))
    assert left.size == mesh.cells["hex8"].shape[0]                       # the hexes are on the left
    np.testing.assert_array_equal(mesh.nodes_of(np.arange(mesh.n_cells)), mesh.used_nodes())
    tets = np.arange(mesh.cells["hex8"].shape[0], mesh.n_cells)
    np.testing.assert_array_equal(mesh.nodes_of(tets[:1]), np.sort(mesh.cells["tet4"][0]))
    assert mesh.nodes_of([]).size == 0
    with pytest.raises(ValueError, match="outside"):
        mesh.nodes_of([mesh.n_cells])
    tip = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.4))
    edited = mesh.with_sets(node_sets={"TIP": tip[::-1], "x0": [0]}, element_sets={"LEFT": np.r_[left, left]})
    np.testing.assert_array_equal(edited.node_sets["TIP"], tip)            # sorted, unique
    np.testing.assert_array_equal(edited.element_sets["LEFT"], left)
    np.testing.assert_array_equal(edited.node_sets["x0"], [0])             # replaced in the copy...
    assert mesh.node_sets["x0"].size > 1 and "TIP" not in mesh.node_sets   # ...the mesh is unchanged
    assert set(edited.node_sets) == set(mesh.node_sets) | {"TIP"}
    with pytest.raises(ValueError, match="element set 'BAD'"):
        mesh.with_sets(element_sets={"BAD": [mesh.n_cells]})


def test_review_masks_and_predicates_are_refused():
    """Review: a boolean mask given as indices would be read as {0, 1}; a predicate that is not a
    boolean array of the right shape (a scalar, Python 'and') is refused with what to write instead."""
    mesh = box(4, 2, 2)
    mask = mesh.cell_centers()[:, 0] > 0.5
    with pytest.raises(ValueError, match="boolean mask"):
        mesh.nodes_of(mask)
    with pytest.raises(ValueError, match="boolean mask"):
        mesh.with_sets(element_sets={"RIB": mask})
    with pytest.raises(ValueError, match="integers"):
        mesh.with_sets(node_sets={"N": [0.5, 1.0]})
    np.testing.assert_array_equal(mesh.with_sets(node_sets={"N": np.array([1.0, 0.0])}).node_sets["N"], [0, 1])
    with pytest.raises(ValueError, match="boolean array of shape"):
        mesh.cells_where(lambda x, y, z: True)
    with pytest.raises(ValueError, match="boolean array of shape"):
        mesh.nodes_where(lambda x, y, z: x)
