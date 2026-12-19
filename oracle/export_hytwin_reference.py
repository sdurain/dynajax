"""Export hytwin_solver references (K, M, modes, static deflection) for the oracle tests of dyna_jax.

Runs in the PyTorch environment of hytwin_solver, not in the JAX one:

    source ~/venv-gpu/bin/activate
    PYTHONPATH=<hytwin_solver> python oracle/export_hytwin_reference.py

It writes tests/data/hytwin_{hex8,tet4,hex20,tet10,ex3}_reference.npz, read by tests/test_oracle_hytwin.py. The mesh is
built here with NumPy (same layout as meshes/box.py) and stored in the file, so both codes run on
exactly the same nodes and cells.

The case ``bracket DECK`` (task T13.2) reads the deck of the bracket of meshes/bracket.py and writes
tests/data/hytwin_bracket_reference.npz (read by verification/cases_cross_code.py). First write the deck in the JAX
environment (``from bracket import write_bracket; write_bracket("bracket.inp")``, with meshes/ on sys.path), then:

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=$HYTWIN_SRC \\
        python oracle/export_hytwin_reference.py bracket bracket.inp
"""
import sys
from pathlib import Path

import numpy as np
import torch

from hytwin_solver.core import DeckData, ElementBlock, Scenario
from hytwin_solver.models.imported import ImportedModel

NX, NY, NZ = 6, 2, 3
LX, LY, LZ = 0.6, 0.1, 0.15                 # rectangular section: distinct bending frequencies
E, NU, RHO = 210e9, 0.3, 7850.0
TIP_FORCE = (0.0, 0.0, -1000.0)             # total force on the free end, split equally over its nodes
N_MODES = 6
OUT = Path(__file__).resolve().parents[1] / "tests" / "data"
#: Edges of hex8 and tet4 in the order of the mid-edge nodes of hex20 and tet10 (VTK).
EDGES = {"hex8": [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)],
         "tet4": [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]}
#: Kuhn split of a hex8 into 6 tet4, as in meshes/box.py.
HEX_TO_TETS = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])


def box_mesh():
    """Nodes [n, 3], hex8 cells [m, 8] (0-based) and the end faces, as in meshes/box.py."""
    axes = [np.linspace(0.0, length, n + 1) for length, n in ((LX, NX), (LY, NY), (LZ, NZ))]
    nodes = np.stack([g.ravel(order="F") for g in np.meshgrid(*axes, indexing="ij")], axis=1)

    def nid(i, j, k):
        return i + (NX + 1) * (j + (NY + 1) * k)

    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij"))
    cells = np.stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                      nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)], 1)
    x0 = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    x1 = np.flatnonzero(np.isclose(nodes[:, 0], LX))
    return nodes, cells, x0, x1


def to_quadratic(nodes, cells, linear_type):
    """One shared node at the middle of every edge (as meshes/box.py quadratic())."""
    edges = np.array(EDGES[linear_type])
    pairs = np.sort(cells[:, edges].reshape(-1, 2), axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    middle = len(nodes) + inverse.reshape(cells.shape[0], len(edges))
    return np.vstack([nodes, nodes[unique].mean(axis=1)]), np.hstack([cells, middle])


def export(cell_type: str) -> None:
    nodes, cells, x0, x1 = box_mesh()
    card = {"hex8": "CHEXA", "tet4": "CTETRA", "hex20": "CHEXA", "tet10": "CTETRA"}[cell_type]
    if cell_type in ("tet4", "tet10"):
        cells = cells[:, HEX_TO_TETS].reshape(-1, 4)
    if cell_type in ("hex20", "tet10"):
        nodes, cells = to_quadratic(nodes, cells, {"hex20": "hex8", "tet10": "tet4"}[cell_type])
        x0 = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
        x1 = np.flatnonzero(np.isclose(nodes[:, 0], LX))
    ids = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.int64)
    deck = DeckData(ids(np.arange(1, len(nodes) + 1)), torch.as_tensor(nodes, dtype=torch.float64),
                    elements=[ElementBlock(cell_type, ids(np.arange(1, len(cells) + 1)), ids(cells + 1), "PID_1",
                                           card)],
                    node_sets={"X0": ids(x0 + 1), "X1": ids(x1 + 1)},
                    element_sets={"PID_1": ids(np.arange(1, len(cells) + 1))}, units={"length": "m"},
                    source={"path": "box_hex8.bdf"})
    model = ImportedModel(deck, n_modes=N_MODES)
    model.material("PID_1", E=E, nu=NU, rho=RHO)
    model.section("PID_1", "solid")
    model.fix("X0", "123")
    model.load("X1", torch.as_tensor(TIP_FORCE, dtype=torch.float64) / len(x1))

    mats = model.matrices()                                      # all dofs, fixed ones included
    dofs = model.dofs().numpy()                                  # (node id, component 1..3) per row
    freqs = model.simulate(None, Scenario("modal", analysis="modal"))["freqs"].numpy()
    u = model.simulate(None, Scenario("static", analysis="static"))["u"].numpy()

    out = OUT / f"hytwin_{cell_type}_reference.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cell_type=cell_type, nodes=nodes, cells=cells, x0=x0, x1=x1, E=E, nu=NU, rho=RHO,
             tip_force=np.asarray(TIP_FORCE),
             K=mats["K"].to_dense().numpy(), M=mats["M"].to_dense().numpy(), dofs=dofs, freqs=freqs, u=u)
    print(f"written {out}: {len(nodes)} nodes, {len(cells)} {cell_type}, frequencies (Hz) {np.round(freqs, 2)}")


#: Smallest EX3 deck (ETH hole-bearing tests, Abaqus): one specimen in tet10, the bolt is a rigid surface.
EX3_DECK = "04_Abaqus_INPUTS/Hole_Bearing_SB_S355M_10_15.inp"


def export_ex3() -> None:
    """Free-free frequencies of the EX3 specimen (rigid R3D4 surfaces skipped), steel in SI units.

    Needs HYTWIN_USECASES (folder holding static_bolt/04_Abaqus_INPUTS.zip). hytwin converts the mm
    coordinates of the deck to metres; dyna_jax computes in mm-t-MPa: the frequencies in Hz agree."""
    import hashlib
    import os
    import tempfile
    import zipfile

    from hytwin_solver.exchange.fe.abaqus_inp import read_abaqus_inp

    archive = Path(os.environ["HYTWIN_USECASES"]) / "static_bolt" / "04_Abaqus_INPUTS.zip"
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as z:
        path = Path(z.extract(EX3_DECK, folder))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        deck = read_abaqus_inp(path, units="mm", skip_elements={"R3D4"})
    model = ImportedModel(deck, n_modes=18)
    model.material("Specimen-1", E=E, nu=NU, rho=RHO)
    model.section("Specimen-1", "solid")
    freqs = model.simulate(None, Scenario("modal", analysis="modal"))["freqs"].numpy()
    out = OUT / "hytwin_ex3_reference.npz"
    np.savez(out, deck=EX3_DECK, sha256=digest, E=E, nu=NU, rho=RHO, freqs=freqs)
    print(f"written {out}: elastic frequencies (Hz) {np.round(freqs[6:12], 3)}")


#: The materials of the bracket of meshes/bracket.py (SI): aluminium plate, steel screws.
BRACKET_MATERIALS = {"PLATE": (70e9, 0.33, 2700.0), **{f"SCREW_{k}": (210e9, 0.3, 7850.0) for k in range(1, 5)}}


def export_bracket(deck_path: str) -> None:
    """The bracket (mm deck) free: K X and M X for three random vectors X; clamped on BASE: ten frequencies; static
    under 10 N in -z at each node of SCREW_HEADS. K, M, u are in SI (the deck is read in mm and converted)."""
    import hashlib

    from hytwin_solver.exchange.fe.abaqus_inp import read_abaqus_inp

    path = Path(deck_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def model(n_modes):
        built = ImportedModel(read_abaqus_inp(path, units="mm"), n_modes=n_modes)
        for group, (young, nu, rho) in BRACKET_MATERIALS.items():
            built.material(group, E=young, nu=nu, rho=rho)
            built.section(group, "solid")
        return built

    free = model(10)
    dofs = free.dofs().numpy()
    mats = free.matrices()
    X = np.random.default_rng(0).standard_normal((len(dofs), 3))
    KX = mats["K"].to_dense().numpy() @ X
    MX = mats["M"].to_dense().numpy() @ X
    held = model(10)
    held.fix("BASE", "123")
    held.load("SCREW_HEADS", torch.as_tensor((0.0, 0.0, -10.0), dtype=torch.float64))
    freqs = held.simulate(None, Scenario("modal", analysis="modal"))["freqs"].numpy()
    u = held.simulate(None, Scenario("static", analysis="static"))["u"].numpy()
    out = OUT / "hytwin_bracket_reference.npz"
    np.savez_compressed(out, sha256=digest, dofs=dofs, X=X, KX=KX, MX=MX, freqs=freqs, u=u)
    print(f"written {out}: {len(dofs)} dofs, frequencies (Hz) {np.round(freqs, 4)}, max |u| {np.abs(u).max():.12g} m")


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "bracket":
        export_bracket(args[1])
        return
    for case in args or ("hex8", "tet4", "hex20", "tet10", "ex3"):
        export_ex3() if case == "ex3" else export(case)


if __name__ == "__main__":
    main()
