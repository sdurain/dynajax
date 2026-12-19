"""The comparisons of dyna_jax with other codes on common cases (task T13.2): ANSYS (the matrices exported from the
model of the pin-disc), hytwin_solver (PyTorch; the bracket of meshes/bracket.py and the console of the oracle tests)
and Abaqus (the EX3 curves, not comparable yet). The report is ``python -m verification --kind cross-code``.

The references are data of another code, read here as data: the matrices of ANSYS by SciPy (``HYTWIN_PINDISC``, the
folder ``simulation/data/macro``, read only), the numbers of hytwin_solver in
``tests/data/hytwin_bracket_reference.npz``
(``oracle/export_hytwin_reference.py bracket``). Never two calls of dyna_jax. The ANSYS cases are work of the host
(SciPy, SuperLU): the CPU; the bracket runs on both devices.

Every gap of a matrix is relative to the reference: Frobenius norm ("frobenius"), or the largest entry of the
difference over the largest entry of the reference ("max entry"); a quantity whose reference is 0 is an absolute gap.
"""
from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import dyna_jax as dj
from dyna_jax.model import Mesh, ProductTree, Setup

from verification.cases_nafems import _modes
from verification.registry import Case, Level, Reference

_DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
_ORTHO = "orthotropic_elastic"
#: The pad of the pin-disc as the deck writes it (global axes): Ex = Ez = 2.0 GPa, Ey = 1.7 GPa, the three ratios
#: p = 0.15 of the deck read with the second axis loaded (nu_ij = p E_i / E_j), the shear moduli on 9 digits.
PAD_DECK = dict(Ex=2.0e9, Ey=1.7e9, Ez=2.0e9, p=0.15, G_xy=869565217.0, G_yz=739130435.0, G_xz=869565217.0)
#: The material of each body (the deck's MPDATA): E [Pa], nu, rho [kg/m3]; the pad is `_pad_values`.
BODIES = {"DISC": (130e9, 0.21, 7110.0), "LAME": (77e9, 0.32, 2760.0), "MASS": (210e9, 0.30, 7850.0)}
PAD_RHO = 2400.0
#: The imposed displacement of the pressing step [m] (`convert_matrices.py` of the thesis: U0 = -1.1137e-4 x 1.15).
PRESS = -1.1137e-4 * 1.15
#: Total mass of the four bodies in the x direction, u_x^T M u_x of the matrix of ANSYS [kg] (measured, `_pindisc`).
PINDISC_MASS = 4.321499762417737


def _pad_values() -> dict:
    """The values of `orthotropic_elastic` for the pad: nu_ij = p_ij E_i / E_j (the conversion of its docstring)."""
    d = PAD_DECK
    E = {"x": d["Ex"], "y": d["Ey"], "z": d["Ez"]}
    nu = {f"nu_{a}{b}": d["p"] * E[a] / E[b] for a, b in ("xy", "yz", "xz")}
    return dict(Ex=d["Ex"], Ey=d["Ey"], Ez=d["Ez"], **nu, G_xy=d["G_xy"], G_yz=d["G_yz"], G_xz=d["G_xz"])


# ---------------------------------------------------------------------------------------------------- pin-disc
@functools.lru_cache(maxsize=1)
def _pindisc():
    """The deck of the pin-disc (mesh, tree) and the matrices of ANSYS (K, M csr on every dof, F [n, 1])."""
    root = Path(os.environ["HYTWIN_PINDISC"])
    deck = dj.exchange.read_deck(root / "ansys" / "model.cdb", units="m")
    mesh, tree = Mesh.from_deck(deck), ProductTree.from_deck(deck)
    K = sp.load_npz(root / "full" / "K.npz").tocsr()
    M = sp.load_npz(root / "full" / "M.npz").tocsr()
    return mesh, tree, K, M, np.load(root / "full" / "F.npy")


def _pindisc_structure(held: bool, pressed: bool = False):
    """The four bodies in the mean dilatation (the element of this deck in ANSYS), the pad orthotropic; ``held``: the
    disc clamped on CL_DISC and the ends of the blade BC_ENTRE and BC_SORTI held in x, y (and ``pressed``: pushed by
    `PRESS` in z, else held in z)."""
    mesh, tree = _pindisc()[:2]
    setup = Setup(mesh, tree)
    for part, (E, nu, rho) in BODIES.items():
        setup.material(part.lower(), E=E, nu=nu, rho=rho)
        setup.assign(part.lower(), cells=f"model/{part}")
    setup.material("pad", law=_ORTHO, rho=PAD_RHO, **_pad_values())
    setup.assign("pad", cells="model/PATIN")
    setup.elements("all", integration="bbar")
    if held:
        setup.displacement("clamp", nodes="CL_DISC", x=0.0, y=0.0, z=0.0)
        setup.displacement("ends", nodes=["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z=PRESS if pressed else 0.0)
    return setup.build()


def _gaps(matrix, reference, rows=None) -> tuple:
    """(Frobenius, max entry) gaps of ``matrix`` to ``reference`` over the rows ``rows`` (all by default)."""
    if rows is not None:
        matrix, reference = matrix[rows], reference[rows]
    difference = (matrix - reference).tocoo()
    reference = reference.tocoo()
    return (float(np.sqrt((difference.data ** 2).sum() / (reference.data ** 2).sum())),
            float(np.abs(difference.data).max() / np.abs(reference.data).max()))


def _dof_rows(nodes) -> np.ndarray:
    return (3 * np.asarray(nodes)[:, None] + np.arange(3)).ravel()


def _pindisc_mass(level):
    mesh, tree, K, M_ansys, F = _pindisc()
    structure = _pindisc_structure(False)
    M = structure.mass().to_scipy().tocsr()
    frobenius, largest = _gaps(M, M_ansys)
    x = np.zeros(M.shape[0])
    x[0::3] = 1.0
    return {"M_frobenius": frobenius, "M_max_entry": largest, "mass": float(x @ (M @ x))}


def _pindisc_stiffness(level):
    mesh, tree, K_ansys, M, F = _pindisc()
    structure = _pindisc_structure(False)
    K = structure.stiffness().to_scipy().tocsr()
    nodes = {part: mesh.nodes_of(tree.cells(part, mesh)) for part in tree.paths("part")}

    def own(part):
        others = np.concatenate([v for p, v in nodes.items() if p != part])
        return _dof_rows(np.setdiff1d(nodes[part], others))

    def shared(a, b):
        return _dof_rows(np.intersect1d(nodes[f"model/{a}"], nodes[f"model/{b}"]))

    frobenius, largest = _gaps(K, K_ansys)
    return {"K_frobenius": frobenius, "K_max_entry": largest,
            "rows_disc": _gaps(K, K_ansys, own("model/DISC"))[0], "rows_lame": _gaps(K, K_ansys, own("model/LAME"))[0],
            "rows_mass": _gaps(K, K_ansys, own("model/MASS"))[0], "rows_pad": _gaps(K, K_ansys, own("model/PATIN"))[0],
            "rows_lame_pad": _gaps(K, K_ansys, shared("LAME", "PATIN"))[0],
            "rows_lame_mass": _gaps(K, K_ansys, shared("LAME", "MASS"))[0]}


def _pindisc_load(level):
    F = _pindisc()[4]
    structure = _pindisc_structure(True, pressed=True)
    mine = np.asarray(structure.load())
    reference = F[structure.dofmap.free, 0]
    return {"load_max": float(np.abs(mine - reference).max() / np.abs(reference).max())}


def _pindisc_modes(level):
    mesh, tree, K_ansys, M_ansys, F = _pindisc()
    structure = _pindisc_structure(True)
    free = structure.dofmap.free
    f = np.asarray(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 10).frequencies)
    K_a, M_a = K_ansys[free][:, free].tocsc(), M_ansys[free][:, free].tocsc()
    w = spla.eigsh(K_a, 10, M_a, sigma=0.0, which="LM", return_eigenvectors=False)
    scipy_f = np.sort(np.sqrt(np.abs(w))) / (2 * np.pi)
    return {"f1": float(f[0]), "gap_to_scipy": float(np.abs(f / scipy_f - 1).max())}


# ---------------------------------------------------------------------------------------------------- bracket
def _bracket_reference():
    return np.load(_DATA / "hytwin_bracket_reference.npz")


def bracket_structure(mesh, held: bool):
    """The bracket of meshes/bracket.py as the reference was made: PLATE aluminium, SCREW_1..4 steel (mm, t, s, N,
    MPa)."""
    setup = Setup(mesh)
    setup.material("alu", E=70e3, nu=0.33, rho=2.7e-9)
    setup.assign("alu", cells="PLATE")
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.assign("steel", cells=[f"SCREW_{k}" for k in range(1, 5)])
    if held:
        setup.displacement("clamp", nodes="BASE", x=0.0, y=0.0, z=0.0)
        setup.force("screws", nodes="SCREW_HEADS", z=-10.0)          # per node, as hytwin_solver (no total=True)
    return setup.build()


def bracket_mesh() -> Mesh:
    """The mesh of the bracket read from the deck that `write_bracket` writes (the file of a pre-processor, mm)."""
    import sys

    folder = str(Path(__file__).resolve().parents[1] / "meshes")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from bracket import write_bracket

    with tempfile.TemporaryDirectory() as folder:
        path = write_bracket(Path(folder) / "bracket.inp")
        return Mesh.from_deck(dj.exchange.read_deck(path, units="mm"))


def _bracket(level):
    ref = _bracket_reference()
    mesh = bracket_mesh()
    perm = 3 * (ref["dofs"][:, 0] - 1) + (ref["dofs"][:, 1] - 1)         # our dof of each row of the hytwin tables
    assert np.array_equal(mesh.node_ids, np.arange(1, mesh.n_nodes + 1)), "the ids of the deck are not 1..n"
    free = bracket_structure(mesh, False)
    X = np.zeros((3 * mesh.n_nodes, 3))
    X[perm] = ref["X"]
    # K [N/mm] and M [t] in the units of the deck: hytwin_solver (SI) has 1e3 times these (N/m, kg)
    KX = 1e3 * (free.stiffness().to_scipy() @ X)[perm]
    MX = 1e3 * (free.mass().to_scipy() @ X)[perm]
    held = bracket_structure(mesh, True)
    f = _modes(held, len(ref["freqs"]))
    u = np.asarray(dj.analysis.static_analysis(held).displacement).reshape(-1)[perm] * 1e-3      # mm -> m
    out = {"KX": float(np.abs(KX - ref["KX"]).max() / np.abs(ref["KX"]).max()),
           "MX": float(np.abs(MX - ref["MX"]).max() / np.abs(ref["MX"]).max()),
           "u": float(np.abs(u - ref["u"]).max() / np.abs(ref["u"]).max()), "u_max": float(np.abs(u).max())}
    out.update({f"f{i + 1}": float(v) for i, v in enumerate(f)})
    return out


def _bracket_references() -> dict:
    ref = _bracket_reference()
    note = ("same elements and rules in the same order of nodes; the two codes share nothing else; "
            "hytwin_solver's static solution is converged to 4e-10")
    out = {"KX": Reference(0.0, "", "hytwin_solver", "gap of K X to the matrix-vector product of hytwin_solver"),
           "MX": Reference(0.0, "", "hytwin_solver", "gap of M X"),
           "u": Reference(0.0, "", "hytwin_solver", "every dof of the static displacement under 10 N in -z per node"),
           "u_max": Reference(float(np.abs(ref["u"]).max()), "m", "hytwin_solver", note)}
    out.update({f"f{i + 1}": Reference(float(v), "Hz", "hytwin_solver") for i, v in enumerate(ref["freqs"])})
    return out


_BRACKET_TOLERANCE = {"KX": 1e-12, "MX": 1e-12, "u": 2e-9, "u_max": 2e-9, **{f"f{i}": 1e-9 for i in range(1, 11)}}

#: Measured on 2026-12-11 (CPU): K X, M X to round-off, the static displacement 4.7e-10 (the 4e-10 of the static
#: tolerance of hytwin_solver), the frequencies 2.6e-10 at most (f1) and 1e-13 to 1e-11 for the others.
_BRACKET_MEASURED = {"KX": "3.4e-15, 2026-12-11", "MX": "2.2e-15, 2026-12-11", "u": "4.7e-10, 2026-12-11",
                     "u_max": "4.6e-10, 2026-12-11", "f1": "2.6e-10, 2026-12-11", "f2": "1.4e-11, 2026-12-11",
                     "f3": "4.7e-13, 2026-12-11", "f4": "7.6e-12, 2026-12-11", "f5": "1.6e-12, 2026-12-11",
                     "f6": "7.9e-13, 2026-12-11", "f7": "5.3e-13, 2026-12-11", "f8": "1.1e-13, 2026-12-11",
                     "f9": "1.7e-13, 2026-12-11", "f10": "3.8e-14, 2026-12-11"}

# ---------------------------------------------------------------------------------------------------- the registry
_STIFFNESS_TOLERANCE = {"K_frobenius": 1e-12, "K_max_entry": 1e-11, "rows_disc": 1e-12, "rows_lame": 1e-12,
                        "rows_mass": 1e-12, "rows_pad": 1e-9, "rows_lame_pad": 1e-10, "rows_lame_mass": 1e-12}
#: Measured on 2026-12-11 (CPU, 21 s, 5.0 GB): the pad rows are the least exact (the shear moduli of the deck on 9
#: digits: 1.9e-10), the interface blade-pad 3.8e-12 (the pad contributes to them), all the rest to round-off.
_STIFFNESS_MEASURED = {"K_frobenius": "2.7e-13, 2026-12-11", "K_max_entry": "4.6e-13, 2026-12-11",
                       "rows_disc": "1.1e-13, 2026-12-11", "rows_lame": "8.8e-14, 2026-12-11",
                       "rows_mass": "9.6e-14, 2026-12-11", "rows_pad": "1.9e-10, 2026-12-11",
                       "rows_lame_pad": "3.8e-12, 2026-12-11", "rows_lame_mass": "9.7e-14, 2026-12-11"}
_MODES_MEASURED = {"f1": "1.9e-6, 2026-12-11", "gap_to_scipy": "5.6e-10, 2026-12-11"}
_PIN_NOTE = ("the same consistent mass of the hex8 (the same formula of the element, a volume integral, nothing "
             "to choose)")

CASES = [
    Case("ansys-pindisc-mass", "mass of the four bodies of the pin-disc (357,558 dofs) against the matrix of ANSYS",
         "cross-code",
         {"M_frobenius": Reference(0.0, "", "ANSYS-matrices", _PIN_NOTE),
          "M_max_entry": Reference(0.0, "", "ANSYS-matrices", "largest entry of the difference over that of ANSYS"),
          "mass": Reference(PINDISC_MASS, "kg", "ANSYS-matrices", "u_x^T M u_x, u_x the rigid motion in x")},
         (Level("full", "slow", {}, {"M_frobenius": 1e-12, "M_max_entry": 1e-12, "mass": 1e-12},
                {"M_frobenius": "1.8e-13, 2026-12-11", "M_max_entry": "1.3e-13, 2026-12-11",
                 "mass": "2.0e-13, 2026-12-11"}),),
         _pindisc_mass, needs=("HYTWIN_PINDISC",), device="cpu"),
    Case("ansys-pindisc-stiffness", "stiffness of the four bodies (mean dilatation, orthotropic pad) against ANSYS",
         "cross-code",
         {name: Reference(0.0, "", "ANSYS-matrices", note) for name, note in {
             "K_frobenius": "every dof: the pad shear moduli are written on 9 digits in the deck (1e-9)",
             "K_max_entry": "largest entry of the difference over that of ANSYS",
             "rows_disc": "rows of the nodes of the disc alone: the same B-bar hex8 (full integration: 20 % off)",
             "rows_lame": "rows of the nodes of the blade alone", "rows_mass": "rows of the nodes of the mass alone",
             "rows_pad": "rows of the nodes of the pad alone: orthotropic, the deck's ratios read with the second "
                         "axis loaded (read as major ones: 6.3e-3 off), shear moduli on 9 digits",
             "rows_lame_pad": "the 609 interface nodes blade-pad: two bodies contribute",
             "rows_lame_mass": "the 693 interface nodes blade-mass: two bodies contribute"}.items()},
         (Level("full", "slow", {}, _STIFFNESS_TOLERANCE, _STIFFNESS_MEASURED),),
         _pindisc_stiffness, needs=("HYTWIN_PINDISC",), device="cpu"),
    Case("ansys-pindisc-pressing-load", "pressing load of the held pin-disc (-K_fp u_p) against F of ANSYS",
         "cross-code",
         {"load_max": Reference(0.0, "", "ANSYS-matrices", "largest gap over the largest load, the free dofs; U0 = "
                                "-1.1137e-4 x 1.15 m on the z dofs of BC_ENTRE and BC_SORTI")},
         (Level("full", "slow", {}, {"load_max": 1e-10}, {"load_max": "2.9e-14, 2026-12-11"}),),
         _pindisc_load, needs=("HYTWIN_PINDISC",), device="cpu"),
    Case("ansys-pindisc-modes", "ten lowest frequencies of the held pin-disc against SciPy on the matrices of ANSYS",
         "cross-code",
         {"f1": Reference(760.62, "Hz", "thesis-pindisc", "the thesis prints two decimals; its reduced model and its "
                          "pad are those of the deck"),
          "gap_to_scipy": Reference(0.0, "", "SciPy-eigsh", "the ten frequencies, K and M of ANSYS restricted to the "
                                    "same free dofs, shift-invert Lanczos of ARPACK (nothing of linalg/eigen.py)")},
         (Level("full", "report", {}, {"f1": 1e-5, "gap_to_scipy": 1e-8}, _MODES_MEASURED),),
         _pindisc_modes, needs=("HYTWIN_PINDISC",), device="cpu"),
    Case("hytwin-bracket", "bracket of meshes/bracket.py (hex20, 8 mm cells): K X, M X, ten frequencies, "
         "static under 10 N",
         "cross-code", _bracket_references(),
         (Level("8mm-2layers", "fast", {}, _BRACKET_TOLERANCE, _BRACKET_MEASURED),),
         _bracket),
    Case("abaqus-ex3-force-displacement", "force-displacement curves simulated by Abaqus (EX3, 72 specimens)",
         "cross-code", {"initial_slope": Reference(0.0, "kN/mm", "Abaqus-EX3")}, pending=(
             "dyna_jax has no rigid bolt: Setup.rigid takes shape plane or sphere only, and the R3D4 facets of the "
             "deck "
             "are refused (read_deck(..., skip_elements={'R3D4'})); no task of the index adds a rigid master of facets "
             "or shape='cylinder' (STATUT of T13.2 asks it). Then, for the whole curve, the plasticity of the "
             "hardening table of 02_Material and large transformations (nlgeom=YES), both not in dyna_jax 1.0; the "
             "slope of "
             "the start (u < 0.05 mm, elastic) needs the bolt alone. The simulated force is not zero at u = 0 "
             "(1.65 kN for SB_10_15 in S355J2N): to understand first (a contact closing at the first increment?). "
             "The kinematic coupling of S_TOP on RP-1 is a displacement of the nodes of TOP: Setup.displacement "
             "is enough.")),
    Case("hytwin-box", "console 6x2x3 in hex8, tet4, hex20, tet10 against hytwin_solver: K, M, frequencies, deflection",
         "cross-code", {"box": Reference(0.0, "", "hytwin_solver", "K and M to 1e-12, six frequencies to 1e-9, static "
                                         "deflection to 1e-10 (the 4e-10 of the solver's own static tolerance)")},
         covered_by="tests/test_oracle_hytwin.py::test_stiffness_and_mass_match_hytwin, "
                    "tests/test_oracle_hytwin.py::test_frequencies_and_static_deflection_match_hytwin"),
    Case("hytwin-ex3-free", "free EX3 specimen (Abaqus deck, 5288 tet10) against hytwin_solver: frequencies",
         "cross-code", {"frequencies": Reference(0.0, "", "hytwin_solver", "1e-9 relative on the elastic frequencies")},
         covered_by="tests/test_mesh_from_deck.py::test_ex3_free_specimen_matches_hytwin"),
    Case("ansys-pindisc-disc", "disc of the pin-disc against ANSYS: K in mean dilatation, ten clamped frequencies",
         "cross-code", {"disc": Reference(0.0, "", "ANSYS-matrices", "K: 1.1e-13 (Frobenius), 4.6e-13 (entry); ten "
                                          "frequencies 7.5e-12; full integration 20 % off in K, 5.4 % in f1; "
                                          "the rows of the disc are "
                                          "repeated by ansys-pindisc-stiffness (rows_disc)")},
         covered_by="tests/test_bbar.py::test_the_disc_of_the_pin_disc_against_ansys"),
    Case("ansys-pindisc-bodies", "blade, mass and pad of the pin-disc against ANSYS, rows of the nodes of one body",
         "cross-code", {"bodies": Reference(0.0, "", "ANSYS-matrices", "blade and mass 1e-12, pad 1e-9 (the shear "
                                            "moduli on 9 digits); the unconverted ratios miss by more than 1e-3; "
                                            "repeated by ansys-pindisc-stiffness (rows_lame, rows_mass, rows_pad)")},
         covered_by="tests/test_orthotropic.py::test_the_blade_the_pad_and_the_mass_of_the_pin_disc_against_ansys"),
]
