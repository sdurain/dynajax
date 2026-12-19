"""Trusses and beams (task T04.6, decision ``docs/decisions/2026-12-11-beams-trusses.md``): ``Setup.elements(...,
formulation="truss" | "beam")`` on ``bar2`` and ``beam2`` cells, `elements.beam`, their section forces
(``StressState.resultants``), the statics, the modes, the transients (implicit; central differences for the trusses).

The references are independent of the library: the element matrices of hytwin_solver (``beam3d.beam_matrices``,
PyTorch, ``tests/data/hytwin_beam_reference.npz`` written by ``oracle/export_beam_reference.py``), assembled here in
NumPy; the closed forms of the cantilever (deflection P L^3 / (3 E I) + P L / (k G A), rotation P L^2 / (2 E I),
torsion T L / (G J), tension P L / (E A)), of the frequencies of Euler-Bernoulli (beta_n L = 1.8751, 4.6941, 7.8548)
and of the equilibrium of the joints of a Warren truss; the method of the displacements of a plane frame written by
hand in NumPy (the frame element of 6 dofs); the modal solution of the same matrices (``scipy.linalg.eigh``) for the
transients; finite differences for the derivatives; ``scipy.linalg.eigh`` for the critical step of central
differences."""
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from dyna_jax.analysis import _explicit
from dyna_jax.elements import beam
from dyna_jax.model import Mesh, Setup
from devices import gpu_equals_cpu
from helpers import STEEL

DATA = Path(__file__).parent / "data" / "hytwin_beam_reference.npz"
E, NU, RHO = STEEL["E"], STEEL["nu"], STEEL["rho"]
G = E / (2.0 * (1.0 + NU))
CLAMP = dict(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
#: A section of a few centimetres (m^2, m^4): area, I_y, I_z, J.
SECTION = dict(area=4.0e-3, inertia_y=1.2e-5, inertia_z=3.0e-5, torsion=2.4e-5)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def dense(A):
    return np.asarray(A.todense())


def line(n, length=1.0, axis=(1.0, 0.0, 0.0), cell="beam2"):
    """A straight line of ``n`` cells of type ``cell`` from the origin along ``axis`` (unit), its nodes 0..n, the node
    sets ``"A"`` (the first), ``"B"`` (the last) and ``"ALL"``."""
    nodes = np.outer(np.linspace(0.0, length, n + 1), np.asarray(axis, dtype=float))
    cells = np.stack([np.arange(n), np.arange(1, n + 1)], axis=1)
    return Mesh(nodes, {cell: cells}, node_sets={"A": [0], "B": [n], "ALL": np.arange(n + 1)},
                element_sets={"CELLS": np.arange(n)})


def cantilever(n=1, length=2.0, orientation=(0.0, 1.0, 1.0), shear=0.85, axis=(1.0, 0.0, 0.0), **section):
    """A cantilever of ``n`` beams along ``axis``, clamped at A; ``shear`` the factor of both planes (None:
    Euler-Bernoulli); ``section`` replaces values of `SECTION`."""
    setup = Setup(line(n, length, axis))
    setup.material("steel", **STEEL)
    factors = {} if shear is None else dict(shear_y=shear, shear_z=shear)
    setup.elements("b", formulation="beam", **{**SECTION, **section}, **factors, orientation=orientation)
    setup.displacement("clamp", nodes="A", **CLAMP)
    return setup


def frame_axes(orientation, axis=(1.0, 0.0, 0.0)):
    """(e1, e2, e3) of a beam along ``axis`` oriented by ``orientation`` (the rule of `elements.beam.frame`, written
    again here)."""
    e1 = np.asarray(axis, float) / np.linalg.norm(axis)
    v = np.asarray(orientation, float)
    e2 = v - v @ e1 * e1
    e2 /= np.linalg.norm(e2)
    return e1, e2, np.cross(e1, e2)


def assembled(K_e, cells, n_nodes):
    """The global matrix [6 n, 6 n] of the element matrices [E, 12, 12] of two-node cells, node-major (written
    here)."""
    out = np.zeros((6 * n_nodes, 6 * n_nodes))
    for k, (a, b) in zip(K_e, cells):
        dofs = np.r_[6 * a:6 * a + 6, 6 * b:6 * b + 6]
        out[np.ix_(dofs, dofs)] += k
    return out


def reference_model(ref, name, **values):
    """The setup of the set ``name`` of the hytwin reference (``frame`` or ``thick``): its nodes and cells, the
    material of the reference, one declaration per orientation."""
    points, cells = ref[f"{name}_points"], ref[f"{name}_cells"]
    setup = Setup(Mesh(points, {"beam2": cells}, node_sets={"BASE": np.flatnonzero(points[:, 2] == 0.0) if name ==
                                                             "frame" else [0]}))
    setup.material("steel", E=float(ref["E"]), nu=float(ref["nu"]), rho=float(ref["rho"]))
    section = {k: float(ref[f"{name}_{key}"]) for k, key in (("area", "area"), ("inertia_y", "iy"),
                                                              ("inertia_z", "iz"), ("torsion", "torsion"),
                                                              ("shear_y", "ky"), ("shear_z", "kz"))}
    orientation = np.atleast_2d(ref[f"{name}_orientation"])
    orientation = np.broadcast_to(orientation, (cells.shape[0], 3))
    kinds = np.unique(orientation, axis=0)
    for k, v in enumerate(kinds):
        mine = np.flatnonzero((orientation == v).all(axis=1))
        setup.elements(f"o{k}", cells=mine, formulation="beam", **{**section, **values}, orientation=v)
    return setup


# ------------------------------------------------------------------------------------ 1: against hytwin_solver
@pytest.mark.parametrize("timoshenko", [True, False])
def test_the_matrices_of_random_beams_equal_those_of_hytwin_solver(timoshenko):
    """Six beams of random nodes, orientations and sections (one declaration each, its section a field per cell):
    the assembled K and consistent M are the block diagonal of hytwin's ``beam_matrices`` (Timoshenko, and
    Euler-Bernoulli without shear factors), each cell to 1e-12 of its largest entry: measured 3.9e-16."""
    ref = np.load(DATA)
    mesh = Mesh(ref["random_points"], {"beam2": ref["random_cells"]})
    setup = Setup(mesh)
    setup.material("steel", E=float(ref["E"]), nu=float(ref["nu"]), rho=float(ref["rho"]))
    for e in range(6):
        factors = dict(shear_y=ref["random_ky"], shear_z=ref["random_kz"]) if timoshenko else {}
        setup.elements(f"b{e}", cells=[e], formulation="beam", area=ref["random_area"], inertia_y=ref["random_iy"],
                       inertia_z=ref["random_iz"], torsion=ref["random_torsion"],
                       orientation=ref["random_orientation"][e], **factors)
    structure = setup.build()
    K, M = dense(structure.stiffness()), dense(structure.mass())
    suffix = "" if timoshenko else "_eb"
    expected = (scipy.linalg.block_diag(*ref["random_K" + suffix]), scipy.linalg.block_diag(*ref["random_M" + suffix]))
    worst = 0.0
    for got, want in zip((K, M), expected):
        assert not got[want == 0.0].any()                               # no coupling between the cells
        for e in range(6):
            block = slice(12 * e, 12 * e + 12)
            worst = max(worst, np.abs(got[block, block] - want[block, block]).max() / np.abs(want[block, block]).max())
    print(f"worst {worst:.2e}")
    assert worst <= 1e-12


# ------------------------------------------------------------------------------------ 2 and 8: the cantilever
@pytest.mark.parametrize("shear", [0.85, None])
def test_a_cantilever_of_one_beam_against_the_closed_forms(shear):
    """One beam of 2 m along x, oriented by (0, 1, 1) (its local axes at 45 degrees of y and z), clamped at A, under a
    tension P_x, forces P along e2 and Q along e3, and a torque T at B: the displacements along e1, e2, e3 and the
    rotations about them are the closed forms P_x L / (E A), P L^3 / (3 E I_z) + P L / (k G A), Q L^3 / (3 E I_y) +
    Q L / (k G A) (the shear term absent without factor: Euler-Bernoulli), T L / (G J), -Q L^2 / (2 E I_y) (r_y =
    -dw/dx) and P L^2 / (2 E I_z), to 1e-12 of each: measured 1.6e-15. Its section forces at the clamp are (P_x, P, Q,
    T, -Q L, P L), at the tip (P_x, P, Q, T, 0, 0), to 1e-10 of the largest: measured 9.1e-16 (their signs: the part
    beyond the cut on the part before it)."""
    L, (A, Iy, Iz, J) = 2.0, SECTION.values()
    e1, e2, e3 = frame_axes((0.0, 1.0, 1.0))
    Px, P, Q, T = 3.0e3, 1.0e3, -2.0e3, 40.0
    setup = cantilever(1, L, shear=shear)
    force = Px * e1 + P * e2 + Q * e3
    setup.force("tip", nodes="B", x=force[0], y=force[1], z=force[2], rx=T)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    u = np.asarray(result.displacement)[1]
    shear_term = 0.0 if shear is None else 1.0 / (shear * G * A)
    expected = np.array([Px * L / (E * A), P * (L ** 3 / (3 * E * Iz) + L * shear_term),
                         Q * (L ** 3 / (3 * E * Iy) + L * shear_term), T * L / (G * J), -Q * L ** 2 / (2 * E * Iy),
                         P * L ** 2 / (2 * E * Iz)])
    R = np.stack([e1, e2, e3])
    error = np.abs(np.r_[R @ u[:3], R @ u[3:]] / expected - 1.0).max()
    resultants = np.asarray(structure.stress_state(result.displacement).resultants[0])[0]
    want = np.array([[Px, P, Q, T, -Q * L, P * L], [Px, P, Q, T, 0.0, 0.0]])
    forces = np.abs(resultants - want).max() / np.abs(want).max()
    print(f"displacements {error:.2e}, section forces {forces:.2e}")
    assert error <= 1e-12 and forces <= 1e-10


# ------------------------------------------------------------------------------------ 3 and 8: the frames
def plane_frame(nodes, members, EA, EI, loads, held):
    """The method of the displacements of a plane frame in (X, Z), written by hand: three dofs per node (u_X, u_Z,
    theta, theta counterclockwise from X to Z, about -y), the frame element of Euler-Bernoulli in its local axes (u,
    v, theta) turned by c, s. Returns the displacements [n, 3] and the end forces of each member in its local axes
    [m, 6] (the forces of the nodes on the member)."""
    n = len(nodes)
    K = np.zeros((3 * n, 3 * n))
    local = []
    for a, b in members:
        d = nodes[b] - nodes[a]
        L = np.linalg.norm(d)
        c, s = d / L
        k = np.zeros((6, 6))
        k[np.ix_([0, 3], [0, 3])] = EA / L * np.array([[1, -1], [-1, 1]])
        k[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = EI / L ** 3 * np.array(
            [[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L], [-12, -6 * L, 12, -6 * L],
             [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
        r = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        T = scipy.linalg.block_diag(r, r)
        dofs = np.r_[3 * a:3 * a + 3, 3 * b:3 * b + 3]
        K[np.ix_(dofs, dofs)] += T.T @ k @ T
        local.append((k, T, dofs))
    free = np.setdiff1d(np.arange(3 * n), held)
    u = np.zeros(3 * n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], loads[free])
    return u.reshape(n, 3), np.array([k @ T @ u[dofs] for k, T, dofs in local])


def test_a_plane_portal_frame_against_the_method_of_the_displacements():
    """A portal frame in the plane (x, z) clamped at its two bases (columns of 3 m, a beam of 4 m, Euler-Bernoulli,
    I_z in the plane), under a lateral force H at the top of the first column and a vertical force V at the top of the
    second: its displacements and rotations (theta = -r_y) are those of the method of the displacements written by
    hand, to 1e-10 of the largest: measured 9.3e-16; the section forces N, V2 and M3 at the ends of each member (the
    moments at the clamps among them), the others zero (V3, T, M2), to 1e-10 of the largest: measured 4.2e-15; the
    reactions balance the loads, to 1e-10: measured 1.3e-15."""
    h, b = 3.0, 4.0
    A, Iz = SECTION["area"], SECTION["inertia_z"]
    plane = np.array([[0.0, 0.0], [0.0, h], [b, h], [b, 0.0]])
    members = [(0, 1), (1, 2), (3, 2)]
    H, V = 2.0e4, -5.0e4
    loads = np.zeros(12)
    loads[3], loads[7] = H, V
    u, ends = plane_frame(plane, members, E * A, E * Iz, loads, held=np.r_[0:3, 9:12])
    mesh = Mesh(np.stack([plane[:, 0], np.zeros(4), plane[:, 1]], axis=1), {"beam2": np.array(members)},
                node_sets={"BASE": [0, 3], "TOP1": [1], "TOP2": [2]})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("columns", cells=[0, 2], formulation="beam", **SECTION, orientation=(1.0, 0.0, 0.0))
    setup.elements("girder", cells=[1], formulation="beam", **SECTION, orientation=(0.0, 0.0, 1.0))
    setup.displacement("clamp", nodes="BASE", **CLAMP)
    setup.force("H", nodes="TOP1", x=H)
    setup.force("V", nodes="TOP2", z=V)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    got = np.asarray(result.displacement)
    mine = np.stack([got[:, 0], got[:, 2], -got[:, 4]], axis=1)
    error = np.abs(mine - u).max() / np.abs(u).max()
    assert np.abs(got[:, [1, 3, 5]]).max() <= 1e-12 * np.abs(u).max()
    columns, girder = structure.stress_state(result.displacement).resultants          # one block per declaration
    resultants = np.stack([columns[0], girder[0], columns[1]])
    sigma = np.array([-1.0, 1.0, -1.0])            # e2 . y' of each member (y' the local normal of the plane method)
    want = np.zeros((3, 2, 6))
    want[:, 0, 0], want[:, 0, 1], want[:, 0, 5] = -ends[:, 0], -sigma * ends[:, 1], -sigma * ends[:, 2]
    want[:, 1, 0], want[:, 1, 1], want[:, 1, 5] = ends[:, 3], sigma * ends[:, 4], sigma * ends[:, 5]
    forces = np.abs(resultants - want).max() / np.abs(want).max()
    reactions = np.asarray(result.reactions)[[0, 3]].sum(axis=0)
    balance = np.abs(reactions[:3] + [H, 0.0, V]).max() / abs(V)
    print(f"displacements {error:.2e}, section forces {forces:.2e}, balance {balance:.2e}")
    assert error <= 1e-10 and forces <= 1e-10 and balance <= 1e-10


def test_a_3d_frame_against_the_assembly_of_hytwin():
    """A 3D frame of 4 columns and 4 top beams (Timoshenko, I_y != I_z, the columns oriented by x, the beams by z)
    clamped at its bases, under forces and a moment at its top: its displacements and rotations are those of the
    element matrices of hytwin assembled and solved in NumPy, to 1e-10 of the largest: measured 1.9e-15."""
    ref = np.load(DATA)
    setup = reference_model(ref, "frame")
    setup.displacement("clamp", nodes="BASE", **CLAMP)
    setup.force("push", nodes=[4], x=1.0e4, y=-3.0e3)
    setup.force("twist", nodes=[5], rz=2.0e3, z=-8.0e3)
    structure = setup.build()
    got = np.asarray(dj.analysis.static_analysis(structure).displacement)
    K = assembled(ref["frame_K"], ref["frame_cells"], 8)
    f = np.zeros(48)
    f[6 * 4 + 0], f[6 * 4 + 1], f[6 * 5 + 5], f[6 * 5 + 2] = 1.0e4, -3.0e3, 2.0e3, -8.0e3
    free = np.arange(24, 48)
    u = np.zeros(48)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    error = np.abs(got.ravel() - u).max() / np.abs(u).max()
    print(f"3D frame {error:.2e}")
    assert error <= 1e-10


# ------------------------------------------------------------------------------------ 4: the frequencies
def test_the_frequencies_of_a_cantilever_of_euler_bernoulli():
    """A cantilever of 1 m in 20 beams without shear factor (a strip 20 x 5 mm, bending about y, the motion out of
    the plane (x, z) held): its first three frequencies against beta_n L = 1.8751, 4.6941, 7.8548 (Euler-Bernoulli,
    without rotary inertia), to 0.1 %: measured 4.8e-6, 3.2e-5, 6.4e-5 with the consistent mass (its rotary inertia
    rho I lowers them by about r^2 (beta L)^2 / 2); with the lumped mass 1.2e-3, 4.0e-3, 6.6e-3, to 1 % (noted)."""
    width, thick = 0.02, 0.005
    section = dict(area=width * thick, inertia_y=width * thick ** 3 / 12, inertia_z=thick * width ** 3 / 12,
                   torsion=1e-9)
    setup = cantilever(20, 1.0, orientation=(0.0, 1.0, 0.0), shear=None, **section)
    setup.displacement("plane", nodes="ALL", y=0.0, rx=0.0, rz=0.0)
    structure = setup.build()
    exact = np.array([1.8751041, 4.6940911, 7.8547574]) ** 2 * np.sqrt(
        E * section["inertia_y"] / (RHO * section["area"])) / (2 * np.pi)
    errors = []
    for lumped in (False, True):
        modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(lumped=lumped), 3)
        errors.append(np.abs(np.asarray(modes.frequencies) / exact - 1.0))
    print(f"consistent {errors[0]}, lumped {errors[1]}")
    assert errors[0].max() <= 1e-3 and errors[1].max() <= 1e-2


@pytest.mark.filterwarnings("ignore:repeated eigenvalues")
def test_the_modes_of_a_thick_timoshenko_beam_equal_those_of_hytwin():
    """A thick cantilever (10 beams of 0.1 m, square section of 8 cm, Timoshenko, k = 5/6) along an inclined axis:
    its first 6 frequencies are those of hytwin's element matrices assembled in NumPy (``scipy.linalg.eigh``), to
    1e-10: measured 7.3e-12 (its square section gives pairs of equal frequencies: the warning of their modes is
    expected)."""
    ref = np.load(DATA)
    setup = reference_model(ref, "thick")
    setup.displacement("clamp", nodes="BASE", **CLAMP)
    structure = setup.build()
    got = np.asarray(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 6).frequencies)
    K, M = (assembled(ref[f"thick_{m}"], ref["thick_cells"], 11)[6:, 6:] for m in ("K", "M"))
    want = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True, subset_by_index=[0, 5])) / (2 * np.pi)
    error = np.abs(got / want - 1.0).max()
    print(f"thick {error:.2e}: {got}")
    assert error <= 1e-10


# ------------------------------------------------------------------------------------ 5: the trusses
def warren():
    """A Warren truss of 7 bars (side a = 2 m) in the plane (x, z): bottom nodes 0, 1, 2, top nodes 3, 4, pinned at 0,
    on a roller at 2, a load P down at 1; the plane y = 0 held."""
    a = 2.0
    h = a * np.sqrt(3.0) / 2.0
    nodes = np.array([[0.0, 0, 0], [a, 0, 0], [2 * a, 0, 0], [a / 2, 0, h], [3 * a / 2, 0, h]])
    bars = np.array([[0, 1], [1, 2], [3, 4], [0, 3], [3, 1], [1, 4], [4, 2]])
    setup = Setup(Mesh(nodes, {"bar2": bars}, node_sets={"PIN": [0], "ROLLER": [2], "LOAD": [1]}))
    setup.material("steel", **STEEL)
    setup.elements("bars", formulation="truss", area=5.0e-4)
    setup.displacement("plane", nodes=np.arange(5), y=0.0)
    setup.displacement("pin", nodes="PIN", x=0.0, z=0.0)
    setup.displacement("roller", nodes="ROLLER", z=0.0)
    return setup


def test_the_normal_forces_of_a_warren_truss_by_the_equilibrium_of_its_joints():
    """The Warren truss under P: its normal forces are those of the equilibrium of the joints, P / (2 sqrt 3) in the
    bottom chord, -P / sqrt 3 in the top chord and the outer diagonals, P / sqrt 3 in the inner ones, to 1e-12 of P:
    measured 1.8e-16; the reactions P / 2; a model of trusses alone has 3 dofs per node (no rotations)."""
    P = 1.0e4
    setup = warren()
    setup.force("load", nodes="LOAD", z=-P)
    structure = setup.build()
    assert structure.dofmap.dofs_per_node == 3 and structure.dofmap.n_dofs == 15
    result = dj.analysis.static_analysis(structure)
    N = np.asarray(structure.stress_state(result.displacement).resultants[0])
    r = P / np.sqrt(3.0)
    want = np.array([r / 2, r / 2, -r, -r, r, r, -r])
    error = np.abs(N[:, 0] - want).max() / P
    reactions = np.asarray(result.reactions)[[0, 2], 2]
    print(f"normal forces {error:.2e}, reactions {reactions}")
    assert N.shape == (7, 1) and error <= 1e-12
    np.testing.assert_allclose(reactions, [P / 2, P / 2], rtol=1e-12)


def tripod(n_bars):
    """A point mass at the apex (1, 1, 1) of ``n_bars`` trusses (1 to 3) from the clamped supports (0, 0, 0),
    (2, 0, 0), (0, 2, 0)."""
    nodes = np.array([[0.0, 0, 0], [2.0, 0, 0], [0.0, 2.0, 0]])[:n_bars]
    nodes = np.vstack([nodes, [1.0, 1.0, 1.0]])
    setup = Setup(Mesh(nodes, {"bar2": [[i, n_bars] for i in range(n_bars)], "mass": [[n_bars]]}))
    setup.material("steel", **STEEL)
    setup.elements("bars", cells=list(range(n_bars)), formulation="truss", area=1e-4)
    setup.elements("apex", cells=[n_bars], formulation="point_mass", mass=1.0)
    setup.displacement("supports", nodes=list(range(n_bars)), x=0.0, y=0.0, z=0.0)
    return setup, nodes


def test_a_point_mass_on_trusses_and_its_mechanisms():
    """The check of the masses is per component (review of T04.6, the limit kept): a point mass at the end of one
    inclined truss, or of two, is built, its free directions mechanisms, the zero eigenvalues of (K, M) (``scipy``
    dense), 3 - n_bars of them, below 1e-12 of the largest (measured 1.2e-16 and 0), as two masses on one inclined
    spring (T04.2); a static solve meets them at the factorization. On three trusses that span the space no
    eigenvalue vanishes and the static solve gives the normal forces of the equilibrium of the apex, sum N_i n_i = F,
    to 1e-12 of F: measured 2.3e-16."""
    for n_bars in (1, 2, 3):
        structure = tripod(n_bars)[0].build()
        lam = scipy.linalg.eigh(dense(structure.stiffness()), dense(structure.mass()), eigvals_only=True)
        assert np.abs(lam[:3 - n_bars]).max(initial=0.0) <= 1e-12 * lam[-1]
        assert lam[3 - n_bars] >= 1e-3 * lam[-1]
    setup, nodes = tripod(3)
    F = np.array([1.0e3, -2.0e3, 5.0e2])
    setup.force("f", nodes=[3], x=F[0], y=F[1], z=F[2])
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    N = np.asarray(structure.stress_state(result.displacement).resultants[0])[:, 0]
    delta = nodes[3] - nodes[:3]
    want = np.linalg.solve((delta / np.linalg.norm(delta, axis=1)[:, None]).T, F)
    error = np.abs(N - want).max() / np.abs(F).max()
    print(f"normal forces of the tripod {error:.2e}")
    assert error <= 1e-12


# ------------------------------------------------------------------------------------ 6: with solids
def test_a_beam_on_a_solid_node_is_a_hinge():
    """A hex8 block clamped at x = 0 and a beam of two cells from a corner of its free face to a clamp 1 m away, loaded
    at its middle: the node shared with the solid has its translations and a free rotation (the solid gives it none),
    so that the section moments of the beam there are zero, to 1e-10 of those at the clamp: measured 1.2e-16; its
    rotation there is not zero (the hinge turns: measured r_z 5.8e-5 rad)."""
    block = box(2, 1, 1, 0.2, 0.1, 0.1)
    corner = int(np.flatnonzero(np.all(block.nodes == [0.2, 0.0, 0.0], axis=1))[0])
    n = block.n_nodes
    nodes = np.vstack([block.nodes, [[0.7, 0.0, 0.0], [1.2, 0.0, 0.0]]])
    mesh = Mesh(nodes, {**block.cells, "beam2": np.array([[corner, n], [n, n + 1]])},
                node_sets={**block.node_sets, "END": [n + 1], "MID": [n]})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("block", cells=[0, 1], formulation="solid")
    setup.elements("rod", cells=[2, 3], formulation="beam", **SECTION, orientation=(0.0, 0.0, 1.0))
    setup.displacement("wall", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("clamp", nodes="END", **CLAMP)
    setup.force("load", nodes="MID", y=5.0e3, z=-2.0e3)
    structure = setup.build()
    assert structure.dofmap.dofs_per_node == 6
    result = dj.analysis.static_analysis(structure)
    forces = np.asarray(structure.stress_state(result.displacement).resultants[-1])
    hinge, clamp = forces[0, 0, 3:], forces[1, 1, 3:]
    ratio = np.abs(hinge).max() / np.abs(clamp).max()
    turn = np.asarray(result.displacement)[corner, 3:]
    print(f"moments at the hinge {ratio:.2e} of the clamp's, its rotation {turn}")
    assert ratio <= 1e-10 and np.abs(turn).max() > 1e-6


# ------------------------------------------------------------------------------------ 7: the gravity
def test_the_weight_of_trusses_and_beams_is_rho_a_l_g_half_on_each_node():
    """Two trusses and two beams of different areas and lengths, free, under a gravity g along z: each node carries
    rho A L g / 2 of each of its cells, to 1e-13: measured 0 (2.2e-16 of the total); the moments of the load are
    zero."""
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 2.0, 0], [0.0, 2.0, 1.5], [0.5, 0.5, 3.0]])
    mesh = Mesh(nodes, {"bar2": np.array([[0, 1], [1, 2]]), "beam2": np.array([[2, 3], [3, 4]])})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    areas = np.array([1e-4, 2e-4, 3e-4, 4e-4])
    setup.elements("ties", cells=[0, 1], formulation="truss", area=areas)
    setup.elements("posts", cells=[2, 3], formulation="beam", area=areas, inertia_y=1e-6, inertia_z=2e-6,
                   torsion=1e-6, orientation=(1.0, 0.0, 0.0))
    setup.gravity("g", z=-9.81)
    structure = setup.build()
    load = np.asarray(structure.dofmap.expand(structure.load()))
    lengths = np.linalg.norm(nodes[[1, 2, 3, 4]] - nodes[[0, 1, 2, 3]], axis=1)
    want = np.zeros(5)
    for (a, b), m in zip([(0, 1), (1, 2), (2, 3), (3, 4)], RHO * areas * lengths * 9.81):
        want[[a, b]] -= m / 2
    error = np.abs(load[:, 2] - want).max() / np.abs(want).max()
    print(f"gravity {error:.2e}")
    assert error <= 1e-13 and not load[:, [0, 1, 3, 4, 5]].any()


# ------------------------------------------------------------------------------------ the lumped mass
def test_the_lumped_mass_of_a_beam_and_of_a_truss():
    """The lumped mass of a free beam along x: rho A L / 2 on each translation of each node, and on its rotations the
    diagonal of R^T diag(rho J_0, rho I_y, rho I_z) L / 2 R (J_0 = I_y + I_z): rho J_0 L / 2 about x, and about y and z
    rho I_y L / 2 and rho I_z L / 2 in the order its orientation gives (e2 along z: I_z about y), to 1e-14 (measured
    0); an inclined beam keeps the trace of the inertia of its section (1e-14: measured 0); a truss has rho A L / 2
    per node and no rotation."""
    L, A, Iy, Iz = 2.0, SECTION["area"], SECTION["inertia_y"], SECTION["inertia_z"]
    half = RHO * L / 2
    for orientation, axes in (((0.0, 0.0, 1.0), (Iy + Iz, Iz, Iy)), ((0.0, 1.0, 0.0), (Iy + Iz, Iy, Iz))):
        setup = Setup(line(1, L))
        setup.material("steel", **STEEL)
        setup.elements("b", formulation="beam", **SECTION, orientation=orientation)
        lumped = np.asarray(setup.build().mass(lumped=True).diagonal()).reshape(2, 6)
        want = half * np.array([A, A, A, *axes])
        np.testing.assert_allclose(lumped, [want, want], rtol=1e-14)
    setup = Setup(line(1, L, axis=(0.6, 0.0, 0.8)))
    setup.material("steel", **STEEL)
    setup.elements("b", formulation="beam", **SECTION, orientation=(0.0, 1.0, 0.0))
    lumped = np.asarray(setup.build().mass(lumped=True).diagonal()).reshape(2, 6)
    assert abs(lumped[0, 3:].sum() / (half * 2 * (Iy + Iz)) - 1.0) <= 1e-14
    setup = Setup(line(1, L, cell="bar2"))
    setup.material("steel", **STEEL)
    setup.elements("t", formulation="truss", area=A)
    structure = setup.build()
    assert structure.dofmap.dofs_per_node == 3
    np.testing.assert_allclose(np.asarray(structure.mass(lumped=True).diagonal()), half * A, rtol=1e-14)


def test_one_damping_takes_the_trusses_and_beams():
    """Two beams and a truss under the damping of the structure: C = alpha M + beta K with their consistent and
    their lumped mass, to 1e-14 of the largest entry: measured 1.2e-16 and 0."""
    mesh = Mesh(np.outer(np.linspace(0.0, 2.0, 4), [1.0, 0.0, 0.0]), {"beam2": [[0, 1], [1, 2]], "bar2": [[2, 3]]},
                node_sets={"A": [0]})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("b", cells=[0, 1], formulation="beam", **SECTION, orientation=(0.0, 0.0, 1.0))
    setup.elements("t", cells=[2], formulation="truss", area=1e-3)
    setup.displacement("clamp", nodes="A", **CLAMP)
    setup.displacement("guide", nodes=[3], y=0.0, z=0.0)
    setup.damping(mass=3.0, stiffness=2e-4)
    structure = setup.build()
    for lumped in (False, True):
        C = dense(structure.damping(lumped=lumped))
        want = 3.0 * dense(structure.mass(lumped=lumped)) + 2e-4 * dense(structure.stiffness())
        assert np.abs(C - want).max() <= 1e-14 * np.abs(want).max()


# ------------------------------------------------------------------------------------ 9: refusals and the setup
def test_the_refusals_have_their_messages():
    """Each refusal says what to do: the orientation parallel to an axis (declared and given to the structure),
    missing, zero; a cell of zero length; ``beam3`` cells; a truss or a beam without declaration; another formulation,
    integration; a planar model; an orthotropic material; two damped materials on beams; central
    differences on beams; a rotation on a truss node; a section not positive."""
    setup = Setup(line(2, 2.0))
    setup.material("steel", **STEEL)
    with raises(ValueError, "orientation= [1.0, 0.0, 0.0] is parallel to the axis of 2 of its cells"):
        setup.elements("b", formulation="beam", **SECTION, orientation=(1.0, 0.0, 0.0))
    with raises(TypeError, "missing orientation= (it sets the local plane (x, y) of the beams"):
        setup.elements("b", formulation="beam", **SECTION)
    with raises(TypeError, "the formulation 'truss' takes ['area'], not ['torsion']"):
        setup.elements("b", formulation="truss", area=1e-3, torsion=1e-6)
    with raises(ValueError, "area= is positive, got -1"):
        setup.elements("b", formulation="truss", area=-1.0)
    with raises(ValueError, "the cells ['beam2'] are trusses or beams; formulation='truss'"):
        setup.elements("b", formulation="solid")
    with raises(ValueError, "trusses and beams take None or 'full'"):
        setup.elements("b", formulation="truss", area=1e-3, integration="reduced")
    with raises(ValueError, "Setup: 2 beam2 cells are in no elements declaration"):
        setup.build()
    setup.elements("b", formulation="beam", **SECTION, orientation=(0.0, 0.0, 1.0))
    structure = setup.build()
    with raises(ValueError, "the value 'b.orientation' [2.0, 0.0, 0.0] is parallel to the axis of 2 cells"):
        structure.stiffness({"b.orientation": [2.0, 0.0, 0.0]})
    with raises(ValueError, "have a length of zero"):
        s = Setup(Mesh(np.array([[0.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]]), {"bar2": [[0, 1], [1, 2]]}))
        s.elements("t", formulation="truss", area=1e-3)
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.5, 0, 0]])
    with raises(ValueError, "the beam3 cells (quadratic beams) are not computed: their node order is not checked"):
        Setup(Mesh(nodes, {"beam3": [[0, 1, 2]]}))
    planar = Mesh(np.array([[0.0, 0], [1.0, 0], [1.0, 1.0], [0.0, 1.0]]), {"quad4": [[0, 1, 2, 3]], "bar2": [[0, 2]]})
    with raises(ValueError, "the quad4 cells of a 3D model are shells (the mesh has the trusses or beams ['bar2'], "
                            "which a planar model does not compute; drop the segments of a planar mesh at reading, "
                            "read_deck(..., skip_elements=...) with their type in the file, {'line'} for a gmsh file)"):
        Setup(planar).elements("plate", cells=[0], formulation="plane_stress")
    orthotropic = Setup(line(1))
    orthotropic.material("ortho", law="orthotropic_elastic", Ex=1e9, Ey=1e9, Ez=1e9, nu_xy=0.3, nu_yz=0.3, nu_xz=0.3,
                         G_xy=4e8, G_yz=4e8, G_xz=4e8)
    orthotropic.elements("t", formulation="truss", area=1e-3)
    with raises(ValueError, "trusses and beams take an isotropic elastic material"):
        orthotropic.build()
    damped = cantilever(2)
    damped.material("steel", **STEEL, damping_mass=1.0)
    damped.material("rest", **STEEL, damping_mass=2.0)
    damped.assign("steel", [0])
    damped.assign("rest", [1])
    with raises(ValueError, "material 'steel': the damping of a material on trusses, beams or shells is not computed"):
        damped.build()
    with raises(ValueError, "central differences take the trusses, not the beams (the elements ['b'])"):
        dj.analysis.transient_analysis(cantilever(2).build(), None, {"time": np.linspace(0.0, 1e-3, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    truss = warren()
    truss.force("twist", nodes="LOAD", rx=1.0)
    with raises(ValueError, "force 'twist': rx= needs nodes with rotations, and no element of the model has any"):
        truss.build()


def test_the_round_trip_of_the_setup_and_the_degree_of_the_mesh():
    """``to_mapping`` writes the orientation as a list and ``from_mapping`` reads it back: the same K, bit for bit;
    ``Mesh.with_degree(2)`` keeps the trusses and beams as they are beside quadratic solids."""
    setup = cantilever(3)
    setup.force("tip", nodes="B", z=1.0)
    mapping = setup.to_mapping()
    body = next(d for d in mapping["declarations"] if d["name"] == "b")
    assert body["values"]["orientation"] == [0.0, 1.0, 1.0] and body["formulation"] == "beam"
    back = Setup.from_mapping(mapping, setup.mesh)
    np.testing.assert_array_equal(back.build().stiffness().values, setup.build().stiffness().values)
    block = box(1, 1, 1)
    mesh = Mesh(np.vstack([block.nodes, [[2.0, 0, 0]]]), {**block.cells, "beam2": [[1, 8]], "bar2": [[0, 8]]})
    quadratic = mesh.with_degree(2)
    assert list(quadratic.cells) == ["hex20", "beam2", "bar2"]
    np.testing.assert_array_equal(quadratic.cells["beam2"], mesh.cells["beam2"])


# ------------------------------------------------------------------------------------ 10: the decks
BDF = """SOL 103
CEND
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,0.0,0.0,1.5
GRID,3,,2.0,0.0,1.5
GRID,4,,2.0,0.0,0.0
CBEAM,1,1,1,2,1.0,0.0,0.0
CBEAM,2,1,4,3,1.0,0.0,0.0
CBAR,3,2,2,3,0.0,0.0,1.0
MAT1,1,2.1+11,,0.3,7850.0
PBEAM,1,1,4.0-3,1.2-5,3.0-5,,2.4-5
PBAR,2,1,3.0-3,2.0-5,1.0-5,1.5-5
ENDDATA
"""
INP = """*NODE
1, 0.0, 0.0, 0.0
2, 0.0, 0.0, 1.5
3, 2.0, 0.0, 1.5
4, 2.0, 0.0, 0.0
*ELEMENT, TYPE=B31, ELSET=LEGS
1, 1, 2
2, 4, 3
*ELEMENT, TYPE=B31, ELSET=TOP
3, 2, 3
*ELEMENT, TYPE=T3D2, ELSET=BRACE
4, 1, 3
*NSET, NSET=BASE
1, 4
"""


def frame_of(mesh, legs, top, brace=None):
    """The portal of the decks: legs and top beams by their sets, a brace truss, clamped at the nodes 0 and 3."""
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("legs", cells=legs, formulation="beam", **SECTION, orientation=(1.0, 0.0, 0.0))
    setup.elements("top", cells=top, formulation="beam", area=3e-3, inertia_y=2e-5, inertia_z=1e-5, torsion=1.5e-5,
                   orientation=(0.0, 0.0, 1.0))
    if brace is not None:
        setup.elements("brace", cells=brace, formulation="truss", area=5e-4)
    setup.displacement("clamp", nodes=[0, 3], **CLAMP)
    return setup.build()


@pytest.mark.parametrize("name", ["frame.bdf", "frame.inp"])
def test_a_deck_of_beams_gives_the_frequencies_of_the_same_model_in_code(tmp_path, name):
    """A short BDF (GRID, CBEAM, CBAR) and a short input file (B31, T3D2) read by ``read_deck`` and declared by their
    sets (``PID_1``, ``PID_2``; ``LEGS``, ``TOP``, ``BRACE``): their first 6 frequencies equal those of the same model
    built by ``Mesh.with_cells``, to 1e-12: measured 0 (the same cells in another order of blocks, 2.2e-16 at most)."""
    path = tmp_path / name
    path.write_text(BDF if name.endswith(".bdf") else INP)
    mesh = Mesh.from_deck(dj.exchange.read_deck(path, units="m"))
    if name.endswith(".bdf"):
        structure = frame_of(mesh, "PID_1", "PID_2")
    else:
        structure = frame_of(mesh, "LEGS", "TOP", "BRACE")
    code = Mesh(mesh.nodes, {"beam2": np.array([[0, 1], [3, 2]])}, element_sets={"LEGS": [0, 1]})
    code = code.with_cells("beam2", np.array([[1, 2]]), element_set="TOP")
    if name.endswith(".inp"):
        code = code.with_cells("bar2", np.array([[0, 2]]), element_set="BRACE")
    same = frame_of(code, "LEGS", "TOP", "BRACE" if name.endswith(".inp") else None)
    got, want = (np.asarray(dj.analysis.modal_analysis(s.stiffness(), s.mass(), 6).frequencies) for s in (structure,
                                                                                                         same))
    error = np.abs(got / want - 1.0).max()
    print(f"{name}: {error:.2e}, {got}")
    assert error <= 1e-12


# ------------------------------------------------------------------------------------ 11: the transients
def released(structure, u0, t, scheme, lumped):
    """The tip displacement of ``structure`` released from ``u0`` at rest over ``t``, by ``scheme`` with its mass
    ``lumped`` or consistent, and that of the modal solution of the same matrices (``scipy.linalg.eigh``, exact in
    time): two arrays [n_t, n_nodes, d]."""
    dofmap = structure.dofmap
    K, M = dense(structure.stiffness()), dense(structure.mass(lumped=lumped))
    w, phi = scipy.linalg.eigh(K, M)
    q0 = phi.T @ M @ np.asarray(dofmap.restrict(jnp.asarray(u0)))
    exact = np.stack([np.asarray(dofmap.expand(jnp.asarray(phi @ (q0 * np.cos(np.sqrt(w) * s))))) for s in t])
    run = dj.analysis.transient_analysis(structure, None, {"time": t}, {"displacement": u0, "velocity": 0 * u0},
                                         settings=dj.analysis.transient_settings(
                                             scheme=scheme, substeps=4, mass="lumped" if lumped else "consistent"))
    return np.asarray(run.displacement), exact


@pytest.mark.parametrize("lumped", [True, False])
def test_a_truss_bar_in_free_vibration_by_central_differences(lumped):
    """A bar of 40 trusses (1 m, clamped at A, the transverse motion held) released from the shape of its first mode
    (a quarter of sine, and 1e-9 m more at its middle node: some content in its highest modes): by central differences
    at their automatic step, with the lumped then the consistent mass, its displacements follow the modal solution of
    the same matrices over two periods of that mode, to 1e-3 of the largest: measured 1.2e-4 and 1.2e-4; the automatic
    step is under the critical step 2 / omega_max of the model (``scipy.linalg.eigh``): ratios 0.90 and 0.90
    (measured, the safety 0.9 of the exact bound of the trusses, 4 E / (rho L^2) lumped, 12 E / (rho L^2)
    consistent; with the lumped bound the consistent run diverged, review of T04.6)."""
    setup = Setup(line(40, 1.0, cell="bar2"))
    setup.material("steel", **STEEL)
    setup.elements("bar", formulation="truss", area=1e-4)
    setup.displacement("clamp", nodes="A", x=0.0)
    setup.displacement("guide", nodes="ALL", y=0.0, z=0.0)
    structure = setup.build()
    params = structure._params(None, "test")
    step = float(_explicit._stable_step(structure, params, lumped=lumped))
    K, M = dense(structure.stiffness()), dense(structure.mass(lumped=lumped))
    critical = 2.0 / np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)[-1])
    u0 = np.zeros((41, 3))
    u0[:, 0] = 1e-4 * np.sin(np.linspace(0.0, np.pi / 2, 41))        # the shape of the first mode of the bar
    u0[20, 0] += 1e-9
    period = 4.0 / np.sqrt(E / RHO)
    t = np.linspace(0.0, 2 * period, 201)
    got, exact = released(structure, u0, t, "central-difference", lumped)
    error = np.abs(got - exact).max() / 1e-4
    print(f"step {step:.4e}, critical {critical:.4e}, ratio {step / critical:.3f}; error {error:.2e}")
    assert step <= critical and error <= 1e-3


def test_a_cantilever_beam_in_free_vibration_by_generalized_alpha():
    """A cantilever of 5 beams (Timoshenko, I_y != I_z, oriented by (0, 1, 1)) released from the sum of its first two
    modes (the bending in its two principal planes, of different frequencies): by generalized-alpha (consistent mass)
    with 4 steps per interval of T1 / 100, its displacements and rotations follow the modal solution of its matrices
    over two periods of its first mode, to 2e-3 of the largest: measured 7.7e-4 (the error of the scheme in time)."""
    structure = cantilever(5, 1.0).build()
    K, M = dense(structure.stiffness()), dense(structure.mass())
    w, phi = scipy.linalg.eigh(K, M, subset_by_index=[0, 1])
    u0 = np.asarray(structure.dofmap.expand(jnp.asarray(phi.sum(axis=1))))
    u0 = u0 * 1e-4 / np.abs(u0).max()
    t = np.linspace(0.0, 4 * np.pi / np.sqrt(w[0]), 201)
    got, exact = released(structure, u0, t, "generalized-alpha", False)
    error = np.abs(got - exact).max() / np.abs(u0).max()
    print(f"generalized-alpha {error:.2e}")
    assert error <= 2e-3


def test_the_harmonic_response_of_a_beam_is_the_solve_of_its_matrices():
    """A cantilever of 5 beams under a tip force along e2 and e3, at 3 frequencies around its first mode: the response
    of ``harmonic_analysis`` is (K - omega^2 M)^-1 f solved in NumPy with its matrices, to 1e-10 of the largest:
    measured 1.5e-13 (near the resonance, the conditioning of K - omega^2 M)."""
    setup = cantilever(5, 1.0)
    setup.force("tip", nodes="B", y=1.0e3, z=-5.0e2)
    structure = setup.build()
    K, M = dense(structure.stiffness()), dense(structure.mass())
    f = np.asarray(structure.load())                                         # on the free dofs
    first = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True, subset_by_index=[0, 0])[0]) / (2 * np.pi)
    frequencies = first * np.array([0.5, 0.9, 1.3])
    got = np.asarray(dj.analysis.harmonic_analysis(structure, None, {"frequency": frequencies}).displacement)
    want = np.stack([np.asarray(structure.dofmap.expand(jnp.asarray(
        np.linalg.solve(K - (2 * np.pi * h) ** 2 * M, f)))) for h in frequencies])
    error = np.abs(got - want).max() / np.abs(want).max()
    print(f"harmonic {error:.2e}")
    assert error <= 1e-10


# ------------------------------------------------------------------------------------ 12: batches and derivatives
def test_vmap_over_the_inertia_and_the_orientation_like_the_loop():
    """``jax.vmap`` of the static analysis over ``"b.inertia_y"`` [4] and over ``"b.orientation"`` [4, 3] equals the
    loop of the same values, to 1e-12 of the largest displacement: measured 2.4e-14 and 3.8e-15 (the frame recomputed
    for each orientation)."""
    setup = cantilever(3, 2.0)
    setup.force("tip", nodes="B", y=1.0e3, z=-2.0e3)
    structure = setup.build()

    def tip(values):
        return dj.analysis.static_analysis(structure, values).displacement

    inertias = jnp.array([1e-5, 2e-5, 4e-5, 8e-5])
    orientations = jnp.array([[0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.3, 1.0], [1.0, 1.0, 0.0]])
    for key, batch in (("b.inertia_y", inertias), ("b.orientation", orientations)):
        mapped = np.asarray(jax.vmap(lambda v: tip({key: v}))(batch))
        loop = np.stack([np.asarray(tip({key: v})) for v in batch])
        error = np.abs(mapped - loop).max() / np.abs(loop).max()
        print(f"{key}: {error:.2e}")
        assert error <= 1e-12
    assert np.abs(loop[0] - loop[1]).max() > 1e-3 * np.abs(loop).max()          # the orientation matters


def test_the_derivatives_of_the_deflection_in_the_section_the_modulus_and_the_length():
    """The deflection along e3 of a cantilever of one beam under Q along e3, delta = Q L^3 / (3 E I_y) + Q L / (k G
    A): ``jax.grad`` in I_y is -delta_bending / I_y, in A -delta_shear / A, in E -delta / E (G = E / (2 (1 + nu))), to
    1e-10: measured 6.7e-16, 3.1e-15, 6.7e-16; in the length (the nodes scaled by ``with_nodes``) against centred
    finite differences (step 1e-4), to 1e-6: measured 3.3e-9."""
    L, Q, k = 2.0, -2.0e3, 0.85
    A, Iy = SECTION["area"], SECTION["inertia_y"]
    setup = cantilever(1, L, orientation=(0.0, 1.0, 0.0), shear=k)
    setup.force("tip", nodes="B", z=Q)
    structure = setup.build()
    bending, shear = Q * L ** 3 / (3 * E * Iy), Q * L / (k * G * A)

    def deflection(values, s=None):
        model = structure if s is None else structure.with_nodes(structure.mesh.nodes * s)
        return dj.analysis.static_analysis(model, values).displacement[1, 2]

    grads = jax.grad(deflection)({"b.inertia_y": Iy, "b.area": A, "steel.E": E})
    errors = [abs(float(grads["b.inertia_y"]) / (-bending / Iy) - 1.0),
              abs(float(grads["b.area"]) / (-shear / A) - 1.0),
              abs(float(grads["steel.E"]) / (-(bending + shear) / E) - 1.0)]
    ds = 1e-4
    d_length = float(jax.grad(lambda s: deflection(None, s))(1.0))
    fd = (float(deflection(None, 1.0 + ds)) - float(deflection(None, 1.0 - ds))) / (2 * ds)
    shape = abs(d_length / fd - 1.0)
    print(f"I, A, E: {errors}; length {shape:.2e}")
    assert max(errors) <= 1e-10 and shape <= 1e-6


# ------------------------------------------------------------------------------------ 13: the GPU
@pytest.mark.gpu
def test_the_gpu_equals_the_cpu_on_a_3d_frame():
    """K, M and the first 6 eigenvalues of the 3D frame of the hytwin reference on the GPU against the CPU: the
    matrices to 1e-12 (measured 1.4e-16 of the largest entry), the eigenvalues to 1e-10 (measured 4.1e-15); the times
    of 10 230 beams on both devices are in the decision."""
    ref = np.load(DATA)
    setup = reference_model(ref, "frame")
    setup.displacement("clamp", nodes="BASE", **CLAMP)
    structure = setup.build()
    worst = []
    for fn, rtol in ((lambda: (structure.stiffness().values, structure.mass().values), 1e-12),
                     (lambda: (dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 6).eigenvalues,),
                      1e-10)):
        runs = gpu_equals_cpu(fn, rtol=rtol)
        worst.append(max(float(np.abs(np.asarray(g) - np.asarray(c)).max() / np.abs(np.asarray(c)).max())
                         for g, c in zip(runs["gpu"].result, runs["cpu"].result)))
    print(f"GPU against CPU: matrices {worst[0]:.2e}, eigenvalues {worst[1]:.2e}")


# ------------------------------------------------------------------------------------ 14: the viewer
def portal_scene():
    """The scene of the static result of a portal of three beams in the plane (x, z), and that result."""
    mesh = Mesh(np.array([[0.0, 0, 0], [0.0, 0, 3.0], [4.0, 0, 3.0], [4.0, 0, 0]]),
                {"beam2": np.array([[0, 1], [1, 2], [3, 2]])}, node_sets={"BASE": [0, 3], "TOP": [1]})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("frame", formulation="beam", **SECTION, orientation=(0.0, 1.0, 0.0))
    setup.displacement("clamp", nodes="BASE", **CLAMP)
    setup.force("H", nodes="TOP", x=2.0e4)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    return dj.view.scene(structure, result), result


def test_the_scene_of_a_frame_holds_its_segments_and_rotations():
    """The scene of the static result of the portal keeps its beams as segments (``beam2``) and the rotations of
    their nodes (``rotation``, the columns 3 to 5 of the displacement, exact)."""
    scene, result = portal_scene()
    assert list(scene.cells) == ["beam2"] and scene.cells["beam2"].shape == (3, 2)
    np.testing.assert_array_equal(scene.fields["rotation"].values[0], np.asarray(result.displacement)[:, 3:])


@pytest.mark.render
def test_a_frame_is_drawn():
    """The portal drawn off screen (pyvista): its mesh actor holds the three segments."""
    from test_render import drawn

    plotter, actors, _ = drawn(portal_scene()[0])
    try:
        cells = [a.mapper.dataset.n_cells for a in plotter.actors.values()
                 if getattr(getattr(a, "mapper", None), "dataset", None) is not None]
        assert 3 in cells
    finally:
        plotter.close()


# ------------------------------------------------------------------------------------ the module
def test_the_frame_of_a_beam_and_its_derivative_at_zero():
    """`elements.beam.frame`: the rows (e1, e2, e3) orthonormal and direct (1e-15: measured 2.2e-16), also for an
    orientation 2e-8 off the axis, near `elements.beam.PARALLEL` (measured 2.2e-16: projected twice, 5.7e-9 once,
    review of T04.6); e2 along the part of v orthogonal to the axis; the gradient of the length stays finite at zero
    length (the ``where``)."""
    x = jnp.array([[0.1, -0.2, 0.3], [1.2, 0.5, -0.4]])
    e1 = (x[1] - x[0]) / jnp.linalg.norm(x[1] - x[0])
    normal = jnp.cross(e1, jnp.array([0.0, 0.0, 1.0]))
    for v in (jnp.array([0.3, 1.0, 0.2]), 1e3 * (e1 + 2e-8 * normal / jnp.linalg.norm(normal))):
        R, L = beam.frame(x, v)
        assert np.abs(np.asarray(R @ R.T) - np.eye(3)).max() <= 1e-15
        assert abs(float(jnp.linalg.det(R)) - 1.0) <= 1e-15
    R, L = beam.frame(x, jnp.array([0.3, 1.0, 0.2]))
    np.testing.assert_allclose(np.asarray(R), np.stack(frame_axes((0.3, 1.0, 0.2), np.asarray(x[1] - x[0]))),
                               atol=1e-15)
    grad = jax.grad(lambda x: beam.frame(x)[1])(jnp.zeros((2, 3)))
    assert np.isfinite(np.asarray(grad)).all()
