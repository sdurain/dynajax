"""Linear shells (task T04.4, decision ``docs/decisions/2026-12-13-linear-shells.md``): ``Setup.elements(...,
formulation="shell")`` on the ``quad4`` and ``tri3`` cells of a 3D model, `elements.shell`, their loads, masses,
stresses of the layers and resultants, the dimension of a mesh of surfaces, the statics, the modes, the implicit
transients.

The references are independent of the library: the element matrices, the frames and the plates of hytwin_solver
(PyTorch, the same formulation, ``tests/data/hytwin_shell_reference.npz`` written by
``oracle/export_shell_reference.py``); the fields of the patch tests of MacNeal and Harder (1985) and the values of
their curved problems (the roof of Scordelis-Lo 0.3024, the pinched cylinder 1.8248e-5, the pinched hemisphere 0.0940,
the twisted beam 5.424e-3 and 1.754e-3); the beam of Timoshenko and the plates of Timoshenko and Woinowsky-Krieger
(clamped 0.00126 q a^4 / D, supported 0.00406 q a^4 / D, omega_mn = pi^2 (m^2 + n^2) / a^2 sqrt(D / (rho t))); a plate
element without the assumed shear, written here in NumPy, that locks; the vector area of a curved surface, summed here;
the modal solution of the same matrices (``scipy.linalg.eigh``) for the transient; finite differences for the
derivatives."""
import logging
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box, line_load
from dyna_jax.elements import materials, shell
from dyna_jax.model import Mesh, Setup
from devices import gpu_equals_cpu
from helpers import STEEL

DATA = Path(__file__).parent / "data" / "hytwin_shell_reference.npz"
CLAMP = dict(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
KINDS = {"quad4": "quad", "tri3": "tri"}
#: The coefficient of the penalty of the rotation about the normal in hytwin_solver.
HYTWIN = 1e-3


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def dense(A):
    return np.asarray(A.todense())


def patch(nx, ny, at, kind="quad4"):
    """A surface of nx x ny quad4, or twice as many tri3, its nodes at ``at(s, t)`` = (x, y, z), s and t in [0, 1]; the
    node sets ``s0``, ``s1``, ``t0``, ``t1`` of its edges; the normal of the cells is dx/ds x dx/dt. In quad8 or tri6
    (`test_quadratic_shells`), the middle nodes are at the middles of (s, t), on the surface."""
    s, t = (a.ravel() for a in np.meshgrid(np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 1.0, ny + 1),
                                           indexing="ij"))
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
    a = i * (ny + 1) + j
    cells = np.stack([a, a + ny + 1, a + ny + 2, a + 1], axis=1)
    if kind in ("tri3", "tri6"):
        cells = np.stack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]], axis=1).reshape(-1, 3)
    if kind in ("quad8", "tri6"):
        plane = Mesh(np.stack([s, t, 0.0 * s], axis=1), {"quad4" if kind == "quad8" else "tri3": cells}).with_degree(2)
        (s, t, _), cells = plane.nodes.T, plane.cells[kind]
    nodes = np.stack(np.broadcast_arrays(*at(s, t)), axis=1).astype(float)
    edges = {"s0": s == 0.0, "s1": s == 1.0, "t0": t == 0.0, "t1": t == 1.0}
    return Mesh(nodes, {kind: cells}, node_sets={k: np.flatnonzero(v) for k, v in edges.items()},
                element_sets={"SKIN": np.arange(cells.shape[0])})


def end_load(mesh, name):
    """The shares [n_nodes] of a unit force on the edge ``name`` of a `patch`: equal on the nodes of linear cells, those
    of a uniform line load on the edges of quadratic ones (`box.line_load`)."""
    kind, = mesh.cells
    nodes = mesh.node_sets[name]
    if kind in ("quad4", "tri3"):
        return np.bincount(nodes, minlength=mesh.n_nodes) / nodes.size
    return line_load(mesh, nodes)


def shells(mesh, E, nu, thickness, rho=1.0, **keywords):
    """The setup of a mesh of shells of one material."""
    setup = Setup(mesh)
    setup.material("m", E=E, nu=nu, rho=rho)
    setup.elements("skin", formulation="shell", thickness=thickness, **keywords)
    return setup


def rectangle(nx, ny, a, b, kind="quad4"):
    return patch(nx, ny, lambda s, t: (a * s, b * t, 0.0 * s), kind)


def moved(structure):
    return np.asarray(dj.analysis.static_analysis(structure).displacement)


def rigid_motions(nodes):
    """The six rigid motions [6 n, 6] of ``nodes`` [n, 3]: the translations, then the rotations about the axes (u = r x
    x, the rotations of the nodes r)."""
    out = np.zeros((len(nodes), 6, 6))
    for c in range(3):
        out[:, c, c] = 1.0
        axis = np.eye(3)[c]
        out[:, :3, 3 + c], out[:, 3:, 3 + c] = np.cross(axis, nodes), axis
    return out.reshape(-1, 6)


# ------------------------------------------------------------------------------------ 1: against hytwin_solver
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_matrices_of_random_shells_equal_those_of_hytwin_solver(kind):
    """Nine quad4 (flat, distorted, warped) and six tri3 in random orientations, each cell with its thickness, E, nu and
    rho (fields per cell): the assembled K and consistent M are the block diagonal of hytwin's element matrices, each
    cell to 1e-12 of its largest entry: measured 7.6e-16 (K) and 7.1e-16 (M). hytwin computes a warped quad4 on its
    projected corners alone: its K is taken here to the nodes by the rigid arms written in NumPy, T^T K T with u' = u +
    r x (x' - x) (T = 1 for a flat cell, the rigid arms change K of the warped ones by up to 2.9 %); and it gives the
    rotation about the normal the inertia of the two others, taken here to the 1e-3 of the penalty of the oracle
    (``drilling``, given: the default of the library is 1e-2). The frames to 1e-12: measured 3.3e-16; the load of a unit
    pressure on the positive faces to 1e-12: measured 4.6e-16."""
    ref = {k.split("_", 1)[1]: v for k, v in np.load(DATA).items() if k.startswith(KINDS[kind] + "_")}
    mesh = Mesh(ref["points"], {kind: ref["cells"]}, element_sets={"ALL": np.arange(len(ref["cells"]))})
    setup = Setup(mesh)
    setup.material("m", E=ref["E"], nu=ref["nu"], rho=ref["rho"])
    setup.elements("skin", formulation="shell", thickness=ref["thickness"], drilling=HYTWIN)
    setup.pressure("p", "ALL", p=1.0)
    structure = setup.build()
    m = 6 * ref["cells"].shape[1]
    x = ref["points"][ref["cells"]]
    n = ref["R"][:, 2]
    arms = -np.einsum("eai,ei->ea", x - x.mean(axis=1, keepdims=True), n)[..., None] * n[:, None]     # x' - x
    T = np.tile(np.eye(m), (len(x), 1, 1))
    for a, c in np.ndindex(x.shape[1], 3):
        T[:, 6 * a:6 * a + 3, 6 * a + 3 + c] = np.cross(np.eye(3)[c], arms[:, a])
    K = np.einsum("eia,eij,ejb->eab", T, ref["K"], T)
    change = np.abs(K - ref["K"]).max(axis=(1, 2)) / np.abs(ref["K"]).max(axis=(1, 2))
    normal = np.tile(np.eye(m), (len(x), 1, 1))                  # 1 - (1 - d) n n^T on the rotations of each node
    for a in range(x.shape[1]):
        at = slice(6 * a + 3, 6 * a + 6)
        normal[:, at, at] -= (1.0 - HYTWIN) * n[:, :, None] * n[:, None, :]
    M = np.einsum("eij,ejk->eik", ref["M"], normal)              # hytwin's: a multiple of 1 on each pair of nodes
    errors = []
    for got, want in ((structure.stiffness(), K), (structure.mass(), M)):
        got = dense(got).reshape(len(want), m, len(want), m).transpose(0, 2, 1, 3).copy()
        blocks = got[np.arange(len(want)), np.arange(len(want))]
        errors.append((np.abs(blocks - want).max(axis=(1, 2)) / np.abs(want).max(axis=(1, 2))).max())
        got[np.arange(len(want)), np.arange(len(want))] = 0.0
        assert not got.any()
    frames = np.abs(jax.vmap(lambda x: shell.frame(x)[0])(ref["points"][ref["cells"]]) - ref["R"]).max()
    load = np.asarray(structure.load()).reshape(-1, 6)
    loads = np.abs(load[ref["cells"], :3] - ref["f"]).max() / np.abs(ref["f"]).max()
    print(f"{kind}: K {errors[0]:.2e}, M {errors[1]:.2e}, frames {frames:.2e}, pressure {loads:.2e}, arms {change}")
    assert max(errors) <= 1e-12 and frames <= 1e-12 and loads <= 1e-12 and not load[:, 3:].any()


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_deflection_of_a_plate_equals_that_of_hytwin_solver(kind):
    """A clamped square plate (8 x 8 quad4, then 8 x 8 x 2 tri3, side 1, thickness 0.02) under a pressure on its
    positive faces: its deflection is that of hytwin's matrices assembled and solved in NumPy, to 1e-10 of the largest:
    measured 3.2e-13 (quad4) and 1.4e-14 (tri3)."""
    ref = np.load(DATA)
    mesh = Mesh(ref["plate_points"], {kind: ref[f"plate_{KINDS[kind]}_cells"]})
    setup = shells(mesh, 70e9, 0.3, 0.02)
    setup.displacement("clamp", mesh.nodes_where(lambda x, y, z: (x % 1.0 == 0.0) | (y % 1.0 == 0.0)), **CLAMP)
    setup.pressure("p", ("node", "ALL") if "ALL" in mesh.node_sets else
                   np.stack([np.arange(mesh.n_cells), np.full(mesh.n_cells, -1)], axis=1), p=1e3)
    w, want = moved(setup.build())[:, 2], ref[f"plate_{KINDS[kind]}_w"]
    error = np.abs(w - want).max() / np.abs(want).max()
    print(f"{kind}: {error:.2e}")
    assert error <= 1e-10


# ------------------------------------------------------------------------------------ the energy, the kernel
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_stiffness_is_the_hessian_of_the_energy_through_the_thickness(kind):
    """K_e against ``jax.hessian`` of the energy of a cell written here with the density of the law (`materials.
    plane_stress`), integrated through the thickness at two Gauss points (z = +-t / (2 sqrt 3), exact for eps + z
    kappa), plus the transverse shear k t G gamma^2 / 2 and the drilling penalty: to 1e-12 of the largest entry:
    measured 1.8e-16."""
    ref = np.load(DATA)
    x = jnp.asarray(ref[f"{KINDS[kind]}_points"][ref[f"{KINDS[kind]}_cells"][-1]])
    E, nu, t = 7.0e10, 0.31, 0.03
    G = E / (2 * (1 + nu))
    density = materials.plane_stress(materials.isotropic_elastic)

    def energy(u):
        ops = shell.operators(x)
        k = shell.shear_factor(x.shape[0], t, ops.area.sum())
        eps, kappa, gamma = (B @ u for B in (ops.membrane, ops.bending, ops.shear))
        total = 0.5 * shell.DRILLING * t * G * ops.area.sum() / x.shape[0] * jnp.sum((ops.drilling @ u) ** 2)
        for z in (-t / (2 * np.sqrt(3.0)), t / (2 * np.sqrt(3.0))):
            e = eps + z * kappa
            tensor = jnp.zeros((e.shape[0], 3, 3)).at[:, 0, 0].set(e[:, 0]).at[:, 1, 1].set(e[:, 1])
            tensor = tensor.at[:, 0, 1].set(e[:, 2] / 2).at[:, 1, 0].set(e[:, 2] / 2)
            total += t / 2 * jnp.sum(ops.area * jax.vmap(lambda e: density(e, E, nu))(tensor))
        return total + 0.5 * k * t * G * jnp.sum(ops.area[:, None] * gamma ** 2)
    K = np.asarray(shell.stiffness_matrix(x, *shell.tangents(E, nu), t))
    H = np.asarray(jax.hessian(energy)(jnp.zeros(6 * x.shape[0])))
    error = np.abs(K - H).max() / np.abs(K).max()
    print(f"{kind}: {error:.2e}")
    assert error <= 1e-12


def test_the_rigid_motions_and_the_kernel_of_a_cell():
    """The zero eigenvalues of K of a free cell (drilling included), those below 1e-12 of the largest (measured 7.0e-17
    at most, the next one above 3e-6): exactly 6 for a flat quad4, a warped one and two tri3 that share an edge; 7 for a
    tri3 alone, whose constant transverse shear (2 rows beside 3 of membrane, 3 of bending and 3 of drilling) leaves one
    motion more, which the next triangle stops. The six rigid motions have no energy, on the warped quad4 too (its nodes
    out of their mean plane by 0.053 of its size): |K r| <= 1e-12 of |K| |r|: measured 6.7e-17 (7.2e-3 without its
    rigid arms, a projection alone)."""
    ref = np.load(DATA)
    quads, tris = ref["quad_points"][ref["quad_cells"]], ref["tri_points"][ref["tri_cells"]]
    x = tris[0]
    pair = np.vstack([x, [x[1] + x[2] - x[0]]])
    zeros, residuals = {}, {}
    for name, nodes, cells in (("flat", quads[3], {"quad4": [[0, 1, 2, 3]]}), ("warped", quads[7], {"quad4":
                               [[0, 1, 2, 3]]}), ("tri3", x, {"tri3": [[0, 1, 2]]}),
                               ("pair", pair, {"tri3": [[0, 1, 2], [1, 3, 2]]})):
        K = dense(shells(Mesh(nodes, cells), 1e9, 0.3, 0.02).build().stiffness())
        w = np.abs(scipy.linalg.eigvalsh(K))
        w = np.sort(w) / w.max()
        zeros[name] = int((w <= 1e-12).sum())
        r = rigid_motions(nodes - nodes.mean(axis=0))
        residuals[name] = np.linalg.norm(K @ r, axis=0) / (np.linalg.norm(K, 2) * np.linalg.norm(r, axis=0))
        print(f"{name}: {zeros[name]} zeros ({w[zeros[name] - 1]:.1e}, then {w[zeros[name]]:.1e}), rigid "
              f"{residuals[name].max():.1e}")
    print(f"warping {shell.warping(quads[7:8])[0]:.3f}")
    assert zeros == {"flat": 6, "warped": 6, "tri3": 7, "pair": 6}
    assert max(r.max() for r in residuals.values()) <= 1e-12


# ------------------------------------------------------------------------------------ 2: the patch tests
def macneal_patch(kind):
    """The distorted plate of five cells of MacNeal and Harder: 0.24 x 0.12, four inner nodes; in tri3 each cell cut."""
    nodes = np.array([[0.0, 0.0], [0.24, 0.0], [0.24, 0.12], [0.0, 0.12], [0.04, 0.02], [0.18, 0.03], [0.16, 0.08],
                      [0.08, 0.08]])
    cells = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])
    if kind == "tri3":
        cells = np.stack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]], axis=1).reshape(-1, 3)
    return Mesh(nodes, {kind: cells}, node_sets={"OUT": [0, 1, 2, 3]})


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_patch_tests_of_macneal_and_harder(kind):
    """The distorted patch (E = 1e6, nu = 0.25, t = 0.001), its four corners moved by a field of constant strain, the
    rest free. Membrane, u = 1e-3 (x + y/2), v = 1e-3 (y + x/2): the inner nodes follow it and sigma_xx = sigma_yy =
    1333.33, sigma_xy = 400 in the three layers. Bending, w = 1e-3 (x^2 + x y + y^2) / 2 with its slopes: the inner
    nodes follow it, M11 = M22 = -1.1111e-7, M12 = -3.3333e-8 and Q = 0. All to 1e-10 of their largest value, N t and Q
    t beside M (the forces that stress the section as much): measured 4.1e-12 at most."""
    mesh = macneal_patch(kind)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    zero = 0.0 * x
    fields = {"membrane": [1e-3 * (x + y / 2), 1e-3 * (y + x / 2), zero, zero, zero, zero],
              "bending": [zero, zero, 1e-3 * (x ** 2 + x * y + y ** 2) / 2, 1e-3 * (y + x / 2), -1e-3 * (x + y / 2),
                          zero]}
    for name, field in fields.items():
        setup = shells(mesh, 1e6, 0.25, 0.001)
        setup.displacement("out", "OUT", **dict(zip(CLAMP, field)))
        structure = setup.build()
        u, want = moved(structure), np.stack(field, axis=1)
        error = np.abs(u - want).max(axis=0) / np.abs(want).max(initial=1e-30)
        state = structure.stress_state(u)
        resultants = np.asarray(state.resultants[0])
        N = np.array([4 / 3, 4 / 3, 0.4]) if name == "membrane" else np.zeros(3)
        M = -np.array([1 / 9, 1 / 9, 1 / 30]) * 1e-6 if name == "bending" else np.zeros(3)
        target, lever = np.array([*N, *M, 0.0, 0.0]), np.array([1e-3] * 3 + [1.0] * 3 + [1e-3] * 2)
        forces = np.abs((resultants - target) * lever).max() / np.abs(target * lever).max()
        print(f"{kind} {name}: displacements {error.max():.2e}, resultants {forces:.2e}")
        assert error.max() <= 1e-10 and forces <= 1e-10
        if name == "membrane":
            sigma = np.zeros((3, 3))
            sigma[:2, :2] = [[4e3 / 3, 400.0], [400.0, 4e3 / 3]]
            assert np.abs(np.asarray(state.point_stress[0]) - sigma).max() <= 1e-10 * 4e3 / 3


# ------------------------------------------------------------------------------------ 3: no shear locking
def locking_plate(nx, L, b, t, E, G):
    """The tip deflection under a unit tip force of a cantilever strip of nx bilinear plate cells (w, tx, ty) of
    Reissner and Mindlin, nu = 0, the transverse shear integrated at 2 x 2 points as the bending (no assumed strain),
    written here: the element that locks."""
    h = L / nx
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    k = np.zeros((12, 12))
    D, S = E * t ** 3 / 12 * np.diag([1.0, 1.0, 0.5]), 5 / 6 * G * t
    for xi in g:
        for eta in g:
            N = (1 + corners[:, 0] * xi) * (1 + corners[:, 1] * eta) / 4
            dx = corners[:, 0] * (1 + corners[:, 1] * eta) / 4 * 2 / h
            dy = corners[:, 1] * (1 + corners[:, 0] * xi) / 4 * 2 / b
            Bb, Bs = np.zeros((3, 12)), np.zeros((2, 12))
            Bb[0, 2::3], Bb[1, 1::3], Bb[2, 1::3], Bb[2, 2::3] = dx, -dy, -dx, dy
            Bs[0, 0::3], Bs[0, 2::3], Bs[1, 0::3], Bs[1, 1::3] = dx, N, dy, -N
            k += h * b / 4 * (Bb.T @ D @ Bb + S * Bs.T @ Bs)
    n = 3 * 2 * (nx + 1)
    K = np.zeros((n, n))
    for e in range(nx):
        nodes = np.array([2 * e, 2 * e + 2, 2 * e + 3, 2 * e + 1])
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        K[np.ix_(dofs, dofs)] += k
    f = np.zeros(n)
    f[[n - 6, n - 3]] = 0.5
    w = np.zeros(n)
    w[6:] = np.linalg.solve(K[6:, 6:], f[6:])
    return w[[n - 6, n - 3]].mean()


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_thin_strip_does_not_lock(kind):
    """A cantilever strip (L = 1, b = 0.125, nu = 0; 8 quad4, then 8 x 1 x 2 tri3) under a tip force, L / t = 10 to
    1000: its tip deflection over that of the beam of Timoshenko, P L^3 / (3 E I) + P L / (k G A), stays within 2 % for
    every slenderness: measured 0.9961 for the quad4 and 0.9990 for the tri3 at each. The bilinear plate cell without
    the assumed shear, written here in NumPy, locks on the same strip: ratio 0.61 at L / t = 10 and 1.5e-4 at 1000
    (asserted < 0.1): the cure acts."""
    L, b, E = 1.0, 0.125, 1e9
    G = E / 2
    ratios, locked = [], []
    for slenderness in (10, 30, 100, 300, 1000):
        t = L / slenderness
        exact = L ** 3 / (3 * E * b * t ** 3 / 12) + L / (5 / 6 * G * b * t)
        setup = shells(rectangle(8, 1, L, b, kind), E, 0.0, t)
        setup.displacement("clamp", "s0", **CLAMP)
        setup.force("tip", "s1", z=1.0, total=True)
        ratios.append(moved(setup.build())[:, 2].max() / exact)
        locked.append(locking_plate(8, L, b, t, E, G) / exact)
    print(f"{kind}: {np.round(ratios, 5)}, without the assumed shear {np.round(locked, 5)}")
    assert 0.98 <= min(ratios) and max(ratios) <= 1.02
    assert locked[-1] < 0.1


# ------------------------------------------------------------------------------------ 4: the plates
def square_plate(n, kind, a=1.0, t=0.01, E=70e9, nu=0.3, rho=2700.0, clamped=True):
    """A square plate of n x n quad4 (or n x n x 2 tri3), clamped, or simply supported (w = 0 and the tangent rotation
    held on each edge)."""
    mesh = rectangle(n, n, a, a, kind)
    setup = shells(mesh, E, nu, t, rho)
    if clamped:
        for edge in ("s0", "s1", "t0", "t1"):
            setup.displacement(edge, edge, **CLAMP)
    else:
        setup.displacement("plane", np.arange(mesh.n_nodes), x=0.0, y=0.0, rz=0.0)
        for edge, tangent in (("s0", "rx"), ("s1", "rx"), ("t0", "ry"), ("t1", "ry")):
            setup.displacement(edge, edge, z=0.0, **{tangent: 0.0})
    return setup


@pytest.mark.parametrize("kind, tolerance", [("quad4", 0.01), ("tri3", 0.02)])
def test_the_square_plates_of_timoshenko_and_woinowsky_krieger(kind, tolerance):
    """A square plate (a / t = 100, nu = 0.3) under a pressure q: the deflection of its centre is 0.00126 q a^4 / D
    clamped and 0.00406 q a^4 / D simply supported, to 1 % with 16 x 16 quad4 (measured 0.33 and 0.02 %) and 2 % with 16
    x 16 x 2 tri3 (measured 0.50 and 0.53 %); the first four frequencies of the supported one are pi^2 (m^2 + n^2) / a^2
    sqrt(D / (rho t)), to 1 % on 24 x 24 quad4 (measured 0.6 % at most; 1.6 % on 16 x 16, the error of the mesh in h^2)
    and 2 % on 24 x 24 x 2 tri3 (1.0 %)."""
    a, t, E, nu, rho, q = 1.0, 0.01, 70e9, 0.3, 2700.0, 1e3
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    ratios = []
    for clamped, coefficient in ((True, 0.00126), (False, 0.00406)):
        setup = square_plate(16, kind, clamped=clamped)
        setup.pressure("q", "SKIN", p=q)
        structure = setup.build()
        centre = setup.mesh.nodes_where(lambda x, y, z: np.isclose(x, a / 2) & np.isclose(y, a / 2))
        ratios.append(-moved(structure)[centre, 2].item() / (coefficient * q * a ** 4 / D))
    structure = square_plate(24, kind, clamped=False).build()
    modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 4)
    exact = np.pi ** 2 * np.array([2.0, 5.0, 5.0, 8.0]) / a ** 2 * np.sqrt(D / (rho * t)) / (2 * np.pi)
    frequencies = np.asarray(modes.frequencies) / exact
    print(f"{kind}: clamped {ratios[0]:.4f}, supported {ratios[1]:.4f}, frequencies {np.round(frequencies, 4)}")
    assert np.abs(np.array(ratios) - 1.0).max() <= tolerance and np.abs(frequencies - 1.0).max() <= tolerance


def mindlin(m, n, a, t, E, nu, rho):
    """omega^2 of the mode (m, n) of bending of a simply supported square plate of Reissner and Mindlin: w = W sin sin,
    the rotations cos sin and sin cos, a closed form of three unknowns."""
    p, q, D, S = m * np.pi / a, n * np.pi / a, E * t ** 3 / (12 * (1 - nu ** 2)), 5 / 6 * E / (2 * (1 + nu)) * t
    K = np.array([[S * (p ** 2 + q ** 2), S * p, S * q],
                  [S * p, D * (p ** 2 + (1 - nu) / 2 * q ** 2) + S, D * (1 + nu) / 2 * p * q],
                  [S * q, D * (1 + nu) / 2 * p * q, D * (q ** 2 + (1 - nu) / 2 * p ** 2) + S]])
    return scipy.linalg.eigh(K, np.diag([rho * t, rho * t ** 3 / 12, rho * t ** 3 / 12]), eigvals_only=True)[0]


def test_the_modes_of_a_thick_plate_are_those_of_the_plate():
    """A thick supported plate (a / t = 10, 24 x 24 quad4), its normal rotations free: its first 8 frequencies are those
    of the bending modes of Reissner and Mindlin in closed form, to 2 % (measured 1.5e-2, the error of the mesh),
    without a mode of the drilling penalty among them: those are at omega^2 = 12 G / (rho t^2) (the eigenvalues of the
    two matrices of one cell restricted to its normal rotations, to 1e-12: measured 7.8e-16), 43 times the last one
    here. With the inertia rho t^3 / 12 on the normal rotation they would be at `shell.DRILLING` of that."""
    a, t, E, nu, rho = 1.0, 0.1, 70e9, 0.3, 2700.0
    mesh = rectangle(24, 24, a, a)
    setup = shells(mesh, E, nu, t, rho)
    setup.displacement("plane", np.arange(mesh.n_nodes), x=0.0, y=0.0)
    for edge, tangent in (("s0", "rx"), ("s1", "rx"), ("t0", "ry"), ("t1", "ry")):
        setup.displacement(edge, edge, z=0.0, **{tangent: 0.0})
    structure = setup.build()
    lam = np.asarray(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 8).eigenvalues)
    pairs = np.sort([mindlin(m, n, a, t, E, nu, rho) for m in range(1, 6) for n in range(1, 6)])[:8]
    cell = shells(rectangle(1, 1, 0.1, 0.1), E, nu, t, rho).build()
    K, M = (dense(A)[5::6, 5::6] for A in (cell.stiffness(), cell.mass(lumped=True)))
    drilling = 12 * E / (2 * (1 + nu)) / (rho * t ** 2)
    error = np.abs(np.sqrt(lam / pairs) - 1.0).max()
    spurious = np.abs(np.diag(K) / np.diag(M) / drilling - 1.0).max()
    print(f"frequencies {error:.2e}, drilling {spurious:.2e}, at {drilling / lam[-1]:.1f} times the last eigenvalue")
    assert error <= 0.02 and spurious <= 1e-12


# ------------------------------------------------------------------------------------ 5: the curved problems
def roof(n, kind="quad4", **keywords):
    """The roof of Scordelis and Lo, a quarter: radius 25, length 50, 40 degrees, t = 0.25, a weight of 90 per unit
    area, diaphragms at its ends (x = 0); the vertical deflection of the middle of its free edge, over 0.3024."""
    a = np.deg2rad(40.0)
    mesh = patch(n, n, lambda s, t: (25 * s, 25 * np.sin(a * t), 25 * np.cos(a * t)), kind)
    setup = shells(mesh, 4.32e8, 0.0, 0.25, rho=360.0, **keywords)
    setup.displacement("diaphragm", "s0", y=0.0, z=0.0)
    setup.displacement("middle", "s1", x=0.0, ry=0.0, rz=0.0)
    setup.displacement("crown", "t0", y=0.0, rx=0.0, rz=0.0)
    setup.gravity("weight", z=-1.0)
    structure = setup.build()
    node = np.intersect1d(mesh.node_sets["s1"], mesh.node_sets["t1"])
    return structure, lambda: -moved(structure)[node, 2].item() / 0.3024


def cylinder(n, kind="quad4"):
    """The pinched cylinder with end diaphragms, an eighth: radius 300, length 600, t = 3; the deflection under the unit
    force, over 1.8248e-5."""
    a = np.pi / 2
    mesh = patch(n, n, lambda s, t: (300 * s, 300 * np.sin(a * t), 300 * np.cos(a * t)), kind)
    setup = shells(mesh, 3e6, 0.3, 3.0)
    setup.displacement("diaphragm", "s0", y=0.0, z=0.0)
    setup.displacement("middle", "s1", x=0.0, ry=0.0, rz=0.0)
    setup.displacement("top", "t0", y=0.0, rx=0.0, rz=0.0)
    setup.displacement("side", "t1", z=0.0, rx=0.0, ry=0.0)
    node = np.intersect1d(mesh.node_sets["s1"], mesh.node_sets["t0"])
    setup.force("pinch", node, z=-0.25)
    return -moved(setup.build())[node, 2].item() / 1.8248e-5


def hemisphere(n, kind="quad4"):
    """The pinched hemisphere with a hole of 18 degrees, a quarter: radius 10, t = 0.04, unit forces outwards along x
    and inwards along y; the deflection under the force along x, over 0.0940."""
    a, b = np.deg2rad(72.0), np.pi / 2
    mesh = patch(n, n, lambda s, t: (10 * np.cos(a * s) * np.cos(b * t), 10 * np.cos(a * s) * np.sin(b * t),
                                     10 * np.sin(a * s)), kind)
    setup = shells(mesh, 6.825e7, 0.3, 0.04)
    setup.displacement("y0", "t0", y=0.0, rx=0.0, rz=0.0)
    setup.displacement("x0", "t1", x=0.0, ry=0.0, rz=0.0)
    A, B = (np.intersect1d(mesh.node_sets["s0"], mesh.node_sets[t]) for t in ("t0", "t1"))
    setup.displacement("z", A, z=0.0)
    setup.force("out", A, x=1.0)
    setup.force("in", B, y=-1.0)
    return moved(setup.build())[A, 0].item() / 0.0940


def twisted(nx, ny, kind="quad4", **keywords):
    """The twisted beam of MacNeal and Harder: length 12, width 1.1, t = 0.32, 90 degrees of twist, clamped, a unit
    force at its tip along its width, then across it: the deflections along the force, over 5.424e-3 and 1.754e-3."""
    def at(s, t):
        a, y = np.pi / 2 * s, 1.1 * (t - 0.5)
        return 12 * s, y * np.cos(a), y * np.sin(a)
    mesh = patch(nx, ny, at, kind)
    tip = mesh.nodes_where(lambda x, y, z: np.isclose(x, 12.0) & (np.abs(y) < 1e-9) & (np.abs(z) < 1e-9))
    out = []
    for c, reference in (("z", 5.424e-3), ("y", 1.754e-3)):
        setup = shells(mesh, 29e6, 0.22, 0.32, **keywords)
        setup.displacement("clamp", "s0", **CLAMP)
        setup.force("tip", "s1", **{c: end_load(mesh, "s1")})
        out.append(moved(setup.build())[tip, "xyz".index(c)].item() / reference)
    return out


def hook(nx, ny, kind="quad4", **keywords):
    """The hook of Raasch: a strip of width 20 and t = 2 along a circle of radius 14 over 60 degrees, then one of radius
    46 over 150 degrees the other way, without twist; clamped, a unit force at its tip along its width: the deflection
    along it, over 5.02, that of the same hook in hex20 solids (5.0144 in 72 x 12 x 4 cells, 5.0189 in 96 x 16 x 5)."""
    a, b = np.deg2rad(60.0), np.deg2rad(150.0)

    def at(s, t):
        first, second = np.minimum(3 * s, 1.0) * a, np.maximum(3 * s - 1.0, 0.0) / 2 * b     # a third of the cells each
        x = np.where(3 * s <= 1, 14 * np.sin(first), 60 * np.sin(a) - 46 * np.sin(a - second))
        y = np.where(3 * s <= 1, 14 * (1 - np.cos(first)), 14 - 60 * np.cos(a) + 46 * np.cos(a - second))
        return x, y, 20 * t
    mesh = patch(nx, ny, at, kind)
    setup = shells(mesh, 3300.0, 0.35, 2.0, **keywords)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.force("tip", "s1", z=end_load(mesh, "s1"))
    return moved(setup.build())[mesh.node_sets["s1"], 2].mean() / 5.02


#: The measured deflections over the references of MacNeal and Harder: the roof, the cylinder and the hemisphere on n x
#: n cells; the twisted beam (its two forces) and the hook of Raasch on nx x ny ones by the drilling coefficient.
CURVED = {"quad4": {8: (0.9722, 0.7426, 0.9449), 16: (0.9890, 0.9284, 0.9852)},
          "tri3": {8: (0.8802, 0.8048, 0.9770), 16: (0.9627, 0.9629, 0.9932)}}
TWISTED = {"quad4": {(12, 2, 1e-3): (1.2813, 1.1951), (12, 2, 1e-2): (1.0200, 0.9589), (24, 4, 1e-2): (1.0274, 1.0042),
                     (24, 4, 1e-1): (0.9989, 0.9794)},
           "tri3": {(12, 2, 1e-3): (1.0951, 0.9318), (12, 2, 1e-2): (1.0083, 0.8566), (24, 4, 1e-2): (1.0207, 0.9490),
                    (24, 4, 1e-1): (0.9941, 0.9245)}}
HOOK = {"quad4": {(36, 5, 1e-3): 1.1113, (72, 10, 1e-3): 1.1949, (72, 10, 1e-2): 1.0141, (72, 10, 1e-1): 0.9880},
        "tri3": {(36, 5, 1e-3): 1.0884, (72, 10, 1e-3): 1.1597, (72, 10, 1e-2): 1.0138, (72, 10, 1e-1): 0.9899}}


@pytest.mark.slow
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_curved_problems_of_macneal_and_harder(kind):
    """The roof, the pinched cylinder and the pinched hemisphere on 8 x 8 and 16 x 16 cells (tri3: each cut in two), the
    deflections over the reference values: the figures of `CURVED`, to 2e-4. The roof and the hemisphere are within 3 %
    at 16 x 16 in quad4 (the criterion of the task), the cylinder at 7 % there and 1 % at 32 x 32 (the decision)."""
    for n, want in CURVED[kind].items():
        ratios = [roof(n, kind)[1](), cylinder(n, kind), hemisphere(n, kind)]
        print(f"{kind} {n} x {n}: roof {ratios[0]:.4f}, cylinder {ratios[1]:.4f}, hemisphere {ratios[2]:.4f}")
        np.testing.assert_allclose(ratios, want, atol=2e-4)
        assert n == 8 or kind == "tri3" or max(abs(ratios[0] - 1.0), abs(ratios[2] - 1.0)) <= 0.03


@pytest.mark.slow
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_twisted_beam_and_the_drilling(kind):
    """The twisted beam of MacNeal and Harder, its quad4 warped (2.4 % of their size at 12 x 2, 0.27 and 0.44 of the
    references without their rigid arms) and thick for its twist (t tau = 0.042, tau the twist per length): the penalty
    of the drilling lets the moments that turn from a facet to the next bend it too much, by about 0.18 (t tau)^2 /
    drilling: with 1e-3 (that of hytwin_solver), 28 and 20 % at 12 x 2, 32 and 26 % on fine meshes; with 1e-2, the
    default, 3 and 2 % there; with 0.1, 0.1 and 2.1 % at 24 x 4 in quad4: the figures of `TWISTED`, to 2e-4."""
    for (nx, ny, drilling), want in TWISTED[kind].items():
        ratios = twisted(nx, ny, kind, drilling=drilling)
        print(f"{kind} {nx} x {ny}, drilling {drilling}: {ratios[0]:.4f} {ratios[1]:.4f}")
        np.testing.assert_allclose(ratios, want, atol=2e-4)


@pytest.mark.slow
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_hook_of_raasch_and_the_drilling(kind):
    """The hook of Raasch, a cylinder without twist that its force bends and twists out of its plane: thick for its
    radius (t / R = 0.14), it has the same error as a surface that twists, and it grows as the mesh is refined: 11, 19
    and 24 % on 36 x 5, 72 x 10 and 144 x 20 quad4 with the penalty of hytwin_solver, 1e-3; 1.4 and 2.7 % on the two
    last ones with the default; -1.2 and 0.0 % with 0.1. The figures of `HOOK`, to 2e-4."""
    for (nx, ny, drilling), want in HOOK[kind].items():
        ratio = hook(nx, ny, kind, drilling=drilling)
        print(f"{kind} {nx} x {ny}, drilling {drilling}: {ratio:.4f}")
        np.testing.assert_allclose(ratio, want, atol=2e-4)


# ------------------------------------------------------------------------------------ 6: the loads
def saddle(kind="quad4", n=5):
    """A curved, warped surface of n x n cells, not symmetric."""
    return patch(n, n, lambda s, t: (s + 0.1 * t ** 2, t, 0.3 * s * t + 0.2 * s ** 2), kind)


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_resultants_of_the_pressure_and_of_the_gravity(kind):
    """On a warped surface: the resultant of a pressure p on the positive faces is -p int n dA (the vector area summed
    here from the triangles of each cell), the opposite on the side -2, to 1e-12: measured 1.5e-16; the resultant of
    a gravity is rho t A g, A the area of the cells projected on their mean planes (`Structure.cell_volume` over t), to
    1e-13: measured 1.6e-16, and no moment is loaded."""
    mesh = saddle(kind)
    cells = mesh.cells[kind]
    x = mesh.nodes[cells]
    area = 0.5 * sum(np.cross(x[:, k] - x[:, 0], x[:, k + 1] - x[:, 0]) for k in range(1, x.shape[1] - 1)).sum(axis=0)
    mesh = mesh.with_sets(facet_sets={"UNDER": np.stack([np.arange(mesh.n_cells), np.full(mesh.n_cells, -2)], axis=1)})
    for region, sign in (("SKIN", -1.0), ("UNDER", 1.0)):
        setup = shells(mesh, 1.0, 0.3, 0.1)
        setup.pressure("p", region, p=3.0)
        load = np.asarray(setup.build().load()).reshape(-1, 6)
        error = np.abs(load[:, :3].sum(axis=0) - sign * 3.0 * area).max() / np.abs(3.0 * area).max()
        print(f"{kind} {region}: {error:.2e}")
        assert error <= 1e-12 and not load[:, 3:].any()
    setup = shells(mesh, 1.0, 0.3, np.linspace(0.1, 0.2, mesh.n_cells), rho=7.0)
    setup.gravity("g", x=1.0, z=-9.81)
    structure = setup.build()
    load = np.asarray(structure.load()).reshape(-1, 6)
    weight = 7.0 * float(structure.cell_volume.sum())
    error = np.abs(load.sum(axis=0) - weight * np.array([1.0, 0, -9.81, 0, 0, 0])).max() / (9.81 * weight)
    print(f"{kind} gravity {error:.2e}")
    assert error <= 1e-13 and not load[:, 3:].any()


def test_the_masses_of_the_shells():
    """The consistent and the lumped mass of a warped surface of quad4 and tri3: the mass of each translation, r^T M r,
    is rho t A, the inertia of the rotations of the nodes rho t^3 / 12 int (1 - (1 - d) n n^T) dA, d the
    ``drilling``, of 1e-2 (the default) and 1e-4, the lumped one its diagonal (1e-13: measured 2.0e-15); the lumped
    mass of a plate normal to a global axis is the row sums of the consistent one, positive (1e-13: measured
    2.2e-16)."""
    for kind, d in (("quad4", shell.DRILLING), ("tri3", shell.DRILLING), ("quad4", 1e-4)):
        structure = shells(saddle(kind), 1.0, 0.3, 0.1, rho=7.0, drilling=d).build()
        M, lumped = dense(structure.mass()), np.asarray(structure.mass(lumped=True).diagonal())
        x = structure.mesh.nodes[structure.mesh.cells[kind]]
        S = 0.5 * sum(np.cross(x[:, k] - x[:, 0], x[:, k + 1] - x[:, 0]) for k in range(1, x.shape[1] - 1))
        A = np.linalg.norm(S, axis=1)                                          # S = A n, the vector area of a cell
        turning = np.eye(3) * A.sum() - (1.0 - d) * np.einsum("ei,ej,e->ij", S, S, 1.0 / A)
        want = scipy.linalg.block_diag(7.0 * 0.1 * A.sum() * np.eye(3), 7.0 * 1e-3 / 12 * turning)
        got = np.array([[M[a::6, b::6].sum() for b in range(6)] for a in range(6)])
        shares = np.array([lumped[c::6].sum() for c in range(6)])
        error = max(np.abs(got - want)[k].max() / want[k].max() for k in (np.s_[:3, :3], np.s_[3:, 3:]))
        error = max(error, np.abs(shares / np.diag(want) - 1.0).max())
        flat = shells(rectangle(3, 2, 1.0, 1.0, kind), 1.0, 0.3, 0.1, rho=7.0).build()
        rows = np.abs(dense(flat.mass()).sum(axis=1) / np.asarray(flat.mass(lumped=True).diagonal()) - 1.0).max()
        print(f"{kind}: total {error:.2e}, rows {rows:.2e}")
        assert error <= 1e-13 and rows <= 1e-13 and lumped.min() > 0.0


# ------------------------------------------------------------------------------------ 7: the stresses
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_layers_and_the_resultants_of_a_strip_under_moment_tension_and_shear(kind):
    """A strip (2 x 0.5, t = 0.1, nu = 0) clamped along x = 0. Under a line moment M about y at its end: sigma_xx =
    +-6 M / t^2 at the top and the bottom and 0 in the middle, M11 = M; under a tension sigma: N11 = sigma t and the
    three layers at sigma; under a transverse line force Q: the mean of Q1 over each column of cells is Q (each quad4
    has it; the tri3 of the loaded end 0.88 to 1.2 times it), the shear stress sigma_xz 3/2 Q1 / t in the middle and 0
    on the faces, all to 1e-10 of the largest: measured 1.2e-12. The nodes take the middle layer."""
    t, b = 0.1, 0.5
    mesh = rectangle(4, 2, 2.0, b, kind)
    edge = mesh.node_sets["s1"][np.argsort(mesh.nodes[mesh.node_sets["s1"], 1])]
    share = np.zeros(mesh.n_nodes)
    share[edge] = b * np.array([0.25, 0.5, 0.25])                      # the shares of the nodes of the edge
    results = {}
    for name, load in (("M", {"ry": 5.0 * share}), ("N", {"x": 3.0e2 * t * share}), ("Q", {"z": 2.0 * share})):
        setup = shells(mesh, 1e7, 0.0, t)
        setup.displacement("clamp", "s0", **CLAMP)
        setup.force("edge", "s1", **load)
        structure = setup.build()
        state = structure.stress_state(moved(structure))
        results[name] = np.asarray(state.point_stress[0]), np.asarray(state.resultants[0]), np.asarray(state.stress)
    sigma, forces, nodal = results["M"]
    top = 6 * 5.0 / t ** 2
    want = np.zeros((3, 3, 3))
    want[:, 0, 0] = [-top, 0.0, top]
    errors = [np.abs(sigma - want).max() / top, np.abs(forces - 5.0 * np.eye(8)[3]).max() / 5.0,
              np.abs(nodal).max() / top]
    sigma, forces, nodal = results["N"]
    want = np.zeros((3, 3))
    want[0, 0] = 3.0e2
    errors += [np.abs(sigma - want).max() / 3.0e2, np.abs(forces - 3.0e2 * t * np.eye(8)[0]).max() / (3.0e2 * t),
               np.abs(nodal - want).max() / 3.0e2]
    sigma, forces, _ = results["Q"]
    errors += [np.abs(forces[..., 6].reshape(4, -1).mean(axis=1) - 2.0).max() / 2.0,
               np.abs(sigma[:, :, 1, 0, 2] - 1.5 * forces[..., 6] / t).max() / (3.0 / t),
               np.abs(sigma[:, :, [0, 2], 0, 2]).max() / (3.0 / t)]
    print(f"{kind}: {np.array(errors)}")
    assert max(errors) <= 1e-10


# ------------------------------------------------------------------------------------ 8: with solids, beams, springs
def block_and_plate(**held):
    """A hex8 block (1 x 1 x 1 in 2 x 2 x 2 cells) clamped at x = 0 and a plate of 2 x 2 quad4 in the plane z = 1 from
    its edge (x = 1, z = 1) to x = 2, its nodes along the edge those of the block; ``held`` on the edge of the plate."""
    block = box(2, 2, 2, 1.0, 1.0, 1.0)
    edge = block.nodes_where(lambda x, y, z: np.isclose(x, 1.0) & np.isclose(z, 1.0))
    edge = edge[np.argsort(block.nodes[edge, 1])]
    n = block.n_nodes
    new = np.array([[x, y, 1.0] for x in (1.5, 2.0) for y in (0.0, 0.5, 1.0)])
    rows = np.concatenate([edge, n + np.arange(6)]).reshape(3, 3)
    quads = [[rows[i, j], rows[i + 1, j], rows[i + 1, j + 1], rows[i, j + 1]] for i in range(2) for j in range(2)]
    mesh = Mesh(np.vstack([block.nodes, new]), {**block.cells, "quad4": np.array(quads)},
                node_sets={**block.node_sets, "EDGE": edge, "TIP": rows[2]}, element_sets={"PLATE": np.arange(8, 12)})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("plate", cells="PLATE", formulation="shell", thickness=0.02)
    setup.displacement("wall", "x0", x=0.0, y=0.0, z=0.0)
    if held:
        setup.displacement("hold", "EDGE", **held)
    return setup


def test_a_plate_of_shells_on_a_solid_block():
    """Shells that share a row of nodes with a hex8 block. A tension of the plate passes whole: the reactions at the
    wall and the membrane force through the row of the nodes are the load (1e-10: measured 2.2e-16). The row is a
    hinge: the solid gives no stiffness to the rotation of the plate about it, so K of the plate loaded in bending is
    singular, with one eigenvalue below 1e-12 of the largest (measured 2.8e-18); with the rotation ry held on the row
    it is regular (measured 1.1e-7)."""
    setup = block_and_plate(ry=0.0)
    setup.force("pull", "TIP", x=1.0e6, total=True)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    reaction = np.asarray(result.reactions)[setup.mesh.node_sets["x0"], 0].sum()
    state = structure.stress_state(result.displacement)
    assert len(state.point_stress) == 2 and state.resultants[0] is None
    internal = np.asarray(structure._discrete_stiffness(structure._params(None, "test"))[0])
    u_e = np.asarray(result.displacement)[setup.mesh.cells["quad4"]].reshape(4, 24)
    f = np.zeros((structure.mesh.n_nodes, 6))
    np.add.at(f, setup.mesh.cells["quad4"], np.einsum("cij,cj->ci", internal, u_e).reshape(4, 4, 6))
    through = -f[setup.mesh.node_sets["EDGE"], 0].sum()
    errors = np.abs(np.array([-reaction, through]) / 1.0e6 - 1.0)
    lowest = []
    for held in ({}, dict(ry=0.0)):
        w = scipy.linalg.eigvalsh(dense(block_and_plate(**held).build().stiffness()))
        lowest.append(w[0] / w[-1])
    print(f"tension {errors}, lowest eigenvalues {lowest}")
    assert errors.max() <= 1e-10 and abs(lowest[0]) <= 1e-12 and lowest[1] >= 1e-9


def test_a_stiffened_plate_and_a_mass_on_it():
    """A plate in z = 0 (a mesh planar until its shells) with beams along its middle line and a point mass at its
    centre: the beams and the mass share its nodes; K and M are linear in the section of the beams and the mass, and
    without them those of the plate alone: K(A) = K_plate + (K(2 A) - K(A)), to 1e-14 of the largest entry: measured
    1.0e-16. The mesh of quad4 and beam2 in z = 0 is a 3D model from the start."""
    plate = rectangle(4, 4, 1.0, 1.0)
    line = plate.nodes_where(lambda x, y, z: np.isclose(y, 0.5))
    centre = plate.nodes_where(lambda x, y, z: np.isclose(y, 0.5) & np.isclose(x, 0.5))
    mesh = plate.with_cells("beam2", np.stack([line[:-1], line[1:]], axis=1), element_set="RIB")
    mesh = mesh.with_cells("mass", centre[:, None], element_set="LUMP")

    def declare(mesh, area=None, mass=None):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        if area is not None:
            setup.elements("rib", "RIB", formulation="beam", area=area, inertia_y=area * 1e-4, inertia_z=area * 1e-4,
                           torsion=area * 1e-4, orientation=(0.0, 0.0, 1.0))
            setup.elements("lump", "LUMP", formulation="point_mass", mass=mass)
        setup.elements("skin", "SKIN", formulation="shell", thickness=0.01)
        setup.displacement("clamp", "s0", **CLAMP)
        structure = setup.build()
        return structure, dense(structure.stiffness()), dense(structure.mass())
    structure, *one = declare(mesh, 1e-3, 5.0)
    _, *two = declare(mesh, 2e-3, 10.0)
    _, *bare = declare(plate)
    errors = [np.abs(a - (p + b - a)).max() / np.abs(a).max() for a, b, p in zip(one, two, bare)]
    ribs = [np.abs(b - a).max() / np.abs(a).max() for a, b in zip(one, two)]
    print(f"K {errors[0]:.2e}, M {errors[1]:.2e}, the parts of the beams and the mass {ribs}")
    assert max(errors) <= 1e-14 and min(ribs) > 1e-3
    assert [b.formulation for b in structure.topology.discrete] == ["shell", "beam", "point_mass"]


# ------------------------------------------------------------------------------------ 9: the dimension, the refusals
def test_the_dimension_of_a_mesh_of_surfaces():
    """Quad4 in z = 0 are a planar model until a declaration of shells, which makes it 3D (six components, the forces
    along z); a copy taken before stays planar; after a displacement the change is refused, with what to do, and so is
    the way back; quad4 out of z = 0 are a 3D model at once, whose planar formulations are refused with the line to
    write."""
    flat = rectangle(2, 2, 1.0, 1.0)
    setup = Setup(flat)
    setup.material("m", E=1.0, nu=0.3)
    with raises(ValueError, "z= in a planar model, whose components are x and y (in axisymmetry, x is the radius and y "
                            "the axis); the shells of a mesh in z = 0 make it 3D: declare them first"):
        setup.displacement("clamp", "s0", z=0.0)
    planar = setup.copy()
    setup.elements("skin", formulation="shell", thickness=0.1)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.force("tip", "s1", z=1.0)
    assert setup.build().dofmap.dofs_per_node == 6
    setup.elements("skin", formulation="shell", thickness=0.2)                       # declared again: still 3D
    with raises(ValueError, "elements 'skin': the shells it replaces made the model 3D (its cells lie in z = 0), and "
                            "the declarations ['clamp', 'tip']"):
        setup.elements("skin", formulation="plane_stress")
    with raises(ValueError, "the quad4 cells of a 3D model are shells (the elements ['skin'] are shells)"):
        setup.elements("other", cells=[0], formulation="plane_strain")
    planar.displacement("clamp", "s0", x=0.0, y=0.0)
    with raises(ValueError, "and the declarations ['clamp'] are those of a planar model: declare the shells before the "
                            "other declarations"):
        planar.elements("skin", formulation="shell", thickness=0.1)
    planar.elements("body", formulation="plane_stress", thickness=0.1)
    assert planar.build().dofmap.dofs_per_node == 2
    with raises(ValueError, "the elements ['body'] are planar"):
        planar.elements("skin", formulation="shell", thickness=0.1)
    curved = Setup(saddle())
    with raises(ValueError, "are not in z = 0: their nodes have |z| up to 0.5): declare them by themselves, "
                            "setup.elements(name, cells=..., formulation='shell', thickness=...), got "
                            "formulation='plane_strain'"):
        curved.elements("body", formulation="plane_strain")
    with raises(ValueError, "Setup: 25 quad4 cells of a 3D model (its planar cells are not in z = 0"):
        curved.build()


def test_a_spring_out_of_the_plane_is_never_read_in_a_planar_model():
    """Quad4 in z = 0 with a spring: to a node at z = 1 the model is 3D and its planar formulations are refused (its
    stiffness would lose the third direction); in the plane, a spring with ``z=`` or ``rx=``, taken while the quad4 were
    shells, refuses the planar model that would replace them, and so does one that takes their name; a spring of the
    plane follows the model both ways."""
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0.0, 1.0, 0], [2.0, 0, 0], [1.0, 0, 1.0]])
    sets = {"PLATE": [0], "SPRING": [1]}
    away = "its planar cells are in z = 0, but not the nodes of its ['spring'] cells, with |z| up to 1"
    for anchor, why in ((5, away), (4, None)):
        setup = Setup(Mesh(nodes, {"quad4": [[0, 1, 2, 3]], "spring": [[1, anchor]]}, element_sets=sets))
        setup.material("m", E=1.0, nu=0.3, rho=1.0)
        if why is not None:
            with raises(ValueError, f"the quad4 cells of a 3D model are shells ({why})"):
                setup.elements("plate", "PLATE", formulation="plane_strain")
            continue
        for given in (dict(z=1e6), dict(rx=1.0), dict(x=1.0, y=1.0, z=1.0, rx=1.0, ry=1.0, rz=1.0)):
            mixed = setup.copy()
            mixed.elements("plate", "PLATE", formulation="shell", thickness=0.1)
            mixed.elements("link", "SPRING", formulation="spring", **given)
            with raises(ValueError, "elements 'plate': the shells it replaces made the model 3D (its cells lie in z = "
                                    "0), and the declarations ['link'] are those of a 3D model"):
                mixed.elements("plate", "PLATE", formulation="plane_strain")
        named = setup.copy()
        named.elements("plate", "PLATE", formulation="shell", thickness=0.1)
        with raises(ValueError, "and the declarations ['plate'] are those of a 3D model"):
            named.elements("plate", "SPRING", formulation="spring", z=1.0)
        setup.elements("link", "SPRING", formulation="spring", axial=5.0, y=2.0)
        sizes = []
        for formulation in ("plane_strain", "shell", "plane_strain"):
            setup.elements("plate", "PLATE", formulation=formulation, thickness=0.1)
            pulled = setup.copy()
            pulled.displacement("held", [0, 1, 2, 3], **(CLAMP if formulation == "shell" else dict(x=0.0, y=0.0)))
            if formulation == "shell":
                pulled.displacement("plane", [4], z=0.0)
            pulled.force("pull", [4], x=5.0, y=2.0)
            structure = pulled.build()
            sizes.append(structure.dofmap.dofs_per_node)
            np.testing.assert_allclose(moved(structure)[4, :2], 1.0, atol=1e-14)
        assert sizes == [2, 6, 2]


def test_the_refusals_have_their_messages():
    """Each refusal says what to do: shells of a mesh of solids without declaration, a thickness missing, negative, of
    the wrong size, a drilling negative or zero, another keyword, a reduced integration, solid cells,
    an orthotropic material, a crossed quad4, an edge of shells under a pressure, the faces -1 of a
    planar model, a contact, a damping by region, central differences; a thickness negative in the values."""
    setup = block_and_plate()
    solid = Setup(setup.mesh)
    solid.material("steel", **STEEL)
    with raises(ValueError, "Setup: 4 quad4 cells of a 3D model (the mesh has the solid cells ['hex8']) are in no "
                            "elements declaration, e.g. [8, 9, 10, 11]: they are shells, setup.elements(name, "
                            "cells=..., formulation='shell', thickness=...)"):
        solid.build()
    with raises(ValueError, "the quad4 cells of a 3D model are shells"):
        solid.elements("all", formulation="solid")
    with raises(ValueError, "formulation='shell' takes the surface cells ['quad4', 'tri3', 'quad8', 'tri6'], not "
                            "['hex8']: give cells="):
        solid.elements("all", formulation="shell", thickness=1.0)
    plate = Setup(rectangle(2, 2, 1.0, 1.0))
    plate.material("m", E=1.0, nu=0.3, rho=1.0)
    with raises(TypeError, "the formulation 'shell' needs thickness="):
        plate.elements("skin", formulation="shell")
    with raises(ValueError, "thickness= is positive, got -1"):
        plate.elements("skin", formulation="shell", thickness=-1.0)
    with raises(ValueError, "thickness= is a number or one value per cell [4], got shape [3]"):
        plate.elements("skin", formulation="shell", thickness=[1.0, 1.0, 1.0])
    for d in (-1.0, 0.0, [1.0, 1.0, 0.0, 1.0]):
        with raises(ValueError, f"drilling= is positive, got {np.min(d):g}: without this penalty nothing holds the "
                                "rotation of a node about the normal of a flat shell (K is singular); None takes 0.01"):
            plate.elements("skin", formulation="shell", thickness=1.0, drilling=d)
    with raises(TypeError, "the formulation 'shell' takes ['thickness', 'drilling'], not ['thicknes']; close names"):
        plate.elements("skin", formulation="shell", thicknes=1.0)
    with raises(ValueError, "a shell has its own rules, free of locking"):
        plate.elements("skin", formulation="shell", thickness=1.0, integration="reduced")
    with raises(ValueError, "holds the sides -1 or -2 of planar cells, the faces of shells, and the model is planar"):
        plate.pressure("p", np.array([[0, -1]]), p=1.0)
    plate.elements("skin", formulation="shell", thickness=1.0)
    with raises(ValueError, "facets= holds 1 edges of shells, e.g. (cell, side) [0, 1]: the facets of a shell are its "
                            "faces, the sides -1 (the side of its normal) and -2"):
        plate.pressure("p", np.array([[0, 1]]), p=1.0)
    structure = plate.build()
    with raises(ValueError, "'skin.thickness'"):
        structure.stiffness({"skin.thickness": -0.1})
    with raises(ValueError, "'skin.drilling'"):
        structure.stiffness({"skin.drilling": 0.0})
    with raises(ValueError, "central differences do not take the shells (the elements ['skin'])"):
        dj.analysis.transient_analysis(structure, None, {"time": np.linspace(0.0, 1e-3, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    damped = plate.copy()
    damped.material("d", E=1.0, nu=0.3, rho=1.0, damping_mass=1.0)
    damped.assign("d", [0])
    damped.assign("m", [1, 2, 3])
    with raises(ValueError, "material 'd': the damping of a material on trusses, beams or shells is not computed"):
        damped.build()
    touching = plate.copy()
    touching.rigid("floor", point=(0.0, 0.0, -1.0), normal=(0.0, 0.0, 1.0))
    touching.contact("touch", slave="SKIN", master="floor")
    with raises(ValueError, "a model with rotations has no contact yet"):
        touching.build()
    ortho = Setup(plate.mesh)
    ortho.material("o", law="orthotropic_elastic", Ex=1e9, Ey=1e9, Ez=1e9, nu_xy=0.3, nu_yz=0.3, nu_xz=0.3, G_xy=4e8,
                   G_yz=4e8, G_xz=4e8)
    ortho.elements("skin", formulation="shell", thickness=1.0)
    with raises(ValueError, "shells take an isotropic elastic material (E, nu, rho; law=None), and their cells have "
                            "the materials ['o'] of the laws ['orthotropic_elastic'] (an orthotropic shell, in the "
                            "axes of its surface, is not in dyna_jax: the composite shells are the task T04.4)"):
        ortho.build()
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0.0, 1.0, 0]])
    for crossed in ([[0, 2, 1, 3]], [[0, 1, 1, 3]]):
        with raises(ValueError, "elements 'skin': 1 quad4 shells are not convex or have no area"):
            shells(Mesh(nodes, {"quad4": crossed}), 1.0, 0.3, 0.1).build()
    with raises(ValueError, "1 tri3 shells are not convex or have no area"):
        shells(Mesh(nodes * [1.0, 0.0, 0.0], {"tri3": [[0, 1, 2]]}), 1.0, 0.3, 0.1).build()


def test_a_warped_shell_is_said_at_warning_level(caplog):
    """A quad4 whose nodes are out of its mean plane by more than 5 % of its size is said at WARNING level, with what to
    do; a tri3, and a quad4 under that, are not."""
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0.0, 1.0, 0]])
    with caplog.at_level(logging.WARNING, "dyna_jax"):
        shells(Mesh(nodes + np.array([[0, 0, 0.1], [0, 0, 0], [0, 0, 0.1], [0, 0, 0]]), {"quad4": [[0, 1, 2, 3]]}),
               1.0, 0.3, 0.1).build()
        assert not caplog.records
        warped = nodes + np.array([[0, 0, 0.3], [0, 0, 0], [0, 0, 0.3], [0, 0, 0]])
        shells(Mesh(warped, {"tri3": [[0, 1, 2]]}), 1.0, 0.3, 0.1).build()
        assert not caplog.records
        shells(Mesh(warped, {"quad4": [[0, 1, 2, 3]]}), 1.0, 0.3, 0.1).build()
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "1 quad4 shells are warped, their nodes up to 0.15 of their size" in caplog.text


def test_the_shells_of_opposite_sides_are_said_once(caplog):
    """Two shells that run along their edge in the same direction have opposite normals, and a pressure on both pushes
    them apart: said once at WARNING level, for all the declarations, with the number of such edges and two cells (a
    quad4 and a tri3 of two declarations here); nothing for a surface of one side, at a junction of three shells, where
    no choice of the normals agrees, nor for two shells on the same nodes. The check sorts the edges: 0.2 s for 10^6
    quad4, 1.2 s when one in three is turned (CPU)."""
    nodes = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0.0, 1.0, 0], [2.0, 0, 0], [2.0, 1.0, 0], [1.0, 0, 1.0],
                      [1.0, 1.0, 1.0]])

    def build(cells):
        setup = Setup(Mesh(nodes, cells))
        setup.material("m", E=1.0, nu=0.3, rho=1.0)
        quads = len(cells["quad4"])
        setup.elements("quads", np.arange(quads), formulation="shell", thickness=0.1)
        if "tri3" in cells:
            setup.elements("tris", np.arange(quads, quads + len(cells["tri3"])), formulation="shell", thickness=0.1)
        caplog.clear()
        with caplog.at_level(logging.WARNING, "dyna_jax"):
            setup.build()
        return [r.getMessage() for r in caplog.records]
    left, right, up = [0, 1, 2, 3], [1, 4, 5, 2], [1, 6, 7, 2]
    assert build({"quad4": [left, right]}) == [] and build({"quad4": [left, right], "tri3": [[4, 1, 6]]}) == []
    assert build({"quad4": [left, left]}) == []
    assert build({"quad4": [left, right, up]}) == [] and build({"quad4": [left, right[::-1], up]}) == []
    for cells in ({"quad4": [left, right[::-1]]}, {"quad4": [left], "tri3": [[1, 2, 5]]}):
        said, = build(cells)
        assert said.startswith("shells: 1 edges are shared by two shells whose normals") and "e.g. cells [0, 1]" in said


def test_the_build_of_shells_beams_and_springs_at_info_level(caplog):
    """The summary of the build counts the discrete cells by type (it read their coordinates instead, and raised, as
    soon as the logger was at INFO level: beams and springs too); its blocks and dofs at DEBUG (task MD7)."""
    line = np.c_[np.linspace(0.0, 1.0, 3), np.zeros((3, 2))]
    beams = Setup(Mesh(line, {"beam2": [[0, 1], [1, 2]]}))
    beams.elements("b", formulation="beam", area=1.0, inertia_y=1.0, inertia_z=1.0, torsion=1.0,
                   orientation=(0.0, 0.0, 1.0))
    springs = Setup(Mesh(line, {"spring": [[0, 1]], "bar2": [[1, 2]]}))
    springs.elements("s", [0], formulation="spring", x=1.0, y=1.0, z=1.0)
    springs.elements("t", [1], formulation="truss", area=1.0)
    plate = shells(rectangle(2, 2, 1.0, 1.0), 1.0, 0.3, 0.1)
    for setup, text, detail in ((beams, "2 beam2);", "1 block; 18 dofs"),
                                (springs, "1 spring, 1 bar2);", "2 blocks; 9 dofs"),
                                (plate, "4 quad4);", "1 block; 54 dofs"),
                                (block_and_plate(), "8 hex8, 4 quad4);", "2 blocks;")):
        if setup is beams or setup is springs:
            setup.material("m", E=1.0, nu=0.3, rho=1.0)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, "dyna_jax"):
            setup.build()
        assert text in caplog.text and f"structure: {detail}" in caplog.text


def test_the_regions_of_a_pressure_on_solids_and_shells():
    """The facets that a region gives in a 3D model: a part of shells, their positive faces (side -1); a node set, the
    faces of the solids and the shells whose nodes it holds; a skin of shells laid on a face of a solid is not loaded
    twice by a region that holds both, one set or a list (the face of the solid alone), but is by itself, and when a
    facet set names it; the resultants along z of a unit pressure (1e-12: measured 2e-16); the planar model of the same
    surface keeps its edges."""
    block = box(1, 1, 1, 1.0, 1.0, 1.0)
    top = block.nodes_where(lambda x, y, z: np.isclose(z, 1.0))
    a, b, c, d = (int(np.flatnonzero(np.all(block.nodes == p, axis=1))[0]) for p in
                  ([0.0, 0, 1], [1.0, 0, 1], [1.0, 1, 1], [0.0, 1, 1]))
    nodes = np.vstack([block.nodes, [[2.0, 0, 1], [2.0, 1, 1]]])
    n = block.n_nodes
    mesh = Mesh(nodes, {**block.cells, "quad4": [[a, b, c, d], [b, n, n + 1, c]]},
                node_sets={"TOP": np.append(top, [n, n + 1])}, facet_sets={"OVER": [[1, -1], [2, -1]]},
                element_sets={"SKIN": [1, 2], "ALL": [0, 1, 2], "BLOCK": [0]})
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("skin", "SKIN", formulation="shell", thickness=0.1)
    found = {}
    for region, expected in (("SKIN", -2.0), ("TOP", -2.0), ("ALL", -1.0),         # ALL: the closed skin, the flap
                             (["BLOCK", "SKIN"], -1.0), (["BLOCK", "TOP"], -1.0), (["BLOCK", "OVER"], -2.0)):
        setup.pressure("p", region, p=1.0)
        found[str(region)] = setup._declarations["p"].found["facets"]
        structure = setup.build()
        total = np.asarray(structure.dofmap.expand(structure.load()))[:, 2].sum()
        assert total == pytest.approx(expected, abs=1e-12)
    np.testing.assert_array_equal(found["SKIN"], [[1, -1], [2, -1]])
    assert found["TOP"].shape == (2, 2) and found["TOP"][0, 0] == 0 and found["TOP"][1].tolist() == [2, -1]
    assert found["ALL"].shape == (7, 2) and (found["ALL"][:6, 0] == 0).all()
    np.testing.assert_array_equal(found["['BLOCK', 'SKIN']"], found["ALL"])
    np.testing.assert_array_equal(found["['BLOCK', 'TOP']"], found["ALL"])
    assert found["['BLOCK', 'OVER']"].shape == (8, 2)                              # the facet set says so
    planar = Setup(rectangle(2, 1, 1.0, 1.0))
    planar.pressure("p", "SKIN", p=1.0)
    assert (planar._declarations["p"].found["facets"][:, 1] >= 0).all()


def test_the_round_trip_of_the_setup():
    """``to_mapping`` and ``from_mapping`` of shells with a pressure on a facet set of sides -2: the same K and load,
    bit for bit, and a named value ``skin.drilling``."""
    mesh = saddle().with_sets(facet_sets={"UNDER": [[0, -2], [3, -2]]})
    setup = shells(mesh, 1e9, 0.3, np.linspace(0.1, 0.2, 25), drilling=1e-2)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.pressure("p", "UNDER", p=2.0)
    mapping = setup.to_mapping()
    body = next(d for d in mapping["declarations"] if d["name"] == "skin")
    assert body["formulation"] == "shell" and body["values"]["drilling"] == 1e-2
    first, back = setup.build(), Setup.from_mapping(mapping, mesh).build()
    assert float(first.values["skin.drilling"]) == 1e-2
    np.testing.assert_array_equal(back.stiffness().values, first.stiffness().values)
    np.testing.assert_array_equal(back.load(), first.load())


# ------------------------------------------------------------------------------------ 10: the decks
INP = """*HEADING
a block with a flange
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
9, 2.0, 0.0, 1.0
10, 2.0, 1.0, 1.0
11, 3.0, 0.5, 1.0
*ELEMENT, TYPE=C3D8, ELSET=BLOCK
1, 1, 2, 3, 4, 5, 6, 7, 8
*ELEMENT, TYPE=S4R, ELSET=FLANGE
2, 6, 9, 10, 7
*ELEMENT, TYPE=S3, ELSET=FLANGE
3, 9, 11, 10
*SURFACE, NAME=OVER, TYPE=ELEMENT
FLANGE, SPOS
*SURFACE, NAME=UNDER, TYPE=ELEMENT
FLANGE, SNEG
*NSET, NSET=BASE
1, 2, 3, 4
*NSET, NSET=LINE
6, 7
"""


def test_a_deck_of_solids_and_shells(tmp_path):
    """A short input file (C3D8, S4R, S3, the surfaces SPOS and SNEG of the shells) read, declared by its sets and
    solved: the surfaces are regions of a pressure, sides -1 and -2, whose loads are -p A e_z and +p A e_z (A = 1.5, to
    1e-13: measured exact); the reactions balance them (1e-10: measured 1.4e-14)."""
    path = tmp_path / "flange.inp"
    path.write_text(INP)
    mesh = Mesh.from_deck(dj.exchange.read_deck(path, units="m"))
    np.testing.assert_array_equal(mesh.facet_sets["OVER"], [[1, -1], [2, -1]])
    np.testing.assert_array_equal(mesh.facet_sets["UNDER"], [[1, -2], [2, -2]])
    for region, sign in (("OVER", -1.0), ("UNDER", 1.0)):
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        setup.elements("flange", cells="FLANGE", formulation="shell", thickness=0.1)
        setup.displacement("base", "BASE", x=0.0, y=0.0, z=0.0)
        setup.displacement("hold", "LINE", rx=0.0, ry=0.0, rz=0.0)
        setup.pressure("p", region, p=100.0)
        structure = setup.build()
        total = np.asarray(structure.dofmap.expand(structure.load()))[:, 2].sum()
        result = dj.analysis.static_analysis(structure)
        reaction = np.asarray(result.reactions)[:, 2].sum()
        print(f"{region}: load {abs(total / (sign * 150.0) - 1):.1e}, reactions {abs(reaction / total + 1):.1e}")
        assert abs(total / (sign * 150.0) - 1) <= 1e-13 and abs(reaction / total + 1) <= 1e-10


# ------------------------------------------------------------------------------------ 11: batches and derivatives
def slope(f, x, h):
    """The derivative of ``f`` at ``x`` by centred differences of order 4."""
    d = lambda k: float(f(x + k * h)) - float(f(x - k * h))
    return (8.0 * d(1) - d(2)) / (12.0 * h)


def bent(thickness=0.004):
    """A clamped strip under a transverse tip force and its tip deflection as a function of the values."""
    mesh = rectangle(4, 2, 1.0, 0.4)
    setup = shells(mesh, 2e9, 0.3, thickness)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.force("tip", "s1", z=1.0, total=True)
    structure = setup.build()
    tip = mesh.node_sets["s1"]
    return structure, lambda values, s=structure: \
        dj.analysis.static_analysis(s, values).displacement[tip, 2].mean()


def test_the_batches_and_the_derivatives():
    """The tip deflection w of a strip. ``jax.vmap`` over the thickness (L / t = 10 to 25) equals the loop, and
    ``jax.jit`` the call (1e-12: measured 4.9e-14 and 2.2e-13). Of a thin one (L / t = 250, whose K is worse
    conditioned: its round-off 1e-10): ``jax.grad`` in t is -3 w / t but the transverse shear (1e-4: measured 3.3e-5)
    and equals centred differences (1e-6: measured 1.4e-8); in E, -w / E (1e-9: measured 5.3e-11); the derivative in the
    coordinates along a random change of shape out of the plane, centred differences (1e-6: measured 2.7e-8); the second
    derivative in t, 12 w / t^2 (1e-4: measured 4.2e-5). ``jax.eval_shape`` and ``repr`` pass, the gradient in every
    value is finite."""
    structure, w = bent(0.1)
    thicknesses = jnp.array([0.04, 0.06, 0.1])
    batch = jax.vmap(lambda t: w({"skin.thickness": t}))(thicknesses)
    loop = np.array([w({"skin.thickness": t}) for t in thicknesses])
    errors = {"vmap": np.abs(np.asarray(batch) / loop - 1.0).max(),
              "jit": abs(float(jax.jit(lambda t: w({"skin.thickness": t}))(0.06)) / loop[1] - 1.0)}
    structure, w = bent()
    t = 0.004
    w0 = float(w(None))
    of_t = lambda t: w({"skin.thickness": t})
    got = float(jax.grad(of_t)(t))
    errors["dt"] = abs(got / (-3.0 * w0 / t) - 1.0)
    errors["dt fd"] = abs(got / slope(of_t, t, 2e-3 * t) - 1.0)
    errors["dE"] = abs(float(jax.grad(lambda E: w({"m.E": E}))(2e9)) / (-w0 / 2e9) - 1.0)
    errors["dtt"] = abs(float(jax.grad(jax.grad(of_t))(t)) / (12.0 * w0 / t ** 2) - 1.0)
    nodes = jnp.asarray(structure.mesh.nodes)
    d = jnp.asarray(np.random.default_rng(4).normal(size=nodes.shape)) * 0.01
    of_s = lambda s: w(None, structure.with_nodes(nodes + d * 0.1 + s * d))
    errors["shape"] = abs(float(jax.grad(of_s)(0.0)) / slope(of_s, 0.0, 1e-3) - 1.0)
    print({k: f"{v:.2e}" for k, v in errors.items()})
    tolerance = {"vmap": 1e-12, "jit": 1e-12, "dt": 1e-4, "dt fd": 1e-6, "dE": 1e-9, "dtt": 1e-4, "shape": 1e-6}
    assert all(errors[k] <= tolerance[k] for k in errors)
    assert jax.eval_shape(of_t, 0.004).shape == () and "quad4" in repr(structure)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(jax.grad(w)(structure.values)))


def test_the_resultants_are_differentiable_and_compiled():
    """``jax.grad`` of a smoothed von Mises of the top layer in the thickness equals centred differences (1e-6: measured
    1.8e-8), through the statics and the stresses, under ``jax.jit``."""
    structure, _ = bent()

    @jax.jit
    def top(t):
        values = {"skin.thickness": t}
        u = dj.analysis.static_analysis(structure, values).displacement
        state = structure.stress_state(u, values)
        return jnp.sum(materials.von_mises(state.point_stress[0][:, :, 2]) ** 2) + jnp.sum(state.resultants[0] ** 2)
    error = abs(float(jax.grad(top)(0.004)) / slope(top, 0.004, 8e-6) - 1.0)
    print(f"{error:.2e}")
    assert error <= 1e-6


# ------------------------------------------------------------------------------------ 12: the transient
def test_a_plate_in_free_vibration_by_generalized_alpha():
    """A curved panel (4 x 4 quad4, clamped on one edge) released from the sum of its first two modes: by
    generalized-alpha, consistent mass, its displacements and rotations follow the modal solution of the same matrices
    over two periods of its first mode, to 5e-3 of the largest: measured 7.7e-4 (the error of the scheme in time);
    the cell matrices of the shells give the internal forces of their energy to 1e-12: measured 1.9e-16; the damping
    of the structure gives C = alpha M + beta K (1e-14: measured 2.1e-16)."""
    mesh = patch(4, 4, lambda s, t: (s, t, 0.2 * t * (1 - t)))
    setup = shells(mesh, 70e9, 0.3, 0.01, rho=2700.0)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.damping(mass=0.0, stiffness=0.0)
    structure = setup.build()
    K, M = dense(structure.stiffness()), dense(structure.mass())
    lam, phi = scipy.linalg.eigh(K, M, subset_by_index=[0, 1])
    omega = np.sqrt(lam)
    shape = phi / np.abs(phi).max(axis=0) * 1e-3
    expand = lambda q: np.asarray(structure.dofmap.expand(jnp.asarray(q)))
    u0 = expand(shape.sum(axis=1))
    t = np.linspace(0.0, 4 * np.pi / omega[0], 201)
    run = dj.analysis.transient_analysis(structure, None, {"time": t}, {"displacement": u0, "velocity": 0 * u0},
                                         settings=dj.analysis.transient_settings(scheme="generalized-alpha",
                                                                                 substeps=4, mass="consistent"))
    exact = np.stack([expand(shape @ np.cos(omega * s)) for s in t])
    error = np.abs(np.asarray(run.displacement) - exact).max() / np.abs(exact).max()
    params = structure._params(None, "test")
    u = jnp.asarray(np.random.default_rng(1).normal(size=u0.shape))
    by_energy = np.asarray(structure._internal_force(params, u))
    by_cells = np.asarray(structure._internal_force(params, u, structure._cell_matrices(params)))
    cells = np.abs(by_cells - by_energy).max() / np.abs(by_energy).max()
    values = {"damping.mass": 3.0, "damping.stiffness": 2e-4}
    damping = []
    for lumped in (False, True):
        C = dense(structure.damping(values, lumped=lumped))
        want = 3.0 * dense(structure.mass(lumped=lumped)) + 2e-4 * K
        damping.append(np.abs(C - want).max() / np.abs(want).max())
    print(f"transient {error:.2e}, cell matrices {cells:.2e}, damping {damping}")
    assert error <= 5e-3 and cells <= 1e-12 and max(damping) <= 1e-14


# ------------------------------------------------------------------------------------ 13: the GPU
@pytest.mark.gpu
def test_the_shells_on_the_gpu_are_those_of_the_cpu():
    """On the GPU against the CPU: K and M of the roof of Scordelis-Lo (8 x 8 quad4) to 1e-12 (measured 3.5e-16 of the
    largest entry), its 10 first eigenvalues to 1e-10 (measured 2.8e-12 to 6.8e-12); the static deflection of a thick
    clamped plate (a / t = 10, 8 x 8), by the factorization on the CPU and the conjugate gradient of Jacobi on the GPU,
    to 1e-8 (measured 2.2e-15), and the layers and resultants of one displacement to 1e-12 (measured 1.8e-15)."""
    structure, _ = roof(8)
    setup = square_plate(8, "quad4", t=0.1)
    setup.pressure("q", "SKIN", p=1e5)
    plate = setup.build()
    u = dj.analysis.static_analysis(plate).displacement

    def results(u):
        state = plate.stress_state(u)
        return state.point_stress[0], state.resultants[0]
    worst = []
    for fn, args, rtol in ((lambda: (structure.stiffness().values, structure.mass().values), (), 1e-12),
                           (lambda: (dj.analysis.modal_analysis(structure.stiffness(), structure.mass(),
                                                                10).eigenvalues,), (), 1e-10),
                           (lambda: (dj.analysis.static_analysis(plate).displacement,), (), 1e-8),
                           (results, (u,), 1e-12)):
        scale = max(float(np.abs(np.asarray(x)).max()) for x in jax.tree.leaves(fn(*args)))
        runs = gpu_equals_cpu(fn, *args, rtol=rtol, atol=rtol * scale)
        worst.append(max(float(np.abs(np.asarray(g) - np.asarray(c)).max() / np.abs(np.asarray(c)).max())
                         for g, c in zip(runs["gpu"].result, runs["cpu"].result)))
    print("GPU against CPU: matrices {:.2e}, eigenvalues {:.2e}, static {:.2e}, stresses {:.2e}".format(*worst))


# ------------------------------------------------------------------------------------ 14: the viewer
def flange_scene():
    """The scene of the static result of a plate of shells on a solid block, a pressure on it, and that result."""
    setup = block_and_plate(ry=0.0)
    setup.pressure("push", "PLATE", p=1.0e3)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    return dj.view.scene(structure, result), result


def test_the_scene_of_shells_and_solids():
    """The scene keeps the solids and the shells as they are (hex8 and quad4), the displacements and the rotations of
    the nodes, exact, the rotations of the nodes of the solids alone zero."""
    scene, result = flange_scene()
    assert {t: c.shape for t, c in scene.cells.items()} == {"hex8": (8, 8), "quad4": (4, 4)}
    u = np.asarray(result.displacement)
    np.testing.assert_array_equal(scene.fields["rotation"].values[0], u[:, 3:])
    assert not u[0, 3:].any() and np.abs(u[-1, 4]) > 0.0


@pytest.mark.render
def test_shells_and_solids_are_drawn():
    """The block and its plate drawn off screen (pyvista): its mesh actor holds the 8 solids and the 4 shells."""
    from test_render import drawn

    plotter, actors, _ = drawn(flange_scene()[0])
    try:
        cells = [a.mapper.dataset.n_cells for a in plotter.actors.values()
                 if getattr(getattr(a, "mapper", None), "dataset", None) is not None]
        assert 12 in cells
    finally:
        plotter.close()
