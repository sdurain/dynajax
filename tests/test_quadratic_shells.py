"""Curved quadratic shells (task T04.5, decision ``docs/decisions/2026-12-13-quadratic-shells.md``):
``Setup.elements(..., formulation="shell")`` on the ``quad8`` and ``tri6`` cells of a 3D model, `elements.shell`: their
kernel and their independence of the numbering, the patch tests, the plates and the curved problems, the resultants, the
modes, with the solids, the beams, the connections and the linear shells, the refusals, the derivatives.

The references are independent of the library: the patch tests of MacNeal and Harder (1985) and the values of their
curved problems; the plates in closed form (Navier; Marcus for the shear of a thick supported one); the curved beam of
Winkler (its resultants those of the statics); the modes of a curved panel in ``hex20`` solids of four cells through
the thickness; two bonded skins, one strip of ``hex20``; the vector area of a surface, that of its boundary; finite
differences. The linear shells (T04.4) are the comparison at the same number of dofs."""
import logging
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from devices import gpu_equals_cpu
from dyna_jax.elements import materials, shell
from dyna_jax.model import Mesh, Setup
from helpers import STEEL
from test_shells import (CLAMP, CURVED, block_and_plate, cylinder, dense, end_load, hemisphere, hook, macneal_patch,
                         mindlin, moved, patch, raises, rectangle, rigid_motions, roof, saddle, shells, slope,
                         square_plate, twisted)

KINDS = ("quad8", "tri6")
#: The numberings of a cell that keep its edges: the circular one, and the reverse, which turns the normal.
TURNED = {"quad8": ([1, 2, 3, 0, 5, 6, 7, 4], [0, 3, 2, 1, 7, 6, 5, 4]),
          "tri6": ([1, 2, 0, 4, 5, 3], [0, 2, 1, 5, 4, 3])}


def cells_of(kind):
    """Cells [n, 3] of one type: flat, its nodes moved in its plane, curved, its nodes moved at random."""
    x = np.hstack([shell.REFERENCES[kind].nodes, np.zeros((len(shell.REFERENCES[kind].nodes), 1))])
    noise = 0.05 * np.random.default_rng(0).normal(size=(2, *x.shape))
    bump = 0.3 * x[:, 0] ** 2 - 0.2 * x[:, 1] ** 2 + 0.2 * x[:, 0] * x[:, 1]
    return {"flat": x, "distorted": x + noise[0] * [1.0, 1.0, 0.0], "curved": x + bump[:, None] * [0.0, 0.0, 1.0],
            "random": x + noise[1]}


def distorted(n, amount, seed=3):
    """The map of (s, t) to itself that moves the inner corners of a mesh of n x n cells at random, up to ``amount`` of
    a cell, and bends its edges with them: bilinear between the corners."""
    moves = amount / n * np.random.default_rng(seed).uniform(-1.0, 1.0, size=(2, n + 1, n + 1))
    moves[:, [0, -1]] = 0.0
    moves[:, :, [0, -1]] = 0.0

    def at(s, t):
        i, j = (np.minimum((v * n + 1e-9).astype(int), n - 1) for v in (s, t))
        a, b = s * n - i, t * n - j
        shift = sum(w * moves[:, i + p, j + q] for p, q, w in
                    ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)))
        return s + shift[0], t + shift[1]
    return at


# ------------------------------------------------------------------------------------ 1: one cell
@pytest.mark.parametrize("kind", KINDS)
def test_the_kernel_of_a_cell_is_the_six_rigid_motions(kind):
    """One cell, flat, distorted, curved and with random nodes, t = 0.1 and 1e-3 for a size of 2 (1 for a tri6): K r = 0
    for the six rigid motions to 1e-13 of |K| |r| (measured 9.8e-16), exactly six eigenvalues below 1e-14 of the largest
    (measured 1.9e-16 at most), the seventh above 1e-5 t^2 of it (measured 2.3e-3 t^2 at least); K symmetric to 1e-15
    (measured 2.6e-16)."""
    C, G = shell.tangents(2.0e11, 0.3)
    worst = np.zeros(4)
    for name, x in cells_of(kind).items():
        for t in (0.1, 1e-3):
            K = np.asarray(shell.stiffness_matrix(jnp.asarray(x), C, G, t))
            r = rigid_motions(x)
            w = np.linalg.eigvalsh(K) / np.linalg.norm(K, 2)
            worst = np.maximum(worst, [np.abs(K @ r).max() / np.abs(K).max() / np.abs(r).max(), np.abs(w[:6]).max(),
                                       t ** 2 / w[6], np.abs(K - K.T).max() / np.abs(K).max()])
    print(f"{kind}: K r {worst[0]:.2e}, zeros {worst[1]:.2e}, seventh {1 / worst[2]:.2e} t^2, skew {worst[3]:.2e}")
    assert worst[0] <= 1e-13 and worst[1] <= 1e-14 and worst[2] <= 1e5 and worst[3] <= 1e-15


def test_a_rule_2x2_leaves_two_motions_without_energy(monkeypatch):
    """With the in-plane strains of the 2 x 2 rule alone (e_11 and e_22 sampled where e_12 is), a quad8 has 8 zero
    eigenvalues (below 1e-12 of E t) instead of 6: why this rule is refused, and what the part of e_11 in eta^2
    holds."""
    C, G = shell.tangents(1.0, 0.3)
    x, tables = jnp.asarray(cells_of("quad8")["flat"]), shell._ASSUMED[8]
    zeros = lambda: int((np.linalg.eigvalsh(shell.stiffness_matrix(x, C, G, 0.1)) < 1e-13).sum())
    assert zeros() == 6
    monkeypatch.setitem(shell._ASSUMED, 8, tables._replace(strains=(tables.strains[2],) * 3))
    assert zeros() == 8


@pytest.mark.parametrize("kind", KINDS)
def test_the_matrices_do_not_depend_on_the_numbering(kind):
    """K, the consistent and the lumped mass of a cell numbered from its second corner, then the other way round (its
    normal turned), are the same matrices, to 1e-13 of the largest entry (measured 1.3e-15); and so are the stress at
    the nodes of a mesh and, its bottom and top exchanged, the mean of each layer over each cell (1e-12: measured
    2.7e-15)."""
    C, G = shell.tangents(1.0, 0.3)
    error = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
    matrices = 0.0
    for x in cells_of(kind).values():
        of = lambda x: [np.asarray(A) for A in (shell.stiffness_matrix(x, C, G, 0.1), shell.mass_matrix(x, 2.0, 0.1),
                                                jnp.diag(shell.mass_matrix(x, 2.0, 0.1, lumped=True)))]
        want = of(jnp.asarray(x))
        for order in TURNED[kind]:
            dofs = (6 * np.array(order)[:, None] + np.arange(6)).ravel()
            matrices = max([matrices] + [error(a, b[np.ix_(dofs, dofs)]) for a, b in zip(of(jnp.asarray(x[order])),
                                                                                         want)])
    mesh = saddle(kind, 3)
    u = np.random.default_rng(1).normal(size=(mesh.n_nodes, 6))
    states = []
    for order in (list(range(mesh.cells[kind].shape[1])), *TURNED[kind]):
        state = shells(Mesh(mesh.nodes, {kind: mesh.cells[kind][:, order]}), 1.0, 0.3, 0.1).build().stress_state(u)
        states.append((np.asarray(state.stress), np.asarray(state.point_stress[0])))
    if kind == "tri6":                                                       # the weights of its points, for a mean
        weights = shell.REFERENCES[kind].weights / shell.REFERENCES[kind].weights.sum()
    else:
        weights = shell.REFERENCES[kind].weights / 4.0
    mean = lambda v: np.einsum("q,eqlij->elij", weights, v)
    layers = [mean(v) for _, v in states]
    stresses = max(error(states[1][0], states[0][0]), error(states[2][0], states[0][0]), error(layers[1], layers[0]),
                   error(layers[2][:, ::-1], layers[0]))
    print(f"{kind}: matrices {matrices:.2e}, stresses {stresses:.2e}")
    assert matrices <= 1e-13 and stresses <= 1e-12


# ------------------------------------------------------------------------------------ 2: the patch tests
@pytest.mark.parametrize("kind", KINDS)
def test_the_patch_tests_of_macneal_and_harder(kind):
    """The distorted plate of five cells (E = 1e6, nu = 0.25, t = 0.001), the nodes of its outline moved by a field of
    constant strain, the rest free, the fields of `test_shells`: the inner nodes follow, the three layers and the
    resultants are exact, in membrane and in bending, the displacements to 1e-10 of the largest (measured 7.7e-12, the
    bending) and the resultants to 1e-9 (measured 2.7e-10, the shear force of the bending: the round-off of k t G at a
    thickness of 1/240 of the plate); in membrane with the inner edges curved too (their middle nodes moved by 0.002 in
    the plane; measured 5.7e-13)."""
    linear = macneal_patch("quad4" if kind == "quad8" else "tri3")
    straight = linear.with_degree(2)
    outline = np.flatnonzero(np.isclose(straight.nodes[:, 0] % 0.24, 0) | np.isclose(straight.nodes[:, 1] % 0.12, 0)
                             | np.isclose(straight.nodes[:, 0], 0.24) | np.isclose(straight.nodes[:, 1], 0.12))
    inner = np.setdiff1d(np.arange(linear.n_nodes, straight.n_nodes), outline)
    bent = straight.nodes.copy()
    bent[inner, :2] += 0.002 * np.random.default_rng(0).uniform(-1.0, 1.0, size=(inner.size, 2))
    tolerance = 1e-10
    for name, nodes in (("membrane", straight.nodes), ("bending", straight.nodes), ("membrane", bent)):
        mesh = Mesh(nodes, straight.cells, node_sets={"OUT": outline})
        (x, y, _), zero = nodes.T, 0.0 * nodes[:, 0]
        field = {"membrane": [1e-3 * (x + y / 2), 1e-3 * (y + x / 2), zero, zero, zero, zero],
                 "bending": [zero, zero, 1e-3 * (x ** 2 + x * y + y ** 2) / 2, 1e-3 * (y + x / 2),
                             -1e-3 * (x + y / 2), zero]}[name]
        setup = shells(mesh, 1e6, 0.25, 0.001)
        setup.displacement("out", "OUT", **dict(zip(CLAMP, field)))
        structure = setup.build()
        u, want = moved(structure), np.stack(field, axis=1)
        error = np.abs(u - want).max(axis=0) / np.abs(want).max(initial=1e-30)
        state = structure.stress_state(u)
        N = np.array([4 / 3, 4 / 3, 0.4]) if name == "membrane" else np.zeros(3)
        M = -np.array([1 / 9, 1 / 9, 1 / 30]) * 1e-6 if name == "bending" else np.zeros(3)
        target, lever = np.array([*N, *M, 0.0, 0.0]), np.array([1e-3] * 3 + [1.0] * 3 + [1e-3] * 2)
        forces = np.abs((np.asarray(state.resultants[0]) - target) * lever).max() / np.abs(target * lever).max()
        print(f"{kind} {name}: displacements {error.max():.2e}, resultants {forces:.2e}")
        assert error.max() <= tolerance and forces <= 10 * tolerance
        if name == "membrane":
            sigma = np.zeros((3, 3))
            sigma[:2, :2] = [[4e3 / 3, 400.0], [400.0, 4e3 / 3]]
            assert np.abs(np.asarray(state.point_stress[0]) - sigma).max() <= tolerance * 4e3 / 3


@pytest.mark.parametrize("kind", KINDS)
def test_a_strip_does_not_lock(kind):
    """A cantilever strip of 4 cells along its length (nu = 0, width L / 8; tri6: 8 triangles) under a transverse force
    at its tip, L / t from 10 to 1000, its cells of 0.8 to 1.2 of their mean length: its deflection over P L^3 / (3 E I)
    + P L / (k G A) is within 0.97 and 1.03, the criterion of the task: measured 1.0000 for both."""
    L, b, E, ratios = 1.0, 0.125, 1e9, []
    corners = np.linspace(0.0, 1.0, 5)
    for slenderness in (10, 100, 1000):
        t = L / slenderness
        mesh = patch(4, 1, lambda s, r: (L * np.interp(s, corners, [0.0, 0.3, 0.5, 0.7, 1.0]), b * r, 0.0 * s), kind)
        setup = shells(mesh, E, 0.0, t)
        setup.displacement("clamp", "s0", **CLAMP)
        setup.force("tip", "s1", z=end_load(mesh, "s1"))
        exact = L ** 3 / (3 * E * b * t ** 3 / 12) + L / (5 / 6 * E / 2 * b * t)
        ratios.append(moved(setup.build())[mesh.node_sets["s1"], 2].mean() / exact)
    print(f"{kind}: {np.round(ratios, 4)}")
    assert 0.97 <= min(ratios) and max(ratios) <= 1.03


# ------------------------------------------------------------------------------------ 3: the plates
def marcus(a, t, E, nu, q):
    """The deflection of the centre of a square plate supported on its four edges (w = 0, the tangent rotation held)
    under a uniform pressure: that of Kirchhoff (Navier's series) plus Phi / (k G t), -lap Phi = q, Phi = 0 on the edges
    (Marcus): exact for the plate of Reissner and Mindlin."""
    odd = np.arange(1, 400, 2)
    m, n = np.meshgrid(odd, odd)
    sign = (-1.0) ** ((m + n) / 2 - 1)
    D, S = E * t ** 3 / (12 * (1 - nu ** 2)), 5 / 6 * E / (2 * (1 + nu)) * t
    w = 16 * q * a ** 4 / (np.pi ** 6 * D) * np.sum(sign / (m * n * (m ** 2 + n ** 2) ** 2))
    return w, w + 16 * q * a ** 2 / (np.pi ** 4 * S) * np.sum(sign / (m * n * (m ** 2 + n ** 2)))


@pytest.mark.parametrize("kind, n", [("quad8", 4), ("tri6", 8)])
def test_the_square_plates(kind, n):
    """A supported square plate under a pressure, 4 x 4 quad8 or 8 x 8 x 2 tri6: a / t = 100, its centre over that of
    Navier's thin plate (0.00406 q a^4 / D), to 0.5 % (measured 0.01 % in both); a / t = 10 over the closed form of
    Reissner and Mindlin, to 0.5 % (measured -0.16 % in quad8 and -0.01 % in tri6); the first frequency of bending of
    the thick one over its closed form, to 0.5 % (measured 0.29 and 0.02 %)."""
    E, nu, rho, q, ratios = 70e9, 0.3, 2700.0, 1e3, []
    for t in (0.01, 0.1):
        setup = square_plate(n, kind, t=t, clamped=False)
        setup.pressure("q", "SKIN", p=q)
        structure = setup.build()
        centre = setup.mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.5) & np.isclose(y, 0.5))
        thin, thick = marcus(1.0, t, E, nu, q)
        ratios.append(-moved(structure)[centre, 2].item() / (thin if t == 0.01 else thick))
    D = E * 0.01 ** 3 / (12 * (1 - nu ** 2))
    assert marcus(1.0, 0.01, E, nu, q)[0] == pytest.approx(0.00406 * q / D, rel=1e-3)
    lam = float(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 1).eigenvalues[0])
    ratios.append(np.sqrt(lam / mindlin(1, 1, 1.0, 0.1, E, nu, rho)))
    print(f"{kind}: thin {ratios[0]:.5f}, thick {ratios[1]:.5f}, frequency {ratios[2]:.5f}")
    assert np.abs(np.array(ratios) - 1.0).max() <= 5e-3


@pytest.mark.parametrize("kind, n, tolerance", [("quad8", 4, 5e-3), ("tri6", 8, 8e-3), ("tri6", 4, 0.06)])
def test_a_thin_clamped_plate_does_not_lock(kind, n, tolerance):
    """A clamped square plate under a pressure, a / t = 100, 1000 and 10 000: the deflection of its centre over
    0.00126532 q a^4 / D, Kirchhoff's value, stays as the plate thins: within 5e-3 in 4 x 4 quad8 (measured 1.0036,
    1.0008, 1.0008) and 8e-3 in 8 x 8 x 2 tri6 (0.9982, 0.9950, 0.9949), 6 % in 4 x 4 x 2 (0.9501, 0.9445, 0.9444:
    without the bubble of its shear 0.82, then 0.70)."""
    E, nu, q, ratios = 70e9, 0.3, 1e3, []
    for t in (1e-2, 1e-3, 1e-4):
        setup = square_plate(n, kind, t=t)
        setup.pressure("q", "SKIN", p=q)
        centre = setup.mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.5) & np.isclose(y, 0.5))
        w = np.asarray(dj.analysis.static_analysis(setup.build(), tol=1e-5).displacement)[centre, 2].item()
        ratios.append(-w / (0.00126532 * q * 12 * (1 - nu ** 2) / (E * t ** 3)))
    print(f"{kind} {n}: {np.round(ratios, 4)}")
    assert np.abs(np.array(ratios) - 1.0).max() <= tolerance


# ------------------------------------------------------------------------------------ 4: the curved problems
def curved_beam(kind):
    """The curved beam of MacNeal and Harder: a quarter of a circle of inner radius 4.12 and outer 4.32, t = 0.1, 6 x 1
    cells in its plane, clamped, a unit force at its tip along its radius, then out of its plane: the deflections along
    the force, over 0.08734 and 0.5022 (24 x 4 quad8: 1.0136 and 0.9920)."""
    mesh = patch(6, 1, lambda s, r: ((4.32 - 0.2 * r) * np.sin(np.pi / 2 * s), (4.32 - 0.2 * r) * np.cos(np.pi / 2 * s),
                                     0.0 * s), kind)
    out = []
    for c, reference in (("x", 0.08734), ("z", 0.5022)):                   # the radius of the tip, then the normal
        setup = shells(mesh, 1e7, 0.25, 0.1)
        setup.displacement("clamp", "s0", **CLAMP)
        setup.force("tip", "s1", **{c: end_load(mesh, "s1")})
        out.append(moved(setup.build())[mesh.node_sets["s1"], "xyz".index(c)].mean() / reference)
    return out


#: The measured deflections over the references: the roof, the cylinder and the hemisphere on n x n cells; the twisted
#: beam (its two forces) and the hook of Raasch on nx x ny cells by the drilling coefficient; the curved beam.
QUADRATIC = {"quad8": {4: (0.9922, 0.9286, 0.8361), 8: (0.9952, 0.9938, 0.9874), 16: (0.9964, 1.0076, 0.9942)},
             "tri6": {4: (0.9771, 0.8068, 0.7753), 8: (0.9942, 0.9307, 0.9769), 16: (0.9962, 0.9891, 0.9917)}}
TWISTED = {"quad8": {(6, 2, 1e-2): (0.9967, 0.9965), (12, 2, 1e-3): (0.9978, 0.9975), (12, 2, 1e-1): (0.9978, 0.9975)},
           "tri6": {(6, 2, 1e-2): (0.9949, 0.9954), (12, 2, 1e-3): (0.9973, 0.9974), (12, 2, 1e-1): (0.9972, 0.9973)}}
HOOK = {"quad8": {(18, 3, 1e-2): 0.9787, (36, 5, 1e-3): 0.9905, (36, 5, 1e-1): 0.9905, (72, 10, 1e-2): 0.9992},
        "tri6": {(18, 3, 1e-2): 0.9749, (36, 5, 1e-3): 0.9881, (36, 5, 1e-1): 0.9881, (72, 10, 1e-2): 0.9984}}
CURVED_BEAM = {"quad8": (1.0072, 0.9599), "tri6": (1.0111, 0.9495)}


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_the_curved_problems_of_macneal_and_harder(kind):
    """The roof, the pinched cylinder and the pinched hemisphere on 4 x 4, 8 x 8 and 16 x 16 cells, the deflections over
    the reference values: the figures of `QUADRATIC`, to 2e-4. In quad8, the criteria of the task: the roof within 2 %
    at 4 x 4 and the hemisphere at 8 x 8; and at the dofs of 16 x 16 quad4 (8 x 8 quad8) the three are closer than the
    flat facets (0.9890, 0.9284 and 0.9852); a tri6 is stiffer on the two pinched shells."""
    for n, want in QUADRATIC[kind].items():
        ratios = [roof(n, kind)[1](), cylinder(n, kind), hemisphere(n, kind)]
        print(f"{kind} {n} x {n}: roof {ratios[0]:.4f}, cylinder {ratios[1]:.4f}, hemisphere {ratios[2]:.4f}")
        np.testing.assert_allclose(ratios, want, atol=2e-4)
    if kind == "quad8":
        errors = np.abs(np.array(QUADRATIC[kind][8]) - 1.0)
        assert QUADRATIC[kind][4][0] >= 0.98 and errors[2] <= 0.02
        assert (errors < np.abs(np.array(CURVED["quad4"][16]) - 1.0)).all()


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_the_beams_and_the_drilling(kind):
    """The twisted and the curved beam of MacNeal and Harder and the hook of Raasch: the figures of `TWISTED`,
    `CURVED_BEAM` and `HOOK`, to 2e-4, within 1 % from 12 x 2 cells (the twisted beam) and 36 x 5 (the hook, 1.2 % in
    tri6). The coefficient of the drilling from 1e-3 to 0.1 changes them by 2e-4 at most, where the flat facets move by
    28 % (the twisted beam) and 21 % (the hook): the default suits the curved cells."""
    for (nx, ny, drilling), want in TWISTED[kind].items():
        ratios = twisted(nx, ny, kind, drilling=drilling)
        print(f"{kind} twisted {nx} x {ny}, drilling {drilling}: {ratios[0]:.4f} {ratios[1]:.4f}")
        np.testing.assert_allclose(ratios, want, atol=2e-4)
    for (nx, ny, drilling), want in HOOK[kind].items():
        ratio = hook(nx, ny, kind, drilling=drilling)
        print(f"{kind} hook {nx} x {ny}, drilling {drilling}: {ratio:.4f}")
        np.testing.assert_allclose(ratio, want, atol=2e-4)
    ratios = curved_beam(kind)
    print(f"{kind} curved beam {ratios[0]:.4f} {ratios[1]:.4f}")
    np.testing.assert_allclose(ratios, CURVED_BEAM[kind], atol=2e-4)


def warnings_of(caplog, build):
    """What ``build()`` says at WARNING level."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, "dyna_jax"):
        build()
    return [r.getMessage() for r in caplog.records]


def steel_strip(kind, nx, ny, twist=0.0, half=0.0):
    """A strip of steel of 2 m x 0.4 m x 4 mm in nx x ny cells, clamped at one end: a blade twisted by ``twist``, under
    two opposite forces at the corners of its tip, normal to it; or a gutter, its section an arc of half angle
    ``half``, under a force at its tip along its axis of symmetry: its setup and the direction of its loads."""
    if half:
        R = 0.2 / np.sin(half)
        mesh = patch(nx, ny, lambda s, r: (2 * s, R * np.sin(half * (2 * r - 1)), R * np.cos(half * (2 * r - 1))), kind)
    else:
        mesh = patch(nx, ny, lambda s, r: (2 * s, 0.4 * (r - 0.5) * np.cos(twist * s),
                                           0.4 * (r - 0.5) * np.sin(twist * s)), kind)
    loads, tip = np.zeros((mesh.n_nodes, 3)), mesh.node_sets["s1"]
    if half:
        loads[tip, 2] = 1.0 / tip.size
    else:
        place = mesh.nodes[tip] @ [0.0, np.cos(twist), np.sin(twist)]
        for node, sign in ((tip[place.argmax()], 1.0), (tip[place.argmin()], -1.0)):
            loads[node] = sign * np.array([0.0, -np.sin(twist), np.cos(twist)])
    setup = shells(mesh, STEEL["E"], STEEL["nu"], 0.004)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.force("tip", np.arange(mesh.n_nodes), **dict(zip("xyz", loads.T)))
    return setup, loads


def test_a_strip_one_cell_wide_is_said(caplog):
    """A blade twisted by 57 degrees (b^2 kappa / t = 20 for a width b of one cell) under a couple, and a gutter of half
    angle 0.5 under a force, over 24 x 8 quad8 (those of 192 x 64 quad4: 1.0015 and 0.9970, not run here). One cell
    across and 8 along is wrong, and the build says so at WARNING level, with what to do: the tip of the blade turns by
    0.734 in quad8 and 0.499 in tri6, that of the gutter moves by 1.021 and 0.397, its first four frequencies are at
    0.83 to 1.02 and 0.86 to 1.63. Three cells across and 12 along, nothing is said: the blade at 0.984 and 0.918, the
    frequencies of the gutter within 2.5 and 8.5 % (these figures to 3e-3). Nothing either of a strip twisted by 2
    degrees, nor of a flat one."""
    def of(*strip, said=False, **shape):
        (setup, loads), built = steel_strip(*strip, **shape), []
        messages = warnings_of(caplog, lambda: built.append(setup.build()))
        assert len(messages) == said, (strip, shape, messages)
        if said:
            text, = messages
            assert "make strips one cell wide" in text and "take at least three cells across" in text
        u = np.asarray(dj.analysis.static_analysis(built[0], tol=1e-6).displacement)[:, :3]
        modes = lambda s: dj.analysis.modal_analysis(s.stiffness(), s.mass(), 4).frequencies
        return np.array([(u * loads).sum(), *(modes(built[0]) if "half" in shape else ())])
    blade, gutter = of("quad8", 24, 8, twist=1.0), of("quad8", 24, 8, half=0.5)
    wanted = {"quad8": ((0.734,), (0.984,), (1.021, 0.932, 1.024, 0.853, 0.831), (1.002, 1.014, 1.002, 1.023, 1.002)),
              "tri6": ((0.499,), (0.918,), (0.397, 1.119, 1.636, 0.968, 0.862), (0.968, 1.047, 1.020, 1.083, 1.028))}
    for kind, want in wanted.items():
        got = (of(kind, 8, 1, twist=1.0, said=True) / blade, of(kind, 12, 3, twist=1.0) / blade,
               of(kind, 8, 1, half=0.5, said=True) / gutter, of(kind, 12, 3, half=0.5) / gutter)
        print(f"{kind}: {[np.round(v, 4).tolist() for v in got]}")
        for twist in (0.0, 0.035):
            assert warnings_of(caplog, steel_strip(kind, 8, 1, twist=twist)[0].build) == []
        for a, b in zip(got, want):
            np.testing.assert_allclose(a, b, atol=3e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_a_distorted_roof(kind):
    """The roof of Scordelis and Lo on 4 x 4 cells (tri6: 8 x 8), its inner corners moved at random by up to 25 % of a
    cell, on the surface: the deflection over 0.3024 is within 0.97 and 1.03, the criterion of the task: measured
    0.9860 in quad8 and 0.9934 in tri6."""
    n, a = (4, np.deg2rad(40.0)) if kind == "quad8" else (8, np.deg2rad(40.0))
    move = distorted(n, 0.25)

    def at(s, t):
        s, t = move(s, t)
        return 25 * s, 25 * np.sin(a * t), 25 * np.cos(a * t)
    mesh = patch(n, n, at, kind)
    setup = shells(mesh, 4.32e8, 0.0, 0.25, rho=360.0)
    setup.displacement("diaphragm", "s0", y=0.0, z=0.0)
    setup.displacement("middle", "s1", x=0.0, ry=0.0, rz=0.0)
    setup.displacement("crown", "t0", y=0.0, rx=0.0, rz=0.0)
    setup.gravity("weight", z=-1.0)
    node = np.intersect1d(mesh.node_sets["s1"], mesh.node_sets["t1"])
    ratio = -moved(setup.build())[node, 2].item() / 0.3024
    print(f"{kind}: {ratio:.4f}")
    assert 0.97 <= ratio <= 1.03


# ------------------------------------------------------------------------------------ 5: the stresses
def ring(kind, n=8, t=0.4, end=np.pi / 2):
    """A strip along a quarter of a circle of radius 1 about y (nu = 0, width 0.5), its normal outward, clamped at its
    first end (x = 0, z = 1): its setup."""
    mesh = patch(n, 1, lambda s, r: (np.sin(end * s), 0.5 * r, np.cos(end * s)), kind)
    setup = shells(mesh, 1e7, 0.0, t)
    setup.displacement("clamp", "s0", **CLAMP)
    return setup


@pytest.mark.parametrize("kind", KINDS)
def test_the_layers_and_the_resultants_of_a_thick_curved_strip(kind):
    """A strip along a quarter of a circle (nu = 0), thick for its radius (t / R = 0.2), in 8 cells (tri6: 8 pairs), the
    means of its resultants over each cell (a pair) against those of the statics. Under a moment m per unit width at its
    end, M11 = m, N11 = Q1 = 0; under a tangential force p there, N11 = p sin a, Q1 = -p cos a, M11 = p R (1 - sin a) at
    the angle a: to 2e-3 of m, m / R, p and p R (measured 3.4e-4; at one point of the cell at the clamp, the shear of a
    quad8 is up to 0.08 away). Under the moment the layers have the stress of the curved beam of Winkler, (A + B z) / (1
    + z / R): -160.7 m inside, 5.0 m in the middle and 140.5 m outside, where a straight one has 150 m: to 5e-3 of the
    largest (measured 2.6e-3, the two Gauss heights)."""
    t, results = 0.2, {}
    for name in ("moment", "force"):
        setup = ring(kind, t=t)
        mesh = setup.mesh
        share = 0.5 * end_load(mesh, "s1")
        setup.force("edge", "s1", **({"ry": share} if name == "moment" else {"z": -share}))
        structure = setup.build()
        results[name] = structure.stress_state(moved(structure))
    ref = shell.REFERENCES[kind]
    points = np.einsum("qa,eac->eqc", np.asarray(ref.N), mesh.nodes[mesh.cells[kind]])
    a = np.arctan2(points[..., 0], points[..., 2])
    mean = lambda v: np.einsum("q,eq...->e...", ref.weights / ref.weights.sum(), v)
    of_strip = lambda v: mean(v).reshape(8, -1, *v.shape[2:]).mean(axis=1)
    zero, one = np.zeros_like(a), np.ones_like(a)
    want = {"moment": (zero, zero, one), "force": (np.sin(a), -np.cos(a), 1.0 - np.sin(a))}
    errors = [np.abs(of_strip(np.asarray(results[k].resultants[0])[..., [0, 6, 3]] - np.stack(v, axis=-1))).max()
              for k, v in want.items()]
    z, w = np.polynomial.legendre.leggauss(20)                                   # int z^k / (1 + z / R) dz, R = 1
    z, w = z * t / 2, w * t / 2
    first, second, third = (np.sum(w * z ** k / (1.0 + z)) for k in range(3))
    A, B = np.linalg.solve([[first, second], [second, third]], [0.0, 1.0])
    layers = np.array([(A + B * z) / (1.0 + z) for z in (-t / 2, 0.0, t / 2)])
    along = np.stack([np.cos(a), zero, -np.sin(a)], axis=-1)
    got = np.einsum("eqi,eqlij,eqj->eql", along, np.asarray(results["moment"].point_stress[0]), along)
    errors.append(np.abs(of_strip(got) - layers).max() / np.abs(layers).max())
    print(f"{kind}: moment {errors[0]:.2e}, force {errors[1]:.2e}, layers {errors[2]:.2e} of {layers}")
    assert max(errors[:2]) <= 2e-3 and errors[2] <= 5e-3


# ------------------------------------------------------------------------------------ 6: the modes against solids
def panel(s, t):
    """The middle surface of a spherical panel of radius 1 on a rectangle 0.7 x 0.5."""
    x, y = 0.7 * (s - 0.5), 0.5 * (t - 0.5)
    return np.stack([x, y, np.sqrt(1.0 - x ** 2 - y ** 2)], axis=-1)


def solid_panel(nx, ny, nz, t):
    """The eigenvalues of the panel of thickness t, clamped on its four edges, in hex20 cells (2 x 2 x 2 points)."""
    mesh = box(nx, ny, nz).with_degree(2)
    u, v, w = mesh.nodes.T
    middle = panel(u, v)
    sides = np.unique(np.concatenate([mesh.node_sets[k] for k in ("x0", "x1", "y0", "y1")]))
    setup = Setup(Mesh(middle * (1.0 + t * (w[:, None] - 0.5)), mesh.cells, node_sets={"SIDES": sides}))
    setup.material("steel", **STEEL)
    setup.elements("body", formulation="solid", integration="reduced")
    setup.displacement("clamp", "SIDES", x=0.0, y=0.0, z=0.0)
    structure = setup.build()
    return np.asarray(dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 6).eigenvalues)


@pytest.mark.slow
def test_the_modes_of_a_spherical_panel_are_those_of_the_solids():
    """A spherical panel (R = 1, 0.7 x 0.5 in plan, t = 0.02, steel) clamped on its four edges: its first 6 frequencies
    in 12 x 8 quad8 and 12 x 8 x 2 tri6, consistent mass, over those of 24 x 16 x 4 hex20 (those of 16 x 12 x 4 are
    within 1.8e-3), to 1 %, the criterion of the task: measured 0.10 % at most in quad8 and 0.28 % in tri6; with the
    lumped mass, to 1 %: measured 0.54 and 0.15 %."""
    t = 0.02
    want, coarse = solid_panel(24, 16, 4, t), solid_panel(16, 12, 4, t)
    print(f"solids {np.sqrt(want) / 2 / np.pi}, {np.abs(np.sqrt(coarse / want) - 1.0).max():.1e}")
    for kind in KINDS:
        mesh = patch(12, 8, lambda s, r: panel(s, r).T, kind)
        setup = shells(mesh, STEEL["E"], STEEL["nu"], t, STEEL["rho"])
        for edge in ("s0", "s1", "t0", "t1"):
            setup.displacement(edge, edge, **CLAMP)
        structure = setup.build()
        for lumped in (False, True):
            lam = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(lumped=lumped), 6).eigenvalues
            ratios = np.sqrt(np.asarray(lam) / want)
            print(f"{kind} lumped {lumped}: {np.round(ratios, 5)}")
            assert np.abs(ratios - 1.0).max() <= 0.01


# ------------------------------------------------------------------------------------ 7: the loads and the masses
def boundary_area(mesh, kind):
    """int n dA of a `patch` of quadratic cells: half the integral of x x dx along its outline, of parabolas."""
    k, conn = (4 if kind == "quad8" else 3), mesh.cells[kind]
    edges = np.stack([conn[:, :k], np.roll(conn[:, :k], -1, axis=1), conn[:, k:]], axis=-1).reshape(-1, 3)
    alone = [tuple(sorted(e[:2])) for e in edges.tolist()]
    edges = edges[[alone.count(e) == 1 for e in alone]]
    a, b, m = (mesh.nodes[edges[:, i]] for i in range(3))
    total = np.zeros(3)
    for xi, w in zip(*np.polynomial.legendre.leggauss(3)):
        x = xi * (xi - 1) / 2 * a + xi * (xi + 1) / 2 * b + (1 - xi ** 2) * m
        total += w / 2 * np.cross(x, (xi - 0.5) * a + (xi + 0.5) * b - 2 * xi * m).sum(axis=0)
    return total


@pytest.mark.parametrize("kind", KINDS)
def test_the_resultants_of_the_pressure_the_gravity_and_the_masses(kind):
    """A quarter of a cylinder (R = 1, L = 2, 4 x 2 cells) and a warped surface: the resultant of a pressure p on the
    positive faces is -p int n dA, the opposite on the sides -2, int n dA from the outline alone (that of the cylinder:
    -L R along y and z, to 1e-12), to 1e-13; no moment is loaded. The weight and the consistent and lumped masses of
    each translation are rho t A, A the area of the cells (`Structure.cell_volume`), and the inertias of the rotations
    of a flat surface rho t^3 / 12 A, `shell.DRILLING` of it about the normal, to 1e-13 (measured 1.1e-15 at most); A is
    that of the cylinder to 1e-4 (measured 2.5e-5); the lumped masses are positive."""
    tube = patch(4, 2, lambda s, t: (2.0 * t, np.sin(np.pi / 2 * s), np.cos(np.pi / 2 * s)), kind)
    worst = []
    for mesh in (tube, saddle(kind, 3)):
        area = boundary_area(mesh, kind)
        under = mesh.with_sets(facet_sets={"UNDER": np.c_[np.arange(mesh.n_cells), np.full(mesh.n_cells, -2)]})
        for region, sign in (("SKIN", -1.0), ("UNDER", 1.0)):
            setup = shells(under, 1.0, 0.3, 0.1)
            setup.pressure("p", region, p=3.0)
            load = np.asarray(setup.build().load()).reshape(-1, 6)
            worst.append(np.abs(load[:, :3].sum(axis=0) - sign * 3.0 * area).max() / np.abs(3.0 * area).max())
            assert not load[:, 3:].any()
        setup = shells(mesh, 1.0, 0.3, np.linspace(0.1, 0.2, mesh.n_cells), rho=7.0)
        setup.gravity("g", z=-9.81)
        structure = setup.build()
        weight = 7.0 * float(structure.cell_volume.sum())
        worst.append(abs(np.asarray(structure.load()).reshape(-1, 6)[:, 2].sum() / (-9.81 * weight) - 1.0))
        lumped = np.asarray(structure.mass(lumped=True).diagonal())
        M = dense(structure.mass())
        assert lumped.min() > 0.0
        worst += [abs(v / weight - 1.0) for c in range(3) for v in (lumped[c::6].sum(), M[c::6, c::6].sum())]
    assert np.abs(boundary_area(tube, kind) + [0.0, 2.0, 2.0]).max() <= 1e-12
    cylinder = float(shells(tube, 1.0, 0.3, 1.0).build().cell_volume.sum()) / np.pi - 1.0
    flat = shells(rectangle(2, 2, 1.0, 2.0, kind), 1.0, 0.3, 0.1, rho=7.0).build()
    inertia = 7.0 * 1e-3 / 12 * 2.0
    for A in (np.diag(np.asarray(flat.mass(lumped=True).diagonal())), dense(flat.mass())):
        worst += [abs(A[c::6, c::6].sum() / inertia / (shell.DRILLING if c == 5 else 1.0) - 1.0) for c in (3, 4, 5)]
    print(f"{kind}: {max(worst):.2e}, the area of the cylinder {cylinder:.2e}")
    assert max(worst) <= 1e-13 and abs(cylinder) <= 1e-4


# ------------------------------------------------------------------------------------ 8: with the other cells
def test_a_model_made_quadratic():
    """The hex8 block and its quad4 plate of `test_shells` by ``mesh.with_degree(2)``: hex20 and quad8 that share their
    edge, with its middle nodes. Under a tension the reactions at the wall are the load (1e-10: measured 9e-15); the row
    of shared nodes is a hinge (K singular, one eigenvalue below 1e-12 of the largest: measured 9e-19), regular with ry
    held on it (measured 1.4e-8). A skin of quad8 laid on a face of a hex20 is not loaded twice by a region that holds
    both (the resultants to 1e-12). A quad4 beside a quad8 is refused, with what to do, on its whole edge or on half of
    it."""
    given = block_and_plate().mesh.with_degree(2)
    assert set(given.cells) == {"hex20", "quad8"}
    lowest = []
    for held in ({}, dict(ry=0.0)):
        setup = Setup(given)
        setup.material("steel", **STEEL)
        setup.elements("plate", cells="PLATE", formulation="shell", thickness=0.02)
        setup.displacement("wall", "x0", x=0.0, y=0.0, z=0.0)
        if held:
            setup.displacement("hold", "EDGE", **held)
        setup.force("pull", "TIP", x=1.0e6, total=True)
        structure = setup.build()
        w = np.linalg.eigvalsh(dense(structure.stiffness()))
        lowest.append(w[0] / w[-1])
    result = dj.analysis.static_analysis(structure)
    error = abs(np.asarray(result.reactions)[given.node_sets["x0"], 0].sum() / -1.0e6 - 1.0)
    assert [v.shape[1:3] for v in structure.stress_state(result.displacement).point_stress] == [(27, 3), (9, 3)]
    print(f"reactions {error:.2e}, lowest eigenvalues {lowest}")
    assert error <= 1e-10 and abs(lowest[0]) <= 1e-12 and lowest[1] >= 1e-10

    block = box(1, 1, 1)
    top = [int(np.flatnonzero(np.all(block.nodes == p, axis=1))[0]) for p in
           ([0.0, 0, 1], [1.0, 0, 1], [1.0, 1, 1], [0.0, 1, 1])]
    skinned = Mesh(block.nodes, {**block.cells, "quad4": [top]},
                   element_sets={"SKIN": [1], "BLOCK": [0]}).with_degree(2)
    for region, total in (("SKIN", -1.0), (["BLOCK", "SKIN"], 0.0)):
        setup = Setup(skinned)
        setup.material("steel", **STEEL)
        setup.elements("skin", "SKIN", formulation="shell", thickness=0.1)
        setup.pressure("p", region, p=1.0)
        structure = setup.build()
        load = np.asarray(structure.dofmap.expand(structure.load()))
        assert load[:, 2].sum() == pytest.approx(total, abs=1e-12)
        assert load[skinned.nodes[:, 2] == 1.0, 2].sum() == pytest.approx(-1.0, abs=1e-12)

    one = Mesh(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]]),
               {"quad4": [[0, 1, 2, 3], [1, 4, 5, 2]]}).with_degree(2)
    with raises(ValueError, "mesh.with_degree(2)"):
        Setup(Mesh(one.nodes, {"quad8": one.cells["quad8"][:1], "quad4": one.cells["quad8"][1:, :4]}))
    large = one.cells["quad8"][0]                       # its edge 1-2, of middle node large[5], beside two quad4
    nodes = np.vstack([one.nodes, [[2.0, 0.5, 0.0]]])
    hanging = Mesh(nodes, {"quad8": [large], "quad4": [[1, 4, len(nodes) - 1, large[5]],
                                                       [large[5], len(nodes) - 1, 5, 2]]})
    with raises(ValueError, f"shells: 1 middle nodes of quad8 or tri6 are corners of other cells, e.g. the node "
                            f"{large[5]}: two smaller cells on one edge"):
        shells(hanging, 1.0, 0.3, 0.1).build()


def test_linear_and_curved_shells_beams_and_masses_in_one_model():
    """Four strips side by side, in quad4, tri3, quad8 and tri6, the quad8 one stiffened by beams along its middle line,
    through its corners and its middle nodes, with a point mass at its end: each has in the common model the
    displacements, the stresses and the resultants that it has alone (1e-9: measured 6.5e-11, the round-off of the
    solves), and the first frequencies are the union of theirs (1e-9: measured 3.5e-12). The build passes with the
    logger at INFO level, and the scene has the cells and the rotations of the nodes."""
    def strip(kind, y):
        return patch(4, 2, lambda s, t: (s, y + 0.25 * t, 0.1 * s * (1 - s)), kind)
    kinds = ("quad4", "tri3", "quad8", "tri6")
    parts = {k: strip(k, 0.5 * i) for i, k in enumerate(kinds)}
    start = dict(zip(kinds, np.cumsum([0] + [parts[k].n_nodes for k in kinds])))
    line = parts["quad8"].nodes_where(lambda x, y, z: np.isclose(y, 1.125))
    line = line[np.argsort(parts["quad8"].nodes[line, 0])]
    assert line.size == 9

    def declare(chosen):
        offsets = {k: start[k] if len(chosen) > 1 else 0 for k in chosen}
        cells = {k: parts[k].cells[k] + offsets[k] for k in chosen}
        sizes, first, sets = {k: len(v) for k, v in cells.items()}, 0, {}
        for k in chosen:
            sets[k], first = np.arange(first, first + sizes[k]), first + sizes[k]
        if "quad8" in chosen:
            nodes = line + offsets["quad8"]
            cells |= {"beam2": np.stack([nodes[:-1], nodes[1:]], axis=1), "mass": nodes[-1:, None]}
            sets |= {"RIB": np.arange(first, first + 8), "LUMP": [first + 8]}
        mesh = Mesh(np.vstack([parts[k].nodes for k in chosen]), cells, element_sets=sets)
        setup = Setup(mesh)
        setup.material("steel", **STEEL)
        for k in chosen:
            setup.elements(k, k, formulation="shell", thickness=0.02)
        if "quad8" in chosen:
            setup.elements("rib", "RIB", formulation="beam", area=1e-4, inertia_y=1e-9, inertia_z=1e-9, torsion=2e-9,
                           orientation=(0.0, 0.0, 1.0))
            setup.elements("lump", "LUMP", formulation="point_mass", mass=0.5)
        setup.displacement("clamp", mesh.nodes_where(lambda x, y, z: x == 0.0), **CLAMP)
        setup.gravity("g", y=3.0, z=-9.81)
        return setup.build()
    whole = declare(kinds)
    u = moved(whole)
    state = whole.stress_state(u)
    names = [b.cell_type for b in whole.topology.discrete]
    modes = lambda s: np.asarray(dj.analysis.modal_analysis(s.stiffness(), s.mass(), 4).frequencies)
    error, frequencies = 0.0, []
    for k in kinds:
        alone = declare([k])
        mine = moved(alone)
        own = alone.stress_state(mine)
        pairs = [(u[start[k]:start[k] + len(mine)], mine), (state.point_stress[names.index(k)], own.point_stress[0]),
                 (state.resultants[names.index(k)], own.resultants[0])]
        error = max([error] + [float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())
                               for a, b in pairs])
        frequencies.append(modes(alone))
    shift = np.abs(modes(whole) / np.sort(np.concatenate(frequencies))[:4] - 1.0).max()
    print(f"{names}: {error:.2e}, frequencies {shift:.2e}")
    assert error <= 1e-9 and shift <= 1e-9
    scene = dj.view.scene(whole, dj.analysis.static_analysis(whole))
    assert {t: len(c) for t, c in scene.cells.items() if t in kinds} == {"quad4": 8, "tri3": 16, "quad8": 8, "tri6": 16}
    np.testing.assert_allclose(scene.fields["rotation"].values[0], u[:, 3:], atol=1e-15)


@pytest.mark.parametrize("kind", KINDS)
def test_the_connections_on_curved_shells(kind):
    """A clamped strip (1 x 0.2 x 0.02, nu = 0, 4 x 2 cells). Its end tied rigidly to a reference node at its centre,
    which takes the six dofs of its nodes: under a moment M there, w = M L^2 / (2 E I) and the rotation M L / (E I)
    (1e-9: measured 1.4e-11). With ``kind="mean"`` and the weights ``"area"`` over its faces, int N_a dS (negative at
    the corners of a quad8), a force spreads as a uniform pressure: the same displacements (1e-9: measured 2.2e-11)."""
    t, E, b = 0.02, 2e11, 0.2

    def strip(point):
        mesh = patch(4, 2, lambda s, r: (s, b * (r - 0.5), 0.0 * s), kind).with_points("REF", [point])
        setup = shells(mesh, E, 0.0, t)
        setup.displacement("clamp", "s0", **CLAMP)
        return setup
    setup = strip((1.1, 0.0, 0.0))
    setup.connection("end", "s1", "REF", kind="rigid")
    setup.force("moment", "REF", ry=-10.0)
    u = moved(setup.build())
    EI, edge = E * b * t ** 3 / 12, setup.mesh.node_sets["s1"]
    errors = [np.abs(u[edge, 2] / (10.0 / (2 * EI)) - 1.0).max(), np.abs(u[edge, 4] / (-10.0 / EI) - 1.0).max()]
    spread = strip((0.5, 0.0, 0.0))
    spread.connection("all", "SKIN", "REF", kind="mean", components="xyz", weights="area")
    spread.force("push", "REF", z=-7.0)
    pushed = strip((0.5, 0.0, 0.0))
    pushed.pressure("p", "SKIN", p=7.0 / b)
    u, want = moved(spread.build()), moved(pushed.build())
    errors.append(np.abs(u - want)[:-1].max() / np.abs(want).max())
    print(f"{kind}: {errors}")
    assert max(errors) <= 1e-9


def test_two_curved_skins_bonded_are_one_strip():
    """Two skins of 0.02 on an arc of 1 rad and of radius 1 (width 0.2, nu = 0), their middle surfaces 0.02 apart, the
    inner one in 8 x 2 cells, the outer one in 13 x 3, tied by `Setup.bond` with that offset and clamped at one end: the
    deflection under a line force at the tip of the inner one, over that of one piece of 0.04 in 12 x 2 x 2 hex20 under
    the same force (24 x 4 x 2 and 48 x 4 x 2 cells are within 1e-4 of it), to 1 %: measured 0.9973 in quad8 and 0.9991
    in tri6 (0.9994 and 0.9999 in 16 x 4 on 23 x 5; 8.0 without the bond, 4.05 without its offset; 0.9945 and
    0.9950 when the offset turned with the gradient of the facets: decision ``2026-12-13-bond-shells``)."""
    t, E, b = 0.02, 2e11, 0.2

    def arc(R):
        return lambda s, r: (R * np.sin(s), b * r, R * np.cos(s))
    grid = box(12, 2, 2).with_degree(2)
    s, r, w = grid.nodes.T
    solid = Setup(Mesh(np.stack(arc(1.0 + t * (2.0 * w - 1.0))(s, r), axis=1), grid.cells, node_sets=grid.node_sets))
    solid.material("m", E=E, nu=0.0, rho=1.0)
    solid.elements("body", formulation="solid", integration="reduced")
    solid.displacement("clamp", "x0", x=0.0, y=0.0, z=0.0)
    line = np.where((s == 1.0) & (w == 0.25), np.where((r == 0.0) | (r == 1.0), 0.25, 0.5), 0.0)
    solid.force("tip", grid.node_sets["x1"], z=line)
    want = line @ moved(solid.build())[:, 2]
    ratios = []
    for kind in KINDS:
        inner, outer = patch(8, 2, arc(1.0 - t / 2), kind), patch(13, 3, arc(1.0 + t / 2), kind)
        n, total = len(inner.cells[kind]), len(inner.cells[kind]) + len(outer.cells[kind])
        mesh = Mesh(np.vstack([inner.nodes, outer.nodes]),
                    {kind: np.vstack([inner.cells[kind], outer.cells[kind] + inner.n_nodes])},
                    node_sets={"WALL": np.append(inner.node_sets["s0"], outer.node_sets["s0"] + inner.n_nodes)},
                    facet_sets={"INNER": np.stack([np.arange(n), np.full(n, -1)], axis=1),
                                "OUTER": np.stack([np.arange(n, total), np.full(total - n, -2)], axis=1)})
        setup = shells(mesh, E, 0.0, t)
        setup.bond("glue", slave="OUTER", master="INNER")
        setup.displacement("clamp", "WALL", **CLAMP)
        line = np.append(end_load(inner, "s1"), np.zeros(outer.n_nodes))
        setup.force("tip", inner.node_sets["s1"], z=line)
        ratios.append(line @ moved(setup.build())[:, 2] / want)
    print(f"bonded skins over one piece: {ratios}")
    assert np.abs(np.array(ratios) - 1.0).max() <= 1e-2


# ------------------------------------------------------------------------------------ 9: the messages and the refusals
def test_the_refusals_have_their_messages():
    """Each refusal says what to do: an undeclared quad8 of a 3D model, a reduced integration, an
    orthotropic material, a crossed cell, one whose middle node is past the quarter of
    its edge, one of zero area, a thickness of
    twice the radius of curvature (declared, then given in the values, then per cell), a contact, a damping by region,
    central differences, a reduction."""
    bent = patch(2, 2, lambda s, t: (np.sin(s), t, np.cos(s)), "quad8")
    setup = Setup(bent)
    setup.material("m", E=1.0, nu=0.3, rho=1.0)
    with raises(ValueError, "Setup: 4 quad8 cells of a 3D model (its planar cells are not in z = 0"):
        setup.build()
    with raises(ValueError, "a shell has its own rules, free of locking"):
        setup.elements("skin", formulation="shell", thickness=0.1, integration="reduced")
    setup.elements("skin", formulation="shell", thickness=0.1)
    setup.displacement("clamp", "s0", **CLAMP)
    ortho = Setup(bent)
    ortho.material("o", law="orthotropic_elastic", Ex=1e9, Ey=1e9, Ez=1e9, nu_xy=0.3, nu_yz=0.3, nu_xz=0.3, G_xy=4e8,
                   G_yz=4e8, G_xz=4e8)
    ortho.elements("skin", formulation="shell", thickness=0.1)
    with raises(ValueError, "shells take an isotropic elastic material"):
        ortho.build()

    x = np.hstack([shell.REFERENCES["quad8"].nodes, np.zeros((8, 1))])
    crossed, folded = x[[0, 2, 1, 3, 4, 5, 6, 7]], x.copy()
    folded[4] = [0.6, -1.0, 0.0]
    for nodes in (crossed, folded, x * [1.0, 0.0, 0.0]):
        with raises(ValueError, "elements 'skin': 1 quad8 shells have no area, or fold (their normal, at a node or at "
                                "an integration point, is at 90 degrees or more from that of the cell), e.g. cells "):
            shells(Mesh(nodes, {"quad8": [np.arange(8)]}), 1.0, 0.3, 0.1).build()

    text = "reaches the centre of curvature of {} curved shells, e.g. cell 0, of radius 1"
    with raises(ValueError, "elements 'skin': thickness= " + text.format(4)):
        shells(bent, 1.0, 0.3, 2.1).build()
    with raises(ValueError, text.format(1)):
        shells(bent, 1.0, 0.3, [2.1, 0.1, 0.1, 0.1]).build()
    structure = setup.build()
    with raises(ValueError, "'skin.thickness'"):
        structure.stiffness({"skin.thickness": 2.1})
    with raises(ValueError, "is positive, got -0.1"):
        structure.stiffness({"skin.thickness": -0.1})
    assert np.isfinite(structure.stiffness({"skin.thickness": 0.5}).values).all()
    flat = shells(rectangle(1, 1, 1.0, 1.0, "quad8"), 1.0, 0.3, 50.0).build()           # a flat one: no limit
    assert np.isfinite(flat.stiffness().values).all()

    with raises(ValueError, "central differences do not take the shells (the elements ['skin'])"):
        dj.analysis.transient_analysis(structure, None, {"time": np.linspace(0.0, 1e-3, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    with raises(ValueError, "beams or shells), which a reduced model does not take"):
        dj.reduction.static_basis(structure, ["loads"])
    damped, touching = setup.copy(), setup.copy()
    damped.material("d", E=1.0, nu=0.3, rho=1.0, damping_mass=1.0)
    damped.assign("d", [0])
    damped.assign("m", [1, 2, 3])
    with raises(ValueError, "material 'd': the damping of a material on trusses, beams or shells is not computed"):
        damped.build()
    touching.rigid("floor", point=(0.0, 0.0, -1.0), normal=(0.0, 0.0, 1.0))
    touching.contact("touch", slave="SKIN", master="floor")
    with raises(ValueError, "a model with rotations has no contact yet"):
        touching.build()


def test_the_sides_and_the_middle_nodes_are_said_once(caplog):
    """At WARNING level: two quad8, or a quad8 and a tri6, that run along their edge in the same direction (opposite
    normals); a curved surface whose middle nodes are left on the chords by ``mesh.with_degree(2)``, a tube of 16 cells
    around, with what to do, also beside a flat plate of four times more cells; a fold of 30 degrees of the part has
    the same message, which says when there is nothing to do. Nothing for the same tube with its nodes on its surface,
    a flat plate, nor a fold of 90 degrees."""
    said = lambda mesh: warnings_of(caplog, shells(mesh, 1.0, 0.3, 0.01).build)
    two = rectangle(2, 1, 2.0, 1.0, "quad8")
    assert said(two) == []
    cells = two.cells["quad8"].copy()
    cells[1] = cells[1][TURNED["quad8"][1]]
    text, = said(Mesh(two.nodes, {"quad8": cells}))
    assert text.startswith("shells: 1 edges are shared by two shells whose normals") and "e.g. cells [0, 1]" in text
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]])
    for tri, count in (([1, 4, 2], 0), ([4, 1, 2], 1)):
        mixed = Mesh(nodes, {"quad4": [[0, 1, 2, 3]], "tri3": [tri]}).with_degree(2)
        assert len(said(mixed)) == count

    for kind, linear in (("quad8", "quad4"), ("tri6", "tri3")):
        tube = lambda k: patch(16, 4, lambda s, t: (np.sin(2 * np.pi * s), t, np.cos(2 * np.pi * s)), k)
        assert said(tube(kind)) == []
        chords = tube(linear).with_degree(2)
        text, = said(chords)
        assert text.startswith("shells: the surface turns by up to 23 degrees across 60 straight edges of quad8 and "
                               "tri6, e.g. between the cells [") and "with_degree(2)" in text
        plate = patch(64, 4, lambda s, t: (3.0 + s, t, 0.0 * s), linear)
        beside = Mesh(np.vstack([tube(linear).nodes, plate.nodes]),
                      {linear: np.vstack([tube(linear).cells[linear], plate.cells[linear] + tube(linear).n_nodes])})
        assert said(beside.with_degree(2)) == [text]
        curved = chords.nodes.copy()
        curved[:, [0, 2]] /= np.hypot(curved[:, 0], curved[:, 2])[:, None]
        assert said(Mesh(curved, chords.cells)) == []
    fold = lambda angle: patch(4, 2, lambda s, t: (np.minimum(s, 0.5) + np.cos(angle) * np.maximum(s - 0.5, 0.0), t,
                                                   np.sin(angle) * np.maximum(s - 0.5, 0.0)), "quad8")
    assert said(fold(np.pi / 2)) == []
    text, = said(fold(np.pi / 6))
    assert "turns by up to 30 degrees across 2 straight edges" in text and "if it is curved there" in text
    assert text.endswith("nothing to do for the folds of the part")


def test_the_limit_of_the_thickness_follows_the_nodes(caplog):
    """``structure.with_nodes``: the thickness is compared with twice the radius of curvature of the new surface, not of
    that of the build. Concrete coordinates: a flat surface has no limit, a tighter one refuses the thickness declared
    at once, or one given to an analysis; traced ones cannot be compared: said at WARNING level."""
    sheet = lambda R: patch(2, 2, lambda s, t: (R * np.sin(s), t, R * np.cos(s)), "quad8")
    structure = shells(sheet(1.0), 1.0, 0.3, 0.1).build()
    text = "reaches the centre of curvature of 4 curved shells"
    with raises(ValueError, text):
        structure.stiffness({"skin.thickness": 2.1})
    flat = patch(2, 2, lambda s, t: (s, t, 0.0 * s), "quad8").nodes
    assert np.isfinite(structure.with_nodes(flat).stiffness({"skin.thickness": 2.1}).values).all()
    with raises(ValueError, "with_nodes: skin.thickness= " + text):
        structure.with_nodes(sheet(0.04).nodes)
    tighter = structure.with_nodes(sheet(0.08).nodes)
    assert np.isfinite(tighter.stiffness().values).all()
    with raises(ValueError, text):
        tighter.stiffness({"skin.thickness": 0.2})
    of = jax.jit(lambda x: structure.with_nodes(x).stiffness({"skin.thickness": 0.2}).values)
    message, = warnings_of(caplog, lambda: of(jnp.asarray(flat)))
    assert message.startswith("with_nodes: the thicknesses ['skin.thickness'] are not compared with the radius")


# ------------------------------------------------------------------------------------ 10: the saved formats
def test_the_round_trip_and_the_pickles(caplog):
    """``to_mapping``/``from_mapping`` and ``pickle`` of a setup of quad8 (a thickness per cell, a pressure on the sides
    -2) and the pickle of its structure: the same K, load and values, bit for bit; the build at INFO level counts the
    cells."""
    mesh = saddle("quad8", 3).with_sets(facet_sets={"UNDER": [[0, -2], [3, -2]]})
    setup = shells(mesh, 1e9, 0.3, np.linspace(0.1, 0.2, 9), drilling=2e-2)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.pressure("p", "UNDER", p=2.0)
    with caplog.at_level(logging.INFO, "dyna_jax"):
        first = setup.build()
    assert "9 quad8); 1 material; 198 free dofs of 240" in caplog.text
    others = (Setup.from_mapping(setup.to_mapping(), mesh).build(), pickle.loads(pickle.dumps(setup)).build(),
              pickle.loads(pickle.dumps(first)))
    for other in others:
        np.testing.assert_array_equal(other.stiffness().values, first.stiffness().values)
        np.testing.assert_array_equal(other.load(), first.load())
        assert float(other.values["skin.drilling"]) == 2e-2
        with raises(ValueError, "reaches the centre of curvature"):
            other.stiffness({"skin.thickness": 100.0})


# ------------------------------------------------------------------------------------ 11: batches and derivatives
@pytest.mark.parametrize("kind", KINDS)
def test_the_batches_and_the_derivatives(kind):
    """The tip deflection w of a curved clamped strip under a force. ``jax.vmap`` over the thickness equals the loop and
    ``jax.jit`` the call (1e-11: measured 2.1e-12 and 9e-13). ``jax.grad`` in E is -w / E (1e-9: measured 9e-13); in t
    and along a random change of shape, with the directors, centred differences of order 4 (1e-6: measured 9e-9); the
    gradient of a von Mises of the top layer and of the resultants in t, under ``jax.jit``, too. ``jax.eval_shape`` and
    ``repr`` pass; the gradient in every value is finite."""
    mesh = patch(3, 1, lambda s, r: (np.sin(s), 0.4 * r, np.cos(s)), kind)
    setup = shells(mesh, 2e9, 0.3, 0.1)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.force("tip", "s1", z=1.0, total=True)
    structure, tip = setup.build(), mesh.node_sets["s1"]
    w = lambda values, s=structure: dj.analysis.static_analysis(s, values).displacement[tip, 2].mean()
    of_t = lambda t: w({"skin.thickness": t})
    thicknesses = jnp.array([0.05, 0.1, 0.2])
    loop = np.array([of_t(t) for t in thicknesses])
    errors = {"vmap": np.abs(np.asarray(jax.vmap(of_t)(thicknesses)) / loop - 1.0).max(),
              "jit": abs(float(jax.jit(of_t)(0.1)) / loop[1] - 1.0),
              "dE": abs(float(jax.grad(lambda E: w({"m.E": E}))(2e9)) / (-loop[1] / 2e9) - 1.0),
              "dt": abs(float(jax.grad(of_t)(0.1)) / slope(of_t, 0.1, 2e-4) - 1.0)}
    nodes = jnp.asarray(mesh.nodes)
    d = jnp.asarray(np.random.default_rng(4).normal(size=nodes.shape)) * 0.01
    of_s = lambda s: w(None, structure.with_nodes(nodes + s * d))
    errors["shape"] = abs(float(jax.grad(of_s)(0.0)) / slope(of_s, 0.0, 1e-2) - 1.0)

    @jax.jit
    def top(t):
        values = {"skin.thickness": t}
        state = structure.stress_state(dj.analysis.static_analysis(structure, values).displacement, values)
        return jnp.sum(materials.von_mises(state.point_stress[0][:, :, 2]) ** 2) + jnp.sum(state.resultants[0] ** 2)
    errors["stress"] = abs(float(jax.grad(top)(0.1)) / slope(top, 0.1, 2e-4) - 1.0)
    print(kind, {k: f"{v:.2e}" for k, v in errors.items()})
    tolerance = {"vmap": 1e-11, "jit": 1e-11, "dE": 1e-9, "dt": 1e-6, "shape": 1e-6, "stress": 1e-6}
    assert all(errors[k] <= tolerance[k] for k in errors)
    assert jax.eval_shape(of_t, 0.05).shape == () and kind in repr(structure)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(jax.grad(w)(structure.values)))
    still = jnp.zeros((mesh.n_nodes, 6))
    states = jax.vmap(lambda t: structure.stress_state(still, {"skin.thickness": t}))(thicknesses)
    assert states.resultants[0].shape == (3, mesh.n_cells, shell.REFERENCES[kind].n_points, 8)


# ------------------------------------------------------------------------------------ 12: the transient
def test_a_curved_panel_in_free_vibration_by_generalized_alpha():
    """A curved panel of 2 x 2 quad8 clamped on one edge, released from its first mode: by generalized-alpha, with the
    consistent and the lumped mass, its displacements and rotations follow the modal solution of the same matrices over
    two periods, to 5e-3 (measured 1.4e-3, the error of the scheme); the cell matrices give the internal forces of
    their energy to 1e-12 (measured 1.6e-16), and the damping of the structure C = alpha M + beta K (1e-14: measured
    2.0e-16)."""
    mesh = patch(2, 2, lambda s, t: (s, t, 0.2 * t * (1 - t)), "quad8")
    setup = shells(mesh, 70e9, 0.3, 0.01, rho=2700.0)
    setup.displacement("clamp", "s0", **CLAMP)
    setup.damping(mass=0.0, stiffness=0.0)
    structure = setup.build()
    expand = lambda q: np.asarray(structure.dofmap.expand(jnp.asarray(q)))
    K, errors = dense(structure.stiffness()), []
    for mass in ("consistent", "lumped"):
        lam, phi = scipy.linalg.eigh(K, dense(structure.mass(lumped=mass == "lumped")), subset_by_index=[0, 0])
        omega, u0 = np.sqrt(lam[0]), expand(phi[:, 0] / np.abs(phi).max() * 1e-3)
        t = np.linspace(0.0, 4 * np.pi / omega, 101)
        run = dj.analysis.transient_analysis(structure, None, {"time": t}, {"displacement": u0, "velocity": 0 * u0},
                                             settings=dj.analysis.transient_settings(scheme="generalized-alpha",
                                                                                     substeps=4, mass=mass))
        exact = u0[None] * np.cos(omega * t)[:, None, None]
        errors.append(np.abs(np.asarray(run.displacement) - exact).max() / np.abs(u0).max())
    params = structure._params(None, "test")
    u = jnp.asarray(np.random.default_rng(1).normal(size=u0.shape))
    by_energy = np.asarray(structure._internal_force(params, u))
    by_cells = np.asarray(structure._internal_force(params, u, structure._cell_matrices(params)))
    cells = np.abs(by_cells - by_energy).max() / np.abs(by_energy).max()
    C = dense(structure.damping({"damping.mass": 3.0, "damping.stiffness": 2e-4}))
    want = 3.0 * dense(structure.mass()) + 2e-4 * K
    damping = np.abs(C - want).max() / np.abs(want).max()
    print(f"transient {errors}, cell matrices {cells:.2e}, damping {damping:.2e}")
    assert max(errors) <= 5e-3 and cells <= 1e-12 and damping <= 1e-14


# ------------------------------------------------------------------------------------ 13: the GPU and the viewer
@pytest.mark.gpu
def test_the_curved_shells_on_the_gpu_are_those_of_the_cpu():
    """On the GPU against the CPU: K and M of the roof of Scordelis and Lo (8 x 8 quad8) to 1e-12 (measured 5.1e-16),
    its 10 first eigenvalues to 1e-10 (measured 5.5e-12); the static deflection of a thick supported plate (a / t = 10,
    4 x 4), by the factorization on the CPU and the conjugate gradient on the GPU, to 1e-8 (measured 1.2e-14), the
    layers and the resultants of one displacement to 1e-12 (measured 6.3e-15)."""
    structure, _ = roof(8, "quad8")
    setup = square_plate(4, "quad8", t=0.1)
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


@pytest.mark.render
def test_curved_shells_are_drawn():
    """A roof of 2 x 2 quad8 drawn off screen (pyvista): its mesh actor holds the 4 cells."""
    from test_render import drawn

    structure, _ = roof(2, "quad8")
    plotter, actors, _ = drawn(dj.view.scene(structure, dj.analysis.static_analysis(structure)))
    try:
        cells = [a.mapper.dataset.n_cells for a in plotter.actors.values()
                 if getattr(getattr(a, "mapper", None), "dataset", None) is not None]
        assert 4 in cells
    finally:
        plotter.close()
