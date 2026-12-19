"""The rotating frame of a spin (task T06.1, decision ``docs/decisions/2026-12-15-spin.md``): ``Setup.spin(name,
cells, speed=, axis=, point=)``, the centrifugal load f_c in ``load``, the softening K_s in ``stiffness`` and in the
internal forces, the gyroscopic matrix G of ``Structure.gyroscopic``, M a + (C + G) v + (K - K_s) u = f + f_c in the
static and transient analyses.

The references are independent of the code of the spins: the matrices assembled by hand in NumPy from the closed-form
consistent masses of rectangles, boxes and tetrahedra; the exact solution of the rotating solid disc with its softening
(u = A J1(k r) - r, Bessel; the classical one of Timoshenko and Goodier at a low speed); the rigid rotation of a body
without stiffness (exact in the discrete equations, which share m_ab); the matrix exponential of the state form
(``scipy.linalg.expm``) of the library's dense matrices; the whirl frequencies |omega_0 +- Omega| of a rigid body on
isotropic springs; central finite differences. Speeds are often unrealistic on purpose: the softening must weigh.
"""
import functools
import json
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.special

import dyna_jax as dj
from box import box, rectangle
from disc import combine, disc
from dyna_jax.model import Mesh, Setup
from dyna_jax.model.setup import SCHEMA

E, NU, RHO = 210e3, 0.3, 7.85e-9            # the disc of steel (N, mm, t)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


# ------------------------------------------------------------------------------------------------ the references
def _line(x0, x1, same):
    """The 1D consistent mass factor of two nodes of a linear segment [x0, x1]: L / 3 (same node) or L / 6."""
    return abs(x1 - x0) * (1.0 / 3.0 if same else 1.0 / 6.0)


def _radial(r0, r1, a, b):
    """int N_a N_b 2 pi r dr of a linear segment [r0, r1] (a, b in {0, 1}: the node at r0 or at r1), closed form."""
    L = r1 - r0
    if a == b == 0:
        return 2 * np.pi * L * (3 * r0 + r1) / 12
    if a == b == 1:
        return 2 * np.pi * L * (r0 + 3 * r1) / 12
    return 2 * np.pi * L * (r0 + r1) / 12


def scalar_mass(mesh: Mesh, rho: float, *, thickness: float = 1.0, axisymmetric: bool = False) -> np.ndarray:
    """The scalar consistent mass m [n_nodes, n_nodes], m_ab = int rho N_a N_b dV, by closed forms: axis-aligned
    hex8 and quad4 (tensor products of the segments; ``thickness`` in plane, 2 pi r in axisymmetry) and tet4
    (rho V / 20 (1 + delta_ab))."""
    n = mesh.n_nodes
    m = np.zeros((n, n))
    for cell_type, cells in mesh.cells.items():
        for cell in np.asarray(cells):
            X = mesh.nodes[cell]
            if cell_type == "tet4":
                V = abs(np.linalg.det(np.stack([X[1] - X[0], X[2] - X[0], X[3] - X[0]], axis=1))) / 6.0
                block = rho * V / 20.0 * (np.ones((4, 4)) + np.eye(4))
            else:
                d = 3 if cell_type == "hex8" else 2
                low, high = X[:, :d].min(axis=0), X[:, :d].max(axis=0)
                block = np.full((len(cell), len(cell)), rho * (1.0 if d == 3 or axisymmetric else thickness))
                for a in range(len(cell)):
                    for b in range(len(cell)):
                        for k in range(d):
                            if axisymmetric and k == 0:
                                block[a, b] *= _radial(low[0], high[0], int(X[a, 0] == high[0]),
                                                       int(X[b, 0] == high[0]))
                            else:
                                block[a, b] *= _line(low[k], high[k], X[a, k] == X[b, k])
            m[np.ix_(cell, cell)] += block
    return m


def cross(e) -> np.ndarray:
    """[e x], the matrix of the cross product e x w."""
    return np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])


def by_hand(mesh, m, speed, axis, point, dimension, axisymmetric=False):
    """K_s, G and f_c on every dof (node-major) from the scalar mass m: Omega^2 m (x) Pi, 2 Omega m (x) [e x] and
    Omega^2 (m (x) Pi)(X - P)."""
    if dimension == 3:
        e = np.asarray(axis, float) / np.linalg.norm(axis)
        Pi, J = np.eye(3) - np.outer(e, e), cross(e)
    elif axisymmetric:
        Pi, J = np.diag([1.0, 0.0]), np.zeros((2, 2))
    else:
        Pi, J = np.eye(2), cross([0.0, 0.0, 1.0])[:2, :2]
    K_s = speed ** 2 * np.kron(m, Pi)
    G = 2 * speed * np.kron(m, J)
    f_c = K_s @ (mesh.nodes[:, :dimension] - np.asarray(point)).reshape(-1)
    return K_s, G, f_c


# --------------------------------------------------------------------------------------------- 1. the matrices
CASES = {
    "hex8": dict(mesh=lambda: box(2, 1, 2, lx=2.0, ly=0.5, lz=1.5), formulation="solid", axis=(0.3, -0.5, 1.0),
                 point=(0.4, -0.3, 0.2)),
    "tet4": dict(mesh=lambda: box(1, 1, 1, lx=1.0, ly=0.8, lz=0.6, cell_type="tet4"), formulation="solid",
                 axis=(1.0, 2.0, -0.5), point=(-0.2, 0.1, 0.3)),
    "quad4 plane stress": dict(mesh=lambda: rectangle(3, 2, lx=1.5, ly=0.8, origin=(0.2, -0.3)),
                               formulation="plane_stress", point=(0.3, -0.1)),
    "quad4 axisymmetric": dict(mesh=lambda: rectangle(3, 2, lx=0.6, ly=0.4, origin=(0.5, -0.1)),
                               formulation="axisymmetric", point=(0.0, 0.0)),
}


def spun(case, speed=37.0, rho=2.5, E=1000.0):
    """The structure of ``CASES[case]`` without supports (every dof free, node-major) spinning at ``speed``."""
    spec = CASES[case]
    mesh = spec["mesh"]()
    setup = Setup(mesh)
    setup.material("m", E=E, nu=0.3, rho=rho)
    extra = {"thickness": 0.7} if spec["formulation"] == "plane_stress" else {}
    setup.elements("body", formulation=spec["formulation"], **extra)
    point = spec["point"] if spec["formulation"] != "axisymmetric" else None
    setup.spin("turn", speed=speed, axis=spec.get("axis"), point=point)
    return mesh, setup.build()


@pytest.mark.parametrize("case", list(CASES))
def test_the_matrices_are_those_assembled_by_hand(case):
    """K_s = K(speed 0) - K(speed), G and f_c = load(speed) - load(0) against NumPy from the closed-form consistent
    masses (an inclined axis and a point off the origin in 3D and in plane): the largest gap over the largest term,
    measured at most 3.8e-15 for K_s (axisymmetric quad4), 4.6e-16 for G and 4.5e-16 for f_c (tolerance 1e-14); G
    antisymmetric, |G + G^T| over its largest term at most 2.5e-17 (tolerance 1e-16; G is 0 in axisymmetry); the
    Hessian of strain_energy equals the stiffness, measured at most 5.5e-16 of its largest term (tolerance 1e-12)."""
    mesh, structure = spun(case)
    spec = CASES[case]
    dimension = structure.dofmap.dimension
    assert structure.dofmap.n_free == structure.dofmap.n_dofs
    probe = np.arange(structure.dofmap.n_dofs, dtype=float).reshape(-1, dimension)
    assert np.array_equal(np.asarray(structure.dofmap.restrict(jnp.asarray(probe))), probe.reshape(-1))
    axisymmetric = spec["formulation"] == "axisymmetric"
    m = scalar_mass(mesh, 2.5, thickness=0.7, axisymmetric=axisymmetric)
    K_s, G, f_c = by_hand(mesh, m, 37.0, spec.get("axis"), spec["point"], dimension, axisymmetric)
    rest = {"turn.speed": 0.0}
    softening = np.asarray(structure.stiffness(rest).todense() - structure.stiffness().todense())
    gyroscopic = np.asarray(structure.gyroscopic().todense())
    load = np.asarray(structure.load() - structure.load(rest))
    gaps = {"K_s": np.abs(softening - K_s).max() / np.abs(K_s).max(),
            "f_c": np.abs(load - f_c).max() / np.abs(f_c).max(),
            "G": np.abs(gyroscopic - G).max() / max(np.abs(G).max(), 1.0)}
    antisymmetry = np.abs(gyroscopic + gyroscopic.T).max() / max(np.abs(gyroscopic).max(), 1.0)
    K = structure.stiffness().todense()
    H = jax.hessian(lambda q: structure.strain_energy(structure.dofmap.expand(q)))(jnp.zeros(K.shape[0]))
    hessian = float(jnp.abs(H - K).max() / jnp.abs(K).max())
    print(f"{case}: {', '.join(f'{k} {v:.1e}' for k, v in gaps.items())}, antisymmetry {antisymmetry:.1e}, "
          f"Hessian {hessian:.1e}")
    assert max(gaps.values()) <= 1e-14 and antisymmetry <= 1e-16 and hessian <= 1e-12
    if axisymmetric:
        assert np.abs(gyroscopic).max() == 0.0


# --------------------------------------------------------------------------------- 2. the rotating solid disc
def disc_structure(size: float):
    """The quarter of a solid disc of radius 1 (quad8, plane stress, thickness 1; ``meshes/disc.py``, uniform cells of
    ``size``), its symmetries held along their normals, spinning about its centre."""
    mesh = disc(1.0, size, growth=1.0, cell_type="quad8")
    setup = Setup(mesh)
    setup.material("steel", E=E, nu=NU, rho=RHO)
    setup.elements("disc", formulation="plane_stress", thickness=1.0)
    setup.displacement("axis", nodes="AXIS", x=0.0)
    setup.displacement("top", nodes="TOP", y=0.0)
    setup.spin("turn", speed=1.0)
    return mesh, setup.build()


@functools.cache
def disc_case(size: float):
    return disc_structure(size)


def disc_speed(kb: float) -> float:
    """The speed at which k b = ``kb``, k^2 = (1 - nu^2) rho Omega^2 / E, b = 1."""
    return kb * np.sqrt(E / ((1 - NU ** 2) * RHO))


def disc_exact(speed: float, E=E, rho=RHO):
    """u(b) and sigma_theta(0) = sigma_r(0) of the spinning solid disc with its softening: u(r) = A J1(k r) - r, A =
    (1 + nu) / (k J1'(k b) + nu J1(k b) / b), sigma(0) = E / (1 - nu) (A k / 2 - 1)."""
    k = np.sqrt((1 - NU ** 2) * rho / E) * speed
    A = (1 + NU) / (k * scipy.special.jvp(1, k) + NU * scipy.special.jv(1, k))
    return A * scipy.special.jv(1, k) - 1.0, E / (1 - NU) * (A * k / 2 - 1)


def rim(mesh, u):
    """The radial displacements of the nodes of the arc."""
    arc = mesh.node_sets["ARC"]
    X = mesh.nodes[arc, :2]
    return (np.asarray(u)[arc] * X).sum(axis=1) / np.linalg.norm(X, axis=1)


def test_the_spinning_disc_is_the_exact_one_with_its_softening():
    """At k b = 0.3 (speed 1.63e6 rad/s, unrealistic so that the softening weighs: the exact u(b) = 1.768012e-2 is
    2.152 % above the classical (1 - nu) rho Omega^2 b^3 / (4 E) = 1.730769e-2 of Timoshenko and Goodier), u(b) at
    every node of the arc against the exact solution on two meshes: measured 1.41e-4 (cells of 1/16, 792 nodes) and
    2.52e-5 (of 1/32, 2720 nodes; tolerances 2e-4 and 4e-5); sigma_theta(0), the nodal stress at the centre, 1.0e-3
    and 3.1e-4 (tolerances 2e-3 and 5e-4). The softening alone: the ratio of u(b) at k b = 0.3 and at k b = 1e-3
    (scaled by the speeds squared) on the fine mesh against the exact ratio, which cancels the error of the mesh:
    measured 3.5e-8 (tolerance 1e-6); at k b = 1e-3, u(b) against the classical solution 2.5e-5 (the mesh: tolerance
    4e-5)."""
    gaps = []
    for size, (u_tol, s_tol) in ((0.0625, (2e-4, 2e-3)), (0.03125, (4e-5, 5e-4))):
        mesh, structure = disc_case(size)
        speed = disc_speed(0.3)
        result = dj.analysis.static_analysis(structure, {"turn.speed": speed})
        ub, s0 = disc_exact(speed)
        centre = int(np.flatnonzero(np.linalg.norm(mesh.nodes[:, :2], axis=1) < 1e-12)[0])
        stress = np.asarray(structure.stress_state(result.displacement, {"turn.speed": speed}).stress)[centre]
        u_gap = float(np.abs(rim(mesh, result.displacement) / ub - 1).max())
        s_gap = float(np.abs(np.array([stress[0, 0], stress[1, 1]]) / s0 - 1).max())
        gaps.append((u_gap, s_gap))
        assert u_gap <= u_tol and s_gap <= s_tol
    slow = disc_speed(1e-3)
    low = dj.analysis.static_analysis(structure, {"turn.speed": slow})
    fast = rim(mesh, result.displacement)
    ratio = fast / rim(mesh, low.displacement) * (slow / speed) ** 2
    exact_ratio = ub / disc_exact(slow)[0] * (slow / speed) ** 2
    softening = float(np.abs(ratio / exact_ratio - 1).max())
    classical = (1 - NU) * RHO * slow ** 2 / (4 * E)
    low_gap = float(np.abs(rim(mesh, low.displacement) / classical - 1).max())
    print(f"disc: {gaps}, softening {softening:.1e}, classical at low speed {low_gap:.1e}, "
          f"exact {ub:.6e} against {(1 - NU) * RHO * speed ** 2 / (4 * E):.6e}")
    assert softening <= 1e-6 and low_gap <= 4e-5


# ---------------------------------------------------------------- 3. the rigid rotation, in the rotating frame
def free_body(speed=2.0):
    """A body of no stiffness, E = 0 (accepted by the build; in plane strain: the plane stress condenses eps_zz by its
    stiffness, not finite at E = 0, whatever the spin), at rest in the fixed frame: seen from the rotating one, each
    point turns back, u(t) = R(-Omega t) X - X, from the initial velocity -Omega e x X."""
    mesh = rectangle(2, 1, lx=0.6, ly=0.3, origin=(0.5, 0.2))
    setup = Setup(mesh)
    setup.material("m", E=0.0, nu=0.3, rho=3.0)
    setup.elements("body", formulation="plane_strain")
    setup.spin("turn", speed=speed)
    X = mesh.nodes[:, :2]
    setup.initial_velocity("v0", nodes=np.arange(mesh.n_nodes), x=speed * X[:, 1], y=-speed * X[:, 0])
    return mesh, setup.build()


def turned(X, speed, t):
    c, s = np.cos(speed * t), np.sin(speed * t)
    return X @ np.array([[c, -s], [s, c]]) - X                   # R(-Omega t) X - X, row by row


def rotation_gaps(mesh, structure, speed, steps, settings):
    """The largest gap to the rigid rotation over one turn, at each number of ``steps``."""
    gaps = []
    period = 2 * np.pi / speed
    for n in steps:
        result = dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, period, n + 1)},
                                                settings=settings)
        u = np.asarray(result.displacement)
        gaps.append(max(np.abs(u[i] - turned(mesh.nodes[:, :2], speed, t)).max()
                        for i, t in enumerate(np.asarray(result.time))))
    return np.array(gaps), result


@pytest.mark.slow
def test_a_body_without_stiffness_turns_back_rigidly():
    """The free body of `free_body` (G, K_s and f_c together; the consistent mass, which they share, so that the
    discrete motion is the rigid one exactly), over one turn (speed 2, the displacements up to 1.9): generalized-alpha
    at rho_inf = 1 converges at order 2 to it, gaps 9.07e-3, 2.27e-3, 5.68e-4 at 50, 100, 200 steps (orders 2.00,
    2.00: tolerance 1.9 to 2.1), its numerical energy at 1.3e-15 (tolerance 1e-12) and its damping 0; Tsit5 at rtol
    1e-10 1.5e-11 (tolerance 1e-8). With ``mass="lumped"`` the inertia M_L does not share m_ab with the rotation
    terms: the body leaves its rigid rotation, 6.19 at 200 steps (at least 1, the documented figure; central
    differences are refused with a spin)."""
    speed = 2.0
    mesh, structure = free_body(speed)
    alpha, result = rotation_gaps(mesh, structure, speed, (50, 100, 200),
                                  dj.analysis.transient_settings(rho_inf=1.0))
    alpha_order = np.log2(alpha[:-1] / alpha[1:])
    numerical = float(np.abs(np.asarray(result.energy["numerical"])).max())
    assert np.all((1.9 <= alpha_order) & (alpha_order <= 2.1)) and numerical <= 1e-12
    assert float(np.abs(np.asarray(result.energy["damping"])).max()) == 0.0
    lumped, _ = rotation_gaps(mesh, structure, speed, (200,), dj.analysis.transient_settings(rho_inf=1.0,
                                                                                            mass="lumped"))
    tsit5, _ = rotation_gaps(mesh, structure, speed, (8,), dj.analysis.transient_settings(
        scheme="Tsit5", rtol=1e-10, atol=1e-12, mass="consistent"))
    print(f"rigid rotation: generalized-alpha {alpha} (orders {alpha_order}, energy {numerical:.1e}), lumped "
          f"{lumped[0]:.3g}, Tsit5 {tsit5[0]:.1e}")
    assert tsit5[0] <= 1e-8 and lumped[0] >= 1.0


# --------------------------------------------------------------------------- 4. the transient against the exponential
def cantilever(damped=True, speed=0.6):
    """A cantilever of 4 x 1 x 1 hex8 clamped at x = 0, spinning about an inclined axis through a point off the origin,
    from a smooth initial velocity; with ``damped`` a Rayleigh damping of the structure (alpha 0.05, beta 1e-3)."""
    mesh = box(4, 1, 1, lx=4.0)
    setup = Setup(mesh)
    setup.material("m", E=100.0, nu=0.3, rho=1.0)
    setup.elements("bar", formulation="solid")
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.spin("turn", speed=speed, axis=(0.3, 0.2, 1.0), point=(0.5, -0.2, 0.1))
    if damped:
        setup.damping(mass=0.05, stiffness=1e-3)
    s = mesh.nodes[:, 0] / 4.0
    setup.initial_velocity("v0", nodes=np.arange(mesh.n_nodes), y=s ** 2, z=0.5 * s ** 2)
    return mesh, setup.build()


def exponential(structure, values, period):
    """u(period) on the free dofs of x' = A x + b, A = [[0, I], [-M^-1 (K - K_s), -M^-1 (C + G)]] and b = [0, M^-1 (f
    + f_c)] (the dense matrices of the library), from u = 0 and the initial velocity, by ``scipy.linalg.expm`` of the
    augmented matrix."""
    K = np.asarray(structure.stiffness(values).todense())
    M = np.asarray(structure.mass(values).todense())
    C = np.asarray(structure.gyroscopic(values).todense())
    if structure.damping(values) is not None:
        C = C + np.asarray(structure.damping(values).todense())
    f = np.asarray(structure.load(values))
    n = K.shape[0]
    inverse = np.linalg.inv(M)
    A = np.zeros((2 * n + 1, 2 * n + 1))
    A[:n, n:2 * n] = np.eye(n)
    A[n:2 * n, :n], A[n:2 * n, n:2 * n], A[n:2 * n, -1] = -inverse @ K, -inverse @ C, inverse @ f
    v0 = np.asarray(structure.dofmap.restrict(structure._velocity(structure._params(values, "test"))))
    x = scipy.linalg.expm(A * period) @ np.concatenate([np.zeros(n), v0, [1.0]])
    return x[:n]


@pytest.mark.slow
def test_the_transient_is_the_matrix_exponential():
    """The damped cantilever of `cantilever` over 0.5 (the largest displacement 0.44): generalized-alpha (rho_inf = 1)
    against the exponential of its state form, gaps over the largest displacement 1.15e-5, 2.88e-6, 7.2e-7 at 400,
    800, 1600 steps (orders 2.00: tolerance 1.9 to 2.1; at the finest, tolerance 2e-6); with preconditioner='jacobi'
    (its BiCGStab, the step matrix not symmetric) the same as the factorization's LU to 1e-12 of it (measured
    9.3e-14)."""
    mesh, structure = cantilever()
    reference = exponential(structure, None, 0.5)
    gaps = []
    for n in (400, 800, 1600):
        result = dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 0.5, n + 1)},
                                                settings=dj.analysis.transient_settings(rho_inf=1.0))
        u = np.asarray(structure.dofmap.restrict(result.displacement[-1]))
        gaps.append(np.abs(u - reference).max() / np.abs(reference).max())
    gaps = np.array(gaps)
    orders = np.log2(gaps[:-1] / gaps[1:])
    jacobi = dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 0.5, 401)},
                                            settings=dj.analysis.transient_settings(rho_inf=1.0,
                                                                                    preconditioner="jacobi"))
    factorized = dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 0.5, 401)},
                                                settings=dj.analysis.transient_settings(rho_inf=1.0))
    same = float(np.abs(np.asarray(jacobi.displacement - factorized.displacement)).max()
                 / np.abs(np.asarray(factorized.displacement)).max())
    print(f"exponential: {gaps} (orders {orders}), jacobi against the factorization {same:.1e}, "
          f"largest {np.abs(reference).max():.2g}")
    assert np.all((1.9 <= orders) & (orders <= 2.1)) and gaps[-1] <= 2e-6 and same <= 1e-12


def test_the_coriolis_forces_do_no_work():
    """The cantilever of `cantilever` without damping, generalized-alpha at rho_inf = 1 over 2 (200 steps): its
    numerical energy at most 1e-10 of the energy of the start (measured 1.9e-15), its damping 0 (G does no work), the
    work of f_c in "external" and the softening in "strain" (the balance holds)."""
    mesh, structure = cantilever(damped=False)
    result = dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 2.0, 201)},
                                            settings=dj.analysis.transient_settings(rho_inf=1.0))
    energy = {key: np.asarray(value) for key, value in result.energy.items()}
    start = energy["kinetic"][0] + energy["strain"][0]
    numerical = float(np.abs(energy["numerical"]).max() / start)
    print(f"energy: numerical {numerical:.1e} of the start, external {np.abs(energy['external']).max():.2g}")
    assert numerical <= 1e-10 and np.abs(energy["damping"]).max() == 0.0 and np.abs(energy["external"]).max() > 0.0


def test_the_damping_takes_the_elastic_stiffness():
    """With a spin, the beta K of Rayleigh's damping takes the elastic K, without the softening K_s (which comes of the
    inertia), in the matrix and in its force without a matrix alike: C v against the damping force of the structure on
    the free dofs, measured 3.8e-16 of its largest entry (tolerance 1e-14); C the same at any speed (exact), and equal
    to alpha M + beta K(speed 0) to 1.4e-16 of its largest entry (tolerance 1e-14)."""
    mesh, structure = cantilever()
    params = structure._params(None, "test")
    v = jnp.asarray(np.random.default_rng(0).normal(size=(mesh.n_nodes, 3)))
    v = structure.dofmap.expand(structure.dofmap.restrict(v))
    C = structure.damping()
    force = structure.dofmap.restrict(structure._damping_force(params, v))
    matrix = C @ structure.dofmap.restrict(v)
    gap = float(jnp.abs(force - matrix).max() / jnp.abs(matrix).max())
    rest = {"turn.speed": 0.0}
    assert float(jnp.abs((C - structure.damping(rest)).values).max()) == 0.0
    expected = 0.05 * structure.mass().todense() + 1e-3 * structure.stiffness(rest).todense()
    elastic = float(jnp.abs(C.todense() - expected).max() / jnp.abs(C.values).max())
    print(f"damping: force {gap:.1e}, elastic {elastic:.1e}")
    assert gap <= 1e-14 and elastic <= 1e-14


# ------------------------------------------------------------------------------------- the frequencies of a spin
def on_springs(speed=0.3, E=1e8):
    """A stiff square of side 2 (plane stress, rho 1, m = 4) on isotropic springs of 1 at its four corners (``spring1``:
    omega_0 = 1 rad/s in translation, sqrt(3) in torsion), spinning about its centre."""
    mesh = rectangle(2, 2, lx=2.0, ly=2.0, origin=(-1.0, -1.0))
    corners = np.flatnonzero((np.abs(np.abs(mesh.nodes[:, 0]) - 1.0) < 1e-12)
                             & (np.abs(np.abs(mesh.nodes[:, 1]) - 1.0) < 1e-12))
    mesh = mesh.with_cells("spring1", corners[:, None], element_set="FEET")
    setup = Setup(mesh)
    setup.material("m", E=E, nu=0.3, rho=1.0)
    setup.elements("body", cells=np.arange(4), formulation="plane_stress", thickness=1.0)
    setup.elements("feet", cells="FEET", formulation="spring", x=1.0, y=1.0)
    setup.spin("turn", speed=speed)
    return setup.build()


@pytest.mark.parametrize("method", ["dense", "arnoldi"])
def test_the_campbell_diagram_splits_the_whirls(method):
    """The complex modes of `on_springs` (``modal_analysis(K, M, 3, C=G, symmetric=False)``) at the speeds 0, 0.3,
    0.6: the backward and forward whirls |omega_0 - Omega| and omega_0 + Omega of the translations (in the rotating
    frame of a rotor isotropic about its axis) and the torsion sqrt(3 - Omega^2) (softened, the stiffening by the
    prestress not computed): the largest relative gap measured 1.2e-8 by "dense" and 2.0e-8 by "arnoldi" (the
    elastic modes, 1.5e4 rad/s, and the round-off of a stiffness ratio of 1e8; tolerance 2e-7)."""
    structure = on_springs()
    gaps = []
    for speed in (0.0, 0.3, 0.6):
        values = {"turn.speed": speed}
        modes = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), 3,
                                           C=structure.gyroscopic(values),
                                           settings=dj.analysis.modal_settings(symmetric=False, method=method))
        found = np.sort(np.asarray(modes.eigenvalues).imag)
        expected = np.sort([abs(1.0 - speed), 1.0 + speed, np.sqrt(3.0 - speed ** 2)])
        gaps.append(float(np.abs(found / expected - 1).max()))
    print(f"campbell {method}: {gaps}")
    assert max(gaps) <= 2e-7


def test_the_softening_lowers_the_frequencies():
    """The real modes of K - K_s (``modal_analysis(stiffness({speed}), mass(), n)``, no Coriolis forces): in plane
    K_s = Omega^2 M, so omega(Omega)^2 = omega(0)^2 - Omega^2 for every mode (the 6 lowest of a clamped plane-stress
    plate of 8 x 2 quad4: gap measured 1.6e-14 of the largest omega(0)^2, tolerance 1e-12); a 3D stiff cube on
    isotropic springs (m = 8, k = 8) spinning about (1, 1, 1): its translations across the axis at sqrt(k / m -
    Omega^2), along it at sqrt(k / m) (measured 1.25e-7, the round-off of a stiffness ratio of 1e8; tolerance 1e-6);
    ``jax.vmap`` over 5 speeds equal to the loop (measured 0.0, tolerance 1e-12) and the frequencies decreasing with
    the speed."""
    mesh = rectangle(8, 2, lx=4.0, ly=1.0)
    setup = Setup(mesh)
    setup.material("m", E=100.0, nu=0.3, rho=1.0)
    setup.elements("plate", formulation="plane_stress", thickness=0.5)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.spin("turn", speed=0.0, point=(1.0, 0.3))
    structure = setup.build()
    M = structure.mass()

    def squares(speed):
        return dj.analysis.modal_analysis(structure.stiffness({"turn.speed": speed}), M, 6,
                                          settings=dj.analysis.modal_settings(method="dense")).eigenvalues

    speeds = jnp.linspace(0.0, 0.8, 5)
    swept = jax.vmap(squares)(speeds)
    looped = jnp.stack([squares(s) for s in speeds])
    loop_gap = float(jnp.abs(swept - looped).max() / jnp.abs(looped).max())
    plane = float(jnp.abs(swept - (swept[0] - speeds[:, None] ** 2)).max() / swept[0].max())
    assert loop_gap <= 1e-12 and plane <= 1e-12 and bool(jnp.all(jnp.diff(swept, axis=0) < 0.0))
    cube = box(1, 1, 1, lx=2.0, ly=2.0, lz=2.0, origin=(-1.0, -1.0, -1.0))
    cube = cube.with_cells("spring1", np.arange(8)[:, None], element_set="FEET")
    setup = Setup(cube)
    setup.material("m", E=1e8, nu=0.3, rho=1.0)
    setup.elements("body", cells=[0], formulation="solid")
    setup.elements("feet", cells="FEET", formulation="spring", x=1.0, y=1.0, z=1.0)
    setup.spin("turn", speed=0.0, axis=(1.0, 1.0, 1.0))
    structure = setup.build()
    gaps = []
    for speed in (0.3, 0.6):
        found = np.sqrt(np.asarray(dj.analysis.modal_analysis(
            structure.stiffness({"turn.speed": speed}), structure.mass(), 3,
            settings=dj.analysis.modal_settings(method="dense")).eigenvalues))
        expected = np.array([np.sqrt(1.0 - speed ** 2)] * 2 + [1.0])
        gaps.append(float(np.abs(found / expected - 1).max()))
    print(f"softening: vmap {loop_gap:.1e}, plane {plane:.1e}, cube {gaps}")
    assert max(gaps) <= 1e-6


# ---------------------------------------------------------------------------------------------- 6. the derivatives
def test_the_derivatives_follow_the_speed_rho_and_e():
    """u(b) of the disc of test 2 (cells of 1/16, k b = 0.3), at the node (b, 0): its derivatives in the speed, rho and
    E by ``jax.grad`` of ``static_analysis`` against central finite differences (relative steps 1e-5; measured 7e-11,
    3.1e-9 and 4.4e-9, tolerance 1e-7) and against the derivatives of the exact solution (scipy, central differences
    of it: measured 1.41e-4 for each, the error of the mesh on u(b) itself; tolerance 3e-4)."""
    mesh, structure = disc_case(0.0625)
    node = int(np.flatnonzero((np.abs(mesh.nodes[:, 0] - 1.0) < 1e-12) & (np.abs(mesh.nodes[:, 1]) < 1e-12))[0])
    speed = disc_speed(0.3)
    base = {"turn.speed": speed, "steel.rho": RHO, "steel.E": E}

    def tip(values):
        return dj.analysis.static_analysis(structure, values).displacement[node, 0]

    grads = jax.grad(tip)({key: jnp.asarray(value) for key, value in base.items()})
    exact = {"turn.speed": lambda x: disc_exact(x)[0], "steel.rho": lambda x: disc_exact(speed, rho=x)[0],
             "steel.E": lambda x: disc_exact(speed, E=x)[0]}
    fd_gaps, exact_gaps = {}, {}
    for key, value in base.items():
        h = 1e-5 * value
        fd = (float(tip({**base, key: value + h})) - float(tip({**base, key: value - h}))) / (2 * h)
        closed = (exact[key](value + h) - exact[key](value - h)) / (2 * h)
        fd_gaps[key] = abs(float(grads[key]) / fd - 1)
        exact_gaps[key] = abs(float(grads[key]) / closed - 1)
    print(f"derivatives: finite differences {fd_gaps}, exact {exact_gaps}")
    assert max(fd_gaps.values()) <= 1e-7 and max(exact_gaps.values()) <= 3e-4


@pytest.mark.slow
def test_the_transient_derivative_in_the_speed():
    """A displacement of the tip of the damped cantilever of test 4 at t = 0.5 (100 steps of generalized-alpha), its
    derivative in the speed by ``jax.grad`` (the adjoint of Diffrax, through the LU of the step matrix and its
    transpose) against central finite differences (step 1e-5): measured 3.9e-10 (tolerance 1e-6)."""
    mesh, structure = cantilever()
    tip = int(np.flatnonzero(mesh.nodes[:, 0] == 4.0)[0])

    def moved(speed):
        return dj.analysis.transient_analysis(structure, {"turn.speed": speed}, {"time": jnp.linspace(0.0, 0.5, 101)},
                                              settings=dj.analysis.transient_settings(rho_inf=1.0)
                                              ).displacement[-1, tip, 1]

    derivative = float(jax.grad(moved)(jnp.asarray(0.6)))
    h = 1e-5
    fd = (float(moved(0.6 + h)) - float(moved(0.6 - h))) / (2 * h)
    gap = abs(derivative / fd - 1)
    print(f"transient derivative: {derivative:.6e} against {fd:.6e}, {gap:.1e}")
    assert gap <= 1e-6


# ------------------------------------------------------------------------------------------- 7. spins by region
def two_bodies():
    """A rotor and a stator, disjoint (``combine``: their nodes apart), quad4 in plane stress."""
    return combine({"rotor": rectangle(2, 1, lx=1.0, ly=0.5), "stator": rectangle(2, 1, lx=1.0, ly=0.5,
                                                                                    origin=(0.0, 2.0))})


def test_a_spin_turns_its_own_cells():
    """The rotor of `two_bodies` spins, the stator does not: K_s, G and f_c are zero on the dofs of the stator (exact)
    and those of the rotor equal those of the rotor alone (measured 0.0, tolerance 1e-15 of the largest term); a node
    shared by a cell that spins and one that does not is refused at the build."""
    mesh = two_bodies()

    def built(m, cells):
        setup = Setup(m)
        setup.material("m", E=1000.0, nu=0.3, rho=2.0)
        setup.elements("body", formulation="plane_stress", thickness=1.0)
        setup.spin("turn", cells=cells, speed=3.0, point=(0.2, 0.1))
        return setup.build()

    both, alone = built(mesh, "rotor"), built(rectangle(2, 1, lx=1.0, ly=0.5), None)
    rest = {"turn.speed": 0.0}
    stator = np.concatenate([2 * mesh.node_sets["stator"], 2 * mesh.node_sets["stator"] + 1])
    rotor = np.arange(2 * mesh.node_sets["rotor"].size)
    for name, of in (("K_s", lambda s: s.stiffness(rest).todense() - s.stiffness().todense()),
                     ("G", lambda s: s.gyroscopic().todense()),
                     ("f_c", lambda s: s.load() - s.load(rest))):
        whole, own = np.asarray(of(both)), np.asarray(of(alone))
        if whole.ndim == 2:
            assert np.abs(whole[stator]).max() == 0.0 and np.abs(whole[:, stator]).max() == 0.0, name
            gap = np.abs(whole[np.ix_(rotor, rotor)] - own).max() / np.abs(own).max()
        else:
            assert np.abs(whole[stator]).max() == 0.0, name
            gap = np.abs(whole[rotor] - own).max() / np.abs(own).max()
        assert gap <= 1e-15, (name, gap)
    one = rectangle(2, 1, lx=1.0, ly=0.5)
    setup = Setup(one)
    setup.material("m", E=1000.0, nu=0.3, rho=2.0)
    setup.elements("body", formulation="plane_stress", thickness=1.0)
    setup.spin("turn", cells=[0], speed=3.0)
    with raises(ValueError, "spin 'turn': 2 nodes (e.g. [1, 4]) join its cells to cells of no spin: two frames that "
                            "turn differently do not join"):
        setup.build()


def frames(mesh=None, spin=True):
    """The rotor of `two_bodies` spinning, the stator not (quad4 in plane stress)."""
    setup = Setup(two_bodies() if mesh is None else mesh)
    setup.material("m", E=1000.0, nu=0.3, rho=2.0)
    setup.elements("body", formulation="plane_stress", thickness=1.0)
    if spin:
        setup.spin("turn", cells="rotor", speed=3.0)
    return setup


def test_a_relation_does_not_join_two_frames():
    """A relation between the nodes of the rotor and of the stator is refused at the build, each message checked: a
    constraint between a node of each, a bond of the top of the rotor on the bottom of the stator, a connection of the
    top of the rotor to a node of the stator. Accepted: a constraint within the rotor, a connection of the rotor to a
    pilot node of no cell (any frame), the same relations without the spin."""
    mesh = two_bodies()
    rotor, stator = mesh.node_sets["rotor"], mesh.node_sets["stator"]
    pilot = mesh.with_points("RP", [[0.5, 1.0]])
    joined = ("two frames that turn differently do not join, by a relation either (a node of the fixed part would "
              "turn with the spin); put all its nodes in one frame, or model the interface by a contact whose master "
              "turns")
    cases = [("constraint 'tie'", [0, 6], mesh,
              lambda s: s.constraint("tie", [(rotor[:1], "x", 1.0), (stator[:1], "x", -1.0)])),
             ("bond 'glue'", [3, 6], mesh, lambda s: s.bond("glue", slave="rotor.y1", master="stator.y0")),
             ("connection 'tie'", [3, 6], mesh,
              lambda s: s.connection("tie", nodes="rotor.y1", reference=stator[:1], kind="mean"))]
    for owner, nodes, m, declare in cases:
        setup = frames(m)
        declare(setup)
        with raises(ValueError, f"{owner}: it ties nodes of the spin 'turn' to nodes of no spin (e.g. nodes {nodes}): "
                                f"{joined}"):
            setup.build()
        setup = frames(m, spin=False)
        declare(setup)
        setup.build()
    for m, declare in ((mesh, lambda s: s.constraint("own", [(rotor[:1], "x", 1.0), (rotor[1:2], "x", -1.0)])),
                       (pilot, lambda s: s.connection("tie", nodes="rotor.y1", reference="RP", kind="mean"))):
        setup = frames(m)
        declare(setup)
        setup.build()


def test_a_chain_through_a_pilot_does_not_join_two_frames():
    """A node of no cell with a mass (a pilot) takes the frame of the first spring or relation that reaches it, so that
    a chain through it is checked too, each message checked: in 3D the rotor connected (``kind="mean"``) to a pilot
    that a spring of two nodes ties to the stator (a bearing; it built before, its static computed); in plane
    u_x(pilot) = u_x(rotor), then u_y(stator) = u_x(pilot). Accepted: a mean connection to a free pilot (plane), a
    rigid connection to a held pilot in 3D (its static: 4.3e-4 at most, finite)."""
    rotor = box(2, 2, 1, lx=1.0, ly=1.0, lz=0.2)
    stator = box(2, 2, 1, lx=1.0, ly=1.0, lz=0.2, origin=(2.0, 0.0, 0.0))
    mesh = combine({"rotor": rotor, "stator": stator}).with_points("PILOT", [[0.5, 0.5, 1.0]])
    pilot = int(mesh.node_sets["PILOT"][0])
    near = int(np.flatnonzero(np.abs(mesh.nodes[:, 0] - 2.0) < 1e-12)[0])
    mesh = mesh.with_cells("spring", np.array([[pilot, near]]), element_set="BEARING")
    setup = Setup(mesh)
    setup.material("m", E=1000.0, nu=0.3, rho=1.0)
    setup.elements("b", cells=np.arange(8), formulation="solid")
    setup.elements("bearing", cells="BEARING", formulation="spring", x=10.0, y=10.0, z=10.0)
    setup.connection("rig", nodes="rotor.z1", reference=[pilot], kind="mean")
    setup.displacement("hold", nodes="stator.x1", x=0.0, y=0.0, z=0.0)
    setup.displacement("hub", nodes="rotor.x0", x=0.0, y=0.0, z=0.0)
    setup.spin("turn", cells="rotor", speed=3.0, axis="z")
    with raises(ValueError, f"connection 'rig': it ties nodes of the spin 'turn' to nodes of no spin (e.g. nodes [9, "
                            f"{pilot}]) (node {pilot} has no cell with a mass: it takes the frame of the first spring "
                            "or relation that reaches it, no spin): two frames that turn differently do not join"):
        setup.build()
    plane = two_bodies().with_points("RP", [[0.5, 1.2]])
    pilot = int(plane.node_sets["RP"][0])
    rotor, stator = plane.node_sets["rotor"], plane.node_sets["stator"]
    setup = frames(plane)
    setup.constraint("first", [([pilot], "x", 1.0), (rotor[:1], "x", -1.0)])
    setup.constraint("second", [(stator[:1], "y", 1.0), ([pilot], "x", -1.0)])
    with raises(ValueError, f"constraint 'second': it ties nodes of the spin 'turn' to nodes of no spin (e.g. nodes "
                            f"[{pilot}, {int(stator[0])}]) (node {pilot} has no cell with a mass: it takes the frame "
                            "of the first spring or relation that reaches it, the spin 'turn')"):
        setup.build()
    setup = frames(plane)
    setup.connection("tie", nodes="rotor.y1", reference="RP", kind="mean")
    setup.build()
    solid = box(2, 2, 1, lx=1.0, ly=1.0, lz=0.2).with_points("RP", [[0.5, 0.5, 1.0]])
    setup = Setup(solid)
    setup.material("m", E=1000.0, nu=0.3, rho=1.0)
    setup.elements("b", formulation="solid")
    setup.connection("rig", nodes="z1", reference="RP", kind="rigid")
    setup.displacement("hold", nodes="RP", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
    setup.spin("turn", speed=3.0, axis="z")
    largest = float(np.abs(np.asarray(dj.analysis.static_analysis(setup.build()).displacement)).max())
    assert np.isfinite(largest) and 0.0 < largest <= 1e-3


def test_a_gravity_across_the_axis_is_refused():
    """A gravity across the axis of a spin, on its cells, is refused at the build (in the rotating frame it turns at
    -speed: a load of one period per turn), each message checked: any gravity in plane (the axis is z), in 3D a part
    across the axis of 0.0816 of a gravity of 1.7 (tolerance: 1e-10 of it). Accepted: the gravity of the stator alone,
    and in 3D a gravity along the inclined axis (1, 1, 1)."""
    setup = frames()
    setup.gravity("g", y=-9.81)
    with raises(ValueError, "gravity 'g': an acceleration across the axis of the spin 'turn' on 2 of its cells (e.g. "
                            "cell 0: g = [0.0, -9.81], its part across the axis 9.81): in the rotating frame it turns "
                            "at -speed, a load of one period per turn, not a static one"):
        setup.build()
    setup = frames()
    setup.gravity("g", cells="stator", y=-9.81)
    setup.build()

    def solid(**g):
        setup = Setup(box(2, 1, 1))
        setup.material("m", E=1000.0, nu=0.3, rho=2.0)
        setup.elements("body", formulation="solid")
        setup.spin("turn", speed=1.0, axis=(1.0, 1.0, 1.0))
        setup.gravity("g", **g)
        return setup

    solid(x=-1.0, y=-1.0, z=-1.0).build()
    with raises(ValueError, "gravity 'g': an acceleration across the axis of the spin 'turn' on 2 of its cells (e.g. "
                            "cell 0: g = [-1.0, -1.0, -1.1], its part across the axis 0.0816)"):
        solid(x=-1.0, y=-1.0, z=-1.1).build()


# ----------------------------------------------------------------------------------------------- 8. the refusals
def plate_setup(dimension=2, formulation="plane_stress", rho=True):
    mesh = rectangle(2, 1) if dimension == 2 else box(2, 1, 1)
    setup = Setup(mesh)
    setup.material("m", E=1000.0, nu=0.3, **({"rho": 2.0} if rho else {}))
    setup.elements("body", formulation=formulation, **({"thickness": 1.0} if formulation == "plane_stress" else {}))
    return mesh, setup


def test_the_declaration_refuses_what_it_does_not_compute():
    """The refusals of ``Setup.spin`` and of the build, each message checked: an axis in plane and in axisymmetry, a
    point in axisymmetry (declared, or given to a computation: its derivative is 0 there), a zero axis, no axis in 3D,
    a material without rho, a cell in two spins, point masses in a spin, a spin of springs alone, a zero axis given to
    an analysis."""
    _, setup = plate_setup()
    with raises(ValueError, "spin 'turn': in a plane model the cells turn about z, the normal of the plane (in "
                            "axisymmetry about the axis of the model, y at x = 0): leave axis= out (in plane, 'z' is "
                            "accepted too), got (0, 0, 1)"):
        setup.spin("turn", speed=1.0, axis=(0, 0, 1))
    _, setup = plate_setup(formulation="axisymmetric")
    with raises(ValueError, "leave axis= out (in plane, 'z' is accepted too), got 'y'"):
        setup.spin("turn", speed=1.0, axis="y")
    setup.spin("turn", speed=1.0, point=(0.0, 0.5))
    with raises(ValueError, "spin 'turn': point= in an axisymmetric model, whose axis is that of the model (y, at x = "
                            "0): leave point= out, got [0.0, 0.5]"):
        setup.build()
    _, setup = plate_setup(formulation="axisymmetric")
    setup.spin("turn", speed=1.0, axis="z")
    with raises(ValueError, "spin 'turn': axis= in an axisymmetric model, whose axis is that of the model "
                            "(y, at x = 0; 'z' would be the normal of a plane model): leave axis= out"):
        setup.build()
    _, setup = plate_setup(formulation="axisymmetric")
    setup.spin("turn", speed=1.0)
    axisymmetric = setup.build()
    with raises(ValueError, "load: the value 'turn.point' is zero (in an axisymmetric model the axis of a spin is that "
                            "of the model, y at x = 0: leave the point at the origin), got [0.2, 0.0]"):
        axisymmetric.load({"turn.point": jnp.array([0.2, 0.0])})
    moved = jax.grad(lambda p: axisymmetric.load({"turn.point": p}).sum())(jnp.zeros(2))
    assert float(jnp.abs(moved).max()) == 0.0
    _, setup = plate_setup(3, "solid")
    with raises(ValueError, "spin 'turn': axis= is a nonzero vector, got [0.0, 0.0, 0.0]"):
        setup.spin("turn", speed=1.0, axis=(0.0, 0.0, 0.0))
    with raises(TypeError, "spin 'turn': a spin in 3D needs axis="):
        setup.spin("turn", speed=1.0)
    setup.spin("turn", speed=1.0, axis="z", cells=[0])
    with raises(ValueError, "spin 'other': 1 of its cells turn in the spin 'turn', e.g. [0]; a cell has one spin at "
                            "most (the spins are disjoint)"):
        setup.spin("other", speed=1.0, axis="z", cells=[0, 1])
    _, setup = plate_setup(rho=False)
    setup.spin("turn", speed=1.0)
    with raises(ValueError, "spin 'turn': the materials ['m'] of its cells have no rho"):
        setup.build()
    mesh = rectangle(2, 1).with_cells("mass", np.array([[5]]), element_set="LUMP")
    setup = Setup(mesh)
    setup.material("m", E=1000.0, nu=0.3, rho=2.0)
    setup.elements("body", cells=[0, 1], formulation="plane_stress", thickness=1.0)
    setup.elements("lump", cells="LUMP", formulation="point_mass", mass=1.0)
    setup.spin("turn", speed=1.0)
    with raises(ValueError, "spin 'turn': 1 of its cells are ['point_mass'] (e.g. [2]): a spin of point masses, "
                            "trusses, beams or shells is not in dyna_jax (the inertia of their rotations would need "
                            "its own gyroscopic terms); model these parts with solid or planar cells (a point mass on "
                            "the body: a small solid of its mass). Leaving them out of the spin (cells=) holds only "
                            "for parts that share no node with it"):
        setup.build()
    mesh = rectangle(2, 1).with_cells("spring1", np.array([[0]]), element_set="FOOT")
    setup = Setup(mesh)
    setup.material("m", E=1000.0, nu=0.3, rho=2.0)
    setup.elements("body", cells=[0, 1], formulation="plane_stress", thickness=1.0)
    setup.elements("foot", cells="FOOT", formulation="spring", x=1.0, y=1.0)
    setup.spin("turn", cells="FOOT", speed=1.0)
    with raises(ValueError, "spin 'turn': its cells are springs alone, which have no mass: it turns nothing"):
        setup.build()
    _, setup = plate_setup(3, "solid")
    setup.spin("turn", speed=1.0, axis=(1.0, 0.0, 0.0))
    structure = setup.build()
    with raises(ValueError, "turn.axis"):
        structure.stiffness({"turn.axis": jnp.zeros(3)})


def spinning_plate():
    """A clamped plate of `plate_setup` that spins (speed 2)."""
    _, setup = plate_setup()
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.force("pull", nodes="x1", y=1.0)
    setup.spin("turn", speed=2.0)
    return setup.build()


def test_the_analyses_refuse_what_they_do_not_compute():
    """The refusals of the analyses of a structure that spins, each message checked: the speed and the axis on a path
    (static and transient), rho on a static path, the harmonic and linearized analyses, a reduced model,
    the modal transient (``modes=n``), central differences (unstable at their step: decision, "Central
    differences"), the multigrid of the transient, and a transient with contact (the message names the drive of a
    contact in the fixed frame)."""
    structure = spinning_plate()
    steady = "the spin 'turn' is steady, the same at every"
    with raises(ValueError, steady):
        dj.analysis.static_analysis(structure, None, {"turn.speed": jnp.array([1.0, 2.0])})
    with raises(ValueError, steady):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1.0, 3),
                                                         "turn.speed": jnp.array([1.0, 2.0, 3.0])})
    with raises(ValueError, "the density of the material 'm' enters K - K_s, the stiffness of its cells that spin"):
        dj.analysis.static_analysis(structure, None, {"m.rho": jnp.array([1.0, 2.0])})
    spins = "the structure spins (the spins ['turn'], Setup.spin: its rotating frame, task T06.1), and"
    with raises(ValueError, f"harmonic_analysis: {spins} its forced response in that frame"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": jnp.array([1.0, 2.0])})
    with raises(ValueError, f"linearize: {spins}"):
        dj.analysis.linearize(structure, dj.analysis.static_analysis(structure))
    with raises(ValueError, f"reduce: {spins} a reduced model does not hold its Coriolis forces G"):
        dj.reduction.reduce(jnp.eye(structure.dofmap.n_free)[:, :2], structure)
    with raises(ValueError, f"transient_analysis: {spins} settings modes=n"):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1.0, 3)},
                                       settings=dj.analysis.transient_settings(modes=2))
    with raises(ValueError, f"transient_analysis: {spins} central differences in a rotating frame are not in "
                            "dyna_jax: their Coriolis forces at the half step v_n+1/2 make the stiff modes grow"):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1.0, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    with raises(ValueError, "take scheme='generalized-alpha' (the default) or a solver of Diffrax (scheme='Tsit5')"):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1.0, 3)},
                                       settings=dj.analysis.transient_settings(scheme="central-difference"))
    with raises(ValueError, f"transient_analysis: {spins} its step matrix c_a M + c_v (C + G) + c_u (K - K_s) is not "
                            "symmetric"):
        dj.analysis.transient_analysis(structure, None, {"time": jnp.linspace(0.0, 1.0, 3)},
                                       settings=dj.analysis.transient_settings(preconditioner="multigrid"))
    mesh = rectangle(8, 4, 1.0, 0.5)
    setup = Setup(mesh)
    setup.material("m", E=1000.0, nu=0.3, rho=2.0)
    setup.elements("body", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor")
    setup.spin("turn", speed=1.0)
    contact = setup.build()
    with raises(ValueError, "a transient analysis in a rotating frame with contact is not in dyna_jax (the contacts "
                            "['touch']): model the rotating body in the fixed frame and its contact with the drive "
                            "velocity of the contact (Setup.contact(..., drive='rotation'))"):
        dj.analysis.transient_analysis(contact, None, {"time": jnp.linspace(0.0, 1.0, 3)})


# ------------------------------------------------------------------------------- the public result, the mapping
def test_the_gyroscopic_matrix_passes_the_transformations():
    """``Structure.gyroscopic`` through ``jax.jit``, ``jax.vmap`` (over 3 speeds, equal to the loop: exact),
    ``jax.eval_shape`` and ``repr``; linear in the speed (exact up to the round-off: measured 0.0, tolerance 1e-15)."""
    structure = spinning_plate()
    jitted = jax.jit(lambda w: structure.gyroscopic({"turn.speed": w}).values)
    speeds = jnp.array([0.5, 1.0, 2.0])
    swept = jax.vmap(jitted)(speeds)
    looped = jnp.stack([structure.gyroscopic({"turn.speed": w}).values for w in speeds])
    assert bool(jnp.all(swept == looped))
    assert float(jnp.abs(swept[2] - 4 * swept[0]).max()) <= 1e-15 * float(jnp.abs(swept[2]).max())
    shape = jax.eval_shape(lambda w: structure.gyroscopic({"turn.speed": w}), 1.0)
    assert shape.values.shape == structure.stiffness().values.shape
    assert "SparseMatrix" in repr(structure.gyroscopic())


def test_the_mapping_of_two_spins_reads_back():
    """``to_mapping`` of a setup of two spins (one with its point, one with axis="z") writes the schema SCHEMA and
    ``from_mapping`` reads it back (through JSON): the same mapping and the same matrices (exact)."""
    mesh = two_bodies()
    setup = Setup(mesh)
    setup.material("m", E=1000.0, nu=0.3, rho=2.0)
    setup.elements("body", formulation="plane_stress", thickness=1.0)
    setup.spin("rotor_spin", cells="rotor", speed=3.0, point=(0.5, 0.25))
    setup.spin("stator_spin", cells="stator", speed=-1.0, axis="z")
    mapping = setup.to_mapping()
    assert mapping["schema"] == SCHEMA
    again = Setup.from_mapping(json.loads(json.dumps(mapping)), mesh)
    assert again.to_mapping() == mapping
    for of in (lambda s: s.stiffness().todense(), lambda s: s.gyroscopic().todense(), lambda s: s.load()):
        assert np.array_equal(np.asarray(of(setup.build())), np.asarray(of(again.build())))


# ------------------------------------------------------------------------------------------- 11. GPU and CPU
@pytest.mark.gpu
def test_the_spin_on_the_gpu_equals_the_cpu():
    """The disc of test 2 (cells of 1/16: the static on the GPU by Jacobi's conjugate gradient) and the damped
    cantilever of test 4 (100 steps: the GPU by Jacobi's BiCGStab, the CPU by the LU of the factorization) on both
    devices, to 1e-8 (relative); measured 6.2e-13 (disc) and 7.3e-13 (cantilever) of the largest displacement, on the
    Tesla V100S (15/12)."""
    from devices import gpu_equals_cpu
    mesh, structure = disc_case(0.0625)
    disc_times = gpu_equals_cpu(lambda w: dj.analysis.static_analysis(structure, {"turn.speed": w}).displacement,
                                jnp.asarray(disc_speed(0.3)), rtol=1e-8, atol=1e-8 * 1.8e-2)
    _, beam = cantilever()
    path = {"time": jnp.linspace(0.0, 0.5, 101)}
    beam_times = gpu_equals_cpu(lambda w: dj.analysis.transient_analysis(beam, {"turn.speed": w}, path).displacement,
                                jnp.asarray(0.6), rtol=1e-8, atol=1e-8 * 0.44)
    gaps = [float(np.abs(np.asarray(t["gpu"].result) - np.asarray(t["cpu"].result)).max()
                  / np.abs(np.asarray(t["cpu"].result)).max()) for t in (disc_times, beam_times)]
    print(f"GPU - CPU (of the largest): disc {gaps[0]:.1e}, cantilever {gaps[1]:.1e}; warm GPU "
          f"{disc_times['gpu'].warm_s:.3f} s and {beam_times['gpu'].warm_s:.3f} s, "
          f"CPU {disc_times['cpu'].warm_s:.3f} s and {beam_times['cpu'].warm_s:.3f} s")
