"""The transient analysis with contact (`analysis.transient_analysis`, step I2 of the plan
``docs/plans/2026-11-26-time-integration.md``): every contact of the library in generalized-alpha, the forces
interpolated, the friction and the history in the state (decision ``docs/decisions/2026-11-27-transient-contact.md``).

The references are independent of the library's time integration:

* the oracle ``oracle/transient_contact_2d.py`` (the schemes of the prototype of 26/11 written by hand, its contact a
  law per node, its linear algebra dense, its Woodbury exact): its generalized-alpha with the forces interpolated (the
  variant of the library) on the block of 20 x 10 quad4 posed on its springs on an incline of 20 degrees (mu 0.2 and
  0.3 slide, 0.5 sticks; the rigid block slides with g (sin a - mu cos a)), and thrown (the flight a parabola, the
  impulses of the friction v_x - v_x0 = -mu (g t + v_y - v_y0) while it slides fast, the energy dissipated by the
  friction); the noise of the contact forces at 135 times the explicit step for rho_inf 1, 0.8 and 0.5;
* the wave theory of a bar that hits a rigid plane: the contact lasts 2L/c, its force is rho c v A, the bar leaves at
  -v;
* Hertz's impact of a sphere at low velocity (Johnson, *Contact Mechanics*, 1985, section 11.4): delta_max = (15 m
  v^2 / (16 E* R^1/2))^2/5, F_max = 4/3 E* R^1/2 delta_max^3/2, t_c = 2.9432 delta_max / v (slow);
* the three methods of the contact against each other (the penalty penetrates, the augmented Lagrangian and the
  Lagrange multipliers do not), large sliding against small sliding while the slips are small and against the rigid
  block over several facets (2D; and 3D, slow), one run against two windows (an exact restart with friction), the
  static equilibrium (a start that stays at rest), central differences of the analysis itself (the derivatives).

The cases of large sliding release their compiled programs (``jax.clear_caches``): each compiles a program of its own.
The module runs on the CPU, also in the GPU mode of the tests (the oracle's digits are those of the CPU; the GPU,
Lagrange multipliers through the host: ``test_devices.py``).
"""
import re
import time
from functools import partial

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
import transient_contact_2d as tc
from box import box, rectangle
from disc import combine, disc
from dyna_jax.analysis import _transient_system
from dyna_jax.linalg import factorization

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The implicit step of the oracle's block: 1e-4 s, 135 times its explicit stable step.
STEP = 1e-4
#: The friction coefficients of the incline: 0.2 and 0.3 slide (tan 20 degrees = 0.364), 0.5 sticks.
MUS = (0.2, 0.3, 0.5)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def block(*, friction=True, method="penalty"):
    """The block of the oracle in the library: its mesh, polymer and gravity "weight" (`tc.block`), the damping
    C = `tc.BETA` K ("rayleigh"), the rigid ground y = 0 ("ground") and the contact "touch" of its bottom face (the
    penalty of the oracle, `tc.PENALTY`; Coulomb's friction, its coefficient the value "touch.friction")."""
    mesh = rectangle(20, 10, tc.L, tc.H)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=tc.E, nu=tc.NU, rho=tc.RHO)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-tc.G)
    setup.damping(stiffness=tc.BETA)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="ground", penalty=None if method == "lagrange" else tc.PENALTY,
                  method=method, friction=0.3 if friction else None)
    return setup.build()


def lumped(**kwargs):
    """The settings of the cases of the oracle: its lumped mass."""
    return dj.analysis.transient_settings(mass="lumped", **kwargs)


@pytest.fixture(scope="module")
def oracle():
    """The oracle's block, K, its lumped masses m [n], the penalties k [p], the load of the incline and the block posed
    on its springs there (every pair closed and stuck, anchored at the declared positions: the start of the incline,
    given to the library as data)."""
    blk = tc.block()
    K, m = tc.matrices(blk)
    k = tc.stiffness(blk)
    load = blk.structure.load(tc.tilted())
    u_rest = tc.posed(blk, K, k, load)
    start = {"displacement": u_rest.reshape(-1, 2), "velocity": jnp.zeros((blk.n_nodes, 2))}
    return blk, K, m, k, load, u_rest, start


def centre(m, field, axis):
    """The centre of mass of nodal fields [..., n_nodes, 2] along x (0) or y (1)."""
    return tc.centre(m, np.asarray(field).reshape(np.shape(field)[:-2] + (-1,)), axis)


def weight(m, alpha=tc.ALPHA):
    """The weight of the block on the ground, m g cos(alpha)."""
    return float(np.sum(m[0::2])) * tc.G * np.cos(alpha)


@pytest.fixture(scope="module")
def incline(oracle):
    """The incline of 40 ms at `STEP` (400 steps) for the three `MUS` (``jax.vmap`` over the friction: one
    compilation), by the library and by the oracle's generalized-alpha with the forces interpolated, rho_inf 0.5."""
    blk, K, m, k, load, u_rest, start = oracle
    n = int(round(0.04 / STEP))
    t = jnp.linspace(0.0, n * STEP, n + 1)
    values = {**tc.tilted(), "touch.friction": jnp.asarray(MUS)}
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=lumped()),       # vmap maps the keywords
                   in_axes=(None, {**dict.fromkeys(tc.tilted()), "touch.friction": 0}, None, None))
    tic = time.perf_counter()
    result = run(block(), values, {"time": t}, start)
    jax.block_until_ready(result.displacement)
    duration = time.perf_counter() - tic
    s0 = jax.vmap(lambda mu: tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), load, mu, tc.BETA))(jnp.asarray(MUS))
    _, (states, _, _, converged) = jax.vmap(lambda s, mu: tc.generalized_alpha(
        blk, K, m, k, s, load, mu, tc.BETA, STEP, 0.5, n_steps=n, interpolated=True))(s0, jnp.asarray(MUS))
    assert np.all(np.asarray(converged))                     # every Newton of the oracle met its tolerance
    return t, result, states, duration


@pytest.mark.slow
def test_the_incline_against_the_oracle(oracle, incline):
    """The block posed on the incline at 135 times the explicit step: the library equals the oracle's generalized-alpha
    with the forces interpolated to round-off at every step (displacements within 1e-9 mm: measured 1.6e-10, 5.8e-11
    and 5.7e-19 mm), so does the energy dissipated by the friction (5e-7: the same law, Sum |t . Delta s|); its centre
    slides as the rigid block (mu 0.2 within 1e-4 of the travel, measured 3.3e-5; 0.3 within 1e-3, measured 3.0e-4:
    the block vibrates on its springs while it slides) or sticks (0.5: 1.6e-19 mm in 40 ms, every pair stuck at every
    instant); the closed pairs slide at the end of the sliding cases, and the normal force stays within 5 % of the
    weight (at 0.5: 1e-12 of it)."""
    blk, K, m, k, load, u_rest, start = oracle
    t, result, states, _ = incline
    assert np.all(np.asarray(result.status == dfx.RESULTS.successful))
    u = np.asarray(result.displacement)                                       # [3, n_t, n_nodes, 2]
    gap = np.abs(u[:, 1:].reshape(3, u.shape[1] - 1, -1) - np.asarray(states.u)).max(axis=(1, 2))
    np.testing.assert_array_less(gap, 1e-9)
    x = centre(m, u, 0)
    for i, mu in enumerate(MUS):
        travel = x[i, -1] - x[i, 0]
        theory = 0.5 * max(tc.G * (np.sin(tc.ALPHA) - mu * np.cos(tc.ALPHA)), 0.0) * float(t[-1]) ** 2
        status = np.asarray(result.contact.status[i, 1:])
        normal = np.asarray(result.contact.force[i, 1:, :, 1]).sum(-1) / weight(m)
        if mu < 0.4:
            assert abs(travel / theory - 1.0) < (1e-4 if mu == 0.2 else 1e-3)
            assert np.all(status[-1] == 2)
            np.testing.assert_array_less(np.abs(normal - 1.0), 0.05)
        else:
            assert abs(travel) < 1e-12
            assert np.all(status == 1)
            np.testing.assert_array_less(np.abs(normal - 1.0), 1e-12)
    rubbed = np.asarray(states.friction[:, -1])
    np.testing.assert_allclose(np.asarray(result.energy["friction"][:2, -1]), rubbed[:2], rtol=5e-7)
    assert abs(float(result.energy["friction"][2, -1])) < 1e-20


@pytest.mark.slow
def test_the_noise_of_rho_inf_at_135_times_the_explicit_step(oracle):
    """The default rho_inf = 0.5, confirmed on the library (the incline at mu = 0.3, 40 ms in 400 steps of 135 times
    the explicit step; decision of 26/11, its table on the oracle): rho_inf = 1 and 0.8 chatter (the pairs open and
    close from a step to the next, every pair open at some step: the normal force up to 20 to 29 times the weight,
    measured, the travel off by 1e-3 to 5e-2, chaotic from a run to the next; the oracle's 41 and 13 times), 0.5 is
    clean (the normal force within 2 % of the weight, the travel within 1e-3, measured 3.0e-4 as the oracle)."""
    blk, K, m, k, load, u_rest, start = oracle
    n = int(round(0.04 / STEP))
    t = jnp.linspace(0.0, n * STEP, n + 1)
    values = {**tc.tilted(), "touch.friction": 0.3}
    theory = 0.5 * tc.G * (np.sin(tc.ALPHA) - 0.3 * np.cos(tc.ALPHA)) * float(t[-1]) ** 2
    rows = {}
    for rho in (1.0, 0.8, 0.5):
        r = dj.analysis.transient_analysis(block(), values, {"time": t}, start, settings=lumped(rho_inf=rho))
        x = centre(m, r.displacement, 0)
        normal = np.asarray(r.contact.force[1:, :, 1]).sum(-1) / weight(m)
        rows[rho] = (abs((x[-1] - x[0]) / theory - 1.0), normal.min(), normal.max())
    for rho in (1.0, 0.8):
        assert rows[rho][1] == 0.0 and rows[rho][2] > 10.0
    assert 0.95 < rows[0.5][1] and rows[0.5][2] < 1.05 and rows[0.5][0] < 1e-3


@pytest.fixture(scope="module")
def throw(oracle):
    """The block thrown from 1 mm at (300, -150) mm/s, mu = 0.3, 10 ms at `STEP` (the flight, the landing at 5.63 ms,
    the first impact), by the library and by the oracle (generalized-alpha, the forces interpolated, rho_inf 0.5)."""
    blk, K, m, k, *_ = oracle
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)
    n = 100
    t = jnp.linspace(0.0, n * STEP, n + 1)
    start = {"displacement": u0.reshape(-1, 2), "velocity": v0.reshape(-1, 2)}
    result = dj.analysis.transient_analysis(block(), None, {"time": t}, start, settings=lumped())
    s0 = tc.start(blk, K, m, k, u0, v0, gravity, 0.3, tc.BETA)
    _, (states, _, _, converged) = tc.generalized_alpha(blk, K, m, k, s0, gravity, 0.3, tc.BETA, STEP, 0.5,
                                                        n_steps=n, interpolated=True)
    assert np.all(np.asarray(converged))
    return t, result, states


@pytest.mark.slow
def test_the_throw_flies_lands_and_follows_the_oracle(oracle, throw):
    """The thrown block flies a parabola to round-off (1e-10 mm, measured 1.4e-11), lands and bounces as the oracle
    (the displacements within 1e-8 mm up to 10 ms, measured 1.3e-9: the impacts close and open the pairs at the same
    steps); the energy balance: the library's energy dissipated by the friction equals the oracle's (5e-6), the
    numerical dissipation of generalized-alpha is never negative (1e-12 of the energy) and the parts sum to the energy
    of the start and the work of the gravity."""
    blk, K, m, k, *_ = oracle
    t, result, states = throw
    u = np.asarray(result.displacement)
    assert np.abs(u[1:].reshape(u.shape[0] - 1, -1) - np.asarray(states.u)).max() < 1e-8
    times = np.asarray(t)
    landing = (tc.V0[1] + np.sqrt(tc.V0[1] ** 2 + 2 * tc.G * tc.LIFT)) / tc.G
    flight = times < landing - STEP
    parabola = tc.LIFT + tc.V0[1] * times - 0.5 * tc.G * times ** 2
    assert np.abs(centre(m, u, 1) - parabola)[flight].max() < 1e-10
    assert np.all(np.asarray(result.contact.status[flight]) == 0)
    energy = {key: np.asarray(value) for key, value in result.energy.items()}
    np.testing.assert_allclose(energy["friction"][-1], float(states.friction[-1]), rtol=5e-6)
    first = 0.5 * float(np.sum(np.asarray(m) * np.asarray(tc.thrown(blk)[1]) ** 2))
    assert energy["numerical"].min() > -1e-10 * first           # the round-off of the flight: -6.6e-12
    total = sum(energy[key] for key in ("kinetic", "strain", "contact", "damping", "friction", "numerical"))
    np.testing.assert_allclose(total, first + energy["external"], rtol=1e-12)


@pytest.mark.slow
def test_the_whole_throw_its_impulses_and_its_stop(oracle):
    """The whole throw (150 ms, 1500 steps of 135 times the explicit step): while the block slides fast (v_x > 30
    mm/s), every closed pair slides backward with mu N, so that v_x - v_x0 = -mu (g t + v_y - v_y0) at every instant
    (1e-6 mm/s, measured 4.6e-7: the identity holds for the scheme, the boundary terms of generalized-alpha cancel when
    every closed pair slides); the library follows the oracle through the first bounces (50 ms, within 1e-5 mm,
    measured 3.1e-7; later the bounces are chaotic, the Newton steps of the oracle and of the library converge by
    other paths: 3.5e-4 mm at 86 ms, where the oracle's Newton misses its tolerance), and the block stops between 80
    and 95 ms (86.0:
    generalized-alpha at that step takes the vibrations of the impacts that keep it bouncing in explicit, 117 ms)."""
    blk, K, m, k, *_ = oracle
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)
    n = 1500
    t = jnp.linspace(0.0, n * STEP, n + 1)
    start = {"displacement": u0.reshape(-1, 2), "velocity": v0.reshape(-1, 2)}
    result = dj.analysis.transient_analysis(block(), None, {"time": t}, start, settings=lumped())
    s0 = tc.start(blk, K, m, k, u0, v0, gravity, 0.3, tc.BETA)
    _, (states, _, _, converged) = tc.generalized_alpha(blk, K, m, k, s0, gravity, 0.3, tc.BETA, STEP, 0.5,
                                                        n_steps=n, interpolated=True)
    times = np.asarray(t[1:])
    trusted = times < 0.05
    assert np.all(np.asarray(converged)[trusted])
    u = np.asarray(result.displacement[1:]).reshape(n, -1)
    assert np.abs(u - np.asarray(states.u))[trusted].max() < 1e-5
    v_x, v_y = centre(m, result.velocity[1:], 0), centre(m, result.velocity[1:], 1)
    fast = v_x > 30.0
    impulses = v_x - tc.V0[0] + 0.3 * (tc.G * times + v_y - tc.V0[1])
    assert np.abs(impulses[fast]).max() < 1e-6
    stop = times[np.argmax(v_x < 0.5)]
    assert 0.080 < stop < 0.095


def bar(*, cells=100, method="penalty"):
    """A steel bar of 100 x 1 mm in plane stress, nu = 0 (a 1D wave, c = sqrt(E / rho)), of ``cells`` quad4 along its
    length, thrown at -1000 mm/s ("throw") against the rigid plane x = 0 ("wall") that its end x0 touches."""
    mesh = rectangle(cells, 1, 100.0, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e3, nu=0.0, rho=7.85e-9)
    setup.elements("bar", formulation="plane_stress")
    setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), x=-1000.0)
    setup.rigid("wall", point=(0.0, 0.0), normal=(1.0, 0.0))
    setup.contact("hit", slave="x0", master="wall", method=method)
    return setup.build()


@pytest.mark.slow
def test_a_bar_against_a_rigid_plane():
    """A bar that hits a rigid plane end on (100 cells, steps of half the time a wave crosses a cell, the consistent
    mass, rho_inf 0.5): the contact lasts 2L/c (within 1 %, measured -0.25 %), its force is rho c v A while it lasts
    (the mean of its middle 60 % within 1e-5, measured 1e-7, and its scatter within 1e-4, measured 3.6e-6), the impulse
    is the change of the momentum of the bar (1e-9) and the bar leaves at v (within 1.5 %, measured -0.9 %: what the
    waves of the discrete bar keep after the rebound, of the first order in the cell)."""
    E, rho, L, v = 210e3, 7.85e-9, 100.0, 1000.0
    c = np.sqrt(E / rho)
    dt = 0.5 * (L / 100) / c
    n = int(np.ceil(4 * L / c / dt))
    t = jnp.linspace(0.0, n * dt, n + 1)
    structure = bar()
    result = dj.analysis.transient_analysis(structure, None, {"time": t})
    times = np.asarray(t)
    F = np.asarray(result.contact.force[:, :, 0]).sum(-1)
    on = np.flatnonzero(F > 1e-6 * rho * c * v)
    duration = times[on[-1]] - times[on[0]] + dt
    assert abs(duration / (2 * L / c) - 1.0) < 0.01
    middle = (times > 0.2 * 2 * L / c) & (times < 0.8 * 2 * L / c)
    force = rho * c * v * 1.0
    assert abs(F[middle].mean() / force - 1.0) < 1e-5
    assert F[middle].std() / force < 1e-4
    masses = np.asarray(structure.dofmap.expand(structure.mass(lumped=True).diagonal()))[:, 0]   # rows of M

    def momentum(k):
        return float(np.sum(masses * np.asarray(result.velocity[k, :, 0])))

    impulse = np.sum(0.5 * (F[1:] + F[:-1]) * np.diff(times))
    np.testing.assert_allclose(impulse, momentum(-1) - momentum(0), rtol=1e-9)
    assert abs(momentum(-1) / np.sum(masses) / v - 1.0) < 0.015


@pytest.mark.slow
def test_the_hertz_impact_at_low_velocity():
    """A hemisphere of radius 1 (axisymmetric, the quarter disc of `meshes/disc.py`, h = a / 10) dropped at low
    velocity (v / c = 4e-4, the contact 18 times R / c: Hertz's quasi-static impact) on a rigid plane, the penalty 100:
    Hertz's largest force within 5 % (measured +3.1 %), its duration within 4 % (-2.5 %: the mesh a little stiffer
    than the sphere, as in `test_hertz.py`), the largest force at half the contact (2 %), and the hemisphere leaves at
    v within 1e-3 (1.3e-4: the impact elastic, a little energy left in its vibrations)."""
    E, nu, R, rho = 1000.0, 0.3, 1.0, 1e-9
    a = 0.05 * R
    modulus = E / (1 - nu ** 2)
    mass = 2.0 / 3.0 * np.pi * R ** 3 * rho
    delta = a ** 2 / R
    v = np.sqrt(delta ** 2.5 * 16 * modulus * np.sqrt(R) / (15 * mass))
    largest = 4.0 / 3.0 * modulus * np.sqrt(R) * delta ** 1.5
    lasting = 2.9432 * delta / v
    mesh = disc(R, a / 10, fine=1.5 * a)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=nu, rho=rho)
    setup.elements("ball", formulation="axisymmetric")
    setup.displacement("symmetry", nodes="AXIS", x=0.0)
    setup.initial_velocity("drop", nodes=np.arange(mesh.n_nodes), y=-v)
    setup.rigid("floor", point=(0.0, -R), normal=(0.0, 1.0))
    setup.contact("touch", slave="ARC", master="floor", penalty=100.0)
    structure = setup.build()
    dt = lasting / 200
    n = int(np.ceil(1.3 * lasting / dt))
    t = jnp.linspace(0.0, n * dt, n + 1)
    result = dj.analysis.transient_analysis(structure, None, {"time": t})
    times = np.asarray(t)
    F = np.asarray(result.contact.force[:, :, 1]).sum(-1)
    on = np.flatnonzero(F > 1e-6 * largest)
    assert abs(F.max() / largest - 1.0) < 0.05
    assert abs((times[on[-1]] - times[on[0]] + dt) / lasting - 1.0) < 0.04
    assert abs(times[np.argmax(F)] / (0.5 * lasting) - 1.0) < 0.02
    masses = np.asarray(structure.dofmap.expand(structure.mass(lumped=True).diagonal()))[:, 1]
    assert abs(np.sum(np.asarray(result.velocity[-1, :, 1]) * masses) / np.sum(masses) / v - 1.0) < 1e-3


@pytest.mark.slow
def test_the_three_methods_on_the_incline(oracle):
    """The block posed on the incline (100 steps of 135 times the explicit step), mu 0.2 (slides) and 0.5 (sticks):
    the penalty, the augmented Lagrangian and the Lagrange multipliers slide alike (their travels within 3e-4 of each
    other's, measured 1.2e-4: the block starts to slide on springs of another compliance, and vibrates; 7e-7 after
    40 ms; each within 1e-3 of the rigid block's), the penalty penetrating by the weight over its springs (about 6e-7
    mm), the augmented Lagrangian by less than contact_tol times h (1e-4 mm) and the Lagrange multipliers to
    round-off; at 0.5 the exact contacts give up the elastic slip of the springs of the posed start (the block moves
    back by 1.7e-7 and 2.0e-7 mm, within 5e-7; the penalty by 3e-20; with the Lagrange multipliers some pairs slide in
    the first five steps while they do) and every pair sticks at the end; the exact contacts agree within contact_tol
    times h (1e-4 mm, measured 8.8e-6)."""
    blk, K, m, k, load, u_rest, start = oracle
    t = jnp.linspace(0.0, 100 * STEP, 101)
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=lumped()),
                   in_axes=(None, {**dict.fromkeys(tc.tilted()), "touch.friction": 0}, None, None))
    values = {**tc.tilted(), "touch.friction": jnp.asarray([0.2, 0.5])}
    out = {method: run(block(method=method), values, {"time": t}, start)
           for method in ("penalty", "augmented", "lagrange")}
    travel = {method: centre(m, r.displacement[:, -1], 0) - centre(m, r.displacement[:, 0], 0)
              for method, r in out.items()}
    for method, r in out.items():
        assert np.all(np.asarray(r.status == dfx.RESULTS.successful))
        assert abs(travel[method][0] / travel["penalty"][0] - 1.0) < 3e-4
        rigid = 0.5 * tc.G * (np.sin(tc.ALPHA) - 0.2 * np.cos(tc.ALPHA)) * float(t[-1]) ** 2
        assert abs(travel[method][0] / rigid - 1.0) < 1e-3
        assert abs(travel[method][1]) < 5e-7
        assert np.all(np.asarray(r.contact.status[1, -1]) == 1)
        closed = np.asarray(r.contact.status[:, 1:]) > 0
        depth = np.max(np.where(closed, -np.asarray(r.contact.gap[:, 1:]), 0.0))
        bound = {"penalty": 1e-6, "augmented": 1e-4, "lagrange": 1e-12}[method]
        assert depth < bound
        if method == "penalty":
            assert depth > 1e-7
    gap = jnp.max(jnp.abs(out["augmented"].displacement - out["lagrange"].displacement))
    assert float(gap) < 1e-4 * 1.0                       # contact_tol times h: the augmented Lagrangian's accuracy


@pytest.mark.slow
def test_an_exact_restart_with_friction(oracle):
    """Two windows of the sliding incline (mu 0.3) equal one run to round-off (1e-12 mm, measured 1.7e-13: the first
    step of a solve and a step of its loop are programs of their own, rounded apart): the state holds the slips of the
    friction, the forces F_n and the energies (the friction dissipated within 1e-15 N mm)."""
    blk, K, m, k, load, u_rest, start = oracle
    t = jnp.linspace(0.0, 100 * STEP, 101)
    values = {**tc.tilted(), "touch.friction": 0.3}
    structure = block()
    whole = dj.analysis.transient_analysis(structure, values, {"time": t}, start, settings=lumped())
    first = dj.analysis.transient_analysis(structure, values, {"time": t[:51]}, start, settings=lumped())
    state = jax.tree.map(lambda a: a[-1], first.state)
    assert set(state.history) == {"applied", "energy", "contact", "contact_step"}
    second = dj.analysis.transient_analysis(structure, values, {"time": t[50:]}, state, settings=lumped())
    assert float(jnp.max(jnp.abs(second.displacement - whole.displacement[50:]))) < 1e-12
    assert float(jnp.max(jnp.abs(second.energy["friction"] - whole.energy["friction"][50:]))) < 1e-15
    np.testing.assert_array_equal(np.asarray(second.contact.status), np.asarray(whole.contact.status[50:]))


@pytest.mark.slow
def test_the_derivatives_through_the_friction(oracle):
    """The travel of the sliding block after 20 steps (mu 0.3) differentiated in mu and in the penalty: ``jax.grad``
    (the implicit derivative of each equilibrium inside Diffrax's checkpointed adjoint, its BiCGStab transposed with
    the transposed preconditioner) against central differences (1e-6, measured 4e-11 in mu), ``"forward"`` (jvp)
    equal to the gradient (1e-10)."""
    blk, K, m, k, load, u_rest, start = oracle
    t = jnp.linspace(0.0, 20 * STEP, 21)
    structure = block()
    weights = jnp.asarray(m[0::2]) / jnp.sum(m[0::2])

    def travel(x, key, derivatives="reverse"):
        values = {**tc.tilted(), "touch.friction": 0.3, key: x}
        r = dj.analysis.transient_analysis(structure, values, {"time": t}, start,
                                           settings=lumped(derivatives=derivatives))
        return jnp.sum((r.displacement[-1, :, 0] - r.displacement[0, :, 0]) * weights)

    for key, x0, tolerance in (("touch.friction", 0.3, 1e-6), ("touch.penalty", 10.0, 1e-4)):
        gradient = jax.grad(travel)(jnp.asarray(x0), key)
        h = 1e-3 * x0
        differences = (travel(x0 + h, key) - travel(x0 - h, key)) / (2 * h)
        assert abs(float(gradient / differences) - 1.0) < tolerance
        forward = jax.jvp(lambda x: travel(x, key, "forward"), (jnp.asarray(x0),), (jnp.asarray(1.0),))[1]
        assert abs(float(forward / gradient) - 1.0) < 1e-10


@pytest.mark.slow
def test_woodbury_against_the_conjugate_gradient_alone(oracle, monkeypatch):
    """Woodbury's preconditioner on the contact dofs (the frictionless penalty, the conjugate gradient: the block posed
    on its 21 springs, pushed along the ground by a twentieth of its weight, 20 steps): the same motion as the step
    matrix alone (1e-10 mm) for less than half its host solves (measured 6.7 per step against 22.9: 1 iteration of the
    conjugate gradient per solve against 12 to 16)."""
    blk, K, m, k, *_ = oracle
    posed = tc.posed(blk, K, k, blk.structure.load({"weight.x": 0.0, "weight.y": -tc.G}))
    start = {"displacement": posed.reshape(-1, 2), "velocity": jnp.zeros((blk.n_nodes, 2))}
    t = jnp.linspace(0.0, 20 * STEP, 21)
    values = {"weight.x": 0.05 * tc.G}
    calls = []
    solve = factorization._solve_host

    def counted(trans, handles, b):
        calls.append(1)
        return solve(trans, handles, b)

    monkeypatch.setattr(factorization, "_solve_host", counted)
    runs = {}
    for woodbury in (True, False):
        if not woodbury:
            monkeypatch.setattr(_transient_system._StructureSystem, "_woodbury", lambda self: False)
        calls.clear()                       # a new structure: a new trace (the program of the first is cached)
        runs[woodbury] = dj.analysis.transient_analysis(block(friction=False), values, {"time": t}, start,
                                                        settings=lumped())
        jax.block_until_ready(runs[woodbury].displacement)
        runs[woodbury] = (runs[woodbury], len(calls))
    assert float(jnp.max(jnp.abs(runs[True][0].displacement - runs[False][0].displacement))) < 1e-10
    assert runs[True][1] < 0.5 * runs[False][1]
    assert np.all(np.asarray(runs[True][0].contact.status[1:]) == 2)        # every pair closed (sliding: no friction)


def sliding_block(sliding, *, solid=False, method="penalty", stiff=5e3):
    """``(mesh, structure)``: a polymer block (10 x 5 mm of 10 x 5 quad4; 4 x 3 x 1 mm of 4 x 3 x 1 hex8) on a stiff
    plate (E ``stiff``, 100 times the block's; 1 mm cells, 40 x 2 mm, 20 x 5 x 1 mm, held at its bottom), the contact
    "touch" of the block's bottom on the plate's top in ``sliding`` with friction 0.2, under a gravity turned by 30
    degrees (the block slides along x with g (sin 30 - 0.2 cos 30) = 3206 mm/s^2), damping C = 2e-6 K. With a plate
    1000 times stiffer than the block, BiCGStab preconditioned by the step matrix did not converge in 3D (the springs
    of the penalty, 10 times the plate's cells, are 1e4 times the block's)."""
    alpha = np.deg2rad(30.0)
    if solid:
        plate, body = box(20, 5, 1, 20.0, 5.0, 1.0, origin=(-3.0, -1.0, -1.0)), box(4, 3, 1, 4.0, 3.0, 1.0)
        top, bottom, gravity = "z1", "z0", {"x": tc.G * np.sin(alpha), "y": 0.0, "z": -tc.G * np.cos(alpha)}
        held = {"x": 0.0, "y": 0.0, "z": 0.0}
    else:
        plate, body = rectangle(40, 2, 40.0, 2.0, origin=(-5.0, -2.0)), rectangle(10, 5, 10.0, 5.0)
        top, bottom, gravity = "y1", "y0", {"x": tc.G * np.sin(alpha), "y": -tc.G * np.cos(alpha)}
        held = {"x": 0.0, "y": 0.0}
    mesh = combine({"PLATE": plate, "BLOCK": body})
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=50.0, nu=0.3, rho=1.2e-9)
    setup.assign("polymer", cells="BLOCK")
    setup.material("steel", E=stiff, nu=0.3, rho=7.8e-9)
    setup.assign("steel", cells="PLATE")
    if not solid:
        setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes=f"PLATE.{bottom}", **held)
    setup.gravity("weight", **gravity)
    setup.damping(stiffness=2e-6)
    setup.contact("touch", slave=f"BLOCK.{bottom}", master=f"PLATE.{top}", friction=0.2, sliding=sliding, method=method)
    return mesh, setup.build()


@pytest.mark.slow
def test_large_sliding_in_2d():
    """The block sliding on the plate over 2.6 facets of the master in 40 ms (200 steps): in large sliding its
    travel is the rigid block's (1e-5, measured 1.1e-7: the plate is flat and stiff) and its contact points move along
    the master (the facets of the history 2 to 3 cells on); while it slides less than half a facet, large sliding
    equals small sliding (1e-9 mm, measured 1.0e-10); a restart from an instant (a new search of the candidates)
    equals the run to round-off (1e-10). Releases its compiled programs."""
    jax.clear_caches()
    t = jnp.linspace(0.0, 0.04, 201)
    runs = {}
    for sliding in ("small", "large"):
        mesh, structure = sliding_block(sliding)
        runs[sliding] = dj.analysis.transient_analysis(structure, None, {"time": t}, settings=lumped())
    nodes = np.asarray(mesh.node_sets["BLOCK"])
    x = {key: np.asarray(r.displacement[:, nodes, 0]).mean(-1) for key, r in runs.items()}
    accel = tc.G * (np.sin(np.deg2rad(30.0)) - 0.2 * np.cos(np.deg2rad(30.0)))
    assert abs(x["large"][-1] / (0.5 * accel * 0.04 ** 2) - 1.0) < 1e-5
    early = x["large"] < 0.5
    assert np.abs(x["large"] - x["small"])[early].max() < 1e-9
    facets = np.asarray(runs["large"].state.history["contact"][0].facet)          # [n_t, P], exact floats
    np.testing.assert_array_equal(facets, np.round(facets))
    moved = facets[-1] - facets[0]
    assert np.all((moved >= 2) & (moved <= 3))
    later = dj.analysis.transient_analysis(structure, None, {"time": t[100:]},
                                           jax.tree.map(lambda a: a[100], runs["large"].state), settings=lumped())
    assert float(jnp.max(jnp.abs(later.displacement - runs["large"].displacement[100:]))) < 1e-10
    jax.clear_caches()


@pytest.mark.slow
def test_large_sliding_in_3d():
    """The hex8 block sliding on the hex8 plate in large sliding (30 ms, 150 steps): its travel is the rigid block's
    within 1e-4 (measured 8.1e-8 on a block of 6 x 4 x 2 cells) and its contact points move along the master. Releases
    its compiled programs."""
    jax.clear_caches()
    t = jnp.linspace(0.0, 0.03, 151)
    mesh, structure = sliding_block("large", solid=True)
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, settings=lumped())
    nodes = np.asarray(mesh.node_sets["BLOCK"])
    x = np.asarray(result.displacement[:, nodes, 0]).mean(-1)
    accel = tc.G * (np.sin(np.deg2rad(30.0)) - 0.2 * np.cos(np.deg2rad(30.0)))
    assert abs(x[-1] / (0.5 * accel * 0.03 ** 2) - 1.0) < 1e-4
    facets = np.asarray(result.state.history["contact"][0].facet)
    assert np.all(facets[-1] != facets[0])
    jax.clear_caches()


def pressed(friction=0.3, method="penalty"):
    """A polymer block (with rho) 1 x 0.5 of 8 x 4 quad4 pressed by 1e-3 onto the rigid line y = 0 by its top
    ("press", its x held) and pushed sideways by a force on its side x1 ("push"), the contact "touch" of its bottom
    with ``friction``: a body held by its displacements, whose static equilibrium starts a transient analysis."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3, rho=1e-9)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.force("push", nodes="x1", x=-0.05, total=True)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", friction=friction, method=method)
    return setup.build()


@pytest.mark.parametrize("method", [pytest.param("penalty", marks=pytest.mark.slow),
                                    pytest.param("augmented", marks=pytest.mark.slow), "lagrange"])
def test_a_static_start_with_contact_stays_at_rest(method):
    """A block pressed and pushed, its static equilibrium (the slips of the friction and the multipliers in
    ``StaticResult.state``) the start of a transient analysis under the same loads: it stays at rest (its
    displacements within 1e-9 of the largest; the augmented Lagrangian within contact_tol times h, its multipliers
    found again in the first step: measured 2.4e-7 mm, h = 0.125 mm), its contact state is the static one, at the start
    (computed from the state of the end of the static increment: the slips, the energy of the springs) and at the end
    (pressures within 1e-6; the augmented Lagrangian 1e-3 at the end, 1e-2 at the start, measured 2.6e-3: there the law
    with the multipliers of the end, <L - k g>, not L itself)."""
    structure = pressed(method=method)
    static = dj.analysis.static_analysis(structure)
    t = jnp.linspace(0.0, 1e-4, 11)
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, static)
    assert np.all(np.asarray(result.status == dfx.RESULTS.successful))
    size = float(jnp.max(jnp.abs(static.displacement)))
    bound = 1e-4 * 0.125 if method == "augmented" else 1e-9 * size
    assert float(jnp.max(jnp.abs(result.displacement - static.displacement))) < bound
    for k, augmented in ((0, 1e-2), (-1, 1e-3)):      # the start (from the state of the end of the static), the end
        np.testing.assert_allclose(np.asarray(result.contact.pressure[k]), np.asarray(static.contact.pressure),
                                   rtol=augmented if method == "augmented" else 1e-6,
                                   atol=1e-9 * float(jnp.max(static.contact.pressure)))
    np.testing.assert_allclose(np.asarray(result.contact.slip[0]), np.asarray(static.contact.slip), rtol=1e-9,
                               atol=1e-12)
    np.testing.assert_allclose(float(result.energy["contact"][0]), float(static.contact.energy),
                               rtol=1e-2 if method == "augmented" else 1e-9)


@pytest.mark.slow
def test_observe_the_contact_and_throw_false(oracle):
    """``observe`` reads the `ContactState` of an instant (``r.contact``) as the result gives it; a step whose
    equilibrium fails (one Newton step allowed) raises its message with ``throw=True`` and gives its status with
    ``throw=False`` (Diffrax's ``nonlinear_max_steps_reached``), NaN from that instant."""
    blk, K, m, k, load, u_rest, start = oracle
    t = jnp.linspace(0.0, 10 * STEP, 11)
    values = {**tc.tilted(), "touch.friction": 0.3}
    structure = block()
    full = dj.analysis.transient_analysis(structure, values, {"time": t}, start, settings=lumped())
    seen = dj.analysis.transient_analysis(structure, values, {"time": t}, start, settings=lumped(),
                                          observe={"normal": lambda r: r.contact.force[:, 1].sum(),
                                                   "slip": lambda r: r.contact.slip})
    np.testing.assert_array_equal(np.asarray(seen.observed["normal"]),
                                  np.asarray(full.contact.force[:, :, 1].sum(-1)))
    np.testing.assert_array_equal(np.asarray(seen.observed["slip"]), np.asarray(full.contact.slip))
    assert seen.contact is None
    with pytest.raises(Exception, match=re.escape("transient_analysis (the equilibrium of a time step): no "
                                                  "equilibrium within max_steps=1 Newton steps")):
        jax.block_until_ready(dj.analysis.transient_analysis(structure, values, {"time": t}, start,
                                                             settings=lumped(max_steps=1)).displacement)
    failed = dj.analysis.transient_analysis(structure, values, {"time": t}, start,
                                            settings=lumped(max_steps=1, throw=False))
    assert failed.status == dfx.RESULTS.nonlinear_max_steps_reached
    assert np.all(np.isnan(np.asarray(failed.displacement[-1])))


@pytest.mark.slow
def test_the_refusals_with_contact(oracle):
    """A free body in a static analysis (the contact does not hold it, a transient analysis does), the Lagrange
    multipliers with Jacobi (their bordered system is factorized), a `StaticResult` start without a contact state, a
    `TransientState` start without the contact of its history."""
    blk, K, m, k, load, u_rest, start = oracle
    t = jnp.linspace(0.0, 2 * STEP, 3)
    with raises(ValueError, "static_analysis: a body of 231 nodes"):
        dj.analysis.static_analysis(block())
    with raises(ValueError, "transient_analysis: the contact 'touch' is of method 'lagrange'"):
        dj.analysis.transient_analysis(block(method="lagrange"), None, {"time": t}, start,
                                       settings=lumped(preconditioner="jacobi"))
    structure = block()
    static = dj.analysis.static_analysis(pressed())
    batched = jax.tree.map(lambda a: jnp.stack([a, a]), static)
    with raises(ValueError, "this StaticResult holds cases of a jax.vmap (no load path)"):
        dj.analysis.transient_analysis(pressed(), None, {"time": t}, batched)
    with raises(ValueError, "the StaticResult start has no contact state"):
        dj.analysis.transient_analysis(structure, None, {"time": t}, static._replace(
            displacement=jnp.zeros((blk.n_nodes, 2)), state=None))
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=lumped())
    state = jax.tree.map(lambda a: a[-1], result.state)
    history = {key: value for key, value in state.history.items() if not key.startswith("contact")}
    with raises(ValueError, "holds ['applied', 'contact', 'contact_step', 'energy']"):
        dj.analysis.transient_analysis(structure, None, {"time": t}, state._replace(history=history))
