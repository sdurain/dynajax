"""The explicit transient analysis with contact (`analysis.transient_analysis` with ``scheme="central-difference"``,
step X2 of the plan ``docs/plans/2026-11-26-time-integration.md``; decision
``docs/decisions/2026-11-27-explicit-contact.md``): the penalty with and without Coulomb's friction, in small and
large sliding (the margin search), the stable step with the springs of the contact (Weyl's bound), the WARNING of a
contact without damping; the frictionless penalty in small sliding with the solvers of Diffrax; the refusals.

The references are independent of the library's time integration:

* the oracle ``oracle/transient_contact_2d.py`` (the central differences of the prototype of 26/11 written by hand, a
  ``lax.scan`` on the matrices, its contact a law per node), run at the step of the library: the block of 20 x 10
  quad4 posed on its springs on an incline of 20 degrees (mu 0.2 and 0.3 slide as the rigid block, 0.5 sticks), the
  block thrown (its flight a parabola, its landing, the first impact in slow motion from a state saved before it, of
  about 2H/c), the energy balance with and without damping (the oracle's: kinetic, strain, springs, gravity, friction
  and damping sum to the energy of the start);
* the exact critical step of the lumped model with every pair closed and stuck (``scipy.linalg.eigh`` of the dense K
  plus the Hessian of the springs, and M), on blocks of quad4, tri3, hex8 and tet4 cells on a rigid plane or on
  another block;
* the wave theory of a bar that hits a rigid plane end on (the contact lasts 2L/c, its force is rho c v A, the bar
  leaves at -v) for the solvers of Diffrax;
* large sliding against itself with a search at every step (the margin search must give the same motion), against
  small sliding while the slips are small and against the rigid block.

The module runs on the CPU, also in the GPU mode of the tests (the oracle's digits are those of the CPU).
"""
import logging
import re
import time
from functools import partial

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
import transient_contact_2d as tc
from box import box, rectangle
from disc import combine
from dyna_jax.analysis import _explicit, _transient_system
from dyna_jax.model import contact as _contact
from helpers import lane_gap

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The friction coefficients of the incline: 0.2 and 0.3 slide (tan 20 degrees = 0.364), 0.5 sticks.
MUS = (0.2, 0.3, 0.5)


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def explicit(**kwargs):
    return dj.analysis.transient_settings(scheme="central-difference", **kwargs)


def block(*, friction=True, damped=True, method="penalty", penalty=tc.PENALTY, beta=tc.BETA):
    """The block of the oracle in the library: its mesh, polymer and gravity "weight" (`tc.block`), with ``damped`` the
    damping C = ``beta`` K ("rayleigh", `tc.BETA` by default), the rigid ground y = 0 ("ground") and the contact
    "touch" of its bottom face (the penalty of the oracle; Coulomb's friction, its coefficient the value
    "touch.friction")."""
    mesh = rectangle(20, 10, tc.L, tc.H)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=tc.E, nu=tc.NU, rho=tc.RHO)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-tc.G)
    if damped:
        setup.damping(stiffness=beta)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="ground", penalty=None if method == "lagrange" else penalty,
                  method=method, friction=0.3 if friction else None)
    return setup.build()


def stable(structure, values=None, path=None):
    """The automatic step of central differences of ``structure`` at ``values``."""
    return float(_explicit._stable_step(structure, structure._params(values, "test"), lumped=True, path=path))


def instants(structure, duration, every, values=None):
    """``(t, dt)``: instants ``every`` steps of the library apart over ``duration`` (an interval of 0.999 times
    ``every`` stable steps takes ``every`` steps), and the step of the library."""
    step = 0.999 * stable(structure, values)
    n = int(np.floor(duration / (every * step)))
    return np.arange(n + 1) * every * step, step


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


# ------------------------------------------------------------------------------------------- the stable step
def exact_critical(structure, *, stuck=True, beta=0.0):
    """The exact critical step of central differences on the lumped model with every pair closed (and stuck: normal
    and tangential springs, or the normal ones alone): 2 / omega_max (sqrt(1 + xi^2) - xi) of the dense K + K_c and M
    (``scipy.linalg.eigh``), K_c the Hessian of sum k |r|^2 / 2 (or k (r . n)^2 / 2), r the relative motion of each
    pair (`model.contact._relative`); and omega_max without the springs."""
    params = structure._params(None, "test")
    dofmap = structure.dofmap
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass(lumped=True).todense())
    stiffnesses = _contact._stiffnesses(structure, params)

    def springs(x):
        u = dofmap.expand(x)
        total = 0.0
        for p, g, k in zip(structure.topology.contacts, structure.contact_geometry, stiffnesses):
            r, n = _contact._relative(p, g, u, params)
            total = total + 0.5 * jnp.sum(k * (jnp.sum(r * r, -1) if stuck else jnp.sum(r * n, -1) ** 2))
        return total

    K_c = np.asarray(jax.hessian(springs)(jnp.zeros(dofmap.n_free)))
    omega = np.sqrt(scipy.linalg.eigh(K + K_c, M, eigvals_only=True)[-1])
    bare = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)[-1])
    xi = beta * omega / 2
    return 2.0 / omega * (np.sqrt(1.0 + xi**2) - xi), bare


def on_ground(mesh, *, solid=False, friction=0.3, penalty=10.0, beta=None):
    """A polymer block (``mesh``) on the rigid plane y = 0 (z = 0 for a solid), the contact of its bottom."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=50.0, nu=0.3, rho=1.2e-9)
    if not solid:
        setup.elements("block", formulation="plane_strain")
    if beta is not None:
        setup.damping(stiffness=beta)
    setup.rigid("ground", point=(0.0,) * (3 if solid else 2), normal=(0.0, 0.0, 1.0) if solid else (0.0, 1.0))
    setup.contact("touch", slave="z0" if solid else "y0", master="ground", penalty=penalty, friction=friction)
    return setup.build()


def two_blocks(shift=0.0, *, friction=0.3, sliding="small"):
    """A polymer block 10 x 5 of 10 x 5 quad4 (shifted along x by ``shift`` cells) on another 20 x 4 held at its
    bottom, node to segment: a deformable master."""
    mesh = combine({"LOWER": rectangle(20, 4, 20.0, 4.0, origin=(-5.0, -4.0)),
                    "UPPER": rectangle(10, 5, 10.0, 5.0, origin=(shift, 0.0))})
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=50.0, nu=0.3, rho=1.2e-9)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="LOWER.y0", x=0.0, y=0.0)
    setup.contact("touch", slave="UPPER.y0", master="LOWER.y1", friction=friction, sliding=sliding)
    return setup.build()


CASES = {
    "quad4": lambda: (on_ground(rectangle(20, 10, 20.0, 10.0)), {}),
    "quad4 frictionless": lambda: (on_ground(rectangle(20, 10, 20.0, 10.0), friction=None), {"stuck": False}),
    "quad4 c = 100": lambda: (on_ground(rectangle(20, 10, 20.0, 10.0), penalty=100.0), {}),
    "quad4 damped": lambda: (on_ground(rectangle(20, 10, 20.0, 10.0), beta=2e-6), {"beta": 2e-6}),
    "tri3": lambda: (on_ground(rectangle(20, 10, 20.0, 10.0, cell_type="tri3")), {}),
    "quad4 of aspect 4": lambda: (on_ground(rectangle(20, 10, 20.0, 2.5)), {}),
    "two blocks": lambda: (two_blocks(), {}),
    "two blocks shifted": lambda: (two_blocks(0.5), {}),
    "two blocks in large sliding": lambda: (two_blocks(0.5, sliding="large"), {}),
    "hex8": lambda: (on_ground(box(4, 4, 4, 4.0, 4.0, 4.0), solid=True), {}),
    "tet4": lambda: (on_ground(box(3, 3, 3, 3.0, 3.0, 3.0, cell_type="tet4"), solid=True), {}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_stable_step_with_contact_against_the_exact_critical_step(case):
    """The automatic step of central differences with contact (0.9 times 2 / omega (sqrt(1 + xi^2) - xi), omega^2
    Irons' bound of the cells plus Weyl's term of the springs of every pair closed and stuck, Gershgorin's row sums of
    M^-1/2 K_c M^-1/2) against the exact critical step of the lumped model with every pair closed and stuck (the
    springs raise omega_max 1.25 to 6.1 times): within [0.5, 1] of it (measured 0.80 to 0.89: quad4 0.840, without
    friction against the normal springs alone 0.818, c = 100 0.892, damped 0.799, tri3 0.853, aspect 4 0.806, a
    deformable master 0.863 and 0.848, in large sliding 0.848, hex8 0.813, tet4 0.800)."""
    structure, options = CASES[case]()
    step = stable(structure)
    critical, bare = exact_critical(structure, **options)
    ratio = step / critical
    print(f"{case}: the stable step {ratio:.3f} of the exact critical step (the springs raise omega_max "
          f"{2.0 / critical / bare:.2f} times)")
    assert 0.5 <= ratio <= 1.0


def test_the_stable_step_takes_the_largest_penalty_of_the_path():
    """A penalty on the path (interpolated linearly in time): the stable step is that of its largest value at the
    instants (to round-off), smaller than at the declared penalty."""
    structure = on_ground(rectangle(20, 10, 20.0, 10.0))
    path = {"touch.penalty": jnp.asarray([10.0, 100.0, 30.0])}
    assert stable(structure, path=path) == pytest.approx(stable(structure, {"touch.penalty": 100.0}), rel=1e-12)
    assert stable(structure, path=path) < 0.5 * stable(structure)


# ------------------------------------------------------------------------------------------- the oracle
@pytest.fixture(scope="module")
def incline(oracle):
    """The incline of 10 ms for the three `MUS` (``jax.vmap`` over the friction: one compilation), by central
    differences of the library at their automatic step and by the oracle's at the same step, its instants every 400
    steps."""
    blk, K, m, k, load, u_rest, start = oracle
    structure = block()
    t, step = instants(structure, 0.01, 400)
    values = {**tc.tilted(), "touch.friction": jnp.asarray(MUS)}
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=explicit()),        # vmap maps the keywords
                   in_axes=(None, {**dict.fromkeys(tc.tilted()), "touch.friction": 0}, None, None))
    tic = time.perf_counter()
    result = run(structure, values, {"time": t}, start)
    jax.block_until_ready(result.displacement)
    duration = time.perf_counter() - tic
    n = int(result.steps[0, 1])
    s0 = jax.vmap(lambda mu: tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), load, mu, tc.BETA))(jnp.asarray(MUS))
    states, contacts = jax.vmap(lambda s, mu: tc.central_difference(
        blk, K, m, k, s, load, mu, tc.BETA, t[1] / n, n_out=t.size - 1, every=n))(s0, jnp.asarray(MUS))
    first = jax.vmap(lambda s, mu: sum(tc.energies(K, m, s, tc.contact(blk, u_rest, jnp.zeros(blk.bottom.size), mu,
                                                                          k), load).values()))(s0, jnp.asarray(MUS))
    balance = jax.vmap(jax.vmap(tc.energies, in_axes=(None, None, 0, 0, None)), in_axes=(None, None, 0, 0, None))(
        K, m, states, contacts, load)
    drift = np.asarray(sum(balance.values())) - np.asarray(first)[:, None]
    print(f"the incline: {3 * n * (t.size - 1)} steps in {duration:.1f} s ({n} steps of {t[1] / n:.3e} s per instant)")
    return t, result, states, drift


@pytest.mark.slow
def test_the_incline_against_the_oracle(oracle, incline):
    """The block posed on the incline, released (10 ms, 15 000 steps of 0.80 times the oracle's exact stable step):
    the library's central differences equal the oracle's at the same step at every instant (the displacements within
    1e-10 mm, measured 1.9e-12, 7.2e-13 and 2.1e-19), and so do the energy dissipated by the friction (1e-9) and the
    balance of the energy (the library's numerical rest minus the drift of the oracle's sum of the energies, within
    1e-10 of the energies, measured 3.7e-12: the same work of the damping force of the step, beta K v_n+1/2; the rest
    itself 4.3e-5 of the energies with this damping); the block slides as the rigid block (mu 0.2 within 2e-4 of the
    travel, measured 6.2e-5; 0.3 within 3e-3, measured 1.7e-3: the block vibrates on its springs from its release, a
    share of the short travel; at 40 ms the slow test) or sticks (0.5: 2e-19 mm, every pair stuck at every
    instant)."""
    blk, K, m, k, load, u_rest, start = oracle
    t, result, states, drift = incline
    assert np.all(np.asarray(result.status == dfx.RESULTS.successful))
    assert result.iterations.max() == 0
    u = np.asarray(result.displacement)                                       # [3, n_t, n_nodes, 2]
    gap = np.abs(u[:, 1:].reshape(3, u.shape[1] - 1, -1) - np.asarray(states.u)).max(axis=(1, 2))
    print(f"the incline against the oracle: {gap} mm")
    np.testing.assert_array_less(gap, 1e-10)
    np.testing.assert_allclose(np.asarray(result.energy["friction"][:2, 1:]), np.asarray(states.friction[:2]),
                               rtol=1e-9)
    scale = np.max([np.abs(np.asarray(result.energy[key])).max(axis=1) for key in ("kinetic", "strain", "external")],
                   axis=0)
    rest = np.asarray(result.energy["numerical"][:, 1:])
    print(f"the numerical rest against the oracle's drift: {np.abs(rest + drift).max(axis=1) / scale}, the rest "
          f"{np.abs(rest).max(axis=1) / scale} of the energies")
    np.testing.assert_array_less(np.abs(rest + drift).max(axis=1), 1e-10 * scale)       # the rest: minus the drift
    x = centre(m, u, 0)
    for i, mu in enumerate(MUS):
        travel = x[i, -1] - x[i, 0]
        theory = 0.5 * max(tc.G * (np.sin(tc.ALPHA) - mu * np.cos(tc.ALPHA)), 0.0) * float(t[-1]) ** 2
        status = np.asarray(result.contact.status[i, 1:])
        if mu < 0.4:
            print(f"mu {mu}: the travel {travel / theory - 1.0:+.2e} of the rigid block's")
            assert abs(travel / theory - 1.0) < (2e-4 if mu == 0.2 else 3e-3)
        else:
            assert abs(travel) < 1e-12
            assert np.all(status == 1)


@pytest.mark.slow
def test_the_throw_and_its_first_impact_in_slow_motion(oracle):
    """The block thrown from 1 mm at (300, -150) mm/s, mu 0.3 (10 ms: the flight, the landing at 5.63 ms, the first
    impact and the bounce): equal to the oracle at the step of the library (within 1e-9 mm, measured 1.7e-10: the
    pairs close and open at the same steps), its flight a parabola (1e-12 mm), the friction dissipated that of the
    oracle (1e-9). The first impact in slow motion: from the state saved at the last instant before the landing, a
    run that saves every 6 steps (the restart exact: its first state that of the run, bit for bit) equals the oracle's
    started from its state there (1e-9 mm, measured 6.2e-11); the impact lasts as the oracle's (to its 6 steps), and
    1.0 to 1.3 times 2H/c, the time of a compression wave up the height and back with free sides (measured 1.10:
    0.103 ms; a bar with its sides held, 0.084 ms; the block, twice as wide as high, is neither)."""
    blk, K, m, k, *_ = oracle
    structure = block()
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)
    t, step = instants(structure, 0.01, 250)
    start = {"displacement": u0.reshape(-1, 2), "velocity": v0.reshape(-1, 2)}
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=explicit())
    assert np.all(result.steps[1:] == 250)
    s0 = tc.start(blk, K, m, k, u0, v0, gravity, 0.3, tc.BETA)
    states, _ = tc.central_difference(blk, K, m, k, s0, gravity, 0.3, tc.BETA, step, n_out=t.size - 1, every=250)
    u = np.asarray(result.displacement[1:]).reshape(t.size - 1, -1)
    gap = np.abs(u - np.asarray(states.u)).max()
    print(f"the throw against the oracle: {gap:.2e} mm")
    assert gap < 1e-9
    landing = (tc.V0[1] + np.sqrt(tc.V0[1] ** 2 + 2 * tc.G * tc.LIFT)) / tc.G
    flight = t < landing - t[1]
    parabola = tc.LIFT + tc.V0[1] * t - 0.5 * tc.G * t ** 2
    assert np.abs(centre(m, result.displacement, 1) - parabola)[flight].max() < 1e-12
    assert np.all(np.asarray(result.contact.status[flight]) == 0)
    np.testing.assert_allclose(float(result.energy["friction"][-1]), float(states.friction[-1]), rtol=1e-9)
    before = int(np.searchsorted(t, landing)) - 1
    state = jax.tree.map(lambda a: a[before], result.state)
    slow = t[before] + np.arange(101) * 6 * step
    clip = dj.analysis.transient_analysis(structure, None, {"time": slow}, state, settings=explicit())
    assert np.all(clip.steps[1:] == 6)
    np.testing.assert_array_equal(np.asarray(clip.displacement[0]), np.asarray(result.displacement[before]))
    again = jax.tree.map(lambda a: a[before - 1], states)                   # the oracle saves t[1:]
    reference, touches = tc.central_difference(blk, K, m, k, again, gravity, 0.3, tc.BETA, step, n_out=100, every=6)
    gap = np.abs(np.asarray(clip.displacement[1:]).reshape(100, -1) - np.asarray(reference.u)).max()
    print(f"the first impact against the oracle: {gap:.2e} mm")
    assert gap < 1e-9
    touching = slow[np.asarray(clip.contact.force[:, :, 1]).sum(-1) > 0.0]
    duration = touching.max() - touching.min()
    oracle_touching = slow[1:][np.asarray(touches.normal).sum(-1) > 0.0]
    assert abs(duration - (oracle_touching.max() - oracle_touching.min())) <= 6 * step * 1.001
    wave = np.sqrt(tc.E / ((1.0 - tc.NU ** 2) * tc.RHO))                    # free sides
    print(f"the first impact lasts {1e3 * duration:.4f} ms, {duration / (2 * tc.H / wave):.3f} times 2H/c")
    assert 1.0 <= duration / (2 * tc.H / wave) <= 1.3


# ------------------------------------------------------------------------------------------- the margin search
def slider(sliding="large"):
    """A polymer block 10 x 5 of 10 x 5 quad4 thrown at 1500 mm/s along x ("throw") on another 40 x 2 of 40 x 2 held at
    its bottom ("base"), under a gravity turned by 30 degrees, damping C = 2e-6 K, the contact "touch" of the block's
    bottom on the other's top in ``sliding``, friction 0.2: the block slides by about a cell per 0.7 ms."""
    alpha = np.deg2rad(30.0)
    mesh = combine({"PLATE": rectangle(40, 2, 40.0, 2.0, origin=(-5.0, -2.0)), "BLOCK": rectangle(10, 5, 10.0, 5.0)})
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=50.0, nu=0.3, rho=1.2e-9)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="PLATE.y0", x=0.0, y=0.0)
    setup.initial_velocity("throw", nodes="BLOCK", x=1500.0)
    setup.gravity("weight", x=tc.G * np.sin(alpha), y=-tc.G * np.cos(alpha))
    setup.damping(stiffness=2e-6)
    setup.contact("touch", slave="BLOCK.y0", master="PLATE.y1", friction=0.2, sliding=sliding)
    return mesh, setup.build()


@pytest.mark.slow
def test_the_margin_search_misses_no_pair(monkeypatch):
    """Large sliding in central differences: the block slides by 0.9 mm (0.9 of a facet of its master) in 0.6 ms, 1476
    steps. The candidates are searched again on the host only when a slave node has moved relative to the master, at
    its contact point, by more than half the margin of the search (`analysis._transient_system.MARGIN`; the margin R,
    the largest circumradius of the master facets, 0.5 mm): 11 calls to the host's search (measured; 7 of them those
    of the start and of the 4 saved instants) against one per step with a search at every step whose displacements
    changed (the rule of the implicit steps: 1483), and the same motion to round-off (1e-12 mm): no pair missed. Under
    ``jax.vmap`` over the friction (0.2 and 0.4), one decision for the cases (``eqxi.unvmap_any``) and one call per
    case: each case equal to its run with a search at every step (1e-12 mm), 18 calls against 2962, and the case of
    0.2 equal to its run alone (1e-12 mm). Its contact points move along the master (the facet of each slave node an
    exact float in the history). Releases its compiled programs."""
    jax.clear_caches()
    calls = []
    search = _contact._search

    def counted(*args):
        calls.append(1)
        return search(*args)

    monkeypatch.setattr(_contact, "_search", counted)
    t = np.linspace(0.0, 6e-4, 4)
    values = {"touch.friction": jnp.asarray([0.2, 0.4])}
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=explicit()),
                   in_axes=(None, {"touch.friction": 0}, None))
    mesh, structure = slider()
    alone = dj.analysis.transient_analysis(structure, None, {"time": t}, settings=explicit())
    jax.block_until_ready(alone.displacement)
    single = len(calls)
    counts, batches = [], []
    for margin in (_transient_system.MARGIN, 0.0):
        monkeypatch.setattr(_transient_system, "MARGIN", margin)
        calls.clear()
        batches.append(run(slider()[1], values, {"time": t}))    # a new structure: a new trace, that reads MARGIN
        jax.block_until_ready(batches[-1].displacement)
        counts.append(len(calls))
        jax.clear_caches()
    steps = int(np.sum(alone.steps))
    print(f"the margin search: {single} calls in {steps} steps, under vmap {counts[0]} against {counts[1]} with a "
          "search at every step")
    assert np.all(np.asarray(alone.status == dfx.RESULTS.successful))
    for i in range(2):
        assert float(jnp.max(jnp.abs(batches[0].displacement[i] - batches[1].displacement[i]))) < 1e-12
    np.testing.assert_allclose(np.asarray(batches[0].displacement[0]), np.asarray(alone.displacement), rtol=0,
                               atol=1e-12)
    assert counts[1] > 2 * steps and single < 0.01 * counts[1] / 2 and counts[0] < 0.01 * counts[1]
    nodes = np.asarray(mesh.node_sets["BLOCK"])
    slid = np.asarray(alone.displacement[-1, nodes, 0]).mean()
    assert 0.8 < slid < 1.0
    facets = np.asarray(alone.state.history["contact"][0].facet)                  # [n_t, P], exact floats
    np.testing.assert_array_equal(facets, np.round(facets))
    assert np.all(facets[-1] - facets[0] >= 0) and np.any(facets[-1] > facets[0])
    jax.clear_caches()



@pytest.mark.slow
def test_a_mixed_batch_in_large_sliding_gives_a_status_per_case():
    """The slider of `test_the_margin_search_misses_no_pair` by ``jax.vmap`` over its initial velocity and its
    friction, ``throw=False`` (0.6 ms): the case thrown at NaN and the case of a NaN friction fail at their first step
    (``nonfinite``), the case at 1500 mm/s (friction 0.2) slides. The history of the case thrown at NaN (its contact
    points at the centres of their facets) is no pairing: the check of the springs against the room of the step
    (`_StructureSystem._within_room`) looks at the cases whose displacements are finite alone, where it raised for the
    batch before (task T09.6). The NaN friction held its pairs stuck by their trial forces (``|t*| >= NaN`` False in
    `elements.contact.coulomb`): its block ran on until a real `_SLID` raised for the batch; its forces are NaN now
    (task T09.7). Three statuses, the fields of the failed cases NaN from their first step; every array of the result
    of the sound case equal to the bit (a tolerance of 0, measured 0) to that case in a batch whose three cases are
    thrown at 1500 mm/s with the friction 0.2 (the same program), and, as that batch, to its run alone to the
    round-off of ``jax.vmap`` (its displacements, velocities, accelerations and contact forces to 1e-12 of their
    largest values, measured 0: equal to the bit there too); 180 s on a loaded CPU."""
    mesh, structure = slider()
    t = np.linspace(0.0, 6e-4, 4)
    settings = explicit(throw=False)
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=settings),
                   in_axes=(None, {"throw.x": 0, "touch.friction": 0}, None))
    mixed = run(structure, {"throw.x": jnp.array([jnp.nan, 1500.0, 1500.0]),
                            "touch.friction": jnp.array([0.2, jnp.nan, 0.2])}, {"time": t})
    sound = run(structure, {"throw.x": jnp.full(3, 1500.0), "touch.friction": jnp.full(3, 0.2)}, {"time": t})
    values = {"throw.x": jnp.asarray(1500.0), "touch.friction": jnp.asarray(0.2)}
    alone = dj.analysis.transient_analysis(structure, values, {"time": t}, settings=settings)
    assert bool(alone.ok) and bool(np.all(np.asarray(sound.ok)))
    np.testing.assert_array_equal(np.asarray(mixed.ok), [False, False, True])
    assert bool(np.all(np.asarray(mixed.status == dfx.RESULTS.nonfinite)[:2]))
    assert np.isnan(np.asarray(mixed.displacement[:2, 1:])).all()
    gap = lane_gap(mixed, sound, alone, lane=2)
    print(f"the case of the mixed batch in explicit against its run alone {gap:.1e}")
    assert gap < 1e-12
    jax.clear_caches()


@pytest.mark.slow
def test_a_slave_that_slides_onto_lighter_master_nodes_raises():
    """The stable step of large sliding takes the springs at the pairing of the build: each step checks those of the
    current pairing against the room that the step leaves them (the largest omega^2 that it tolerates minus Irons'
    bound of the cells), and raises beyond it. The block thrown along the other whose cells beyond its front (x > 10)
    are 10 times lighter (their own frequencies shorten the step: 1.76e-7 s against 4.07e-7): its front slave node
    slides onto the master facet [10, 11], whose far node weighs a tenth; with a quarter of the facet slid its springs
    are within the room (1.90e12 against 2.23e12, measured), with half of it beyond (2.42e12), and the analysis raises
    (whatever ``throw``) at that step; the same structure without the light cells runs (the margin search test)."""
    mesh, structure = slider()
    quads = np.asarray(mesh.cells["quad4"])
    centres = np.asarray(mesh.nodes)[quads, 0].mean(axis=1)
    plate = np.isin(np.arange(quads.shape[0]), np.asarray(mesh.element_sets["PLATE"]))
    rho = np.where(plate & (centres > 10.0), 1.2e-10, 1.2e-9)
    t = np.linspace(0.0, 4e-4, 3)
    with raises(Exception, "the slaves slid onto master nodes whose contact springs raise the bound of omega_max "
                "beyond what the step of central differences tolerates"):
        result = dj.analysis.transient_analysis(structure, {"polymer.rho": rho}, {"time": t},
                                                settings=explicit(throw=False))
        jax.block_until_ready(result.displacement)
    jax.clear_caches()

# ------------------------------------------------------------------------------------------- the energy balance
@pytest.mark.slow
def test_the_energy_balance_with_and_without_damping_and_the_warning(oracle, caplog):
    """The block posed on the incline, mu 0.2, 10 ms (the lesson of the prototype of 26/11): without damping the energy
    balance of central differences with the penalty drifts by the order of the kinetic energy (its numerical rest
    beyond 0.1 of the largest kinetic energy, measured 0.39; 0.37 at 40 ms: the pairs that open and close within a
    step leave their springs with energy that nothing takes out), and the analysis says so by a WARNING, that gives
    beta = 2 / omega_max, the damping of the stiffness that damps the highest frequency critically (1.86e-6 s, omega_max
    the bound of the stable step: within [0.9, 1] of 2 / omega_max of the oracle's exact one, 1.995e-6, measured
    0.933); with that damping the balance holds (the rest within 1e-3 of the largest kinetic energy, measured ...),
    and no WARNING."""
    blk, K, m, k, load, u_rest, start = oracle
    values = {**tc.tilted(), "touch.friction": 0.2}
    undamped = block(damped=False)
    t, _ = instants(undamped, 0.01, 200)
    with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.transient"):
        free = dj.analysis.transient_analysis(undamped, values, {"time": t}, start, settings=explicit())
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "no damping of the stiffness" in warnings[0]
    beta = float(re.search(r"beta = ([0-9.e+-]+) s = 2 / omega_max", warnings[0]).group(1))
    _, (_, omega) = tc.stable_step(blk, K, m, k, 0.0)
    print(f"the WARNING's beta {beta:.3g} s, {beta * omega / 2:.3f} of 2 / omega_max of the oracle")
    assert 0.9 <= beta * omega / 2 <= 1.0
    caplog.clear()
    damped = block(beta=beta)
    t, _ = instants(damped, 0.01, 200)
    with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.transient"):
        held = dj.analysis.transient_analysis(damped, values, {"time": t}, start, settings=explicit())
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    ratios = []
    for run in (free, held):
        energy = {key: np.asarray(value) for key, value in run.energy.items()}
        ratios.append(np.abs(energy["numerical"]).max() / energy["kinetic"].max())
    print(f"the numerical rest: {ratios[0]:.2e} of the largest kinetic energy without damping, {ratios[1]:.2e} with")
    assert ratios[0] > 0.1 and ratios[1] < 1e-3


# ------------------------------------------------------------------------------------------- the solvers of Diffrax
def bar(*, friction=None):
    """A steel bar of 100 x 1 mm in plane stress, nu = 0 (a 1D wave, c = sqrt(E / rho)), of 100 quad4 along its
    length, thrown at -1000 mm/s ("throw") against the rigid plane x = 0 ("wall") that its end x0 touches."""
    mesh = rectangle(100, 1, 100.0, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e3, nu=0.0, rho=7.85e-9)
    setup.elements("bar", formulation="plane_stress")
    setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), x=-1000.0)
    setup.rigid("wall", point=(0.0, 0.0), normal=(1.0, 0.0))
    setup.contact("hit", slave="x0", master="wall", friction=friction)
    return setup.build()


@pytest.mark.slow
def test_a_solver_of_diffrax_with_the_frictionless_penalty():
    """A bar that hits a rigid plane end on, by Tsit5 (the first-order form, its adaptive steps on the instants of
    half the crossing of a cell; the frictionless penalty in small sliding, an energy: no history) and by central
    differences: the contact lasts 2L/c (within 1 %, measured -0.25 % and +0.25 %, the instants of the saves), its
    force is rho c v A on average while it lasts (the mean of its middle 60 % within 1e-2, measured 3.5e-3 and
    9.0e-4: the end node bounces on its spring, the force scattered about its mean without damping), the bar leaves at
    v (within 1.5 %, measured -1.1 % and -0.8 %); Tsit5's energy balance is its error (the numerical rest within 1e-4
    of the energy, measured 1.4e-5; 1.3e-7 at rtol 1e-9), the energy of the springs in it."""
    E, rho, L, v = 210e3, 7.85e-9, 100.0, 1000.0
    c = np.sqrt(E / rho)
    dt = 0.5 * (L / 100) / c
    n = int(np.ceil(4 * L / c / dt))
    t = jnp.linspace(0.0, n * dt, n + 1)
    structure = bar()
    times = np.asarray(t)
    masses = np.asarray(structure.dofmap.expand(structure.mass(lumped=True).diagonal()))[:, 0]
    for scheme in ("Tsit5", "central-difference"):
        result = dj.analysis.transient_analysis(structure, None, {"time": t},
                                                settings=dj.analysis.transient_settings(scheme=scheme))
        assert result.status == dfx.RESULTS.successful
        F = np.asarray(result.contact.force[:, :, 0]).sum(-1)
        on = np.flatnonzero(F > 1e-6 * rho * c * v)
        duration = times[on[-1]] - times[on[0]] + dt
        middle = (times > 0.2 * 2 * L / c) & (times < 0.8 * 2 * L / c)
        mean = F[middle].mean() / (rho * c * v * 1.0)
        leaving = float(np.sum(masses * np.asarray(result.velocity[-1, :, 0]))) / np.sum(masses) / v
        energy = {key: np.asarray(value) for key, value in result.energy.items()}
        rest = np.abs(energy["numerical"]).max() / energy["kinetic"][0]
        print(f"{scheme}: {int(result.steps.sum())} steps, the contact {duration / (2 * L / c) - 1.0:+.2e} of 2L/c, "
              f"its force {mean - 1.0:+.2e} of rho c v A, the bar leaves at {leaving - 1.0:+.2e} of v, the rest "
              f"{rest:.1e} of the energy")
        assert abs(duration / (2 * L / c) - 1.0) < 0.01
        assert abs(mean - 1.0) < 1e-2
        assert abs(leaving - 1.0) < 0.015
        assert np.all(energy["contact"] >= 0.0) and energy["contact"].max() > 0.0
        if scheme == "Tsit5":
            assert rest < 1e-4


# ------------------------------------------------------------------------------------------- the derivatives
@pytest.mark.slow
def test_the_derivatives_through_the_explicit_contact(oracle):
    """The travel of the sliding block (mu 0.3) after 1 ms (1500 steps) differentiated in mu and in the penalty
    through central differences, the friction and the penalty (``jax.grad`` through Diffrax's checkpointed adjoint;
    the stable step without gradient): against central differences of the analysis (mu within 1e-8, measured
    6.2e-11; the penalty within 1e-5, measured 2.8e-7, its differences at 1e-4 of it), ``"forward"`` equal to the
    gradient (1e-12)."""
    blk, K, m, k, load, u_rest, start = oracle
    structure = block()
    t, _ = instants(structure, 1e-3, 300)
    weights = jnp.asarray(m[0::2]) / jnp.sum(m[0::2])

    def travel(x, key, derivatives="reverse"):
        values = {**tc.tilted(), "touch.friction": 0.3, key: x}
        r = dj.analysis.transient_analysis(structure, values, {"time": t}, start,
                                           settings=explicit(derivatives=derivatives))
        return jnp.sum((r.displacement[-1, :, 0] - r.displacement[0, :, 0]) * weights)

    for key, x0, tolerance in (("touch.friction", 0.3, 1e-8), ("touch.penalty", 10.0, 1e-5)):
        gradient = jax.grad(travel)(jnp.asarray(x0), key)
        h = 1e-4 * x0
        differences = (travel(x0 + h, key) - travel(x0 - h, key)) / (2 * h)
        print(f"d travel / d {key}: {abs(float(gradient / differences) - 1.0):.1e} of the differences")
        assert abs(float(gradient / differences) - 1.0) < tolerance
        forward = jax.jvp(lambda x: travel(x, key, "forward"), (jnp.asarray(x0),), (jnp.asarray(1.0),))[1]
        assert abs(float(forward / gradient) - 1.0) < 1e-12


# ------------------------------------------------------------------------------------------- the refusals
def test_the_refusals_of_the_explicit_schemes_with_contact():
    """Central differences take the contacts of method "penalty" (the augmented Lagrangian and the Lagrange
    multipliers iterate within a step) on the lumped mass (the bound of their springs); the solvers of Diffrax the
    frictionless penalty in small sliding (friction, large sliding, the augmented Lagrangian and the Lagrange
    multipliers have a history, which their first-order form cannot hold), with the advice of a structural scheme."""
    t = np.linspace(0.0, 1e-4, 3)
    for method in ("augmented", "lagrange"):
        with raises(ValueError, "central differences take the contacts of method 'penalty': the contacts ['touch'] "
                    "of method 'augmented' or 'lagrange'"):
            dj.analysis.transient_analysis(block(method=method), None, {"time": t}, settings=explicit())
    with raises(ValueError, "central differences with contact (the contacts ['touch']) take the lumped mass"):
        dj.analysis.transient_analysis(block(), None, {"time": t}, settings=explicit(mass="consistent"))
    for structure in (block(), block(friction=False, method="augmented"), block(method="lagrange"), slider()[1]):
        with raises(ValueError, "with a history (friction, large sliding, the augmented Lagrangian or Lagrange "
                    "multipliers): a solver of Diffrax (scheme='Tsit5') integrates the first-order form y = (u, v), "
                    "which holds no history (it takes the frictionless penalty in small sliding, an energy); take a "
                    "structural scheme"):
            dj.analysis.transient_analysis(structure, None, {"time": t},
                                           settings=dj.analysis.transient_settings(scheme="Tsit5"))


# ------------------------------------------------------------------------------------------- slow
@pytest.mark.slow
def test_the_incline_for_40_ms(oracle):
    """The prototype's incline (40 ms, 60 700 steps per case, ``jax.vmap`` over mu): equal to the oracle at the step of
    the library (within 1e-9 mm, measured 5.2e-10, 2.0e-10 and 2.1e-19), the travel as the rigid block's (mu 0.2
    within 2e-5, measured 6.6e-6, the prototype 4.9e-6; 0.3 within 1e-3, measured 4.6e-4 as the prototype; 0.5 within
    1e-12 mm), every pair of 0.5 stuck, and the closed pairs of 0.2 sliding at the end."""
    blk, K, m, k, load, u_rest, start = oracle
    structure = block()
    t, step = instants(structure, 0.04, 400)
    run = jax.vmap(partial(dj.analysis.transient_analysis, settings=explicit()),
                   in_axes=(None, {**dict.fromkeys(tc.tilted()), "touch.friction": 0}, None, None))
    result = run(structure, {**tc.tilted(), "touch.friction": jnp.asarray(MUS)}, {"time": t}, start)
    s0 = jax.vmap(lambda mu: tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), load, mu, tc.BETA))(jnp.asarray(MUS))
    states, _ = jax.vmap(lambda s, mu: tc.central_difference(blk, K, m, k, s, load, mu, tc.BETA, step,
                                                             n_out=t.size - 1, every=400))(s0, jnp.asarray(MUS))
    u = np.asarray(result.displacement)
    gap = np.abs(u[:, 1:].reshape(3, t.size - 1, -1) - np.asarray(states.u)).max(axis=(1, 2))
    print(f"the incline of 40 ms against the oracle: {gap} mm")
    np.testing.assert_array_less(gap, 1e-9)
    x = centre(m, u, 0)
    for i, (mu, tolerance) in enumerate(zip(MUS, (2e-5, 1e-3, None))):
        travel = x[i, -1] - x[i, 0]
        theory = 0.5 * max(tc.G * (np.sin(tc.ALPHA) - mu * np.cos(tc.ALPHA)), 0.0) * float(t[-1]) ** 2
        status = np.asarray(result.contact.status[i, -1])
        if tolerance is None:
            assert abs(travel) < 1e-12 and np.all(np.asarray(result.contact.status[i]) == 1)
        else:
            print(f"mu {mu}: the travel {travel / theory - 1.0:+.2e} of the rigid block's")
            assert abs(travel / theory - 1.0) < tolerance
            assert mu != 0.2 or np.all(status == 2)


@pytest.mark.slow
def test_the_whole_throw(oracle):
    """The whole throw (150 ms, 227 750 steps, about 105 s): the library follows the oracle at its step through the
    bounces (within 1e-6 mm up to 80 ms, measured 5.9e-8; later the slow sliding is chaotic); while the block slides
    fast every closed pair slides backward with mu N, so that v_x - v_x0 = -mu (g t + v_y - v_y0) at every instant
    while v_x > 35 mm/s (until 73.9 ms: within 1e-10 mm/s, measured 7.7e-13; the prototype 1.6e-6 while v_x > 30; at
    74.09 ms, v_x 33.3 mm/s, pairs stick already: 9.5e-2); the block stops between 105 and 125 ms (115.9 as the oracle
    at this step; the prototype at its own 117.1) after 11.64 mm (11.67), its largest normal force 60 times its weight
    (63); the energy balance closes on the oracle's (the numerical rest minus the oracle's drift within 1e-8 of the
    energy of the throw up to 80 ms, measured 2.7e-9; the rest 4.8e-4 of it, the prototype 1.1e-3 at its step): the
    energy goes to the friction (9.6e-3 N mm) and the damping (6.2e-3)."""
    blk, K, m, k, *_ = oracle
    structure = block()
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)
    t, step = instants(structure, 0.15, 250)
    start = {"displacement": u0.reshape(-1, 2), "velocity": v0.reshape(-1, 2)}
    result = dj.analysis.transient_analysis(structure, None, {"time": t}, start, settings=explicit())
    s0 = tc.start(blk, K, m, k, u0, v0, gravity, 0.3, tc.BETA)
    states, contacts = tc.central_difference(blk, K, m, k, s0, gravity, 0.3, tc.BETA, step, n_out=t.size - 1,
                                             every=250)
    times = t[1:]
    u = np.asarray(result.displacement[1:]).reshape(t.size - 1, -1)
    early = times < 0.08
    assert np.abs(u - np.asarray(states.u))[early].max() < 1e-6
    v_x, v_y = centre(m, result.velocity[1:], 0), centre(m, result.velocity[1:], 1)
    impulses = np.abs(v_x - tc.V0[0] + 0.3 * (tc.G * times + v_y - tc.V0[1]))
    for speed in (30.0, 35.0, 40.0):
        fast = v_x > speed
        worst = np.argmax(np.where(fast, impulses, 0.0))
        print(f"the impulses within {impulses[fast].max():.2e} mm/s while v_x > {speed:g} mm/s (until "
              f"{1e3 * times[fast].max():.2f} ms; the worst at {1e3 * times[worst]:.2f} ms, v_x {v_x[worst]:.1f})")
    assert impulses[v_x > 35.0].max() < 1e-10
    stop = times[np.argmax(v_x < 0.5)]
    print(f"the block stops at {1e3 * stop:.1f} ms after {centre(m, result.displacement[-1], 0):.3f} mm")
    assert 0.105 < stop < 0.125
    N = np.asarray(result.contact.force[:, :, 1]).sum(-1)
    assert 50 < N.max() / (float(np.sum(m[0::2])) * tc.G) < 70
    first = 0.5 * float(np.sum(np.asarray(m) * np.asarray(v0) ** 2)) - float(gravity @ u0)
    parts = jax.vmap(tc.energies, in_axes=(None, None, 0, 0, None))(K, m, states, contacts, gravity)
    drift = np.asarray(sum(parts.values())) - first
    rest = np.asarray(result.energy["numerical"][1:])
    print(f"the numerical rest {np.abs(rest).max() / first:.2e} of the energy, against the oracle's drift "
          f"{np.abs(rest + drift)[early].max() / first:.1e} up to 80 ms")
    assert np.abs(rest + drift)[early].max() < 1e-8 * first
    assert np.abs(rest).max() < 2e-3 * first



@pytest.mark.slow
def test_the_gradient_through_the_margin_search():
    """Large sliding in central differences (the block thrown on another, 300 steps): the gradient of its slide in
    mu through the margin search (the ``lax.cond`` and the host's search without gradient inside Diffrax's
    checkpointed adjoint, the forward runs again from the checkpoints) against central differences of the analysis
    (within 1e-7, measured 7.8e-10; 66 s)."""
    mesh, structure = slider()
    t = np.linspace(0.0, 1.2e-4, 3)
    nodes = np.asarray(mesh.node_sets["BLOCK"])

    def slid(mu):
        r = dj.analysis.transient_analysis(structure, {"touch.friction": mu}, {"time": t}, settings=explicit())
        return r.displacement[-1, nodes, 0].mean()

    gradient = jax.grad(slid)(jnp.asarray(0.2))
    differences = (slid(0.2 + 1e-4) - slid(0.2 - 1e-4)) / 2e-4
    print(f"d slide / d mu in large sliding: {abs(float(gradient / differences) - 1.0):.1e} of the differences")
    assert abs(float(gradient / differences) - 1.0) < 1e-7
    jax.clear_caches()
