"""The oracle of the transient analysis with frictional contact in 2D (`oracle/transient_contact_2d.py`) gives the
figures of the prototype of 26/11 (``~/prototypes/transient_contact_2d``), as it printed them:
steps I2, X2 and G of the plan ``docs/plans/2026-11-26-time-integration.md`` compare the library to this oracle.

The flight is fast; the incline, the throw, the damping and the implicit table are slow (about a minute together).
The printed digits are compared where the motion is not chaotic (the model, the damped incline in explicit, the
implicit cases that the Diffrax solver of step 0 matched to 1e-10); the chaotic ones are checked to tolerances: without
damping (its digits change with the last bits: 1.5e-3 here, 1.4e-3 in the prototype, whose K was a constant of its
program; the balance moves by the whole kinetic energy), the impacts and the end of the throw (its travel 11.663 mm,
11.669 in the prototype), the chattering implicit cases. The module runs on the CPU, also in the GPU mode of the tests
(its digits are those of the CPU)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import transient_contact_2d as tc

pytestmark = pytest.mark.usefixtures("on_the_cpu")


@pytest.fixture(scope="module")
def model():
    blk = tc.block()
    K, m = tc.matrices(blk)
    k = tc.stiffness(blk)
    dt = 0.9 * tc.stable_step(blk, K, m, k, tc.BETA)[0]
    return blk, K, m, k, dt


@pytest.fixture(scope="module")
def incline(model):
    blk, K, m, k, dt = model
    f = blk.structure.load(tc.tilted())
    return f, tc.posed(blk, K, k, f)


def _e(x):
    return f"{x:+.1e}"


def test_model_and_stable_step(model):
    """The mass of the block (rho L H), the highest frequencies without and with the contact springs and the stable
    step with the damping, as printed by the prototype."""
    blk, K, m, k, dt = model
    limit, (free, full) = tc.stable_step(blk, K, m, k, tc.BETA)
    assert f"{float(m[0::2].sum()):.4e}" == "2.4000e-07"
    assert (f"{free:.3e}", f"{full:.3e}", f"{limit:.3e}") == ("4.781e+05", "1.002e+06", "8.249e-07")


def test_flight_is_a_parabola(model):
    """The block thrown from 1 mm flies a parabola until it lands (5.63 ms) to round-off: 7000 explicit steps."""
    blk, K, m, k, dt = model
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)
    states, touches = tc.central_difference(blk, K, m, k, tc.start(blk, K, m, k, u0, v0, gravity, 0.3, tc.BETA),
                                            gravity, 0.3, tc.BETA, dt, n_out=70, every=100)
    t = np.asarray(states.time)
    assert t[-1] < (tc.V0[1] + np.sqrt(tc.V0[1] ** 2 + 2 * tc.G * tc.LIFT)) / tc.G
    assert np.all(np.asarray(touches.normal) == 0.0)
    y = tc.LIFT + tc.V0[1] * t - 0.5 * tc.G * t**2
    assert np.abs(tc.centre(m, states.u, 1) - y).max() < 1e-10
    assert np.abs(tc.centre(m, states.u, 0) - tc.V0[0] * t).max() < 1e-10


@pytest.mark.slow
def test_incline_explicit(model, incline):
    """The block released on the incline (gravity turned by 20 degrees) for 40 ms, mu = 0.2, 0.3 (it slides) and 0.5
    (it sticks) in one ``jax.vmap``: the centre of mass against the rigid block, the statuses at the end and the
    energy balance (1e-8 N mm, a kinetic energy of 4e-4)."""
    blk, K, m, k, dt = model
    f, u_rest = incline
    mus = jnp.array([0.2, 0.3, 0.5])
    n_out = int(np.ceil(0.04 / (dt * 400)))
    history, contacts = jax.vmap(lambda mu: tc.central_difference(
        blk, K, m, k, tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), f, mu, tc.BETA), f, mu, tc.BETA, dt,
        n_out=n_out, every=400))(mus)
    assert n_out * 400 == 54000
    times = dt * 400 * np.arange(1, n_out + 1)
    x0 = float(tc.centre(m, u_rest, 0))
    x_c = tc.centre(m, history.u, 0)
    for i, (mu, error, statuses) in enumerate(zip((0.2, 0.3, 0.5), ("+4.9e-06", "+4.6e-04", "+1.5e-08"),
                                                  ([4, 13, 4], [12, 5, 4], [0, 21, 0]))):
        accel = max(tc.G * (np.sin(tc.ALPHA) - mu * np.cos(tc.ALPHA)), 0.0)
        theory = 0.5 * accel * times[-1] ** 2
        assert _e((x_c[i, -1] - x0 - theory) / max(theory, 1e-12)) == error
        assert np.bincount(np.asarray(contacts.status[i, -1]), minlength=3).tolist() == statuses
        one = jax.tree.map(lambda a: a[i], (history, contacts))
        total = sum(jax.vmap(tc.energies, in_axes=(None, None, 0, 0, None))(K, m, *one, f).values())
        s0 = tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), f, mu, tc.BETA)
        first = sum(tc.energies(K, m, s0, tc.contact(blk, u_rest, jnp.zeros(blk.bottom.size), mu, k), f).values())
        assert np.abs(np.asarray(total) - float(first)).max() < 2e-8


@pytest.mark.slow
def test_throw_explicit(model):
    """The throw at (300, -150) mm/s, mu = 0.3, 0.15 s: the flight, the impulses (v_x - v_x(0) = -mu (g t + v_y -
    v_y(0)) while it slides fast), the first impact, the stop, the largest force and tilt, the energy balance."""
    blk, K, m, k, dt = model
    gravity = blk.structure.load()
    u0, v0 = tc.thrown(blk)
    n_out = int(np.ceil(0.15 / (dt * 250)))
    throw, touches = tc.central_difference(blk, K, m, k, tc.start(blk, K, m, k, u0, v0, gravity, 0.3, tc.BETA),
                                           gravity, 0.3, tc.BETA, dt, n_out=n_out, every=250)
    assert n_out * 250 == 202250
    times = dt * 250 * np.arange(1, n_out + 1)
    x_c, y_c = tc.centre(m, throw.u, 0), tc.centre(m, throw.u, 1)
    v_x, v_y = tc.centre(m, throw.v, 0), tc.centre(m, throw.v, 1)
    landing = (tc.V0[1] + np.sqrt(tc.V0[1] ** 2 + 2 * tc.G * tc.LIFT)) / tc.G
    flight = times < landing - dt * 250
    assert f"{1e3 * landing:.3f}" == "5.630"
    assert np.abs(y_c - (tc.LIFT + tc.V0[1] * times - 0.5 * tc.G * times**2))[flight].max() < 1e-10
    assert np.abs(x_c - tc.V0[0] * times)[flight].max() < 1e-10
    # the impacts: the prototype printed 1.6e-6 mm/s, 74 ms, 103.7 mm/s, 117.1 ms, 11.67 mm, 63 times the weight, 4.01
    # degrees, 1.1e-3, 9.7438e-3 and 6.1217e-3 N mm (the oracle 11.663 mm, 9.7443e-3 and 6.1222e-3)
    fast = v_x > 30.0
    impulses = v_x - tc.V0[0] + 0.3 * (tc.G * times + v_y - tc.V0[1])
    assert fast.any() and np.abs(impulses[fast]).max() < 2e-6
    assert abs(1e3 * times[fast].max() - 74.0) < 2.0
    after = times > landing + 1e-3
    assert after.any() and abs(tc.V0[0] - v_x[np.argmax(after)] - 103.7) < 0.5
    stopped = v_x < 0.5
    assert stopped.any() and abs(1e3 * times[np.argmax(stopped)] - 117.1) < 1.0
    assert abs(x_c[-1] - 11.669) < 1e-2
    mass = float(m[0::2].sum())
    assert abs(np.asarray(touches.normal).sum(1).max() / (mass * tc.G) - 63.0) < 3.0
    rise = throw.u[:, 2 * blk.bottom[-1] + 1] - throw.u[:, 2 * blk.bottom[0] + 1]
    assert abs(np.abs(np.degrees(np.asarray(rise) / tc.L)).max() - 4.01) < 0.05
    parts = jax.vmap(tc.energies, in_axes=(None, None, 0, 0, None))(K, m, throw, touches, gravity)
    first = 0.5 * float(jnp.sum(m * v0**2)) - float(gravity @ u0)
    assert f"{first:.4e}" == "1.5854e-02"
    assert 0.8e-3 < np.abs(np.asarray(sum(parts.values())) - first).max() / first < 1.4e-3
    dissipated = float(parts["friction"][-1]), float(parts["damping"][-1])
    assert np.allclose(dissipated, (9.7438e-3, 6.1217e-3), rtol=1e-3)


@pytest.mark.slow
def test_explicit_needs_damping(model, incline):
    """The incline at mu = 0.2 without damping: the balance moves by the whole kinetic energy (the penalty springs
    that open and close within a step); with beta = 2e-6 s by 1.4e-8 N mm, 3e-5 of it."""
    blk, K, m, k, _ = model
    f, u_rest = incline
    drifts = []
    for beta in (0.0, tc.BETA):
        dt = 0.9 * tc.stable_step(blk, K, m, k, beta)[0]
        n_out = int(np.ceil(0.04 / (dt * 200)))
        s0 = tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), f, 0.2, beta)
        run, touch = tc.central_difference(blk, K, m, k, s0, f, 0.2, beta, dt, n_out=n_out, every=200)
        parts = jax.vmap(tc.energies, in_axes=(None, None, 0, 0, None))(K, m, run, touch, f)
        rest = tc.contact(blk, u_rest, jnp.zeros(blk.bottom.size), 0.2, k)
        drift = np.abs(np.asarray(sum(parts.values()) - sum(tc.energies(K, m, s0, rest, f).values()))).max()
        drifts.append((drift, float(parts["kinetic"].max())))
    (undamped, kinetic), (damped, moving) = drifts
    assert 0.5 * kinetic < undamped < 2.0 * kinetic and kinetic > 1e-3
    assert damped < 2e-8 and abs(moving - 4.4e-4) < 0.1e-4               # the prototype: 1.4e-8 and 4.4e-4


#: The incline at mu = 0.3 in generalized-alpha, per step (27, 135 and 540 times the explicit one) and rho_inf (1, 0.8,
#: 0.5): the relative error of the travel, N / weight (smallest, largest), the mean Newton steps, and whether the case
#: chatters (its contact opens and closes from step to step: chaotic, checked to tolerances; the others to the printed
#: digits, every Newton converged); the forces at the alpha point (the prototype) and interpolated (the library's).
IMPLICIT = {
    False: {2e-5: [("+1.6e-04", "0.00", "17.9", "3.24", True), ("+1.6e-04", "0.00", "13.7", "3.11", True),
                   ("+1.7e-04", "0.00", "9.2", "2.87", False)],
            1e-4: [("+3.1e-01", "0.00", "3788.5", "3.77", True), ("+6.7e-02", "0.00", "4987.2", "2.92", True),
                   ("+1.0e-04", "0.98", "1.0", "1.81", False)],
            4e-4: [("-1.9e-06", "0.70", "1.3", "3.19", False), ("+1.4e-04", "0.98", "1.0", "2.29", False),
                   ("+4.0e-04", "1.00", "1.0", "1.63", False)]},
    True: {2e-5: [("+1.9e-04", "0.00", "3.8", "3.16", True), ("+1.6e-04", "0.00", "3.7", "3.07", True),
                  ("+1.9e-04", "0.00", "3.0", "2.86", False)],
           1e-4: [("+1.3e-01", "0.00", "40.9", "3.02", True), ("-4.7e-04", "0.00", "13.4", "3.25", True),
                  ("+3.0e-04", "0.98", "1.0", "1.81", False)],
           4e-4: [("+1.2e-03", "0.66", "1.3", "3.48", False), ("+1.2e-03", "0.98", "1.0", "2.35", False),
                  ("+1.2e-03", "1.00", "1.0", "1.64", False)]},
}


@pytest.mark.slow
@pytest.mark.parametrize("interpolated", [False, True])
def test_incline_implicit(model, incline, interpolated):
    """The table of the prototype: at 135 times the explicit step rho_inf = 1 and 0.8 chatter with the forces at the
    alpha point (thousands of times the weight, the travel off by 7 to 31 %, Newton at its limit), 0.5 stays within 2 %
    of the weight; with the forces interpolated, 1 still chatters (13 %), 0.8 is right (5e-4), 0.5 within 2 % of the
    weight. The cases that chatter to their tolerances: the travel within a factor 2 of the printed error, the largest
    N within a factor 2, the mean Newton steps within 0.5."""
    blk, K, m, k, _ = model
    f, u_rest = incline
    mass = float(m[0::2].sum())
    weight = mass * tc.G * np.cos(tc.ALPHA)
    theory = 0.5 * tc.G * (np.sin(tc.ALPHA) - 0.3 * np.cos(tc.ALPHA)) * 0.04**2
    x0 = float(tc.centre(m, u_rest, 0))
    s0 = tc.start(blk, K, m, k, u_rest, jnp.zeros(blk.n), f, 0.3, tc.BETA)
    for dt, rows in IMPLICIT[interpolated].items():
        _, (states, touched, iterations, converged) = jax.vmap(lambda rho: tc.generalized_alpha(
            blk, K, m, k, s0, f, 0.3, tc.BETA, dt, rho, n_steps=int(round(0.04 / dt)),
            interpolated=interpolated))(jnp.array([1.0, 0.8, 0.5]))
        x_c = tc.centre(m, states.u, 0)
        normal = np.asarray(touched.normal).sum(-1) / weight
        for i, (error, low, high, newton, chatters) in enumerate(rows):
            got = (x_c[i, -1] - x0 - theory) / theory
            if not chatters:
                assert bool(np.all(converged[i])), (dt, i)
                assert (_e(got), f"{normal[i].min():.2f}", f"{normal[i].max():.1f}",
                        f"{float(iterations[i].mean()):.2f}") == (error, low, high, newton), (dt, i)
                continue
            assert 0.5 < got / float(error) < 2.0, (dt, i, got)
            assert 0.5 < normal[i].max() / float(high) < 2.0, (dt, i, normal[i].max())
            assert abs(float(iterations[i].mean()) - float(newton)) < 0.5, (dt, i)
