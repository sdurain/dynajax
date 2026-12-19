"""The contact of an implicit time step far below the explicit stable one (task T08.9, decision
``docs/decisions/2026-12-15-contact-small-steps.md``).

The Lagrange multipliers stopped their semi-smooth Newton when its equations were below ``tol`` times the largest
force of the iterate, the inertia of the displacements since the start A u among them: a force that grows as 1 / dt^2,
so that at small steps the prediction passed the test with no Newton step at all, a body at rest on its plane off by
33 to 3400 times its weight, a body falling on it passing through. The references are independent of the analysis:
the rigid mass, whose discrete motion of generalized-alpha (the forces interpolated) on a plane is solved by hand, and
the multipliers of a deformable block by NumPy (a linear complementarity problem per step, Murty's principal
pivoting, the step matrix dense), K, M and the load alone taken from dyna_jax.
"""
import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from test_augmented_transient import G, MASS, column, moved, square, warned

pytestmark = pytest.mark.usefixtures("on_the_cpu")

#: The penalty of a contact of method "lagrange" scales its complementarity functions only: from 1e-3 to 1e3 of it.
SCALES = jnp.asarray([1e-3, 1.0, 1e3])


def coefficients(rho_inf=0.5):
    """(alpha_m, alpha_f, gamma, beta) of Chung and Hulbert's generalized-alpha."""
    alpha_m, alpha_f = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0), rho_inf / (rho_inf + 1.0)
    return alpha_m, alpha_f, 0.5 - alpha_m + alpha_f, 0.25 * (1.0 - alpha_m + alpha_f) ** 2


def rigid_mass(dt, n, height=0.0, speed=0.3, plane=lambda t: 0.3 * t):
    """N / (m g) [n + 1] of a rigid mass on a plane at y = plane(t), by hand: generalized-alpha with the forces
    interpolated, (1 - a_m) m a_n+1 + a_m m a_n + (1 - a_f)(m g - N_n+1) + a_f (m g - N_n) = 0, Newmark's relations,
    a_0 = -g (no contact force at the start), the exact contact: the free motion of the step, or, where it would go
    below the plane, the mass on it and N from the equation (positive: checked). From y = ``height`` at ``speed``."""
    alpha_m, alpha_f, gamma, beta = coefficients()
    t = dt * np.arange(n + 1)
    y, v, a, N = height, speed, -G, [0.0]
    for k in range(n):
        free = -(alpha_m * a + (1.0 - alpha_f) * G + alpha_f * (G - N[-1])) / (1.0 - alpha_m)
        y_free = y + dt * v + dt * dt * ((0.5 - beta) * a + beta * free)
        if y_free >= plane(t[k + 1]):
            a_next, y_next, force = free, y_free, 0.0
        else:
            y_next = plane(t[k + 1])
            a_next = (y_next - y - dt * v) / (beta * dt * dt) - (0.5 / beta - 1.0) * a
            force = ((1.0 - alpha_m) * a_next + alpha_m * a + alpha_f * (G - N[-1])) / (1.0 - alpha_f) + G
            assert force >= 0.0
        v = v + dt * ((1.0 - gamma) * a + gamma * a_next)
        y, a = y_next, a_next
        N.append(force)
    return np.array(N) / G


def murty(W, q):
    """z >= 0 with w = q + W z >= 0 and z w = 0, W symmetric positive definite: Murty's least-index principal
    pivoting."""
    active = np.zeros(q.size, bool)
    scale = np.abs(q).max()
    for _ in range(10 * q.size + 50):
        z = np.zeros(q.size)
        if active.any():
            z[active] = np.linalg.solve(W[np.ix_(active, active)], -q[active])
        w = q + W @ z
        wrong = np.flatnonzero((active & (z < -1e-13 * scale)) | (~active & (w < -1e-13 * scale)))
        if wrong.size == 0:
            return np.where(active, z, 0.0)
        active[wrong[0]] = ~active[wrong[0]]
    raise RuntimeError("Murty's pivoting did not end")


def numpy_multipliers(K, M, f, R, gap, v0, dt, n):
    """The normal forces [n + 1, p] of the nodes of the rows R [p, N] (their gaps gap + R u >= 0, ``gap`` [p] or per
    step [n, p]) by NumPy: the same generalized-alpha, each step the complementarity problem of its multipliers
    (dense), from rest at speed v0."""
    alpha_m, alpha_f, gamma, beta = coefficients()
    S = (1.0 - alpha_m) / (beta * dt * dt) * M + (1.0 - alpha_f) * K
    S_R = np.linalg.solve(S, R.T)
    W = (1.0 - alpha_f) * R @ S_R
    u, v, lam = np.zeros(K.shape[0]), v0, np.zeros(R.shape[0])
    a = np.linalg.solve(M, f)
    out = [lam]
    for gaps in np.broadcast_to(gap, (n, R.shape[0])):
        star = u + dt * v + dt * dt * (0.5 - beta) * a
        rhs = (1.0 - alpha_m) / (beta * dt * dt) * M @ star - alpha_m * M @ a + (1.0 - alpha_f) * f - alpha_f * (
            K @ u - f - R.T @ lam)
        base = np.linalg.solve(S, rhs)
        lam = murty(W, gaps + R @ base)
        u_next = base + (1.0 - alpha_f) * S_R @ lam
        a_next = (u_next - star) / (beta * dt * dt)
        v = v + dt * ((1.0 - gamma) * a + gamma * a_next)
        u, a = u_next, a_next
        out.append(lam)
    return np.array(out)


def posed_or_falling(structure, dt, c, fall=False):
    """(N / (m g) [41], the result) of 40 steps of ``dt`` of the `square` at the penalty ``c``: at rest on its plane
    rising at 0.3 m/s, or (``fall``) thrown down at 0.3 m/s onto its plane fixed 20 steps of that speed below."""
    t = dt * jnp.arange(41.0)
    y = jnp.full_like(t, -0.3 * 20 * dt) if fall else 0.3 * t
    values = {"touch.penalty": c, **({"rise.y": -0.3} if fall else {})}
    result = dj.analysis.transient_analysis(structure, values, {"time": t, "plane.point": jnp.stack(
        [jnp.zeros_like(t), y], axis=-1)}, settings=dj.analysis.transient_settings(tol=1e-11, throw=False))
    return result.contact.normal.max(1) / (MASS * G), result


def test_lagrange_multipliers_at_small_steps():
    """The square of `test_augmented_transient` (a rigid mass, method "lagrange"), at rest on its plane rising at 0.3
    m/s, then thrown down at 0.3 m/s onto a fixed plane (it hits it near the 20th step), steps of 10 us to 10 ns,
    penalties 1e-3 to 1e3 of the default (``jax.vmap``; the scale of the complementarity functions), ``tol`` 1e-11: the
    normal force of every step is that of the rigid mass by hand to 1e-4 of the weight (measured 2.5e-6 at rest,
    2.1e-7 falling), every step succeeds. Before: off by 33 to 3400 times the weight from 10 us down, the prediction
    taken as the solution (0.07 to 0.13 Newton step a step); the body fell through. ``jax.grad`` of the force of the
    10th step at 0.1 us by the gravity is that of the rigid mass, -m N_10 / (m g), to 1e-6 (measured 2e-9)."""
    exact = square("lagrange")
    for fall in (False, True):
        run = jax.jit(jax.vmap(lambda dt, c: posed_or_falling(exact, dt, c, fall), in_axes=(None, 0)))
        for dt in (1e-5, 1e-6, 1e-7, 1e-8):
            force, result = run(dt, SCALES)
            reference = rigid_mass(dt, 40, 0.3 * 20 * dt, -0.3, lambda _: 0.0) if fall else rigid_mass(dt, 40)
            assert np.all(np.asarray(result.status == dfx.RESULTS.successful)), (dt, fall)
            assert float(jnp.max(jnp.abs(force - reference))) < 1e-4, (dt, fall)

    def last(weight):
        return moved(exact, 1e-7, {"weight.y": weight}, n=10)[0][-1] * MASS * G

    assert abs(float(jax.grad(last)(-G)) / (MASS * rigid_mass(1e-7, 10)[-1]) + 1.0) < 1e-6


def test_the_declared_scale_of_lagrange_changes_no_force():
    """The square of `test_augmented_transient` (method "lagrange"), steps of 1 ms, its penalty from 1e-3 to 1e8
    (``jax.vmap``; the scale k of the complementarity functions, not of the solution): at rest on its plane rising at
    0.3 m/s, E 1e9, 200 steps; thrown down at 0.3 m/s onto its plane fixed 20 steps below, E 2e11, 40 steps. The normal
    force of every step is that of the rigid mass by hand to 1e-8 of the weight at rest (measured 1.7e-11), to 1e-5 in
    the fall (measured 4.9e-6 under ``jax.vmap``, 3.3e-11 alone: its 17th step ends on the plane to the round-off),
    every step succeeds. Before (the round-off of a gap read as k times it in the force that the pair reports, a force
    far above the resistance of the pair: steps taken with no Newton step): at rest, off by 3.5e-3 at 1e6 and 0.30 at
    1e8 (a review of task T08.9); with the floor of every row at the resistance (the first remedy tried), the falls fail
    (the rows of the kinematics, scaled by k, never below it)."""
    def force(c, values, n, y):
        t = 1e-3 * jnp.arange(n + 1.0)
        result = dj.analysis.transient_analysis(square("lagrange"), {"touch.penalty": c, **values}, {
            "time": t, "plane.point": jnp.stack([jnp.zeros_like(t), y(t)], axis=-1)},
            settings=dj.analysis.transient_settings(throw=False))
        return result.contact.normal.max(1) / (MASS * G), result.status

    for scales, values, n, y, reference, tolerance in (
            ([1.0, 1e6, 1e8], {"body.E": 1e9}, 200, lambda t: 0.3 * t, rigid_mass(1e-3, 200), 1e-8),
            ([1e-3, 1.0, 1e3], {"body.E": 2e11, "rise.y": -0.3}, 40, lambda t: jnp.full_like(t, -6e-3),
             rigid_mass(1e-3, 40, 6e-3, -0.3, lambda _: 0.0), 1e-5)):
        normal, status = jax.jit(jax.vmap(lambda c: force(c, values, n, y)))(jnp.asarray(scales))
        assert np.all(np.asarray(status == dfx.RESULTS.successful)), values
        assert float(jnp.max(jnp.abs(normal - reference))) < tolerance, values


def test_a_given_gap_is_in_the_round_off_of_a_pair():
    """The square of `test_augmented_transient` (method "lagrange", the given gap of its other bottom node 1 m), E 2e11,
    thrown down at 0.3 m/s from its fixed plane, 100 steps of 0.1 ms, its penalty 0.1 and 10 (a tenth and ten times the
    default), each analysis alone: it bounces off at the first step (1014 times its weight) and flies; every step
    succeeds, its normal force that of the rigid mass by hand to 1e-8 of the weight (measured 5.7e-13). Before (the
    round-off of the kinematics of the open pair, one epsilon of its gap of 1 m times k, 18 times the floor of its row,
    which held its displacement alone): the Newton of the 85th step cycled on that round-off, the analysis ended at
    max_steps (the second review of task T08.9)."""
    exact, t = square("lagrange"), 1e-4 * jnp.arange(101.0)
    reference = rigid_mass(1e-4, 100, 0.0, -0.3, lambda _: 0.0)
    for c in (0.1, 10.0):
        result = dj.analysis.transient_analysis(exact, {"touch.penalty": c, "body.E": 2e11, "rise.y": -0.3}, {
            "time": t, "plane.point": jnp.zeros((t.size, 2))}, settings=dj.analysis.transient_settings(throw=False))
        assert bool(result.status == dfx.RESULTS.successful), c
        assert float(jnp.max(jnp.abs(result.contact.normal.max(1) / (MASS * G) - reference))) < 1e-8, c


def test_a_contact_tol_out_of_reach_is_said(caplog):
    """The `column` on its feet 5 mm apart, method "augmented", 30 steps of 0.1 us, alone and under ``jax.vmap`` of
    two gravities: the round-off of the positions of its pairs over the rate of its updates is above ``contact_tol``
    there, which a WARNING says once per analysis (the column is then off by 5.8e-3 of its weight at 0.1 us, 3.6e-2 at
    10 ns, 60 steps against NumPy's multipliers); none with method "lagrange" (3.7e-4) nor at 10 us (2.7e-4).
    Before: nothing said (a review of task T08.9)."""
    def said(structure, dt, gravity=None):
        t = dt * jnp.arange(31.0)

        def run(g):
            return dj.analysis.transient_analysis(structure, None if g is None else {"weight.y": g}, {
                "time": t, "plane.point": jnp.stack([jnp.zeros_like(t), 0.3 * t], axis=-1)},
                settings=dj.analysis.transient_settings(throw=False)).contact.normal

        caplog.clear()
        with caplog.at_level("WARNING", logger="dyna_jax"):
            jax.block_until_ready(run(None) if gravity is None else jax.vmap(run)(gravity))
        return [r.getMessage() for r in caplog.records if "cannot be settled" in r.getMessage()]

    augmented = column("augmented", width=0.005)[0]
    for text in (said(augmented, 1e-7), said(augmented, 1e-7, jnp.asarray([-G, -2.0 * G]))):
        assert len(text) == 1 and "contact_tol=0.0001" in text[0] and "method='lagrange'" in text[0]
    assert said(augmented, 1e-5) == [] and said(column("lagrange", width=0.005)[0], 1e-7) == []


@pytest.mark.slow
def test_a_deformable_block_against_numpy_multipliers():
    """A block of 4 x 2 quad4 (40 x 20 mm, E = 1 MPa, rho = 1000), free, thrown at 0.5 m/s onto a rigid plane 5 dt
    below it, method "lagrange", 40 steps of 0.1 us and 10 ns: the normal forces of its five pairs at every step are
    those of NumPy's multipliers to 1e-6 of the largest (measured 1.1e-13). Before: 3.5e-4 at 0.1 us, 3.0 at 10 ns (the
    impact missed)."""
    mesh = rectangle(4, 2, 0.04, 0.02)
    setup = dj.model.Setup(mesh)
    setup.material("soft", E=1e6, nu=0.3, rho=1000.0)
    setup.elements("cells", formulation="plane_strain")
    setup.gravity("weight", y=-G)
    setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), y=-0.5)
    setup.rigid("plane", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="plane", method="lagrange")
    structure = setup.build()
    dofmap = structure.dofmap
    K, M = np.asarray(structure.stiffness().todense()), np.asarray(structure.mass().todense())
    slaves = np.asarray(structure.topology.contacts[0].slave)
    R = np.stack([np.asarray(dofmap.restrict(jnp.zeros((dofmap.n_nodes, 2)).at[i, 1].set(1.0))) for i in slaves])
    v0 = np.asarray(dofmap.restrict(jnp.zeros((dofmap.n_nodes, 2)).at[:, 1].set(-0.5)))
    for dt in (1e-7, 1e-8):
        t = dt * np.arange(41)
        plane = np.stack([np.zeros_like(t), np.full_like(t, -5 * dt)], axis=-1)
        result = dj.analysis.transient_analysis(structure, None, {"time": t, "plane.point": plane})
        reference = numpy_multipliers(K, M, np.asarray(structure.load()), R, np.full(slaves.size, 5 * dt), v0, dt, 40)
        assert np.abs(np.asarray(result.contact.normal) - reference).max() < 1e-6 * np.abs(reference).max(), dt


def column_forces(structure, dt, n):
    """The normal forces [n + 1, 2] of the feet of the `column` (``structure``) on its plane rising at 0.3 m/s, by
    NumPy's multipliers: its rows R on the free dofs through the relations, T^T of a unit force on each foot."""
    dofmap = structure.dofmap
    K, M = np.asarray(structure.stiffness().todense()), np.asarray(structure.mass().todense())
    feet = np.asarray(structure.topology.contacts[0].slave)
    R = np.stack([np.asarray(dofmap._project(jnp.zeros((dofmap.n_nodes, 2)).at[i, 1].set(1.0))) for i in feet])
    v0 = np.asarray(dofmap.restrict(jnp.zeros((dofmap.n_nodes, 2)).at[:, 1].set(0.3)))
    gaps = -0.3 * dt * np.arange(1, n + 1)[:, None] * np.ones(feet.size)
    return numpy_multipliers(K, M, np.asarray(structure.load()), R, gaps, v0, dt, n)


@pytest.mark.parametrize("method", ["augmented", "lagrange"])
def test_a_column_on_two_close_feet(method, caplog):
    """The `column` of `test_augmented_transient` (a rigid body by relations on its two feet, 5 mm apart: the
    resistance to its rocking 13 333 times that of a foot alone), 60 steps of 0.1 ms and 10 us at the default
    settings: the normal force of each foot at every step is that of NumPy's multipliers to 1e-3 of the weight
    (measured 2.8e-4 with method "augmented", 3.3e-6 with "lagrange"), every step succeeds, no WARNING; ``jax.vmap``
    of ``jax.grad`` of the forces by the gravity is their central difference to 1e-4 (measured 6.2e-6 and 2.3e-9).
    Before, method "augmented": a foot lost its load to the other, off by 0.91 of the weight (the coupled resistance
    unseen: the updates stopped while the rocking was far from settled), with a WARNING; method "lagrange": off by
    1.5e-3 at 10 us (the test of the inertia, `test_lagrange_multipliers_at_small_steps`), singular at 1 us."""
    structure, weight = column(method, width=0.005)
    for dt in (1e-4, 1e-5):
        t = dt * jnp.arange(61.0)
        path = {"time": t, "plane.point": jnp.stack([jnp.zeros_like(t), 0.3 * t], axis=-1)}
        result = []
        assert warned(caplog, lambda: result.append(dj.analysis.transient_analysis(
            structure, None, path, settings=dj.analysis.transient_settings(throw=False)))) == []
        assert bool(result[0].status == dfx.RESULTS.successful), dt
        reference = column_forces(structure, dt, 60) / weight
        assert np.abs(np.asarray(result[0].contact.normal) / weight - reference).max() < 1e-3, dt

    def carried(gravity):                                   # 20 steps of 10 us: the forces on the feet at the last
        t = 1e-5 * jnp.arange(21.0)
        path = {"time": t, "plane.point": jnp.stack([jnp.zeros_like(t), 0.3 * t], axis=-1)}
        return jnp.sum(dj.analysis.transient_analysis(structure, {"weight.y": gravity}, path).contact.normal[-1])

    slopes = jax.vmap(jax.grad(carried))(jnp.asarray([-G, -2.0 * G]))
    assert abs(float(slopes[0]) * 2e-3 / float(carried(-G + 1e-3) - carried(-G - 1e-3)) - 1.0) < 1e-4
