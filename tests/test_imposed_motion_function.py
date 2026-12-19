"""An imposed displacement given as a function of time (task TR4, decision
``docs/decisions/2026-12-04-imposed-motion-function.md``): ``{"time": t, "clamp.z": lambda t: A * jnp.sin(w * t)}``
on a `Structure` and on a reduced model, its velocity and acceleration exact (``jax.jvp`` of the function), from the
start (the free accelerations with the inertia of the held masses) and at every step of generalized-alpha, central
differences and the solvers of Diffrax.

The references are independent of the analysis: the modal solution of the motion relative to the base (every
eigenpair of the dense K and M by ``scipy.linalg.eigh``; each mode forced by sines in closed form, and started by the
relative velocity of the base), the reactions M a + K u of the full matrices of the mesh without supports on that exact
motion, the full model for a reduced model of a complete basis, the same support written as a displacement for the
second member of a linear relation, central finite differences for the derivatives, the loop for ``jax.vmap``.
"""
import logging
import re
from typing import Any, NamedTuple

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from dyna_jax.analysis import _explicit
from helpers import reduction
from test_reduced_model import two_blocks, worst
from test_reduced_transient import TIME, against_full
from test_transient_analysis import AMPLITUDE, MESH, TIP, beam, orders, relative

#: on the CPU (the factorization of the full model) also with DYNA_JAX_GPU=1 (conftest), but the test marked gpu
pytestmark = pytest.mark.usefixtures("on_the_cpu")
#: The clamped nodes of the beam (x = 0).
CLAMPED = MESH.node_sets["x0"]


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


# ------------------------------------------------------------------------------------------- the oracle
class Base(NamedTuple):
    """A motion of the base along z: ``function`` u_b(t) in JAX (the value of the path), ``exact(t)`` (u_b, u_b'') in
    NumPy, ``terms`` -u_b'' = sum G sin(O t), ``velocity`` u_b'(0)."""

    function: Any
    exact: Any
    terms: list
    velocity: float


def cubed(W: float) -> Base:
    """u_b = A sin^3(W t): its displacement, velocity and acceleration zero at t = 0 (sin^3 x = (3 sin x - sin 3x) /
    4)."""
    A = AMPLITUDE

    def exact(t):
        return A * np.sin(W * t) ** 3, A * W**2 * (-3 * np.sin(W * t) + 9 * np.sin(3 * W * t)) / 4

    return Base(lambda t: A * jnp.sin(W * t) ** 3, exact, [(3 * A * W**2 / 4, W), (-9 * A * W**2 / 4, 3 * W)], 0.0)


def sine(W: float) -> Base:
    """u_b = A sin(W t): it starts with the velocity A W."""
    A = AMPLITUDE
    return Base(lambda t: A * jnp.sin(W * t), lambda t: (A * np.sin(W * t), -A * W**2 * np.sin(W * t)),
                [(A * W**2, W)], A * W)


class Oracle(NamedTuple):
    """The modal solution of the clamped beam (`beam`) whose clamp moves along z, for one mass: the eigenpairs of its
    dense K and M on the free dofs (``w`` [n], ``phi`` [n_free, n] normalized to M), ``M_free``, the full ``M`` and
    ``K`` of the mesh without supports (every dof), ``iota`` the rigid motion along z [n_dofs], ``free`` the indices of
    the free dofs, ``prescribed`` the mask of the clamped ones. The beam starts at rest (its free dofs at u = v = 0)."""

    w: np.ndarray
    phi: np.ndarray
    M_free: np.ndarray
    M: np.ndarray
    K: np.ndarray
    iota: np.ndarray
    free: np.ndarray
    prescribed: np.ndarray

    def motion(self, t, base: Base) -> tuple:
        """``(u, a)`` [n_t, n_dofs] on every dof: u = u_b iota + w on the free dofs, w the motion relative to the base,
        M_ff w'' + K_ff w = -(M iota)_f u_b'' from w(0) = 0, w'(0) = -u_b'(0) iota_f (each mode forced by the sines of
        -u_b'' and started by its relative velocity)."""
        w, phi = self.w, self.phi
        p = phi.T @ (self.M @ self.iota)[self.free]
        start = phi.T @ self.M_free @ (-base.velocity * self.iota[self.free])
        tt = np.asarray(t)[:, None]
        q = sum(p * G / (w**2 - O**2) * (np.sin(O * tt) - O / w * np.sin(w * tt)) for G, O in base.terms)
        a = sum(p * G / (w**2 - O**2) * (-O**2 * np.sin(O * tt) + O * w * np.sin(w * tt)) for G, O in base.terms)
        q, a = q + start / w * np.sin(w * tt), a - start * w * np.sin(w * tt)
        u_b, a_b = base.exact(np.asarray(t))
        u, acceleration = np.outer(u_b, self.iota), np.outer(a_b, self.iota)
        u[:, self.free] += q @ phi.T
        acceleration[:, self.free] += a @ phi.T
        return u, acceleration

    def errors(self, run, base: Base) -> tuple:
        """The errors of a run relative to the largest exact value: the displacements of the free dofs and the reactions
        on the clamped dofs (M a + K u there)."""
        t = np.asarray(run.time)
        u, a = self.motion(t, base)
        reactions = (a @ self.M.T + u @ self.K.T)[:, self.prescribed]
        found = np.asarray(run.reactions).reshape(t.size, -1)
        assert np.all(found[:, ~self.prescribed] == 0.0)
        return relative(np.asarray(run.displacement).reshape(t.size, -1)[:, self.free], u[:, self.free]), \
            relative(found[:, self.prescribed], reactions)


ORACLES = {}


def oracle(structure, mass: str = "consistent") -> Oracle:
    """The `Oracle` of the beam ``structure`` for ``mass`` (computed once)."""
    if mass not in ORACLES:
        lumped = mass == "lumped"
        K, M = np.asarray(structure.stiffness().todense()), np.asarray(structure.mass(lumped=lumped).todense())
        w2, phi = scipy.linalg.eigh(K, M)
        free = beam(clamped=False)
        dofmap = structure.dofmap
        iota = np.zeros(dofmap.n_dofs)
        iota[2::3] = 1.0
        ORACLES[mass] = Oracle(np.sqrt(w2), phi, M, np.asarray(free.mass(lumped=lumped).todense()),
                               np.asarray(free.stiffness().todense()), iota, np.asarray(dofmap.free),
                               np.asarray(structure.topology.prescribed))
    return ORACLES[mass]


@pytest.fixture(scope="module")
def plain():
    return beam()


def frequency(structure) -> float:
    """0.6 times the first circular frequency of the beam (consistent mass): the frequency of the bases."""
    return 0.6 * oracle(structure).w[0]


def duration(structure, periods: int = 3) -> float:
    return periods * 2 * np.pi / oracle(structure).w[0]


# ------------------------------------------------------------------------------------------- generalized-alpha
@pytest.mark.slow
def test_a_base_motion_against_the_modal_solution(plain):
    """The clamp moves as A sin^3(Omega t), a function of time (``"clamp.z"``), Omega = 0.6 omega_1 (the case
    ``excited`` of ``test_transient_analysis.py``), three periods of the first mode, rho_inf 0.5: the free dofs at order
    2 like the samples (orders above 1.8, error below 1e-3 at 1600 steps; measured 1.91 and 1.95, 6.9e-3, 1.8e-3,
    4.7e-4, the samples 4.7e-4 too), the held dofs on the function at every instant (bit for bit), its values in
    ``result.path`` (bit for bit). With ``substeps=4`` on 401 instants, the error of the samples on 1601 instants (to 2
    %: measured 4.72e-4 against 4.75e-4) where the samples on the same 401 instants and 4 substeps add the error of
    their linear interpolation (above 1.2 times; measured 6.09e-4, 1.28 times)."""
    base = cubed(frequency(plain))
    truth = oracle(plain)
    errors = []
    for n in (400, 800, 1600):
        t = np.linspace(0.0, duration(plain), n + 1)
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function})
        errors.append(truth.errors(run, base)[0])
    samples = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.exact(t)[0]})
    held = np.asarray(jax.vmap(base.function)(jnp.asarray(t)))
    np.testing.assert_array_equal(run.path["clamp.z"], held)
    np.testing.assert_array_equal(np.asarray(run.displacement)[:, CLAMPED, 2],
                                  np.repeat(held[:, None], CLAMPED.size, 1))
    coarse = np.linspace(0.0, duration(plain), 401)
    four = settings(substeps=4)
    substepped = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": coarse, "clamp.z": base.function},
                                                settings=four)
    interpolated = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": coarse,
                                                                         "clamp.z": base.exact(coarse)[0]},
                                                  settings=four)
    fine, substeps, linear = (truth.errors(r, base)[0] for r in (samples, substepped, interpolated))
    print("a base motion:", errors, orders(errors), "samples", fine, "substeps", substeps, "interpolated", linear)
    assert np.all(orders(errors) > 1.8) and errors[-1] < 1e-3
    assert abs(substeps / fine - 1.0) < 2e-2 and linear > 1.2 * fine


@pytest.mark.slow
def test_a_start_with_a_velocity(plain):
    """The clamp moves as A sin(Omega t): it starts with the velocity A Omega, the beam at rest, so that the motion
    relative to the base starts with the velocity -A Omega on the free dofs (each mode started so, the modal solution in
    closed form). The function: v = A Omega on the clamped dofs at t0 exactly (bit for bit) and a0 with the inertia of
    the held masses; the free dofs of order 2 from the start, rho_inf 0.5, one period, once the step resolves the
    highest mode of the beam that the jump of the relative velocity excites (omega_max h 0.33, 0.16, 0.08 at 3200, 6400,
    12 800 steps: orders above 1.8, error below 1e-4 at 12 800 steps; measured 1.88 and 1.98, 6.9e-4, 1.9e-4, 4.8e-5;
    at 1600 steps, omega_max h 0.66, 1.7e-3, order 1.3). The samples start the clamp on the slope of their first
    interval, A sin(Omega h) / h, of second order in h: the same error to 1e-5 (measured 1.7e-6), that of the jump."""
    W = frequency(plain)
    base = sine(W)
    truth = oracle(plain)
    errors = []
    for n in (3200, 6400, 12800):
        t = np.linspace(0.0, duration(plain, 1), n + 1)
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function})
        errors.append(truth.errors(run, base)[0])
    assert np.all(np.asarray(run.velocity)[0, CLAMPED, 2] == np.float64(AMPLITUDE * W))
    samples = truth.errors(dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t,
                                                                                  "clamp.z": base.exact(t)[0]}), base)
    print("a start with a velocity:", errors, orders(errors), "samples", samples[0])
    assert np.all(orders(errors) > 1.8) and errors[-1] < 1e-4 and abs(samples[0] / errors[-1] - 1.0) < 1e-5


@pytest.mark.slow
def test_the_reactions_at_rho_inf_1(plain):
    """At rho_inf = 1 (the trapezoidal rule), the reactions of the clamp moving as A sin^3(Omega t): on samples,
    Newmark's relations on the held dofs keep an oscillation of period 2h that does not decay, the reactions off by
    0.18 whatever the step (decision of 26/11; measured 0.185, 0.182, 0.182 at 400, 800, 1600 steps); given as a
    function, the held dofs on its velocity and acceleration at each step, the reactions converge (below 2e-3 at 1600
    steps, orders above 1.4; measured 1.27e-2, 3.7e-3, 1.3e-3, orders 1.77 and 1.51: the accelerations of the free dofs
    of the trapezoidal rule, which damps no unresolved mode); the free dofs at order 2 (measured 4.9e-3, 1.3e-3,
    3.1e-4, orders 1.92 and 2.04). The energy balance counts the work of the support on its exact motion: its
    numerical part of order 2 in the step (below 3e-5 of the largest kinetic energy at 400 steps, orders above 1.9;
    measured 2.1e-5, 5.2e-6, 1.3e-6, orders 2.00), zero to round-off on samples only (`test_transient_analysis.py`)."""
    base = cubed(frequency(plain))
    truth = oracle(plain)
    trapezoidal = settings(rho_inf=1.0)
    found, sampled, numerical = [], [], []
    for n in (400, 800, 1600):
        t = np.linspace(0.0, duration(plain), n + 1)
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function},
                                             settings=trapezoidal)
        found.append(truth.errors(run, base))
        energy = run.energy
        numerical.append(float(np.abs(np.asarray(energy["numerical"])).max() / np.max(energy["kinetic"])))
        samples = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.exact(t)[0]},
                                                 settings=trapezoidal)
        sampled.append(truth.errors(samples, base)[1])
    found = np.array(found)
    print("rho_inf 1:", found, orders(found[:, 1]), "samples", sampled, "numerical", numerical, orders(numerical))
    assert np.all(np.asarray(sampled) > 0.15)
    assert np.all(orders(found[:, 1]) > 1.4) and found[-1, 1] < 2e-3
    assert np.all(orders(found[:, 0]) > 1.8) and found[-1, 0] < 1e-3
    assert np.all(orders(numerical) > 1.9) and numerical[0] < 3e-5


@pytest.mark.slow
def test_the_function_against_finer_samples(plain):
    """1600 steps of generalized-alpha over three periods under the function A sin^3(Omega t) against the same steps
    under its samples on 101, 201, 401, 801 instants (16, 8, 4, 2 substeps): the difference of the displacements
    decreases at order 2 at least, the error of the linear interpolation of the samples (orders above 1.9; measured
    2.44, 2.09, 2.33: 6.7e-3, 1.2e-3, 2.9e-4, 5.8e-5)."""
    base = cubed(frequency(plain))
    t = np.linspace(0.0, duration(plain), 101)
    exact = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function},
                                           settings=settings(substeps=16))
    differences = []
    for k in (1, 2, 4, 8):
        instants = np.linspace(0.0, duration(plain), 100 * k + 1)
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": instants,
                                                                     "clamp.z": base.exact(instants)[0]},
                                             settings=settings(substeps=16 // k))
        differences.append(worst(np.asarray(run.displacement)[::k], exact.displacement))
    print("the function against its samples:", differences, orders(differences))
    assert np.all(orders(differences) > 1.9)


def test_the_second_member_of_a_relation_as_a_function(plain):
    """The tip held by a linear relation to a clamped node, u_z(tip) - u_z(clamped) = v(t), its second member
    ``"tie.value"`` the function A sin(Omega t) (the slaves of the relation, held by the same code as the held dofs:
    their velocity and acceleration those of the function, the step on T q + u_0): the motion equals that of the tip
    held by a displacement on the same function, to 1e-10 of the largest displacement (measured 1.1e-15), from the
    start (its velocity A Omega there) on."""
    W = frequency(plain)
    base = sine(W)
    setup = dj.model.Setup(MESH)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.constraint("tie", [("x1", "z", 1.0), ([int(CLAMPED[0])], "z", -1.0)], value=0.0)
    tied = setup.build()
    setup = dj.model.Setup(MESH)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.displacement("tip", nodes="x1", z=0.0)
    held = setup.build()
    t = np.linspace(0.0, duration(plain, 1), 201)
    relation = dj.analysis.transient_analysis(tied, None, {"time": t, "tie.value": base.function})
    support = dj.analysis.transient_analysis(held, None, {"time": t, "tip.z": base.function})
    gap = worst(relation.displacement, support.displacement)
    print("a relation against a displacement:", gap)
    assert gap < 1e-10 and worst(relation.velocity, support.velocity) < 1e-10
    assert np.all(np.asarray(relation.velocity)[0, MESH.node_sets["x1"], 2] == np.float64(AMPLITUDE * W))


# ------------------------------------------------------------------------------------------- a reduced model
def test_a_complete_basis_with_a_press_as_a_function():
    """The press of ``test_a_complete_basis_from_its_static_and_with_a_moving_support`` (``test_reduced_transient.py``,
    two blocks with friction and a drive) moving as -1e-3 (1 + 0.5 sin(300 t)), a function of time: a complete basis
    equals the full model to 1e-10 (measured 5.7e-13), its velocity at the start the derivative of the function on the
    pressed nodes, -0.15 (to 1e-15), the work of the press in the energy."""
    mesh, structure = two_blocks()
    reduced = reduction(structure, keep="all", complete=True)
    tight = settings(tol=1e-12)
    path = {"time": TIME, "press.z": lambda t: -1e-3 * (1.0 + 0.5 * jnp.sin(300.0 * t))}
    full = dj.analysis.transient_analysis(structure, None, path, settings=tight)
    result = dj.analysis.transient_analysis(reduced, None, path, settings=tight)
    differences = against_full(reduced, full, result)
    print("a complete basis:", max(differences.values()))
    assert max(differences.values()) < 1e-10, differences
    pressed = mesh.node_sets["upper_z1"]
    for run in (full, result):
        np.testing.assert_allclose(np.asarray(run.velocity)[0, pressed, 2], -0.15, rtol=0, atol=1e-15)
    assert float(np.abs(np.asarray(full.energy["external"])).max()) > 0.0


# ------------------------------------------------------------------------------------------- the other schemes
@pytest.mark.slow
def test_central_differences_with_both_masses(plain):
    """Central differences under the clamp moving as A sin^3(Omega t), a function of time, two periods: on the lumped
    mass with paths of instants 1, 1/2, 1/4 of the automatic step apart (one step per interval), of order 2 (orders in
    (1.85, 2.15), error below 1e-4 at 1/4; measured 2.01 and 2.00, 2.1e-4, 5.3e-5, 1.3e-5), and so are the reactions,
    which now hold the inertia of the held masses (on samples they lack it, 1.5e-2 of them,
    ``test_transient_explicit.py``; measured 1.96 and 1.98, 6.4e-5 at 1/4); the consistent mass with a moving support
    (refused on samples) likewise, at its own stable step (measured 2.05 and 2.01, 5.1e-6; the reactions 1.90 and
    1.90, 2.5e-5). The energy balance oscillates at order 2 without drifting (below 1e-4 of the kinetic energy at 1/4;
    measured 6.2e-6 lumped, 2.4e-6 consistent)."""
    base = cubed(frequency(plain))
    end = duration(plain, 2)
    for mass in ("lumped", "consistent"):
        truth = oracle(plain, mass)
        step = float(_explicit._stable_step(plain, plain._params(None, "test"), lumped=mass == "lumped"))
        errors = []
        for fraction in (1.0, 0.5, 0.25):
            t = np.arange(0, int(end / (fraction * step)) + 1) * fraction * step
            run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function},
                                                 settings=settings(scheme="central-difference", mass=mass))
            assert int(run.steps.max()) == 1
            errors.append(truth.errors(run, base))
        errors = np.array(errors)
        energy = run.energy
        numerical = float(np.abs(np.asarray(energy["numerical"])).max() / np.max(energy["kinetic"]))
        print("central differences", mass, errors, orders(errors[:, 0]), orders(errors[:, 1]), numerical)
        for column in (0, 1):
            assert np.all((orders(errors[:, column]) > 1.85) & (orders(errors[:, column]) < 2.15))
        assert errors[-1, 0] < 1e-4 and errors[-1, 1] < 1e-4 and numerical < 1e-4


@pytest.mark.slow
def test_tsit5_with_both_masses(plain):
    """Tsit5 (rtol 1e-10, atol 1e-14) under the clamp moving as A sin^3(Omega t), a function of time, three periods on
    101 instants: the free dofs and the reactions to its tolerance whatever the instants (the motion of the support
    exact, no interpolation; below 1e-9 of the largest value; measured 4.3e-12 and 8.4e-12 lumped, 4.8e-11 and 6.2e-11
    consistent), on the lumped mass and on the consistent one (refused on samples), its steps between the instants
    (``step_ts``, no ``jump_ts``: 6814 lumped, 17 608 consistent); the energy balance to its tolerance (below 1e-9 of
    the kinetic energy; measured 2.5e-14 and 2.9e-11)."""
    base = cubed(frequency(plain))
    t = np.linspace(0.0, duration(plain), 101)
    for mass in ("lumped", "consistent"):
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": base.function},
                                             settings=settings(scheme="Tsit5", mass=mass, rtol=1e-10, atol=1e-14))
        errors = oracle(plain, mass).errors(run, base)
        energy = run.energy
        numerical = float(np.abs(np.asarray(energy["numerical"])).max() / np.max(energy["kinetic"]))
        print("Tsit5", mass, errors, int(run.steps.sum()), numerical)
        assert max(errors) < 1e-9 and numerical < 1e-9


def test_central_differences_on_a_reduced_model():
    """Central differences on a reduced model whose support moves (refused on samples: its mass couples the
    accelerations of the support to the coordinates, B^T M L a_l): the beam reduced on a complete basis against the
    full beam by central differences on the consistent mass (that of the reduced model, inverted there by the
    conjugate gradient at tol 1e-12), the same steps (a floor of steps above the stable steps of both), the clamp
    moving as A sin^3(Omega t): equal to 1e-10 of the largest value (measured: displacements 1.8e-13, velocities
    1.9e-13, accelerations 9.2e-12; 1.3e-10 for the accelerations at the default tol 1e-10)."""
    structure = beam()
    reduced = reduction(structure, keep="all", complete=True)
    base = cubed(frequency(structure))
    t = np.linspace(0.0, duration(structure, 1), 41)
    path = {"time": t, "clamp.z": base.function}
    explicit = settings(scheme="central-difference", mass="consistent", tol=1e-12)
    steps = max(int(dj.analysis.transient_analysis(model, {"tip.z": 0.0}, path, settings=explicit if model is
                                                   structure else settings(scheme="central-difference")).steps.max())
                for model in (structure, reduced))
    full = dj.analysis.transient_analysis(structure, {"tip.z": 0.0}, path, settings=settings(
        scheme="central-difference", mass="consistent", substeps=steps, tol=1e-12))
    result = dj.analysis.transient_analysis(reduced, {"tip.z": 0.0}, path, settings=settings(
        scheme="central-difference", substeps=steps))
    assert np.array_equal(full.steps, result.steps)
    differences = {name: worst(getattr(result, name), getattr(full, name))
                   for name in ("displacement", "velocity", "acceleration")}
    print("central differences on a reduced model:", steps, differences)
    assert max(differences.values()) < 1e-10, differences


# ------------------------------------------------------------------------------------------- the derivatives
def tip_of(structure, parameters, t, settings_=None):
    """The tip deflection under the clamp moving as A sin(W t), A and W the ``parameters`` closed in the function."""
    amplitude, omega = parameters[0], parameters[1]
    path = {"time": t, "clamp.z": lambda s: amplitude * jnp.sin(omega * s)}
    return dj.analysis.transient_analysis(structure, {"tip.z": 0.0}, path, settings=settings_,
                                          observe={"tip": lambda r: r.displacement[TIP, 2]}).observed["tip"]


@pytest.mark.slow
def test_the_derivatives_in_the_amplitude_and_the_frequency(plain):
    """The amplitude and the frequency of the motion of the clamp, closed in the function (traced values hoisted out of
    it, their derivatives through the velocity and the acceleration of the support, ``jax.jvp`` of the function), the
    root mean square of the tip deflection over two periods (81 instants, 2 substeps, the derivatives "both"):
    ``jax.grad`` against central finite differences (steps 1e-5 of each: 1e-7, measured 4.9e-12 and 6.8e-10),
    ``jax.jvp`` along a direction equal to the gradient's product (1e-10, measured 7.8e-16); ``jax.vmap`` over three
    frequencies equal to the loop (1e-12 of the largest, measured 2.3e-15), ``jax.jit`` of the analysis equal to the
    call (1e-14, measured 2.4e-15)."""
    t = jnp.linspace(0.0, duration(plain, 2), 81)
    W = frequency(plain)
    both = settings(substeps=2, derivatives="both")

    def rms(parameters):
        return jnp.sqrt(jnp.mean(tip_of(plain, parameters, t, both) ** 2))

    at = jnp.array([AMPLITUDE, W])
    gradient = np.asarray(jax.grad(rms)(at))
    steps = 1e-5 * np.asarray(at)
    differences = [float((rms(at.at[i].add(steps[i])) - rms(at.at[i].add(-steps[i]))) / (2 * steps[i]))
                   for i in range(2)]
    direction = jnp.array([0.3 * AMPLITUDE, -0.2 * W])
    _, tangent = jax.jvp(rms, (at,), (direction,))
    gaps = np.abs(gradient / np.asarray(differences) - 1.0)
    print("gradient against differences:", gaps, abs(float(tangent) / float(gradient @ direction) - 1.0))
    assert np.all(gaps < 1e-7) and abs(float(tangent) / float(gradient @ direction) - 1.0) < 1e-10
    omegas = jnp.array([0.5 * W, W, 1.5 * W])
    batch = jax.vmap(lambda w: tip_of(plain, jnp.array([AMPLITUDE, w]), t))(omegas)
    loop = jnp.stack([tip_of(plain, jnp.array([AMPLITUDE, w]), t) for w in omegas])
    compiled = jax.jit(lambda p: tip_of(plain, p, t))(at)
    called = tip_of(plain, at, t)
    print("vmap against the loop:", worst(batch, loop), "jit against the call:", worst(compiled, called))
    assert worst(batch, loop) <= 1e-12 and worst(compiled, called) <= 1e-14


def shaker(t):
    """The motion of the clamp of the tests of the compilations, m: a function of time defined once."""
    return 1e-4 * jnp.sin(2e3 * t)


def test_windows_under_vmap_and_a_second_call(plain, caplog):
    """Two windows of a run under the clamp moving as the function `shaker`, mapped by ``jax.vmap`` (their instants
    and their starts, the states of the run at their first instants) equal the run (1e-13 of the largest value,
    measured 2.3e-15): the restart keeps the velocity and the acceleration of the held dofs. A second call with the
    same function compiles nothing again (``jax.log_compiles``: no message "Compiling", measured none)."""
    t = np.linspace(0.0, 2e-3, 41)
    run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": shaker})
    starts = jax.tree.map(lambda a: a[jnp.array([0, 20])], run.state)
    times = jnp.stack([t[:21], t[20:]])
    windows = jax.vmap(lambda s, start: dj.analysis.transient_analysis(plain, {"tip.z": 0.0},
                                                                       {"time": s, "clamp.z": shaker}, start))
    mapped = windows(times, starts)
    together = jnp.concatenate([mapped.displacement[0], mapped.displacement[1, 1:]])
    print("windows against the run:", worst(together, run.displacement))
    assert worst(together, run.displacement) < 1e-13

    def call():
        return jax.block_until_ready(dj.analysis.transient_analysis(plain, {"tip.z": 0.0},
                                                                    {"time": t, "clamp.z": shaker}).displacement)

    call()
    caplog.clear()
    with jax.log_compiles(True), caplog.at_level(logging.WARNING, logger="jax"):
        call()
    assert [r.getMessage() for r in caplog.records if "Compiling" in r.getMessage()] == []


# ------------------------------------------------------------------------------------------- the refusals
def test_the_values_of_the_contacts_and_a_mix_are_refused():
    """A value of a contact given as a function of time is refused, with the values that may be and why the contacts
    may not (its penalty, its drive, a rigid master's point); a mix of functions and samples among the moving
    supports is refused, with what to do."""
    _, structure = two_blocks()
    t = jnp.linspace(0.0, 1e-3, 3)
    allowed = "['base.x', 'base.y', 'base.z', 'press.x', 'press.y', 'press.z', 'pull.x', 'pull.y']"
    for key in ("touch.penalty", "touch.drive"):
        with raises(ValueError, f"transient_analysis: the values of the path ['{key}'] are given as functions of "
                    "time: only the values of the loads (the forces, the pressures, the gravities) and of the imposed "
                    f"motions (the displacements, the second members of the linear relations) may be: {allowed}; "
                    "give the others per instant, [n_t, ...] (a value of a contact: the largest penalty along the "
                    "path bounds the stable step of central differences, and a drive moves the matter of its master "
                    "linearly over a step, h (V_n + V_n+1) / 2)"):
            dj.analysis.transient_analysis(structure, None, {"time": t, key: lambda s: 1.0 + s})
    twice = dj.model.Setup(MESH)                                        # "again" holds what "press" holds already
    twice.material("steel", E=210e9, nu=0.3, rho=7850.0)
    twice.displacement("press", nodes="x1", z=0.0)
    twice.displacement("again", nodes="x1", z=0.0)
    with raises(ValueError, "a displacement whose dofs others hold already moves nothing: give the function to these"):
        dj.analysis.transient_analysis(twice.build(), None, {"time": t, "again.z": lambda s: 1e-3 * s})
    with raises(ValueError, "transient_analysis: the imposed motions ['press.z'] are given as functions of time and "
                "['base.z'] per instant: give them all as functions"):
        dj.analysis.transient_analysis(structure, None, {"time": t, "press.z": lambda s: -1e-3 * s,
                                                         "base.z": jnp.zeros(3)})
    setup = dj.model.Setup(MESH)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("press", nodes="x1", z=0.0)
    setup.rigid("floor", point=(0.0, 0.0, -0.01), normal=(0.0, 0.0, 1.0))
    setup.contact("touch", slave="z0", master="floor")
    on_rigid = setup.build()
    with raises(ValueError, "transient_analysis: the values of the path ['floor.point'] are given as functions"):
        dj.analysis.transient_analysis(on_rigid, None, {"time": t, "floor.point": lambda s: jnp.zeros(3) * s})
    reduced = reduction(structure, keep="all", complete=True)
    with raises(ValueError, "transient_analysis: the values of the path ['touch.penalty'] are given as functions"):
        dj.analysis.transient_analysis(reduced, None, {"time": t, "touch.penalty": lambda s: 1.0 + s})


# ------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_a_reduced_model_with_a_press_as_a_function_on_the_gpu():
    """The complete basis of `test_a_complete_basis_with_a_press_as_a_function` on the GPU (``tools/check.sh --gpu``),
    in JAX alone, equals the CPU: the displacements, velocities, accelerations and contact forces to 1e-12 of their
    largest value (measured on the V100S, free: 2.0e-15, 4.2e-15, 1.6e-14, 5.6e-15), every step successful on both
    (the call 6.1 s then 0.13 s on the CPU, 14.4 s then 0.026 s on the GPU, compilation in the first)."""
    from devices import run_on

    _, structure = two_blocks()
    reduced = reduction(structure, keep="all", complete=True)
    path = {"time": TIME, "press.z": lambda t: -1e-3 * (1.0 + 0.5 * jnp.sin(300.0 * t))}

    def motion(reduced):
        result = dj.analysis.transient_analysis(reduced, None, path, settings=settings(tol=1e-12))
        return result.displacement, result.velocity, result.acceleration, result.contact.force, result.status

    cpu, gpu = run_on("cpu", motion, reduced), run_on("gpu", motion, reduced)
    assert cpu.result[-1] == dfx.RESULTS.successful and gpu.result[-1] == dfx.RESULTS.successful
    assert {d.platform for d in gpu.result[0].devices()} == {"gpu"}
    differences = [worst(g, c) for g, c in zip(gpu.result[:4], cpu.result[:4])]
    print("GPU against CPU:", differences, "times", cpu.first_s, cpu.warm_s, gpu.first_s, gpu.warm_s)
    assert max(differences) < 1e-12, differences
