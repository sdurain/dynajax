"""The transient analysis of a structure (`analysis.transient_analysis`, step I1 of the plan
``docs/plans/2026-11-26-time-integration.md``): generalized-alpha written as a Diffrax solver on a `Structure` without
contact.

The references are independent of the time integration: the modal solution of the semi-discrete model, from the
eigenpairs of its dense K and M by ``scipy.linalg.eigh`` (every mode): a free vibration in two modes and its decay
under Rayleigh's damping (each mode a damped oscillator), the response of a clamped beam to a step load (each mode
q_s (1 - e^(-xi w t) (cos w_d t + xi w / w_d sin w_d t))), and the motion relative to a base that moves as A
sin^3(Omega t) (each mode forced by sines in closed form), which a gravity on the path, -u_b''(t), gives in the frame
of the base and a moving support in the absolute frame; the reactions of that support from the full K and M of the same
mesh without supports; the static equilibrium of `analysis.static_analysis` (a start that stays at rest); central
differences of the analysis itself for the derivatives (values, the weights of an equinox MLP); one run against two
windows (an exact restart); the fields of a run against its observations.
"""
import json
import logging
import re
from dataclasses import asdict
from functools import partial
from typing import Any, NamedTuple

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from jax.tree_util import Partial

import dyna_jax as dj
from box import box
from devices import on_the_gpu
from dyna_jax.analysis import transient as transient_module

#: Steel in SI units.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
#: The beam of the tests: a hex8 cantilever 0.4 x 0.05 x 0.08 m of 4 x 1 x 1 cells (48 free dofs), clamped on x = 0.
MESH = box(4, 1, 1, 0.4, 0.05, 0.08)
TIP = int(MESH.node_sets["x1"][0])
#: Rayleigh's damping of the damped cases: a damping ratio of 6.4e-3 for the first mode, 0.45 for the last one.
RAYLEIGH = {"mass": 20.0, "stiffness": 2e-6}
#: The base excitation: u_b(t) = A sin^3(Omega t), whose displacement, velocity and acceleration are zero at t = 0.
AMPLITUDE = 1e-4


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def beam(*, damping=False, velocity=False, clamped=True, rho=True):
    """The beam: the material "steel", the displacement "clamp" (x0, every component 0), the force "tip" (x1, z =
    -1000 N in all), the gravity "g" (z = 0); with ``damping`` Rayleigh's `RAYLEIGH`, with ``velocity`` the initial
    velocity "throw" on every node (fields of zeros, given by values)."""
    setup = dj.model.Setup(MESH)
    setup.material("steel", **(STEEL if rho else {"E": STEEL["E"], "nu": STEEL["nu"]}))
    if clamped:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    if rho:
        setup.gravity("g", z=0.0)
    if damping:
        setup.damping(**RAYLEIGH)
    if velocity:
        zero = np.zeros(MESH.n_nodes)
        setup.initial_velocity("throw", nodes=np.arange(MESH.n_nodes), x=zero, y=zero, z=zero)
    return setup.build()


@pytest.fixture(scope="module")
def plain():
    return beam()


@pytest.fixture(scope="module")
def damped():
    return beam(damping=True)


def modal(structure, *, lumped=False):
    """(omega [n], Phi [n_free, n] normalized to M): every eigenpair of the dense K and M on the free dofs."""
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass(lumped=lumped).todense())
    w2, phi = scipy.linalg.eigh(K, M)
    return np.sqrt(w2), phi


def free_dofs(structure, field):
    """The free dofs of nodal fields [n_t, n_nodes, d] -> [n_t, n_free]."""
    return np.asarray(jax.vmap(structure.dofmap.restrict)(field))


def relative(got, exact):
    return float(np.abs(np.asarray(got) - exact).max() / np.abs(exact).max())


def orders(errors):
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


# ------------------------------------------------------------------------------------------- free vibration
@pytest.mark.parametrize("mass", [pytest.param("consistent", marks=pytest.mark.slow), "lumped"])
def test_a_free_vibration_against_the_modal_solution(plain, mass):
    """From a displacement in the first two modes and a velocity in the first (a dict start), the motion is the modal
    solution phi (q0 cos w t + q0' / w sin w t): at rho_inf = 1 (the trapezoidal rule) of order 2 in the step
    (measured 2.00, error 9.6e-4 at 200 steps per period, both masses), its numerical dissipation zero to round-off
    (1.6e-14 of the energy); at rho_inf = 0.5, 1.4e-3, the numerical dissipation positive and small (5e-5 of the
    energy: the two modes resolved)."""
    lumped = mass == "lumped"
    w, phi = modal(plain, lumped=lumped)
    M = np.asarray(plain.mass(lumped=lumped).todense())
    u0 = 1e-4 * phi[:, 0] / np.abs(phi[:, 0]).max() + 3e-5 * phi[:, 1] / np.abs(phi[:, 1]).max()
    v0 = 0.2 * phi[:, 0] / np.abs(phi[:, 0]).max()
    q0, p0 = phi.T @ M @ u0, phi.T @ M @ v0
    t = np.linspace(0.0, 2 * 2 * np.pi / w[0], 101)
    exact = (q0 * np.cos(np.outer(t, w)) + p0 / w * np.sin(np.outer(t, w))) @ phi.T
    start = {"displacement": plain.dofmap.expand(u0), "velocity": plain.dofmap.expand(v0)}
    errors = []
    for substeps in (1, 2, 4):
        result = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t}, start,
                                                settings=settings(rho_inf=1.0, substeps=substeps, mass=mass))
        errors.append(relative(free_dofs(plain, result.displacement), exact))
        energy = result.energy
        total = np.asarray(energy["kinetic"] + energy["strain"])
        assert np.abs(np.asarray(energy["numerical"])).max() < 1e-12 * total[0]
        np.testing.assert_allclose(total, total[0], rtol=1e-12)
        assert np.all(np.asarray(energy["external"]) == 0.0) and np.all(np.asarray(energy["damping"]) == 0.0)
        assert result.steps.tolist() == [0] + [substeps] * 100 and result.iterations.tolist() == result.steps.tolist()
    assert np.all((orders(errors) > 1.9) & (orders(errors) < 2.1)) and errors[-1] < 2e-3
    damped = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t}, start,
                                            settings=settings(substeps=4, mass=mass))
    assert relative(free_dofs(plain, damped.displacement), exact) < 3e-3
    numerical = np.asarray(damped.energy["numerical"])
    start = float(damped.energy["kinetic"][0] + damped.energy["strain"][0])
    assert numerical[-1] > 0.0 and np.abs(numerical).max() < 1e-3 * start


@pytest.mark.slow
def test_the_decay_of_rayleigh_damping_against_the_modal_solution():
    """A velocity in the first mode, declared (``Setup.initial_velocity``, its fields given as values), under
    Rayleigh's damping: the damped oscillator of that mode, e^(-xi w t) q0' / w_d sin(w_d t), xi = alpha / (2 w) + beta
    w / 2; at rho_inf = 1 of order 2 (measured 2.00, 1.8e-3 after four periods at 200 steps per period) and the
    energy balance exact (start = kinetic + strain + damping, to 1e-12 of it), the dissipated 0.275 of the start, 1 -
    e^(-2 xi w t). The declared velocity is that of the free dofs, zero on the clamped ones."""
    structure = beam(damping=True, velocity=True)
    w, phi = modal(structure)
    v0 = 0.2 * phi[:, 0] / np.abs(phi[:, 0]).max()
    field = np.array(structure.dofmap.expand(v0))
    field[MESH.node_sets["x0"]] = 1.0                       # the clamped nodes: left out by the build
    values = {"tip.z": 0.0, **{f"throw.{c}": field[:, i] for i, c in enumerate("xyz")}}
    M = np.asarray(structure.mass().todense())
    p0 = (phi.T @ M @ v0)[0]
    xi = RAYLEIGH["mass"] / (2 * w[0]) + RAYLEIGH["stiffness"] * w[0] / 2
    wd = w[0] * np.sqrt(1 - xi**2)
    t = np.linspace(0.0, 4 * 2 * np.pi / w[0], 201)
    exact = np.outer(np.exp(-xi * w[0] * t) * p0 / wd * np.sin(wd * t), phi[:, 0])
    errors = []
    for substeps in (1, 2, 4):
        result = dj.analysis.transient_analysis(structure, values, {"time": t},
                                                settings=settings(rho_inf=1.0, substeps=substeps))
        errors.append(relative(free_dofs(structure, result.displacement), exact))
        energy = {key: np.asarray(value) for key, value in result.energy.items()}
        start = energy["kinetic"][0] + energy["strain"][0]
        np.testing.assert_allclose(energy["kinetic"] + energy["strain"] + energy["damping"], start, rtol=1e-12)
        assert np.abs(energy["numerical"]).max() < 1e-12 * start
        assert abs(energy["damping"][-1] / start - (1 - np.exp(-2 * xi * w[0] * t[-1]))) < 1e-2   # 0.27
    np.testing.assert_allclose(free_dofs(structure, result.velocity[:1])[0], v0, rtol=0, atol=1e-15)
    assert np.all(np.asarray(result.velocity[0, MESH.node_sets["x0"]]) == 0.0)
    assert np.all((orders(errors) > 1.9) & (orders(errors) < 2.1)) and errors[-1] < 3e-3


# ------------------------------------------------------------------------------------------- a moving base
class Base(NamedTuple):
    """The motion of the base u_b(t) = A sin^3(Omega t), Omega = 0.6 omega_1, and the modal solution of the motion
    relative to it (``relative``: q'' + w^2 q = (Phi^T b) g(t) from rest, b the load of a unit gravity along z, the row
    sums of M over every dof, g = -u_b''); ``K`` and ``M`` the beam's on every dof (the same mesh without supports),
    ``duration`` three periods of the first mode."""

    omega: float
    relative: Any
    K: np.ndarray
    M: np.ndarray
    duration: float

    def motion(self, t):
        """u_b and u_b'' at t; sin^3 x = (3 sin x - sin 3x) / 4."""
        W = self.omega
        return AMPLITUDE * np.sin(W * t) ** 3, AMPLITUDE * W**2 * (-3 * np.sin(W * t) + 9 * np.sin(3 * W * t)) / 4


@pytest.fixture(scope="module")
def excited(plain):
    w, phi = modal(plain)
    W = 0.6 * w[0]
    terms = [(3 * AMPLITUDE * W**2 / 4, W), (-9 * AMPLITUDE * W**2 / 4, 3 * W)]     # -u_b'' = sum G sin(O t)
    p = phi.T @ np.asarray(plain.load({"g.z": 1.0, "tip.z": 0.0}))

    def relative_motion(t):
        t = np.asarray(t)[:, None]
        q = sum(p * G / (w**2 - O**2) * (np.sin(O * t) - O / w * np.sin(w * t)) for G, O in terms)
        a = sum(p * G / (w**2 - O**2) * (-O**2 * np.sin(O * t) + O * w * np.sin(w * t)) for G, O in terms)
        return q @ phi.T, a @ phi.T

    free = beam(clamped=False)
    return Base(W, relative_motion, np.asarray(free.stiffness().todense()), np.asarray(free.mass().todense()),
                3 * 2 * np.pi / w[0])


def test_a_base_excitation_by_a_gravity_on_the_path(plain, excited):
    """In the frame of the base, a gravity on the path, g(t) = -u_b''(t), interpolated linearly: the modal solution
    of the relative motion at order 2 (measured 1.93 then 1.99, error 5.5e-4 at 1600 steps for 3 periods of the first
    mode; rho_inf 0.5)."""
    errors = []
    for n in (400, 800, 1600):
        t = np.linspace(0.0, excited.duration, n + 1)
        result = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "g.z": -excited.motion(t)[1]})
        errors.append(relative(free_dofs(plain, result.displacement), excited.relative(t)[0]))
    assert np.all(orders(errors) > 1.8) and errors[-1] < 1e-3


@pytest.mark.slow
def test_a_moving_support_and_its_reactions(plain, excited):
    """The clamp moves as u_b(t) (``"clamp.z"`` on the path): the absolute motion minus the rigid u_b is the same modal
    solution at order 2 (1.91 then 1.95), the held dofs at their imposed displacement exactly; the reactions, M a + K u
    on the clamped dofs from the full K and M of the mesh and the exact motion, converge (measured 1.8e-2, 5.2e-3,
    1.9e-3 at 400, 800, 1600 steps; rho_inf 0.5: the acceleration of generalized-alpha, of order 1 to 2 here). At
    rho_inf = 1 the energy balance, which counts the work of the support, is exact (to 1e-12 of the kinetic energy);
    there the accelerations of the held dofs, the trapezoidal rule on a sampled motion, keep an oscillation of
    period 2h that does not decay (the reactions off by about 0.18 whatever the step, measured): the docstring of
    `TransientResult` says it."""
    dofmap, prescribed = plain.dofmap, np.asarray(plain.topology.prescribed)
    iota = np.zeros(dofmap.n_dofs)
    iota[2::3] = 1.0
    errors = []
    for n in (400, 800, 1600):
        t = np.linspace(0.0, excited.duration, n + 1)
        u_b, a_b = excited.motion(t)
        result = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": u_b})
        u_rel, a_rel = excited.relative(t)
        got = free_dofs(plain, result.displacement) - u_b[:, None] * iota[dofmap.free]
        np.testing.assert_allclose(np.asarray(result.displacement)[:, MESH.node_sets["x0"], 2],
                                   np.repeat(u_b[:, None], MESH.node_sets["x0"].size, axis=1), rtol=0, atol=1e-18)
        u, a = np.outer(u_b, iota), np.outer(a_b, iota)
        u[:, dofmap.free] += u_rel
        a[:, dofmap.free] += a_rel
        exact = (a @ excited.M.T + u @ excited.K.T)[:, prescribed]
        reactions = np.asarray(result.reactions).reshape(n + 1, -1)
        assert np.all(reactions[:, ~prescribed] == 0.0)
        errors.append([relative(got, u_rel), relative(reactions[:, prescribed], exact)])
    errors = np.array(errors)
    assert np.all(orders(errors[:, 0]) > 1.8) and errors[-1, 0] < 1e-3
    assert np.all(orders(errors[:, 1]) > 1.2) and errors[-1, 1] < 3e-3
    t = np.linspace(0.0, excited.duration, 401)
    trapezoidal = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": excited.motion(t)[0]},
                                                 settings=settings(rho_inf=1.0))
    energy = trapezoidal.energy
    assert np.abs(np.asarray(energy["numerical"])).max() < 1e-12 * float(np.max(energy["kinetic"]))
    assert float(np.max(np.abs(energy["external"]))) > 0.1 * float(np.max(energy["kinetic"]))


# ------------------------------------------------------------------------------------------- starts
@pytest.mark.slow
def test_a_static_start_stays_at_rest_and_a_step_load(damped):
    """From the static equilibrium under the tip force (a `StaticResult` start, the same force), the beam stays at
    rest: its displacement and reactions those of the statics to 1e-12 (measured 2.3e-13 and 2.9e-13), its velocity
    zero. From
    rest, the same force as a step: the damped modal solution, of order 2 (measured 1.98 then 1.62: unresolved high
    modes), 1.1e-2 of the static deflection at 133 steps per period; its peak about twice the static deflection
    (1.95); at rho_inf = 1 the balance exact (the work of the force, the energy dissipated by the damping, 0.16 of
    it); after 120 periods the static deflection (4.3e-14)."""
    preload = dj.analysis.static_analysis(damped)
    w, phi = modal(damped)
    T = 2 * np.pi / w[0]
    t = np.linspace(0.0, 3 * T, 101)
    rest = dj.analysis.transient_analysis(damped, None, {"time": t}, preload)
    assert relative(rest.displacement, np.asarray(preload.displacement)[None]) < 1e-12
    assert relative(rest.reactions, np.asarray(preload.reactions)[None]) < 1e-12
    assert float(jnp.abs(rest.velocity).max()) < 1e-12 * float(jnp.abs(preload.displacement).max()) * w[-1]

    f = np.asarray(damped.load())
    static = np.linalg.solve(np.asarray(damped.stiffness().todense()), f)
    xi = RAYLEIGH["mass"] / (2 * w) + RAYLEIGH["stiffness"] * w / 2            # every mode under-damped
    assert xi.max() < 1.0
    wd = w * np.sqrt(1 - xi**2)

    def exact(t):
        t = np.asarray(t)[:, None]
        decay = np.exp(-xi * w * t) * (np.cos(wd * t) + xi * w / wd * np.sin(wd * t))
        return (phi.T @ f / w**2 * (1 - decay)) @ phi.T

    errors = []
    for n in (100, 200, 400):
        t = np.linspace(0.0, 3 * T, n + 1)
        result = dj.analysis.transient_analysis(damped, None, {"time": t})
        got = free_dofs(damped, result.displacement)
        errors.append(float(np.abs(got - exact(t)).max() / np.abs(static).max()))
    assert np.all(orders(errors) > 1.5) and errors[-1] < 1.5e-2
    assert 1.9 < np.abs(got).max() / np.abs(static).max() < 2.0
    t = np.linspace(0.0, 3 * T, 401)
    exact_balance = dj.analysis.transient_analysis(damped, None, {"time": t}, settings=settings(rho_inf=1.0))
    energy = exact_balance.energy
    assert np.abs(np.asarray(energy["numerical"])).max() < 1e-12 * float(energy["external"][-1])
    assert 0.1 < float(energy["damping"][-1] / energy["external"][-1]) < 0.2
    late = dj.analysis.transient_analysis(damped, None, {"time": np.linspace(0.0, 120 * T, 401)})
    assert relative(damped.dofmap.restrict(late.displacement[-1]), static) < 1e-6


def damper(c, t, u, v):
    """A learned force of the tests, without t: a damper on the velocity."""
    return -c * v


@pytest.mark.slow
def test_two_windows_equal_one_run(plain):
    """One run under a load on the path with a correction (its history in the state), against two windows: the
    second from ``result.state`` at the instant 20, equal to the end of the run to 1e-13 (measured 2e-15), its
    energies and counts continued; the same with its time relative to its start (the correction does not depend on
    t); the two windows under ``jax.vmap`` (``in_axes=(None, None, 0, 0)``) equal to them."""
    t = np.linspace(0.0, 4e-3, 41)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    correction = Partial(damper, 2.0)
    run = partial(dj.analysis.transient_analysis, plain, None, correction=correction)
    full = run(path)
    k = 20
    state = jax.tree.map(lambda a: a[k], full.state)
    assert set(state.history) == {"applied", "energy", "correction"}
    window = {"time": t[k:], "tip.z": path["tip.z"][k:]}
    second = run(window, state)
    shifted = run({**window, "time": t[k:] - t[k]}, state)
    scale = float(jnp.abs(full.displacement).max())
    for other in (second, shifted):
        assert float(jnp.abs(other.displacement - full.displacement[k:]).max()) < 1e-13 * scale
        for key in full.energy:
            np.testing.assert_allclose(other.energy[key], full.energy[key][k:], rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(other.state.counts[-1], full.state.counts[-1])
        assert other.steps[0] == 0 and other.steps[1] == 1
    windows = {key: np.stack([value[:k + 1], value[k:]]) for key, value in path.items()}
    starts = jax.tree.map(lambda a: a[np.array([0, k])], full.state)
    both = jax.vmap(run)(windows, starts)
    assert float(jnp.abs(both.displacement[1] - second.displacement).max()) < 1e-13 * scale
    assert float(jnp.abs(both.displacement[0] - full.displacement[:k + 1]).max()) < 1e-13 * scale
    with raises(ValueError, "this TransientState is stacked per instant"):
        run(window, full.state)


@pytest.mark.slow
def test_a_restart_that_adds_or_drops_the_correction(plain):
    """A restart that drops the correction of the first window, or adds one to a window without: its forces F_n are
    those of the correction of the analysis (K u - f, and K u - f - c(t, u, v) with it, on the free dofs, to 1e-12),
    not those of the state (generalized-alpha would apply alpha_f c_n of a correction dropped in its first step), its
    correction in its history or not; at rho_inf = 1 the energy balance stays exact (1e-12 of the work)."""
    t = np.linspace(0.0, 4e-3, 41)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    exact = settings(rho_inf=1.0)
    k = 20
    window = {key: value[k:] for key, value in path.items()}
    K, dofmap = plain.stiffness(), plain.dofmap
    load = plain.load({"tip.z": window["tip.z"][0]})
    for first, then in ((Partial(damper, 2.0), None), (None, Partial(damper, 2.0))):
        before = dj.analysis.transient_analysis(plain, None, path, settings=exact, correction=first)
        state = jax.tree.map(lambda a: a[k], before.state)
        after = dj.analysis.transient_analysis(plain, None, window, state, settings=exact, correction=then)
        assert ("correction" in after.state.history) == (then is not None)
        u, v = dofmap.restrict(state.displacement), dofmap.restrict(state.velocity)
        expected = K @ u - load + (0.0 if then is None else 2.0 * v)
        np.testing.assert_allclose(dofmap.restrict(after.state.forces[0]), expected, rtol=0,
                                   atol=1e-12 * float(jnp.abs(expected).max()))
        scale = float(jnp.abs(after.energy["external"]).max())
        assert float(jnp.abs(after.energy["numerical"]).max()) < 1e-12 * scale


def test_the_default_checkpoints_count_the_state_of_the_solver(monkeypatch):
    """The reverse mode keeps at most `CHECKPOINT_BYTES` in its checkpoints by default: each one holds the state y and
    the state of the solver (the cache of the step: the step matrix and its pattern with the factorization), counted
    both; else floor(sqrt(2 n)) checkpoints, at least 1."""
    carried = (jnp.zeros(1000), (jnp.zeros(3), jnp.zeros(11997, dtype=jnp.int64)))      # 8000 + 96000 bytes
    adjoint = transient_module._adjoint
    assert adjoint(settings(), carried, 5000).checkpoints == 100                          # sqrt(1e4)
    monkeypatch.setattr(transient_module, "CHECKPOINT_BYTES", 3 * 104000)
    assert adjoint(settings(), carried, 5000).checkpoints == 3
    monkeypatch.setattr(transient_module, "CHECKPOINT_BYTES", 1000)
    assert adjoint(settings(), carried, 5000).checkpoints == 1
    assert adjoint(settings(checkpoints=7), carried, 5000).checkpoints == 7
    assert isinstance(adjoint(settings(derivatives="forward"), carried, 5000), dfx.ForwardMode)
    assert isinstance(adjoint(settings(derivatives="both"), carried, 5000), dfx.DirectAdjoint)


def test_observe_gives_the_fields_inside_diffrax_and_the_end_state(plain):
    """``observe`` with a ``dj.doe.Select`` of the displacement and of the reactions and functions of the result of the
    instant (``r.velocity``, ``r.time``, ``r.acceleration``): equal bit for bit to the fields of the run without it;
    the energies and counts the same; the fields None, the state that of the last instant (the start of the next
    window)."""
    t = np.linspace(0.0, 4e-3, 41)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    full = dj.analysis.transient_analysis(plain, None, path)
    tip = dj.doe.Select("displacement", nodes="x1", components="z", reduce="max_abs", structure=plain)
    support = dj.doe.Select("reactions", nodes="x0", components="z", structure=plain)
    observe = {"tip": tip, "support": support, "speed": lambda r: r.velocity[TIP, 2], "time": lambda r: r.time,
               "acceleration": lambda r: r.acceleration[TIP]}
    seen = dj.analysis.transient_analysis(plain, None, path, observe=observe)
    assert seen.displacement is None and seen.velocity is None and seen.reactions is None
    np.testing.assert_array_equal(seen.observed["tip"], jnp.abs(full.displacement[:, MESH.node_sets["x1"], 2]).max(1))
    np.testing.assert_array_equal(seen.observed["support"], full.reactions[:, MESH.node_sets["x0"], 2])
    np.testing.assert_array_equal(seen.observed["speed"], full.velocity[:, TIP, 2])
    np.testing.assert_array_equal(seen.observed["acceleration"], full.acceleration[:, TIP])
    np.testing.assert_array_equal(seen.observed["time"], t)
    for key in full.energy:
        np.testing.assert_array_equal(seen.energy[key], full.energy[key])
    np.testing.assert_array_equal(seen.iterations, full.iterations)
    jax.tree.map(np.testing.assert_array_equal, seen.state, jax.tree.map(lambda a: a[-1], full.state))


# ------------------------------------------------------------------------------------------- the correction
class Learned(eqx.Module):
    """A learned force: an MLP shared by the nodes, from the displacement and the velocity of each node (in units of
    1e-4 m and 0.1 m/s) to a force of at most 50 N per component."""

    mlp: eqx.nn.MLP

    def __call__(self, t, u, v):
        return 50.0 * jax.vmap(self.mlp)(jnp.concatenate([u / 1e-4, v / 0.1], axis=1))


def network(key):
    return Learned(eqx.nn.MLP(6, 3, 8, 2, activation=jnp.tanh, final_activation=jnp.tanh,
                              key=jax.random.PRNGKey(key)))


@pytest.mark.slow
def test_a_learned_correction_its_gradient_and_no_compilation_again(plain):
    """An equinox MLP as the correction: the gradient of a loss of the observed tip in its weights
    (``eqx.filter_grad``) equal to central differences of the analysis to 1e-6 (measured 2.2e-8 at eps 1e-4); three
    instances under ``eqx.filter_jit``: one compilation, as a new instance given to the analysis directly; a plain
    function compiles again at each call and gives the result of the same correction as a ``Partial``."""
    t = np.linspace(0.0, 2e-3, 21)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    observe = {"tip": lambda r: r.displacement[TIP, 2]}

    def loss(net):
        run = dj.analysis.transient_analysis(plain, None, path, correction=net, observe=observe)
        return jnp.mean((run.observed["tip"] / 1e-4) ** 2)

    learn = eqx.filter_jit(eqx.filter_value_and_grad(loss))
    for key in (0, 1, 2):
        value, grads = learn(network(key))
        assert np.isfinite(float(value))
    assert learn._cached._cache_size() == 1
    net = network(0)
    _, grads = learn(net)
    weight = net.mlp.layers[0].weight
    eps = 1e-4
    plus, minus = (eqx.tree_at(lambda m: m.mlp.layers[0].weight, net, weight.at[2, 1].add(s * eps)) for s in (1, -1))
    difference = (loss(plus) - loss(minus)) / (2 * eps)
    assert abs(float(grads.mlp.layers[0].weight[2, 1] - difference)) < 1e-6 * abs(float(difference))
    assert abs(float(difference)) > 1e-8

    dj.analysis.transient_analysis(plain, None, path, correction=network(3))
    size = transient_module._transient._cached._cache_size()
    dj.analysis.transient_analysis(plain, None, path, correction=network(4))
    assert transient_module._transient._cached._cache_size() == size
    pytree = dj.analysis.transient_analysis(plain, None, path, correction=Partial(damper, 3.0))
    for _ in range(2):
        plain_function = dj.analysis.transient_analysis(plain, None, path, correction=lambda t, u, v: -3.0 * v)
        np.testing.assert_allclose(plain_function.displacement, pytree.displacement, rtol=0, atol=1e-20)
    assert transient_module._transient._cached._cache_size() == size + 3


# ------------------------------------------------------------------------------------------- derivatives
@pytest.mark.slow
def test_the_derivatives_forward_and_both():
    """In the modulus and the amplitude of a load on the path, the displacement of the tip at the end: the reverse
    mode (``jax.grad``) against central differences to 1e-6 (measured 3e-11), ``"forward"`` (``jax.jacfwd``) and
    ``"both"`` (``jax.grad``) equal to it to 1e-10 (1e-15), and with ``"both"`` the second derivatives
    ``jax.jacfwd(jax.grad(...))`` against central differences of the gradient to 1e-6 of the largest entry (measured
    5e-8), symmetric."""
    structure = dj.model.Setup(box(2, 1, 1, 0.2, 0.05, 0.08))
    structure.material("steel", **STEEL)
    structure.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure.force("tip", nodes="x1", z=-1000.0, total=True)
    structure = structure.build()
    tip = int(structure.mesh.node_sets["x1"][0])
    t = np.linspace(0.0, 1e-3, 11)
    scale = np.array([210e9, 1000.0])

    def end(x, derivatives="reverse"):
        E, F = x * scale
        path = {"time": t, "tip.z": -F * jnp.sin(3000.0 * t)}
        run = dj.analysis.transient_analysis(structure, {"steel.E": E}, path,
                                             settings=settings(derivatives=derivatives))
        return run.displacement[-1, tip, 2] / 1e-6

    x = jnp.ones(2)
    gradient = np.asarray(jax.grad(end)(x))
    for i in range(2):
        e = jnp.zeros(2).at[i].set(1e-5)
        assert abs(float((end(x + e) - end(x - e)) / 2e-5) - gradient[i]) < 1e-6 * np.abs(gradient).max()
    forward = jax.jacfwd(partial(end, derivatives="forward"))(x)
    np.testing.assert_allclose(forward, gradient, rtol=1e-10)
    both = partial(end, derivatives="both")
    np.testing.assert_allclose(jax.grad(both)(x), gradient, rtol=1e-10)
    hessian = np.asarray(jax.jacfwd(jax.grad(both))(x))
    for i in range(2):
        e = jnp.zeros(2).at[i].set(1e-4)
        row = (np.asarray(jax.grad(end)(x + e)) - np.asarray(jax.grad(end)(x - e))) / 2e-4
        np.testing.assert_allclose(hessian[i], row, rtol=0, atol=1e-6 * np.abs(hessian).max())
    assert abs(hessian[0, 1] - hessian[1, 0]) < 1e-10 * np.abs(hessian).max()


# ------------------------------------------------------------------------------------------- failures
def blow_up(after, t, u, v):
    """A correction that gives NaN after ``after``."""
    return jnp.where(t > after, jnp.nan, 0.0) * jnp.ones_like(u)


def test_throw_false_gives_a_status_per_case(plain):
    """Two cases under ``jax.vmap``, the correction of one giving NaN from 2.05 ms: with ``throw=False`` that case stops
    with the status ``nonfinite``, its fields NaN from the step that failed (2.1 ms: its correction evaluated at its
    end is not finite), its iterations and steps 0 after it; the other succeeds, equal to its run alone (to 1e-13 of
    its largest displacement, 1e-4: measured 6.8e-19 on the CPU; on the GPU to 1e-12, measured 1.3e-17 in three runs,
    as the batch and the case alone round their products differently there, task T01.8); with ``throw=True`` the
    analysis raises; with ``observe`` the state of a failed case is NaN, counts included."""
    t = np.linspace(0.0, 4e-3, 41)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    lenient = settings(throw=False)

    def case(after):
        return dj.analysis.transient_analysis(plain, None, path, settings=lenient, correction=Partial(blow_up, after))

    both = jax.vmap(case)(jnp.array([1.0, 2.05e-3]))
    assert (both.status == dfx.RESULTS.successful).tolist() == [True, False]
    assert (both.status == dfx.RESULTS.nonfinite).tolist() == [False, True]
    assert dfx.RESULTS[jax.tree.map(lambda a: a[1], both.status)].startswith("Nonfinite")
    alone = dj.analysis.transient_analysis(plain, None, path)
    np.testing.assert_allclose(both.displacement[0], alone.displacement, rtol=0,
                               atol=(1e-12 if on_the_gpu() else 1e-13) * 1e-4)
    failed = np.asarray(both.displacement[1, :, TIP, 2])
    assert np.all(np.isfinite(failed[:21])) and np.all(np.isnan(failed[21:]))
    assert np.all(np.isnan(np.asarray(both.energy["kinetic"][1, 21:])))
    assert both.iterations[1].tolist() == [0] + [1] * 21 + [0] * 19
    with pytest.raises(Exception, match="Nonfinite"):
        jax.block_until_ready(dj.analysis.transient_analysis(plain, None, path, correction=Partial(blow_up, 2.05e-3)))
    seen = dj.analysis.transient_analysis(plain, None, path, settings=lenient, correction=Partial(blow_up, 2.05e-3),
                                          observe={"tip": lambda r: r.displacement[TIP, 2]})
    assert bool(seen.status == dfx.RESULTS.nonfinite) and np.all(np.isnan(np.asarray(seen.observed["tip"][21:])))
    assert all(np.all(np.isnan(np.asarray(leaf))) for leaf in jax.tree.leaves(seen.state))     # no start


@pytest.mark.gpu
def test_on_the_gpu_jacobi_agrees_with_the_factorization_on_the_cpu():
    """With ``jax.default_device`` on the GPU, ``auto`` takes the conjugate gradient preconditioned by the diagonal of
    the step matrix (pure JAX): the tip and its gradient in E equal those of the factorization on the CPU to 1e-9
    (measured 8e-14 and 7e-15 on 216 free dofs)."""
    structure = dj.model.Setup(box(8, 2, 2, 0.4, 0.05, 0.08))
    structure.material("steel", **STEEL)
    structure.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    structure.force("tip", nodes="x1", z=-1000.0, total=True)
    structure = structure.build()
    tip = int(structure.mesh.node_sets["x1"][0])
    t = np.linspace(0.0, 4e-3, 41)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}

    def end(E):
        return dj.analysis.transient_analysis(structure, {"steel.E": E}, path).displacement[-1, tip, 2]

    with jax.default_device(jax.devices("cpu")[0]):
        u_cpu, g_cpu = jax.value_and_grad(end)(STEEL["E"])
    with jax.default_device(jax.devices("gpu")[0]):
        u_gpu, g_gpu = jax.value_and_grad(end)(STEEL["E"])
        with raises(ValueError, "where preconditioner='auto' takes 'jacobi'"):
            dj.analysis.transient_analysis(structure, None, path, settings=settings(backend="superlu"))
    assert next(iter(u_gpu.devices())).platform == "gpu"
    np.testing.assert_allclose(float(u_gpu), float(u_cpu), rtol=1e-9)
    np.testing.assert_allclose(float(g_gpu), float(g_cpu), rtol=1e-9)


# ------------------------------------------------------------------------------------------- settings, refusals
def test_the_settings_are_checked_and_json_ready():
    """`transient_settings` gives the defaults, round-trips through JSON (``dataclasses.asdict``), and refuses each
    wrong setting before any array (those of the schemes of step X1: ``tests/test_transient_explicit.py``)."""
    default = dj.analysis.transient_settings()
    assert asdict(default) == {"scheme": "generalized-alpha", "rho_inf": 0.5, "substeps": 1, "mass": None,
                               "derivatives": "reverse", "checkpoints": None, "tol": 1e-10, "preconditioner": "auto",
                               "backend": None, "throw": True, "rtol": None, "atol": None, "max_steps": 50,
                               "contact_tol": 1e-4, "modes": None, "residual": None, "modal": None}
    chosen = settings(rho_inf=np.float64(0.8), substeps=np.int64(3), mass="lumped", checkpoints=7, tol=1e-8,
                      max_steps=np.int64(20), preconditioner="factorization", backend="superlu", contact_tol=1e-3,
                      throw=False)
    assert dj.analysis.transient_settings(**json.loads(json.dumps(asdict(chosen)))) == chosen
    assert type(chosen.rho_inf) is float and type(chosen.substeps) is int and type(chosen.max_steps) is int
    for kwargs, error, text in [
            ({"scheme": "newmark"}, ValueError, "scheme='newmark' unknown; choose among ('generalized-alpha', "
             "'central-difference')"),
            ({"rho_inf": 1.5}, ValueError, "rho_inf must be a number in [0, 1], got 1.5"),
            ({"rho_inf": True}, ValueError, "rho_inf must be a number in [0, 1]"),
            ({"substeps": 0}, ValueError, "substeps must be an integer >= 1, got 0"),
            ({"substeps": 2.0}, ValueError, "substeps must be an integer >= 1, got 2.0"),
            ({"mass": "diagonal"}, ValueError, "mass='diagonal' unknown; choose among ('consistent', 'lumped')"),
            ({"derivatives": "adjoint"}, ValueError, "derivatives='adjoint' unknown"),
            ({"checkpoints": 0}, ValueError, "checkpoints must be an integer >= 1 or None, got 0"),
            ({"checkpoints": 5, "derivatives": "forward"}, ValueError, "checkpoints are those of the reverse mode"),
            ({"tol": 0.0}, ValueError, "tol must be a number in (0, 1), got 0.0"),
            ({"max_steps": 0}, ValueError, "max_steps must be an integer >= 1, got 0"),
            ({"max_steps": 5.0}, ValueError, "max_steps must be an integer >= 1, got 5.0"),
            ({"contact_tol": 1.0}, ValueError, "contact_tol must be a number in (0, 1), got 1.0"),
            ({"preconditioner": "ilu"}, ValueError, "preconditioner='ilu' unknown"),
            ({"backend": "superlu", "preconditioner": "jacobi"}, ValueError,
             "it has no use with preconditioner='jacobi'"),
            ({"backend": "nope"}, ValueError, "unknown sparse solver 'nope'"),
            ({"throw": "yes"}, TypeError, "throw is True or False, got 'yes'")]:
        with raises(error, text):
            settings(**kwargs)


def test_the_refusals_of_the_analysis_and_its_message(plain, caplog, on_the_cpu):
    """A material without rho, the path (no "time", instants not increasing or fewer than two, values of another
    length, a value of K, a key given twice), the starts (shapes, a stacked state, a dict of other keys, another type),
    observe and the correction, the settings; the INFO message (the refusals with contact:
    ``test_transient_contact.py``)."""
    t = np.linspace(0.0, 1e-3, 11)
    run = partial(dj.analysis.transient_analysis, plain)
    with raises(ValueError, "the materials ['steel'] have no rho"):
        dj.analysis.transient_analysis(beam(rho=False), None, {"time": t})
    for path, error, text in [
            ({"tip.z": t}, TypeError, "path is a dict with the instants under 'time'"),
            (t, TypeError, "path is a dict with the instants under 'time'"),
            ({"time": t[::-1]}, ValueError, "path['time'] must be finite and strictly increasing"),
            ({"time": t[:1]}, ValueError, "path['time'] holds the instants [n_t], n_t >= 2, got shape [1]"),
            ({"time": t, "tip.z": t[:5]}, ValueError, "one entry per instant of path['time'] (11), got {'tip.z': 5}"),
            ({"time": t, "steel.E": 0 * t + 1.0}, ValueError, "'steel.E' cannot be on the path"),
            ({"time": t, "steel.rho": 0 * t + 1.0}, ValueError, "the density of the material 'steel' enters M")]:
        with raises(error, text):
            run(None, path)
    with raises(ValueError, "the value 'tip.z' is given in values and on the path"):
        run({"tip.z": 1.0}, {"time": t, "tip.z": t})
    shape = (MESH.n_nodes, 3)
    for start, error, text in [
            ({"displacement": np.zeros(shape)}, ValueError,
             "holds 'displacement' and 'velocity', got ['displacement']"),
            ({"displacement": np.zeros((3, 3)), "velocity": np.zeros(shape)}, ValueError,
             f"start['displacement'] is a nodal field {list(shape)}, got shape [3, 3]"),
            (np.zeros(shape), TypeError, "start is None, a StaticResult, a TransientState or a dict"),
            (dj.analysis.TransientState(*([np.zeros(shape)] * 4), {"energy": np.zeros(3)}, np.zeros(2)), ValueError,
             "holds ['applied', 'energy']")]:
        with raises(error, text):
            run(None, {"time": t}, start)
    with raises(TypeError, "observe is a non-empty dict {name: choice}"):
        run(None, {"time": t}, observe={})
    with raises(TypeError, "observe['tip'] is a function of the result of an instant (a TransientResult of an "
                "instant: r.displacement, r.contact...; a dj.doe.Select), got str"):
        run(None, {"time": t}, observe={"tip": "displacement"})
    with raises(TypeError, "correction is a function (t, u, v) -> [n_nodes, d]"):
        run(None, {"time": t}, correction=np.zeros(shape))
    with raises(ValueError, "the correction returns a force on every dof [n_nodes, d] = [20, 3], got float64 of shape "
                "[3]"):
        run(None, {"time": t}, correction=lambda t, u, v: jnp.zeros(3))
    with raises(TypeError, "settings= takes what dj.analysis.transient_settings(...) returns, got dict"):
        run(None, {"time": t}, settings={"rho_inf": 1.0})
    with caplog.at_level(logging.DEBUG, logger="dyna_jax.analysis.transient"):
        run(None, {"time": t}, settings=settings(substeps=2, mass="lumped"), observe={"tip": lambda r: r.time})
    assert [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "dyna_jax.analysis.transient"] == [
        ("INFO", "transient analysis: generalized-alpha (rho_inf 0.5), 20 steps over 0.001 s, SuperLU on cpu"),
        ("DEBUG", "transient analysis: 48 free dofs, 12 prescribed, generalized-alpha (rho_inf 0.5), lumped mass, no "
                  "damping, 11 instants, 20 steps, the step by factorization (superlu, default), derivatives reverse, "
                  "start rest, observe ['tip'], on cpu")]                  # the line, then in full (task MD7)
