"""The explicit transient analysis of a structure and the solvers of Diffrax on its first-order form
(`analysis.transient_analysis` with ``scheme="central-difference"`` or the name of a solver of Diffrax, step X1 of the
plan ``docs/plans/2026-11-26-time-integration.md``; `analysis._explicit`).

The references are independent of the analysis: d'Alembert's solution of the wave in a bar, which central differences
on a uniform chain of lumped masses give exactly at the nodes at a Courant number of 1; the exact critical step of
central differences, 2 / omega_max (sqrt(1 + xi^2) - xi), omega_max from the eigenvalues of the dense K and lumped M
(``scipy.linalg.eigh``); the oracle of step 0 (``oracle/transient_contact_2d.py``, the central differences of the
prototype of 26/11 written by hand, its block thrown in flight: no contact) and the laws of a free body (its centre of
mass on the parabola, its momentum gaining M g t); Diffrax on the dense matrices of the model (`helpers.matrix_motion`,
another system, another vector field; ``integrators.Diffrax(K, M)`` before task TR1), at a tight tolerance for the
semi-discrete motion and at the tolerances of the analysis for the same solver; the modal solution of a base that moves
(each mode forced by sines in closed form) with the lumped mass.
"""
import importlib.util
import json
import logging
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import pytest
import scipy.linalg
from jax.tree_util import Partial

import dyna_jax as dj
import transient_contact_2d as oracle
from box import box, rectangle
from dyna_jax.analysis import _explicit
from dyna_jax.analysis import transient as _transient_module
from helpers import matrix_motion

#: Steel in SI units.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
#: The beam: a hex8 cantilever 0.4 x 0.05 x 0.08 m of 4 x 1 x 1 cells (48 free dofs), clamped on x = 0.
MESH = box(4, 1, 1, 0.4, 0.05, 0.08)
TIP = int(MESH.node_sets["x1"][0])


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


def beam(*, damping=None, mesh=MESH):
    """The cantilever: the material "steel", the displacement "clamp" (x0, every component 0), the force "tip" (x1, z
    = -1000 N in all); with ``damping`` Rayleigh's ``{"mass": alpha, "stiffness": beta}``."""
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    if damping is not None:
        setup.damping(**damping)
    return setup.build()


@pytest.fixture(scope="module")
def plain():
    return beam()


def free_dofs(structure, field):
    """The free dofs of nodal fields [n_t, n_nodes, d] -> [n_t, n_free]."""
    return np.asarray(jax.vmap(structure.dofmap.restrict)(field))


def relative(got, exact):
    return float(np.abs(np.asarray(got) - exact).max() / np.abs(exact).max())


def orders(errors):
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


def critical(structure, *, lumped=True, rayleigh=None):
    """The exact critical step of central differences on the dense K and M of the free dofs: 2 / omega_max (sqrt(1 +
    xi^2) - xi), xi = alpha / (2 omega_max) + beta omega_max / 2."""
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass(lumped=lumped).todense())
    omega = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)[-1])
    alpha, beta = (0.0, 0.0) if rayleigh is None else (rayleigh["mass"], rayleigh["stiffness"])
    xi = alpha / (2 * omega) + beta * omega / 2
    return 2.0 / omega * (np.sqrt(1.0 + xi**2) - xi)


def stable(structure, *, lumped=True):
    return float(_explicit._stable_step(structure, structure._params(None, "test"), lumped=lumped))


def reference(structure, t, start=None, *, lumped=True, solver=None, rtol=1e-12, atol=1e-18, controller=None):
    """The motion of the free dofs [n_t, n_free] by Diffrax on the dense matrices of the model (`helpers.matrix_motion`:
    Dopri8 at a tight tolerance by default, the semi-discrete motion, or ``solver`` and ``controller``), from ``start``
    (u0, v0) on the free dofs, from rest under the tip force otherwise (a step at t = 0)."""
    K, M = structure.stiffness(), structure.mass(lumped=lumped)
    C = structure._damping(structure._params(None, "test"), lumped=lumped)
    load = None if start is not None else Partial(lambda f, t: f, structure.load())
    return np.asarray(matrix_motion(K, M, t, load, C=C, start=start, solver=dfx.Dopri8() if solver is None else solver,
                                    rtol=rtol, atol=atol, controller=controller, dt0=1e-7, max_steps=200_000))


# ------------------------------------------------------------------------------------------- central differences
@pytest.fixture
def fresh():
    """The trace of the analysis made again (a test that changes a constant read at its trace), and the programs it
    compiles released after it: XLA's code keeps memory mappings, and the tests of the floor of steps (task P6, a
    dozen programs under ``jax.vmap`` each) took this module alone from 43 000 to 65 335 of them, at the kernel's limit
    (``vm.max_map_count``, 65 530): a process of ``tools/check.sh`` that ran other modules before aborted in a
    compilation."""
    jax.clear_caches()
    yield
    jax.clear_caches()


def test_the_exact_wave_at_a_courant_number_of_1(monkeypatch, fresh):
    """A bar of 60 square quad4 cells in plane stress, nu = 0, its lateral dofs held (a chain of lumped masses, its
    highest frequency 2 c / h, equal to Irons' bound here), a smooth pulse of displacement at rest in its middle:
    d'Alembert's solution, two half pulses that travel at c, (f(x - c t) + f(x + c t)) / 2. With the step at the bound
    itself (the safety factor set to 1: a Courant number of 1, one step per interval of h / c), central differences
    give it at the nodes to round-off (measured 3e-15 of the pulse after 20 steps; 1e-12); at the automatic step (0.9
    of it, two steps per interval) the dispersion of the scheme shows (2.4e-2)."""
    n, h, length = 60, 1.0, 60.0
    mesh = rectangle(n, 1, length, h)
    setup = dj.model.Setup(mesh)
    setup.material("rubber", E=1.0, nu=0.0, rho=1.0)
    setup.elements("strip", formulation="plane_stress", thickness=1.0)
    setup.displacement("lateral", nodes=np.arange(mesh.n_nodes), y=0.0)
    bar = setup.build()
    assert stable(bar) == pytest.approx(0.9 * h, rel=1e-12)            # c = 1: the critical step h / c, exactly
    x = np.asarray(mesh.nodes[:, 0])

    def pulse(x):
        return np.where(np.abs(x - 30.0) < 8.0, np.cos(np.pi * (x - 30.0) / 16.0) ** 4, 0.0)

    t = np.arange(21) * h
    start = {"displacement": np.stack([pulse(x), 0 * x], axis=1), "velocity": np.zeros((mesh.n_nodes, 2))}
    exact = np.stack([(pulse(x - s) + pulse(x + s)) / 2 for s in t])
    monkeypatch.setattr(_explicit, "SAFETY", 1.0)
    run = dj.analysis.transient_analysis(bar, None, {"time": t}, start, settings=settings(scheme="central-difference"))
    assert run.steps.tolist() == [0] + [1] * 20
    error = float(np.abs(np.asarray(run.displacement[..., 0]) - exact).max())
    print(f"Courant 1: {error:.2e}")
    assert error < 1e-12
    monkeypatch.undo()
    jax.clear_caches()
    run = dj.analysis.transient_analysis(bar, None, {"time": t}, start, settings=settings(scheme="central-difference"))
    assert run.steps.tolist() == [0] + [2] * 20
    dispersed = float(np.abs(np.asarray(run.displacement[..., 0]) - exact).max())
    print(f"Courant 0.9: {dispersed:.2e}")
    assert dispersed > 1e-3


@pytest.mark.parametrize("case", ["quad4", "tri3", "quad4-stretched", "quad4-axisymmetric", "hex8", "tet4",
                                  "hex8-damped", "quad4-consistent"])
def test_the_automatic_step_against_the_exact_critical_step(case):
    """The automatic step, 0.9 times Irons' bound (and Rayleigh's damping at it), between 0.5 and 1 times the exact
    critical step of the lumped model (``eigh`` of the dense K and M), for every linear cell, a plane strain block,
    cells of aspect 4, the axisymmetric formulation, a damping (a ratio of 0.5 at the highest frequency) and the
    consistent mass (its own critical step); measured 0.66 (tet4) to 0.90."""
    kind = case.split("-")[0]
    if kind in ("hex8", "tet4"):
        mesh = box(3, 2, 2, 0.3, 0.1, 0.1, cell_type=kind)
        setup = dj.model.Setup(mesh)
        setup.material("steel", **STEEL)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    else:
        mesh = rectangle(8, 4, 0.4 if "stretched" not in case else 1.6, 0.2, cell_type=kind)
        setup = dj.model.Setup(mesh)
        setup.material("steel", **STEEL)
        if "axisymmetric" in case:
            mesh = rectangle(8, 4, 0.4, 0.2, origin=(0.1, 0.0))
            setup = dj.model.Setup(mesh)
            setup.material("steel", **STEEL)
            setup.elements("ring", formulation="axisymmetric")
        else:
            setup.elements("plate", formulation="plane_strain", thickness=0.01)
        setup.displacement("clamp", nodes="y0", x=0.0, y=0.0)
    rayleigh = {"mass": 0.0, "stiffness": 1e-7} if "damped" in case else None
    if rayleigh is not None:
        setup.damping(**rayleigh)
    structure = setup.build()
    lumped = "consistent" not in case
    ratio = stable(structure, lumped=lumped) / critical(structure, lumped=lumped, rayleigh=rayleigh)
    print(f"{case}: {ratio:.3f}")
    assert 0.5 <= ratio <= 1.0


def thrown_block(damped):
    """The block of the oracle (20 x 10 quad4 of a polymer in plane strain under its weight, no support), lifted by 4
    mm, thrown at (300, -150) mm/s and spun at 40 rad/s about its centre (its cells deform as it flies); with
    ``damped`` Rayleigh's damping beta K of the oracle (`oracle.BETA`). ``(structure, blk, u0, v0)``, u0 and v0 nodal
    [n_nodes, 2]."""
    blk = oracle.block()
    mesh = blk.structure.mesh
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=oracle.E, nu=oracle.NU, rho=oracle.RHO)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-oracle.G)
    if damped:
        setup.damping(stiffness=oracle.BETA)
    u0, v0 = (np.asarray(a).reshape(-1, 2) for a in oracle.thrown(blk, lift=4.0))
    X = np.asarray(mesh.nodes[:, :2]) - np.array([oracle.L / 2, oracle.H / 2])
    v0 = v0 + 40.0 * np.stack([-X[:, 1], X[:, 0]], axis=1)
    return setup.build(), blk, u0, v0


@pytest.mark.parametrize("damped", [False, True])
def test_a_free_body_against_the_oracle_and_its_momentum(damped):
    """The thrown block in flight for 4 ms (its lowest node stays above the ground: no contact), by central
    differences at their automatic step (0.76 and 0.70 of the critical step of the oracle, its ``eigvalsh``: omega_max
    4.781e5 rad/s as the prototype printed): equal at every instant to the oracle's central differences (a
    ``lax.scan`` on the matrices, written by hand) at the same step to 1e-10 of the displacement (measured 1.2e-11),
    without and with the damping beta K on the velocity of the half step; the centre of mass on the parabola of the
    throw and the momentum p0 + M g t to 1e-12 (measured 3.4e-15 to 7.0e-15 and 9.4e-16 to 1.1e-15): the internal and
    damping forces sum to zero, a constant acceleration is integrated exactly."""
    structure, blk, u0, v0 = thrown_block(damped)
    t = np.linspace(0.0, 4e-3, 21)
    run = dj.analysis.transient_analysis(structure, None, {"time": t}, {"displacement": u0, "velocity": v0},
                                         settings=settings(scheme="central-difference"))
    n = int(run.steps[1])
    assert run.steps.tolist() == [0] + [n] * 20 and run.iterations.tolist() == [0] * 21
    assert n * stable(structure) >= t[1] > (n - 1) * stable(structure)
    K, m = oracle.matrices(blk)
    k = oracle.stiffness(blk)
    beta = oracle.BETA if damped else 0.0
    exact, (omega, _) = oracle.stable_step(blk, K, m, 0.0 * k, beta)       # the oracle's eigvalsh, no spring
    print(f"the stable step: {stable(structure) / exact:.3f} of the oracle's critical one, omega_max {omega:.4g}")
    assert 0.5 <= stable(structure) / exact <= 1.0
    f = structure.load()
    start = oracle.start(blk, K, m, k, jnp.asarray(u0.reshape(-1)), jnp.asarray(v0.reshape(-1)), f, 0.3, beta)
    states, contacts = oracle.central_difference(blk, K, m, k, start, f, 0.3, beta, t[1] / n, n_out=20, every=n)
    assert float(jnp.abs(contacts.normal).max()) == 0.0
    u = np.asarray(run.displacement).reshape(21, -1)
    error = relative(u[1:], np.asarray(states.u))
    print(f"oracle: {error:.2e}, steps {n} of {t[1] / n:.3e} s")
    assert error < 1e-10
    lumped = np.asarray(structure.mass(lumped=True).diagonal())
    mass = lumped[0::2].sum()
    v = np.asarray(run.velocity).reshape(21, -1)
    momentum = np.stack([v[:, 0::2] @ lumped[0::2], v[:, 1::2] @ lumped[1::2]], axis=1)
    expected = momentum[0] + np.outer(t, [0.0, -oracle.G * mass])
    assert relative(momentum, expected) < 1e-12
    centre = np.stack([u[:, 0::2] @ lumped[0::2], u[:, 1::2] @ lumped[1::2]], axis=1) / mass
    parabola = centre[0] + np.outer(t, momentum[0] / mass) + np.outer(t**2, [0.0, -oracle.G / 2])
    print(f"momentum {relative(momentum, expected):.1e}, centre {relative(centre, parabola):.1e}")
    assert relative(centre, parabola) < 1e-12
    energy = {key: np.asarray(value) for key, value in run.energy.items()}
    total = energy["kinetic"] + energy["strain"]
    assert np.abs(energy["numerical"]).max() < 1e-3 * total.max()


# ------------------------------------------------------------------------------------------- the beam
@pytest.fixture(scope="module")
def response(plain):
    """A free vibration of the beam over two periods of its first mode, 41 instants: from a displacement in its first
    two modes and a velocity in the first (those of the lumped model), the start ``{"displacement", "velocity"}`` and
    (u0, v0) on the free dofs, and the semi-discrete motion of each mass (`reference`)."""
    K = np.asarray(plain.stiffness().todense())
    M = np.asarray(plain.mass(lumped=True).todense())
    w2, phi = scipy.linalg.eigh(K, M)
    shape = phi[:, :2] / np.abs(phi[:, :2]).max(axis=0)
    u0, v0 = 1e-5 * shape[:, 0] + 3e-6 * shape[:, 1], 0.02 * shape[:, 0]
    t = np.linspace(0.0, 2 * 2 * np.pi / np.sqrt(w2[0]), 41)
    start = {"displacement": plain.dofmap.expand(u0), "velocity": plain.dofmap.expand(v0)}
    exact = {"lumped": reference(plain, t, (u0, v0)), "consistent": reference(plain, t, (u0, v0), lumped=False)}
    return t, start, (u0, v0), exact


@pytest.mark.slow
def test_the_beam_by_each_scheme_against_diffrax_on_its_matrices(plain, response):
    """A free vibration of the beam, against `reference` (Dopri8 at rtol 1e-12 on its matrices: the semi-discrete
    motion): central differences of order 2 (paths of instants 1/2, 1/4 and 1/8 of the automatic step apart, one step
    each; measured 2.00 and 2.00, 2.2e-6 of the motion at 1/8), and at their automatic step on the path of the
    reference (1.3e-4); Tsit5 and Dopri5 at rtol 1e-10 within 1e-8 of it (measured 1.7e-10 and 1.4e-10), and Tsit5
    with the consistent mass (its inverse by the conjugate gradient of the mass) 5e-11; generalized-alpha (the
    consistent mass, rho_inf 0.5) at 80 steps per period 1.2e-2; Tsit5 at the tolerances of the analysis (rtol 1e-7,
    atol 1e-9) against `reference` with Tsit5 at the same tolerances and the same clip on the instants: 2e-7."""
    t, start, initial, exact = response
    step = stable(plain)
    errors = []
    for fraction in (0.5, 0.25, 0.125):
        s = np.arange(0, int(t[-1] / (fraction * step)) + 1) * fraction * step
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": s}, start,
                                             settings=settings(scheme="central-difference"))
        assert run.steps.tolist() == [0] + [1] * (s.size - 1)
        errors.append(relative(free_dofs(plain, run.displacement), reference(plain, s, initial)))
    print("central differences:", errors, orders(errors))
    assert np.all((orders(errors) > 1.9) & (orders(errors) < 2.1)) and errors[-1] < 1e-5
    found = {}
    for scheme, extra in [("central-difference", {}), ("Tsit5", {"rtol": 1e-10, "atol": 1e-16}),
                          ("Dopri5", {"rtol": 1e-10, "atol": 1e-16}),
                          ("Tsit5", {"rtol": 1e-10, "atol": 1e-16, "mass": "consistent"}),
                          ("generalized-alpha", {"substeps": 4})]:
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t}, start,
                                             settings=settings(scheme=scheme, **extra))
        mass = "lumped" if _explicit._lumped(scheme, extra.get("mass")) else "consistent"
        found[f"{scheme} {mass}"] = relative(free_dofs(plain, run.displacement), exact[mass])
    print(found)
    assert found["central-difference lumped"] < 3e-4
    assert found["Tsit5 lumped"] < 1e-8 and found["Dopri5 lumped"] < 1e-8 and found["Tsit5 consistent"] < 1e-8
    assert found["generalized-alpha consistent"] < 2e-2
    clipped = dfx.ClipStepSizeController(dfx.PIDController(rtol=1e-7, atol=1e-9), step_ts=t)
    same = reference(plain, t, initial, solver=dfx.Tsit5(), controller=clipped)
    run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t}, start, settings=settings(scheme="Tsit5"))
    print("Tsit5 at the same tolerances:", relative(free_dofs(plain, run.displacement), same))
    assert relative(free_dofs(plain, run.displacement), same) < 1e-5
    assert int(run.steps.sum()) > 40 and run.iterations.tolist() == [0] * 41


# ------------------------------------------------------------------------------------------- a moving support
def base_motion(t, omega):
    """u_b(t) = A sin^3(omega t), A = 1e-4 m, and -u_b''(t) as sum G sin(O t) terms (sin^3 x = (3 sin x - sin 3x) /
    4)."""
    A = 1e-4
    return A * np.sin(omega * t) ** 3, [(3 * A * omega**2 / 4, omega), (-9 * A * omega**2 / 4, 3 * omega)]


@pytest.mark.slow
def test_a_moving_support_by_central_differences_and_tsit5(plain):
    """The clamp moves as u_b(t) = A sin^3(Omega t) along z (``"clamp.z"`` on the path, interpolated linearly), Omega =
    0.6 omega_1 of the lumped model: the motion relative to the base is the modal solution of M w'' + K w = -M iota
    u_b'' (the lumped mass couples no free dof to the support), each mode forced by sines in closed form. Central
    differences (paths of instants 1, 1/2, 1/4 of the automatic step apart) of order 2 (measured 2.01 and 2.00,
    1.5e-5 at 1/4); Tsit5 (rtol 1e-10, its steps on the instants: jump_ts, the velocity of the support jumps there) of
    order 2 in the instants of the path, its interpolation of the motion (2.00 and 2.00, 1.4e-4 at 400 instants); the
    held dofs on u_b exactly (1e-18); the energy balance with the work of the support, its impulses on the held masses
    at the instants included (central differences 6.6e-6 of the kinetic energy, 1e-2; Tsit5 2.4e-13, 1e-6). The
    reactions of central differences lack the inertia of the held masses (a = 0 there: 1.5e-2 of the reactions,
    against M a + K u of the full matrices of the mesh and the exact motion); with M u_b'' there added, of order 2
    (1.1e-3, 2.8e-4, 6.9e-5)."""
    K = np.asarray(plain.stiffness().todense())
    M = np.asarray(plain.mass(lumped=True).todense())
    w2, phi = scipy.linalg.eigh(K, M)
    w = np.sqrt(w2)
    W = 0.6 * w[0]
    dofmap = plain.dofmap
    iota = np.zeros(dofmap.n_dofs)
    iota[2::3] = 1.0
    iota = iota[dofmap.free]
    p = phi.T @ M @ iota

    def exact(t):
        _, terms = base_motion(t, W)
        t = np.asarray(t)[:, None]
        return sum(p * G / (w**2 - O**2) * (np.sin(O * t) - O / w * np.sin(w * t)) for G, O in terms) @ phi.T

    unheld = dj.model.Setup(MESH)
    unheld.material("steel", **STEEL)
    unheld = unheld.build()
    K_all = np.asarray(unheld.stiffness().todense())
    M_all = np.asarray(unheld.mass(lumped=True).todense())
    prescribed = np.asarray(plain.topology.prescribed)
    along = np.zeros(dofmap.n_dofs)
    along[2::3] = 1.0

    def supports(t):
        """The exact reactions M a + K u on the prescribed dofs, and the inertia of the held masses M a_b there."""
        u_b, terms = base_motion(t, W)
        a_b = -sum(G * np.sin(O * t) for G, O in terms)
        tt = np.asarray(t)[:, None]
        a_rel = sum(p * G / (w**2 - O**2) * (-O**2 * np.sin(O * tt) + O * w * np.sin(w * tt)) for G, O in terms)
        u, a = np.outer(u_b, along), np.outer(a_b, along)
        u[:, dofmap.free] += exact(t)
        a[:, dofmap.free] += a_rel @ phi.T
        return (a @ M_all.T + u @ K_all.T)[:, prescribed], (np.outer(a_b, along) @ M_all.T)[:, prescribed]

    duration = 2 * 2 * np.pi / w[0]
    step = stable(plain)
    errors, reactions = [], []
    for fraction in (1.0, 0.5, 0.25):
        t = np.arange(0, int(duration / (fraction * step)) + 1) * fraction * step
        u_b = base_motion(t, W)[0]
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": u_b},
                                             settings=settings(scheme="central-difference"))
        got = free_dofs(plain, run.displacement) - u_b[:, None] * iota
        errors.append(relative(got, exact(t)))
        R, inertia = supports(t)
        found = np.asarray(run.reactions).reshape(t.size, -1)[:, prescribed]
        reactions.append([relative(found, R), relative(found + inertia, R)])
        np.testing.assert_allclose(np.asarray(run.displacement)[:, MESH.node_sets["x0"], 2],
                                   np.repeat(u_b[:, None], MESH.node_sets["x0"].size, axis=1), rtol=0, atol=1e-18)
    energy = {key: np.asarray(value) for key, value in run.energy.items()}
    print("central differences:", errors, orders(errors), np.abs(energy["numerical"]).max() / energy["kinetic"].max(),
          "reactions", reactions)
    assert np.abs(energy["numerical"]).max() < 1e-2 * energy["kinetic"].max()
    assert np.all((orders(errors) > 1.9) & (orders(errors) < 2.1)) and errors[-1] < 1e-3
    reactions = np.array(reactions)
    assert np.all(reactions[:, 0] > 1e-2)                     # the held masses take no acceleration (a = 0)
    assert np.all((orders(reactions[:, 1]) > 1.9) & (orders(reactions[:, 1]) < 2.1)) and reactions[-1, 1] < 2e-4
    errors = []
    for n in (100, 200, 400):
        t = np.linspace(0.0, duration, n + 1)
        u_b = base_motion(t, W)[0]
        run = dj.analysis.transient_analysis(plain, {"tip.z": 0.0}, {"time": t, "clamp.z": u_b},
                                             settings=settings(scheme="Tsit5", rtol=1e-10, atol=1e-16))
        got = free_dofs(plain, run.displacement) - u_b[:, None] * iota
        errors.append(relative(got, exact(t)))
        np.testing.assert_allclose(np.asarray(run.displacement)[:, MESH.node_sets["x0"], 2],
                                   np.repeat(u_b[:, None], MESH.node_sets["x0"].size, axis=1), rtol=0, atol=1e-18)
    energy = {key: np.asarray(value) for key, value in run.energy.items()}
    print("Tsit5:", errors, orders(errors), np.abs(energy["numerical"]).max() / energy["kinetic"].max())
    assert np.all((orders(errors) > 1.9) & (orders(errors) < 2.1)) and errors[-1] < 3e-4
    assert np.abs(energy["numerical"]).max() < 1e-6 * energy["kinetic"].max()
    assert np.abs(energy["external"]).max() > 0.1 * energy["kinetic"].max()


# ------------------------------------------------------------------------------------------- Kvaerno
@pytest.mark.slow
def test_kvaerno_on_a_small_model_and_its_dense_limit(plain, response, monkeypatch, caplog):
    """Kvaerno5 on the beam (125 unknowns of the first-order form) with Rayleigh's damping over a quarter of the first
    period, against `reference` with Kvaerno5 at the same tolerances and clip (1e-10; measured 9e-13) and the
    semi-discrete motion (1e-8; 1.1e-10); its dense Newton refused above `DENSE_LIMIT` (a beam of 3155 unknowns,
    before any array), allowed with an iterative root finder (optimistix's Newton with GMRES, matrix-free) and a
    WARNING: here with the limit lowered to 50, equal to the dense one on three intervals to its tolerance (measured
    1e-10)."""
    rayleigh = {"mass": 0.0, "stiffness": 2e-6}
    damped = beam(damping=rayleigh)
    t = np.linspace(0.0, response[0][10] / 2, 11)
    tight = {"rtol": 1e-8, "atol": 1e-14}
    run = dj.analysis.transient_analysis(damped, None, {"time": t}, settings=settings(scheme="Kvaerno5", **tight))
    clipped = dfx.ClipStepSizeController(dfx.PIDController(**tight), step_ts=t)
    same = reference(damped, t, solver=dfx.Kvaerno5(), controller=clipped)
    exact = reference(damped, t)
    got = free_dofs(damped, run.displacement)
    print("Kvaerno5:", relative(got, same), relative(got, exact), int(run.steps.sum()))
    assert relative(got, same) < 1e-10 and relative(got, exact) < 1e-8
    large = beam(mesh=box(20, 4, 4, 2.0, 0.2, 0.2))
    assert 2 * large.dofmap.n_dofs + 5 == 3155 > _explicit.DENSE_LIMIT
    with raises(ValueError, "scheme='Kvaerno5' solves its stages by a dense Newton on the 3155 unknowns of the "
                "first-order form (u and v on every dof, the energy and the counts), above DENSE_LIMIT = 2000"):
        dj.analysis.transient_analysis(large, None, {"time": t}, settings=settings(scheme="Kvaerno5"))
    iterative = dfx.Kvaerno5(root_finder=optx.Newton(rtol=1e-8, atol=1e-14, linear_solver=lx.GMRES(1e-10, 1e-16)))
    monkeypatch.setattr(_explicit, "DENSE_LIMIT", 50)
    with raises(ValueError, "above DENSE_LIMIT = 50"):
        dj.analysis.transient_analysis(damped, None, {"time": t}, settings=settings(scheme="Kvaerno5"))
    with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.transient"):
        free = dj.analysis.transient_analysis(damped, None, {"time": t[:4]},
                                              settings=settings(scheme=iterative, **tight))
    assert any("matrix-free Newton: slow on a structure" in r.getMessage() for r in caplog.records)
    print("Kvaerno5 GMRES:", relative(free_dofs(damped, free.displacement), got[:4]))
    assert relative(free_dofs(damped, free.displacement), got[:4]) < 1e-6


# ------------------------------------------------------------------------------------------- the correction
def lumped_damper(alpha, masses, t, u, v):
    """-alpha m v on every dof, m the lumped masses of the nodes [n_nodes, 1]: Rayleigh's damping alpha M."""
    return -alpha * masses * v


class Learned(eqx.Module):
    """A learned force: an MLP shared by the nodes, from the displacement and the velocity of each node (in units of
    1e-5 m and 0.01 m/s) to a force of at most 50 N per component."""

    mlp: eqx.nn.MLP

    def __call__(self, t, u, v):
        return 50.0 * jax.vmap(self.mlp)(jnp.concatenate([u / 1e-5, v / 1e-2], axis=1))


def network(key):
    return Learned(eqx.nn.MLP(6, 3, 8, 2, activation=jnp.tanh, final_activation=jnp.tanh,
                              key=jax.random.PRNGKey(key)))


@pytest.mark.slow
def test_the_correction_in_explicit(plain):
    """A solver of Diffrax evaluates the correction at each stage: Tsit5 with the correction -alpha M v (the lumped
    mass) is the motion with Rayleigh's damping alpha M (to 1e-8 of it, measured 4e-12), its work the opposite of the
    dissipated energy (1e-8); central differences hold it through the step (c_n with the forces at u_n+1), of first
    order in the step there (within 1e-2 of the damping alpha M, measured 4.3e-4). An equinox MLP as the correction of
    central differences: the gradient of a loss in its weights (``eqx.filter_grad``) against central differences of the
    analysis (1e-6; measured 2e-9), and a new instance compiles nothing again."""
    t = np.linspace(0.0, 2e-3, 21)
    alpha = 400.0
    masses = plain._lumped(plain._params(None, "test"))[:, :1]
    tsit5 = settings(scheme="Tsit5", rtol=1e-10, atol=1e-16)
    corrected = dj.analysis.transient_analysis(plain, None, {"time": t}, settings=tsit5,
                                               correction=Partial(lumped_damper, alpha, masses))
    damped = beam(damping={"mass": alpha, "stiffness": 0.0})
    rayleigh = dj.analysis.transient_analysis(damped, None, {"time": t}, settings=tsit5)
    gap = relative(corrected.displacement, np.asarray(rayleigh.displacement))
    work = relative(corrected.energy["external"] - rayleigh.energy["external"], -np.asarray(rayleigh.energy["damping"]))
    print(f"Tsit5: {gap:.1e}, work {work:.1e}")
    assert gap < 1e-8 and work < 1e-8
    central = settings(scheme="central-difference")
    lagged = dj.analysis.transient_analysis(plain, None, {"time": t}, settings=central,
                                            correction=Partial(lumped_damper, alpha, masses))
    half = dj.analysis.transient_analysis(damped, None, {"time": t}, settings=central)
    print(f"central differences: {relative(lagged.displacement, np.asarray(half.displacement)):.1e}")
    assert relative(lagged.displacement, np.asarray(half.displacement)) < 1e-2

    observe = {"tip": lambda r: r.displacement[TIP, 2]}

    def loss(net):
        run = dj.analysis.transient_analysis(plain, None, {"time": t}, settings=central, correction=net,
                                             observe=observe)
        return jnp.mean((run.observed["tip"] / 1e-5) ** 2)

    learn = eqx.filter_jit(eqx.filter_value_and_grad(loss))
    net = network(0)
    _, grads = learn(net)
    learn(network(1))
    assert learn._cached._cache_size() == 1
    weight = net.mlp.layers[0].weight
    eps = 1e-4
    plus, minus = (eqx.tree_at(lambda m: m.mlp.layers[0].weight, net, weight.at[2, 4].add(s * eps)) for s in (1, -1))
    difference = (loss(plus) - loss(minus)) / (2 * eps)
    print(f"MLP: {abs(float(grads.mlp.layers[0].weight[2, 4] - difference)) / abs(float(difference)):.1e}")
    assert abs(float(grads.mlp.layers[0].weight[2, 4] - difference)) < 1e-6 * abs(float(difference))
    assert abs(float(difference)) > 1e-6


# ------------------------------------------------------------------------------------------- derivatives, batches
@pytest.mark.slow
def test_the_derivatives_and_a_batch_of_stable_steps(plain):
    """Central differences, the tip at the end in the modulus and the amplitude of a load on the path: ``jax.grad``
    against central differences of the analysis to 1e-6 (measured 1e-10; the path holds 2.5 stable steps per interval,
    so that E +- eps keeps the number of steps), ``"forward"`` (``jax.jacfwd``) equal to it to 1e-10; ``jax.vmap``
    over three moduli, three stable steps and numbers of steps (the masked steps of the faster cases), equal to the
    loop to 1e-13 (measured 1e-16), its gradient too."""
    step = stable(plain)
    t = np.arange(13) * 2.5 * step

    def end(x, derivatives="reverse"):
        E, F = x * np.array([210e9, 1000.0])
        path = {"time": t, "tip.z": -F * jnp.sin(3000.0 * t)}
        run = dj.analysis.transient_analysis(plain, {"steel.E": E}, path,
                                             settings=settings(scheme="central-difference", derivatives=derivatives))
        return run.displacement[-1, TIP, 2] / 1e-6

    x = jnp.ones(2)
    gradient = np.asarray(jax.grad(end)(x))
    for i in range(2):
        e = jnp.zeros(2).at[i].set(1e-6)
        difference = float((end(x + e) - end(x - e)) / 2e-6)
        print(f"grad {i}: {abs(difference - gradient[i]) / np.abs(gradient).max():.1e}")
        assert abs(difference - gradient[i]) < 1e-6 * np.abs(gradient).max()
    np.testing.assert_allclose(jax.jacfwd(partial(end, derivatives="forward"))(x), gradient, rtol=1e-10)
    moduli = jnp.array([[1.0, 1.0], [0.5, 1.0], [2.0, 1.0]])
    batch = jax.vmap(end)(moduli)
    loop = np.array([float(end(m)) for m in moduli])
    np.testing.assert_allclose(batch, loop, rtol=1e-13)
    counts = [int(dj.analysis.transient_analysis(plain, {"steel.E": float(m[0]) * 210e9}, {"time": t},
                                                 settings=settings(scheme="central-difference")).steps[1])
              for m in moduli]
    assert counts == [3, 2, 4]                                # 2.5 stable steps per interval at E
    np.testing.assert_allclose(jax.vmap(jax.grad(end))(moduli)[0], gradient, rtol=1e-12)


# ------------------------------------------------------------------------------------------- a floor of steps (P6)
def stable_at(structure, values):
    """The stable step of central differences of ``structure`` at the named ``values`` (lumped mass)."""
    return float(_explicit._stable_step(structure, structure._params(values, "test"), lumped=True))


@pytest.mark.slow
def test_a_floor_of_steps_is_never_above_the_stable_step(plain, caplog, on_the_cpu, fresh):
    """``substeps=k`` with central differences (task P6): at least k uniform steps per interval, more where the stable
    step of a case needs it. On the path of 2.5 stable steps per interval at E, the steps of E x (1, 0.5, 2) under
    ``jax.vmap``: [3, 2, 4] with substeps 1 (as before) and 2 (a floor never lowers the steps), 5 for every case with
    5; every step at most the stable step of its case. The INFO message says the floor, with the stable step when the
    values are concrete, of each case under ``jax.vmap`` (the line of MD7, the settings in full at DEBUG) (texts)."""
    step = stable(plain)
    t = np.arange(13) * 2.5 * step
    moduli = jnp.array([1.0, 0.5, 2.0]) * 210e9
    for k, expected in ((1, [3, 2, 4]), (2, [3, 2, 4]), (5, [5, 5, 5])):
        floor = settings(scheme="central-difference", substeps=k)
        steps = jax.vmap(lambda E: dj.analysis.transient_analysis(plain, {"steel.E": E}, {"time": t},
                                                                  settings=floor).steps)(moduli)
        assert np.asarray(steps)[:, 1:].tolist() == [[n] * 12 for n in expected]
        for E, n in zip(moduli, expected):
            assert 2.5 * step / n <= stable_at(plain, {"steel.E": E})
    floor = settings(scheme="central-difference", substeps=5)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax.analysis.transient"):
        dj.analysis.transient_analysis(plain, None, {"time": t}, settings=floor)
        jax.vmap(lambda E: dj.analysis.transient_analysis(plain, {"steel.E": E}, {"time": t}, settings=floor).steps)(
            moduli)
    said = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.transient" and
            r.levelno == logging.INFO]
    span = f" over {float(t[-1]):.4g} s"
    assert said == [
        f"transient analysis: central differences (explicit){span}, lumped mass, no damping, 13 instants, at least 5 "
        f"steps per interval, more where the stable step {step:.4g} (0.9 times Irons' bound) needs it, on cpu",
        f"transient analysis: central differences (explicit){span}, lumped mass, no damping, 13 instants, at least 5 "
        "steps per interval, more where the stable step of a case needs it, on cpu"]   # vmap over E: no stable step
    # the settings in full at DEBUG (task MD7: the INFO line keeps the floor, the stable step and Irons' bound)
    detailed = [r.getMessage() for r in caplog.records if r.name == "dyna_jax.analysis.transient" and
                r.levelno == logging.DEBUG and "free dofs" in r.getMessage()]
    common = ("transient analysis: 48 free dofs, 12 prescribed, central-difference, lumped mass, no damping, 13 "
              "instants, ")
    assert detailed == [
        f"{common}at least 5 steps per interval, more where the stable step {step:.4g} (0.9 times Irons' bound) needs "
        "it, derivatives reverse, start rest, on cpu",
        f"{common}at least 5 steps per interval, more where the stable step of a case needs it, derivatives reverse, "
        "start rest, on cpu"]


@pytest.mark.slow
def test_a_floor_of_steps_against_the_loop_by_hand(on_the_cpu, fresh):
    """The beam of the suite of n = 2 (``box(8, 2, 2)``, 216 free dofs), 10 instants k stable steps apart (200
    steps): with ``substeps=2k + 1``, every interval makes 2k + 1 steps, the tip deflection at the instants equal to
    that of the loop by hand (`bench/cases.py`, `HandLeapfrog`) at the step tau / (2k + 1), to 1e-12 of its largest
    value (measured 2.4e-15, k = 20)."""
    cases = _bench_cases()
    model = cases.beam(2)
    observe = cases.observe_tip(model.observed)
    path, k, _ = cases.explicit_path(model.structure, observe, None, 200, cases.N_SAVE)
    floor = 2 * k + 1
    tau = float(path["time"][1])
    hand = np.asarray(jax.jit(cases.HandLeapfrog(model).runner(tau / floor, floor, cases.N_SAVE))(
        jnp.float64(STEEL["E"])))
    result = dj.analysis.transient_analysis(model.structure, None, path, observe=observe,
                                            settings=settings(scheme="central-difference", substeps=floor))
    assert np.asarray(result.steps)[1:].tolist() == [floor] * cases.N_SAVE
    gap = float(np.abs(np.asarray(result.observed["tip"][1:]) - hand).max() / np.abs(hand).max())
    print(f"the floor of {floor} steps against the loop by hand: {gap:.1e}")
    assert gap < 1e-12


def regions_beam():
    """The cantilever damped by two regions, two materials of steel: "near" on the cells of x < 0.2 (alpha 12 /s,
    beta 2e-6 s), "far" on the others (beta 7e-6 s)."""
    near = MESH.cells_where(lambda x, y, z: x < 0.2)
    setup = dj.model.Setup(MESH)
    setup.material("near", **STEEL, damping_mass=12.0, damping_stiffness=2e-6)
    setup.assign("near", near)
    setup.material("far", **STEEL, damping_stiffness=7e-6)
    setup.assign("far", np.setdiff1d(np.arange(MESH.n_cells), near))
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    return setup.build()


#: The moduli of the batches of the floor: E in [0.8, 1.2] x 210 GPa, the stiffest the last.
BATCH = jnp.linspace(0.8, 1.2, 8) * 210e9


@pytest.mark.slow
@pytest.mark.parametrize("model", ["plain", "regions", "moving"])
def test_a_batch_equals_its_loop_with_and_without_a_floor(plain, model, fresh):
    """``jax.vmap`` over 8 moduli in [0.8, 1.2] x 210 GPa, the tip observed at 6 instants 20.5 stable steps (at E)
    apart: by default each case its steps (19 to 23 per interval, 18 to 24 damped: the softer cases make masked
    steps), with ``substeps`` the steps of the stiffest case (23, 24) every case the same; both equal to the loop,
    case by case, to 1e-12 of the largest value (measured 5.2e-16 both ways on the beam, 3.6e-16 damped, 8.0e-16 and
    1.1e-15 moving), on the beam, the beam damped by two regions (their beta lowers the stable step), and the beam
    whose clamp moves along z (`_explicit._HeldWork`)."""
    structure = regions_beam() if model == "regions" else plain
    moduli = ("near.E", "far.E") if model == "regions" else ("steel.E",)       # the E of every material
    step = stable_at(structure, {})
    t = np.arange(6) * 20.5 * step
    path = {"time": t, **({"clamp.z": 1e-6 * np.sin(3000.0 * t)} if model == "moving" else {})}
    observe = {"tip": lambda r: r.displacement[TIP, 2]}
    default = settings(scheme="central-difference")
    k = int(dj.analysis.transient_analysis(structure, dict.fromkeys(moduli, BATCH[-1]), path,
                                           settings=default).steps[1])
    for chosen in (default, settings(scheme="central-difference", substeps=k)):
        def run(E, chosen=chosen):
            result = dj.analysis.transient_analysis(structure, dict.fromkeys(moduli, E), path, settings=chosen,
                                                    observe=observe)
            return result.observed["tip"], result.steps

        tip, steps = jax.vmap(run)(BATCH)
        loop = [run(E) for E in BATCH]
        gap = float(np.abs(np.asarray(tip) - np.stack([o[0] for o in loop])).max() / np.abs(np.asarray(tip)).max())
        print(f"{model}, substeps {chosen.substeps}: the batch against the loop {gap:.1e}, steps per interval "
              f"{sorted(set(np.asarray(steps)[:, 1:].ravel().tolist()))}")
        assert gap < 1e-12
        np.testing.assert_array_equal(steps, np.stack([o[1] for o in loop]))
        per_case = set(np.asarray(steps)[:, 1:].ravel().tolist())
        assert per_case == {k} if chosen.substeps == k else len(per_case) > 1


@pytest.mark.slow
def test_the_derivatives_of_a_batch_with_a_floor(plain, fresh):
    """The tip at the end in E (x = E / 210 GPa), 6 instants 20.5 stable steps apart: ``jax.vmap(jax.grad(f))`` over
    4 moduli equal to ``jax.grad(f)`` case by case to 1e-12, by default (each case its steps) and with the floor
    (``substeps`` the 23 steps of the stiffest: every case 23; measured 1.7e-14 and 2.1e-14); ``derivatives=
    "forward"``: ``jax.vmap(jax.jacfwd(f))`` equal to the loop to 1e-12, both ways (measured 3.9e-15 and 8.4e-15);
    with the floor, ``jax.grad`` against central differences of the analysis to 1e-6 (measured 1.2e-9), the floor
    holding the steps at E +- eps."""
    step = stable(plain)
    t = np.arange(6) * 20.5 * step
    x = jnp.linspace(0.8, 1.2, 4)
    k = int(dj.analysis.transient_analysis(plain, {"steel.E": 1.2 * 210e9}, {"time": t},
                                           settings=settings(scheme="central-difference")).steps[1])

    def end(x, substeps=1, derivatives="reverse"):
        chosen = settings(scheme="central-difference", substeps=substeps, derivatives=derivatives)
        run = dj.analysis.transient_analysis(plain, {"steel.E": x * 210e9}, {"time": t}, settings=chosen)
        return run.displacement[-1, TIP, 2] / 1e-6

    for substeps in (1, k):
        for derivatives, derive in (("reverse", jax.grad), ("forward", jax.jacfwd)):
            f = derive(partial(end, substeps=substeps, derivatives=derivatives))
            batch = np.asarray(jax.vmap(f)(x))
            loop = np.array([float(f(xi)) for xi in x])
            print(f"substeps {substeps}, {derivatives}: vmap against the loop "
                  f"{np.abs(batch - loop).max() / np.abs(loop).max():.1e}")
            np.testing.assert_allclose(batch, loop, rtol=1e-12)
    floor = partial(end, substeps=k)
    gradient = float(jax.grad(floor)(1.0))
    eps = 1e-6
    for side in (1.0 + eps, 1.0 - eps):
        steps = dj.analysis.transient_analysis(plain, {"steel.E": side * 210e9}, {"time": t},
                                               settings=settings(scheme="central-difference", substeps=k)).steps
        assert np.asarray(steps)[1:].tolist() == [k] * 5
    difference = float((floor(1.0 + eps) - floor(1.0 - eps)) / (2 * eps))
    print(f"the floor: grad {gradient:.6e}, central differences {difference:.6e}, "
          f"{abs(difference - gradient) / abs(gradient):.1e}")
    assert abs(difference - gradient) < 1e-6 * abs(gradient)


def blow_up(after, t, u, v):
    """A correction that gives NaN after ``after``."""
    return jnp.where(t > after, jnp.nan, 0.0) * jnp.ones_like(u)


@pytest.mark.parametrize("scheme, extra, status", [
    ("central-difference", {}, "nonfinite"),
    pytest.param("LeapfrogMidpoint", {"substeps": 40}, "nonfinite", marks=pytest.mark.slow),
    ("Tsit5", {}, "dt_min_reached")])
def test_a_failed_step_stops_its_case(plain, scheme, extra, status):
    """A correction that gives NaN from 1.05 ms: central differences and a solver of Diffrax of fixed steps
    (LeapfrogMidpoint) stop that case with the status ``nonfinite`` (Diffrax would otherwise take NaN to its last
    step); an adaptive solver (Tsit5) rejects the step, tries smaller ones and stops at ``dtmin`` (1e-12 of the path),
    ``dt_min_reached``, instead of never ending; the fields NaN from the instant after; under ``jax.vmap`` the other
    case goes on, equal to its run alone; with ``throw=True`` the analysis raises."""
    t = np.linspace(0.0, 2e-3, 21)
    lenient = settings(scheme=scheme, throw=False, **extra)

    def case(after):
        return dj.analysis.transient_analysis(plain, None, {"time": t}, settings=lenient,
                                              correction=Partial(blow_up, after))

    both = jax.vmap(case)(jnp.array([1.0, 1.05e-3]))
    assert (both.status == getattr(dfx.RESULTS, status)).tolist() == [False, True]
    alone = dj.analysis.transient_analysis(plain, None, {"time": t}, settings=settings(scheme=scheme, **extra))
    np.testing.assert_allclose(both.displacement[0], alone.displacement, rtol=0, atol=1e-12 * 1e-4)
    failed = np.asarray(both.displacement[1, :, TIP, 2])
    assert np.all(np.isfinite(failed[:11])) and np.all(np.isnan(failed[12:]))
    message = {"nonfinite": "Nonfinite", "dt_min_reached": "minimum step size"}[status]
    with pytest.raises(Exception, match=message):
        jax.block_until_ready(dj.analysis.transient_analysis(plain, None, {"time": t},
                                                             settings=settings(scheme=scheme, **extra),
                                                             correction=Partial(blow_up, 1.05e-3)))


@pytest.mark.slow
def test_two_windows_equal_one_run(plain):
    """Central differences: one run under a load on the path, against a second window from ``result.state`` at the
    instant 20, equal to the end of the run bit for bit (the state is the whole y of the scheme), its energies and
    counts continued; the state of Tsit5 restarts the run to its tolerance (its controller starts again: 1e-6,
    measured 4e-9) and generalized-alpha from it (a complete state: its forces, accelerations and history)."""
    t = np.linspace(0.0, 4e-3, 41)
    path = {"time": t, "tip.z": -1000.0 * np.sin(3000.0 * t)}
    k = 20
    window = {key: value[k:] for key, value in path.items()}
    central = settings(scheme="central-difference")
    full = dj.analysis.transient_analysis(plain, None, path, settings=central)
    state = jax.tree.map(lambda a: a[k], full.state)
    second = dj.analysis.transient_analysis(plain, None, window, state, settings=central)
    np.testing.assert_array_equal(second.displacement, full.displacement[k:])
    for key in full.energy:
        np.testing.assert_array_equal(second.energy[key], full.energy[key][k:])
    np.testing.assert_array_equal(second.state.counts[-1], full.state.counts[-1])
    tsit5 = settings(scheme="Tsit5", rtol=1e-10, atol=1e-16)
    run = dj.analysis.transient_analysis(plain, None, path, settings=tsit5)
    again = dj.analysis.transient_analysis(plain, None, window, jax.tree.map(lambda a: a[k], run.state),
                                           settings=tsit5)
    print(f"Tsit5 restart: {relative(again.displacement, np.asarray(run.displacement[k:])):.1e}")
    assert relative(again.displacement, np.asarray(run.displacement[k:])) < 1e-6
    implicit = dj.analysis.transient_analysis(plain, None, window, jax.tree.map(lambda a: a[k], run.state),
                                              settings=settings(substeps=4, mass="lumped"))
    print(f"generalized-alpha from it: {relative(implicit.displacement, np.asarray(run.displacement[k:])):.1e}")
    assert relative(implicit.displacement, np.asarray(run.displacement[k:])) < 1e-2


# ------------------------------------------------------------------------------------------- settings, refusals
def test_the_settings_of_the_explicit_schemes():
    """The names of the schemes and of the solvers of Diffrax, an instance, round-trips through JSON (but an
    instance), the defaults of the mass, and the refusals of the settings that a scheme has no use for, before any
    array; central differences take ``substeps`` (a floor of their steps, task P6: it was refused before)."""
    for scheme in ("central-difference", "Tsit5", "Dopri5", "Heun", "Kvaerno5", "Euler"):
        chosen = settings(scheme=scheme)
        assert dj.analysis.transient_settings(**json.loads(json.dumps(asdict(chosen)))) == chosen
    floor = settings(scheme="central-difference", substeps=40)
    assert floor.substeps == 40 and dj.analysis.transient_settings(**asdict(floor)) == floor
    assert dj.analysis.transient_settings(**json.loads(json.dumps(asdict(floor)))) == floor
    adaptive = settings(scheme="Dopri8", rtol=1e-9, atol=np.float64(1e-12), mass="consistent", checkpoints=10)
    assert dj.analysis.transient_settings(**json.loads(json.dumps(asdict(adaptive)))) == adaptive
    assert type(adaptive.atol) is float
    loose = settings(scheme="Tsit5", rtol=np.float32(1e-6), atol=2.0)        # an absolute tolerance in mm, mm/s
    assert type(loose.rtol) is float and loose.atol == 2.0
    instance = settings(scheme=dfx.Tsit5())
    assert instance == settings(scheme=dfx.Tsit5()) and hash(instance) == hash(settings(scheme=dfx.Tsit5()))
    assert settings(scheme="Euler", substeps=4, derivatives="both").substeps == 4
    assert [_explicit._lumped(s, None) for s in ("generalized-alpha", "central-difference", "Tsit5")] == \
        [False, True, True]
    for kwargs, error, text in [
            ({"scheme": "newmark"}, ValueError, "scheme='newmark' unknown; choose among ('generalized-alpha', "
             "'central-difference') or a solver of Diffrax"),
            ({"scheme": "AbstractERK"}, ValueError, "is no solver that Diffrax builds without arguments"),
            ({"scheme": "HalfSolver"}, ValueError, "is no solver that Diffrax builds without arguments"),
            ({"scheme": "KenCarp3"}, ValueError, "scheme='KenCarp3' is a solver of Diffrax for other terms"),
            ({"scheme": "SemiImplicitEuler"}, ValueError, "is a solver of Diffrax for other terms"),
            ({"scheme": dfx.SRA1()}, ValueError, "scheme='SRA1' is a solver of Diffrax for other terms"),
            ({"scheme": 3}, TypeError, "scheme is a name or a diffrax.AbstractSolver, got int"),
            ({"scheme": "central-difference", "substeps": 0}, ValueError,
             "substeps must be an integer >= 1, got 0"),
            ({"scheme": "Tsit5", "substeps": 2}, ValueError, "scheme='Tsit5' is a solver of adaptive steps"),
            ({"scheme": "Tsit5", "rho_inf": 1.0}, ValueError, "rho_inf is the spectral radius of generalized-alpha"),
            ({"scheme": "central-difference", "derivatives": "both"}, ValueError,
             "derivatives='both' (diffrax.DirectAdjoint) needs the number of steps before the solve"),
            ({"scheme": "Dopri5", "derivatives": "both"}, ValueError, "derivatives='both' (diffrax.DirectAdjoint)"),
            ({"scheme": "central-difference", "preconditioner": "jacobi"}, ValueError,
             "scheme='central-difference' solves none"),
            ({"scheme": "Tsit5", "backend": "superlu"}, ValueError, "scheme='Tsit5' solves none"),
            ({"scheme": "central-difference", "rtol": 1e-6}, ValueError,
             "rtol is a tolerance of the steps of an adaptive solver of Diffrax: scheme='central-difference' has "
             "none"),
            ({"scheme": "Euler", "atol": 1e-6}, ValueError, "atol is a tolerance of the steps"),
            ({"atol": 1e-6}, ValueError, "scheme='generalized-alpha' has none"),
            ({"scheme": "Tsit5", "rtol": 0.0}, ValueError, "rtol must be a number in (0, 1), got 0.0"),
            ({"scheme": "Tsit5", "rtol": 1.0}, ValueError, "rtol must be a number in (0, 1), got 1.0"),
            ({"scheme": "Tsit5", "atol": 0.0}, ValueError, "atol must be a number > 0 (in the units of u and v)"),
            ({"scheme": "Tsit5", "atol": True}, ValueError, "atol must be a number > 0"),
            ({"scheme": dfx.Kvaerno5(root_finder=optx.Newton(rtol=jnp.asarray(1e-8), atol=1e-10))}, ValueError,
             "scheme=Kvaerno5 holds arrays: a setting is static")]:
        with raises(error, text):
            settings(**kwargs)
    with raises(ValueError, "the structural schemes of an analysis are chosen by name"):
        settings(scheme=dj.integrators.CentralDifference())


@pytest.mark.slow
def test_the_refusals_of_the_explicit_analysis_and_its_message(plain, caplog, on_the_cpu):
    """Quadratic cells and the reduced integration in central differences, a moving support with the consistent mass,
    a cell without mass; the INFO messages, short (task MD7: the scheme, its mass, its damping, its steps), and their
    settings in full at DEBUG (the refusals of the contacts: ``tests/test_transient_explicit_contact.py``, step X2)
    (texts)."""
    t = np.linspace(0.0, 1e-3, 11)
    quadratic = beam(mesh=MESH.with_degree(2))
    with raises(ValueError, "central differences take the linear cells ('hex8', 'tet4', 'quad4', 'tri3') (their "
                "lumped mass is the row sums of the consistent one), the structure has ['hex20']"):
        dj.analysis.transient_analysis(quadratic, None, {"time": t}, settings=settings(scheme="central-difference"))
    dj.analysis.transient_analysis(quadratic, None, {"time": t[:3]}, settings=settings(scheme="Tsit5"))
    reduced = dj.model.Setup(MESH.with_degree(2))
    reduced.material("steel", **STEEL)
    reduced.elements("beam", integration="reduced")
    reduced.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    with raises(ValueError, "the structure has ['hex20']"):
        dj.analysis.transient_analysis(reduced.build(), None, {"time": t},
                                       settings=settings(scheme="central-difference"))
    from dyna_jax.model.structure import _reference
    linear = beam()
    references = list(linear.topology.references)
    references[0] = _reference("hex8", 1)                     # a reduced rule (one point), as a test of the refusal
    linear.topology.references = tuple(references)
    with raises(ValueError, "central differences take the full integration, the structure has ['hex8'] cells in "
                "reduced integration"):
        dj.analysis.transient_analysis(linear, None, {"time": t}, settings=settings(scheme="central-difference"))
    for scheme in ("central-difference", "Tsit5"):
        with raises(ValueError, f"the imposed displacements ['clamp.z'] move along the path: scheme={scheme!r} "
                    "takes the lumped mass then"):
            dj.analysis.transient_analysis(plain, None, {"time": t, "clamp.z": 1e-6 * t},
                                           settings=settings(scheme=scheme, mass="consistent"))
    with raises(Exception, "every cell needs a mass (rho > 0)"):
        values = {"steel.rho": np.where(np.arange(plain.n_cells) == 0, 0.0, 7850.0)}
        jax.block_until_ready(dj.analysis.transient_analysis(plain, values, {"time": t},
                                                             settings=settings(scheme="central-difference")))
    with caplog.at_level(logging.DEBUG, logger="dyna_jax.analysis.transient"):
        dj.analysis.transient_analysis(plain, None, {"time": t}, settings=settings(scheme="central-difference"))
        dj.analysis.transient_analysis(plain, None, {"time": t}, settings=settings(scheme="Tsit5", rtol=1e-8))
        dj.analysis.transient_analysis(plain, None, {"time": t}, settings=settings(scheme="Euler", substeps=3))
    step = stable(plain)
    records = [r for r in caplog.records if r.name == "dyna_jax.analysis.transient"]
    assert [r.getMessage() for r in records if r.levelno == logging.INFO] == [         # task MD7: one short line
        "transient analysis: central differences (explicit) over 0.001 s, lumped mass, no damping, 11 instants, steps "
        f"of at most the stable step {step:.4g} (0.9 times Irons' bound), on cpu",
        "transient analysis: Tsit5 over 0.001 s, lumped mass, no damping, 11 instants, adaptive steps (rtol 1e-08, "
        "atol 1e-09), on cpu",
        "transient analysis: Euler over 0.001 s, lumped mass, no damping, 11 instants, 30 steps, on cpu"]
    assert [r.getMessage() for r in records if r.levelno == logging.DEBUG and "free dofs" in r.getMessage()] == [
        "transient analysis: 48 free dofs, 12 prescribed, central-difference, lumped mass, no damping, 11 instants, "
        f"steps of at most the stable step {step:.4g} (0.9 times Irons' bound), derivatives reverse, start rest, "
        "on cpu",
        "transient analysis: 48 free dofs, 12 prescribed, Tsit5, lumped mass, no damping, 11 instants, adaptive "
        "steps (rtol 1e-08, atol 1e-09), derivatives reverse, start rest, on cpu",
        "transient analysis: 48 free dofs, 12 prescribed, Euler, lumped mass, no damping, 11 instants, 30 steps, "
        "derivatives reverse, start rest, on cpu"]


# ------------------------------------------------------------------------------------------- the cost of a step (P4)
class _Solve(Exception):
    """The arguments of ``diffrax.diffeqsolve`` that `transient_analysis` gives it."""


def step_primitives(monkeypatch, structure, values, path, **options):
    """The primitives of the jaxpr of one step of the solver that `transient_analysis` gives to Diffrax (its
    ``_transient`` run without ``jax.jit`` up to ``diffeqsolve``), the inexact arrays of the system, y and the solver
    state arguments of the trace (no constant folded into the counts), counted in the sub-jaxprs too."""
    def capture(term, solver, **kwargs):
        raise _Solve(term, solver, kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(_transient_module, "_transient", _transient_module._transient.__wrapped__)
        patched.setattr(dfx, "diffeqsolve", capture)
        with pytest.raises(_Solve) as found:
            dj.analysis.transient_analysis(structure, values, path, settings=settings(**options))
    term, solver, kwargs = found.value.args
    args, y0, t0 = kwargs["args"], kwargs["y0"], kwargs["t0"]
    t1 = t0 + 1e-7
    state = solver.init(term, t0, t1, y0, args)
    dynamic, static = eqx.partition(args, eqx.is_inexact_array)
    closed = jax.make_jaxpr(lambda y, s, d: solver.step(term, t0, t1, y, eqx.combine(d, static), s, False))(
        y0, state, dynamic)
    counts = Counter()

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            counts[eqn.primitive.name] += 1
            for param in eqn.params.values():
                for sub in (param if isinstance(param, (tuple, list)) else (param,)):
                    if isinstance(sub, jax.extend.core.ClosedJaxpr):
                        walk(sub.jaxpr)
                    elif isinstance(sub, jax.extend.core.Jaxpr):
                        walk(sub)

    walk(closed.jaxpr)
    return type(solver).__name__, tuple(counts[name] for name in ("scatter-add", "scatter", "gather"))


def test_one_explicit_step_computes_no_invariant_again(monkeypatch):
    """The jaxpr of one step of central differences on the beam (task P4): the scatter-adds, scatters and gathers of
    its primitives. Without damping 1 / 1 / 2: the internal force (its gather of u at the cells and its scatter-add)
    and the inverse of the lumped mass on the free dofs (restrict, a gather, and expand, a scatter: kept, decision of
    P4), against 1 / 0 / 1 for the loop by hand (`bench/cases.py`, `HandLeapfrog`); before P4 7 / 2 / 2 (the loads
    twice, the lumped masses three times, the imposed displacements, the impulse of a support that does not move).
    Damped (alpha M + beta K) 2 / 1 / 3: the force of the damping beta K v once, its work in the energy balance taken
    from it (before: 11 / 2 / 4, a third gradient of the energy). A load on the path adds its scatter-add twice (the
    forces of the step and the applied forces of the balance, at the same t1: XLA's CSE takes one), a support that
    moves its scatter (the imposed displacements at t1) and `_HeldWork` (its impulse added to the work of the three
    energies, a scatter-add of one entry)."""
    t = jnp.linspace(0.0, 1e-4, 5)
    plain, damped = beam(), beam(damping={"mass": 1.0, "stiffness": 1e-6})
    central = {"scheme": "central-difference"}
    assert step_primitives(monkeypatch, plain, None, {"time": t}, **central) == ("_Balanced", (1, 1, 2))
    assert step_primitives(monkeypatch, damped, None, {"time": t}, **central) == ("_Balanced", (2, 1, 3))
    loaded = {"time": t, "tip.z": -1000.0 * jnp.sin(3000.0 * t)}
    assert step_primitives(monkeypatch, plain, None, loaded, **central) == ("_Balanced", (3, 1, 2))
    moving = {"time": t, "clamp.z": 1e-6 * t}
    assert step_primitives(monkeypatch, plain, None, moving, **central) == ("_HeldWork", (2, 2, 2))


@pytest.mark.slow
def test_the_derivatives_through_the_invariants_of_the_step(plain):
    """The lumped masses, the constant loads and the geometry computed once before the time loop (task P4) are
    leaves of the system, differentiable: ``jax.grad`` of the tip deflection at the end in rho, in the constant tip
    force and in the x of the tip nodes (`Structure.with_nodes`) against central differences of the analysis to 1e-6
    of the largest component (measured 6.8e-11; 2.5 stable steps per interval, so that +- eps keeps the number of
    steps), ``"forward"`` (``jax.jacfwd``) equal to it to 1e-10 (measured 2e-18); ``jax.vmap`` over rho and the force
    (the masses and the loads of each case, their own numbers of steps) equal to the loop to 1e-13 (measured 7e-17),
    its gradient to 1e-12 (measured 5e-16)."""
    step = stable(plain)
    t = np.arange(13) * 2.5 * step
    nodes = jnp.asarray(plain.mesh.nodes)
    end_nodes = np.asarray(plain.mesh.node_sets["x1"])

    def end(x, derivatives="reverse"):
        structure = plain.with_nodes(nodes.at[end_nodes, 0].add(1e-3 * x[2]))
        values = {"steel.rho": 7850.0 * x[0], "tip.z": -1000.0 * x[1]}
        run = dj.analysis.transient_analysis(structure, values, {"time": t},
                                             settings=settings(scheme="central-difference", derivatives=derivatives))
        return run.displacement[-1, TIP, 2] / 1e-6

    x = jnp.array([1.0, 1.0, 0.0])                             # rho, the force, the shift of the tip nodes
    gradient = np.asarray(jax.grad(end)(x))
    scale = np.abs(gradient).max()
    for i in range(3):
        e = jnp.zeros(3).at[i].set(1e-6)
        difference = float((end(x + e) - end(x - e)) / 2e-6)
        print(f"grad {i}: {abs(difference - gradient[i]) / scale:.1e}")
        assert abs(difference - gradient[i]) < 1e-6 * scale
    forward = np.asarray(jax.jacfwd(partial(end, derivatives="forward"))(x))
    print(f"forward: {np.abs(forward - gradient).max() / scale:.1e}")
    np.testing.assert_allclose(forward, gradient, rtol=1e-10, atol=1e-10 * scale)
    cases = jnp.stack([x, jnp.array([0.8, 1.5, 0.0]), jnp.array([1.3, 0.5, 0.0])])
    batch = jax.vmap(end)(cases)
    loop = np.array([float(end(c)) for c in cases])
    print(f"vmap: {np.abs(np.asarray(batch) - loop).max() / np.abs(loop).max():.1e}")
    np.testing.assert_allclose(batch, loop, rtol=1e-13)
    batched = np.asarray(jax.vmap(jax.grad(end))(cases)[0])
    print(f"vmap of grad: {np.abs(batched - gradient).max() / scale:.1e}")
    np.testing.assert_allclose(batched, gradient, rtol=1e-12, atol=1e-12 * scale)


def _bench_cases():
    """``bench/cases.py`` imported by file (as ``tests/test_bench.py`` does): the beam of the suite and its loop by
    hand."""
    name = "bench_cases"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "bench" / "cases.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _best(runs, repeats=5):
    """The best time of each of ``runs`` (functions), their calls alternated (so that a change of the load of the
    machine touches them alike), after one call each."""
    for run in runs:
        jax.block_until_ready(run())
    times = [[] for _ in runs]
    for _ in range(repeats):
        for run, spent in zip(runs, times):
            start = time.perf_counter()
            jax.block_until_ready(run())
            spent.append(time.perf_counter() - start)
    return [min(spent) for spent in times]


@pytest.mark.slow
def test_a_step_against_the_loop_by_hand(on_the_cpu):
    """The beam of the suite of n = 8 (``box(32, 8, 8)``, 7776 free dofs), 200 steps of central differences on the
    CPU: the tip deflection at its 10 instants equal to that of the loop by hand (`bench/cases.py`, `HandLeapfrog`,
    the same steps) to 1e-12 of its largest value, and its time (the best of 5 calls of `transient_analysis` as the
    user makes them, without ``jax.jit``, alternated with those of the loop by hand) below `RATIO` times that of the
    loop by hand: measured 4.46 on 20 CPUs under a load of 60 (the harness, the machine calm: 4.06; main 5.7). What
    remains is mostly the internal force by the gradient of the strain energy, against the einsum of the stresses of the
    loop by hand (task P5, the cell matrices); the harness measures the target of the plan (2, `tools/perf.sh`)."""
    cases = _bench_cases()
    model = cases.beam(8)
    observe = cases.observe_tip(model.observed)
    path, k, dt = cases.explicit_path(model.structure, observe, None, 200, cases.N_SAVE)
    hand = jax.jit(cases.HandLeapfrog(model).runner(dt, k, cases.N_SAVE))
    E = jnp.float64(STEEL["E"])

    def library():
        return dj.analysis.transient_analysis(model.structure, None, path, settings=cases.central(), observe=observe)

    by_hand = np.asarray(hand(E))
    result = library()
    assert np.asarray(result.steps)[1:].tolist() == [k] * cases.N_SAVE
    np.testing.assert_allclose(result.observed["tip"][1:], by_hand, rtol=0, atol=1e-12 * np.abs(by_hand).max())
    mine, theirs = _best([library, lambda: hand(E)])
    ratio = mine / theirs
    print(f"dyna_jax / by hand: {ratio:.2f} ({10 * k} steps)")
    assert ratio < RATIO


#: The bound of `test_a_step_against_the_loop_by_hand` (time of dyna_jax over that of the loop by hand): 6 with the
#: internal force by the gradient of the energy (task P4), to lower with the cell matrices of task P5 (its target 3).
RATIO = 6.0


# ------------------------------------------------------------------------------------------- the GPU
@pytest.mark.gpu
def test_central_differences_on_the_gpu():
    """A hex8 cantilever of 40 x 4 x 4 cells (3000 free dofs), 2000 steps of central differences: on the GPU equal to
    the CPU to 1e-9 (measured 1e-15), and a batch of 256 moduli under ``jax.vmap`` costs per case and step less than
    half of one case alone. Measured on the V100S in the GPU mode of the tests (XLA's deterministic scatter-adds): one
    case 236 us per step, 256 cases 72 us per case and step (281 and 73 before task P4); without them (a script, before
    P4): 114 us and 13 us (from 16 cases on), against 2.7 ms per step on the CPU (one gradient of the strain energy per
    step, under the load of other tests)."""
    structure = beam(mesh=box(40, 4, 4, 1.0, 0.1, 0.1))
    tip = int(structure.mesh.node_sets["x1"][0])
    step = stable(structure)
    t = np.arange(21) * 100 * step * 0.999

    def end(E):
        run = dj.analysis.transient_analysis(structure, {"steel.E": E}, {"time": t},
                                             settings=settings(scheme="central-difference"),
                                             observe={"tip": lambda r: r.displacement[tip, 2]})
        return run.observed["tip"]

    with jax.default_device(jax.devices("cpu")[0]):
        cpu = jax.jit(end)(STEEL["E"])
    batch = jnp.linspace(0.9, 1.1, 256) * STEEL["E"]
    with jax.default_device(jax.devices("gpu")[0]):
        one, many = jax.jit(end), jax.jit(jax.vmap(end))
        jax.block_until_ready((one(STEEL["E"]), many(batch)))
        start = time.perf_counter()
        gpu = jax.block_until_ready(one(STEEL["E"]))
        single = time.perf_counter() - start
        start = time.perf_counter()
        jax.block_until_ready(many(batch))
        batched = time.perf_counter() - start
    assert next(iter(gpu.devices())).platform == "gpu"
    np.testing.assert_allclose(gpu, cpu, rtol=1e-9, atol=1e-9 * float(jnp.abs(cpu).max()))
    steps = 20 * 100
    print(f"GPU: one case {single / steps * 1e6:.1f} us per step, 256 cases {batched / steps / 256 * 1e6:.2f} us "
          "per case and step")
    assert batched / 256 < single / 2


@pytest.mark.gpu
def test_a_batch_with_a_floor_of_steps_on_the_gpu(fresh):
    """The cantilever of 40 x 4 x 4 cells (3000 free dofs), 256 moduli in [0.8, 1.2] x 210 GPa, 10 instants 25
    stable steps (at E) apart, with ``substeps`` the steps of the stiffest case (task P6): every case the same steps,
    the GPU equal to the CPU for three cases run alone there to 1e-9 of the largest value (measured 4.9e-16), the time
    per case and step printed, not asserted (the GPU mode of the tests: XLA's deterministic scatter-adds; the harness,
    ``bench/batch_ablations.py``, measures the targets). Measured on the V100S in that mode (30/11, k = 28): 66.9 us
    per case and step, 256 cases in 4.80 s; in the same run, the default of `test_central_differences_on_the_gpu`
    (the same beam and batch): 66.7 us."""
    structure = beam(mesh=box(40, 4, 4, 1.0, 0.1, 0.1))
    tip = int(structure.mesh.node_sets["x1"][0])
    t = np.arange(11) * 25 * stable(structure)
    batch = jnp.linspace(0.8, 1.2, 256) * STEEL["E"]
    k = int(dj.analysis.transient_analysis(structure, {"steel.E": batch[-1]}, {"time": t[:2]},
                                           settings=settings(scheme="central-difference")).steps[1])
    floor = settings(scheme="central-difference", substeps=k)

    def end(E):
        run = dj.analysis.transient_analysis(structure, {"steel.E": E}, {"time": t}, settings=floor,
                                             observe={"tip": lambda r: r.displacement[tip, 2]})
        return run.observed["tip"], run.steps

    with jax.default_device(jax.devices("gpu")[0]):
        many = jax.jit(jax.vmap(end))
        jax.block_until_ready(many(batch))
        start = time.perf_counter()
        gpu, steps = jax.block_until_ready(many(batch))
        batched = time.perf_counter() - start
    assert next(iter(gpu.devices())).platform == "gpu"
    np.testing.assert_array_equal(np.asarray(steps)[:, 1:], k)
    with jax.default_device(jax.devices("cpu")[0]):
        one = jax.jit(end)
        cpu = np.stack([np.asarray(one(batch[i])[0]) for i in (0, 127, 255)])
    gap = float(np.abs(np.asarray(gpu)[[0, 127, 255]] - cpu).max() / np.abs(cpu).max())
    print(f"GPU, the floor of {k} steps: 256 cases {batched / (10 * k) / 256 * 1e6:.2f} us per case and step "
          f"({batched:.2f} s), against the CPU {gap:.1e}")
    assert gap < 1e-9
