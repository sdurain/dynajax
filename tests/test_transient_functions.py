"""`analysis.transient_analysis` as the one time command (task TR1, decision
``docs/decisions/2026-12-04-one-transient.md``): a load of the path given as a function of time, the function of an
``observe`` that reads the result of the instant, a second call that compiles nothing again, and the cases that
``integrators.Diffrax(K, M)`` covered before it was removed (the beam under a load of time, the gradients of example
04 in a field of E, the cases of example 05 under ``jax.vmap``).

The references are independent of the analysis: the exponential of the state space of the dense matrices
(``scipy.linalg.expm``, a sine load carried by two states of its own), the path sampled finely at the instants of the
steps, central finite differences for ``jax.grad`` and the loop for ``jax.vmap``.
"""
import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from test_transient_analysis import MESH, RAYLEIGH, TIP, beam

#: The circular frequency of the sine loads (a period of 3.3e-4 s, near the first mode of the beam, 2.6e-3 s).
OMEGA = 2 * np.pi * 3e3


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


@pytest.fixture(scope="module")
def damped():
    return beam(damping=True)


def sine(t):
    """The tip force of the tests, N: a function of time, defined once (static: a second call compiles nothing)."""
    return -1000.0 * jnp.sin(OMEGA * t)


#: The tip of the beam, observed.
OBSERVE = {"tip": lambda r: r.displacement[TIP, 2]}


def test_a_load_of_time_against_the_state_space(damped):
    """The damped beam from rest under the tip force -1000 sin(OMEGA t) N, a function of time, over 1e-3 s (21
    instants), by Tsit5 at rtol 1e-10 with the consistent mass: its free dofs against the exponential of the state
    space (y = (u, v, sin, cos), ``scipy.linalg.expm``), relative to the largest displacement: 1e-7 (measured 1.1e-10;
    before task TR1, ``integrators.Diffrax(K, M)`` at the same tolerance, 3.5e-9 from the new run on the same case);
    ``result.path`` holds the values of the function at the instants (bit for bit)."""
    t = jnp.linspace(0.0, 1e-3, 21)
    settings = dj.analysis.transient_settings(scheme="Tsit5", rtol=1e-10, atol=1e-14, mass="consistent")
    run = dj.analysis.transient_analysis(damped, None, {"time": t, "tip.z": sine}, settings=settings)
    got = np.asarray(jax.vmap(damped.dofmap.restrict)(run.displacement))
    np.testing.assert_array_equal(run.path["tip.z"], jax.vmap(sine)(t))
    K, M = np.asarray(damped.stiffness().todense()), np.asarray(damped.mass().todense())
    C = RAYLEIGH["mass"] * M + RAYLEIGH["stiffness"] * K
    n = K.shape[0]
    A = np.zeros((2 * n + 2, 2 * n + 2))
    A[:n, n:2 * n] = np.eye(n)
    A[n:2 * n, :n] = -np.linalg.solve(M, K)
    A[n:2 * n, n:2 * n] = -np.linalg.solve(M, C)
    A[n:2 * n, 2 * n] = np.linalg.solve(M, np.asarray(damped.load()))     # the load of tip.z = -1000 N, times sin
    A[2 * n, 2 * n + 1], A[2 * n + 1, 2 * n] = OMEGA, -OMEGA           # (sin, cos)' = OMEGA (cos, -sin)
    y0 = np.zeros(2 * n + 2)
    y0[-1] = 1.0
    expected = np.stack([(scipy.linalg.expm(float(s) * A) @ y0)[:n] for s in t])
    gap = np.abs(got - expected).max() / np.abs(expected).max()
    print("function of time against expm:", gap)
    assert gap < 1e-7


def test_a_function_equals_its_samples_at_the_steps(damped):
    """Generalized-alpha (rho_inf 0.5) over 2e-3 s: 41 instants of 100 substeps under the function equal 4001 instants
    of one step under its samples (the function evaluated at the step times: the same steps), the tip relative to its
    largest value: 1e-12 (measured 4.1e-15)."""
    t = jnp.linspace(0.0, 2e-3, 41)
    fine = jnp.linspace(0.0, 2e-3, 4001)
    coarse = dj.analysis.transient_analysis(damped, None, {"time": t, "tip.z": sine}, observe=OBSERVE,
                                            settings=dj.analysis.transient_settings(substeps=100))
    sampled = dj.analysis.transient_analysis(damped, None, {"time": fine, "tip.z": sine(fine)}, observe=OBSERVE)
    tip = np.asarray(sampled.observed["tip"])[::100]
    gap = np.abs(np.asarray(coarse.observed["tip"]) - tip).max() / np.abs(tip).max()
    print("function against its samples:", gap)
    assert gap < 1e-12


#: The amplitude that `read_amplitude` reads, a global changed between two calls.
AMPLITUDE = -1000.0
#: The same, an array.
ARRAY = jnp.asarray(-1000.0)


def read_amplitude(t):
    """A tip force that reads the global `AMPLITUDE` (a Python number: a literal of its program)."""
    return AMPLITUDE * jnp.sin(OMEGA * t)


def read_array(t):
    """A tip force that reads the global `ARRAY` (an array: a constant of its program)."""
    return ARRAY * jnp.sin(OMEGA * t)


def test_a_second_call_compiles_nothing_again(damped, caplog):
    """A second call with the same function of time and the same ``OBSERVE`` (defined once) runs the compiled program
    again: under ``jax.log_compiles`` no message "Compiling" (measured: none); a new lambda (a new function) compiles
    again, as a new ``observe`` (measured: 2 programs each). No ``jax.jit`` is needed around the call. A global that
    the function reads, a number or an array, changed between two calls, is seen: the motion and ``result.path``
    scale by 5 (1e-12 of their largest value, measured 5.2e-15 and 1.8e-16), its program compiles again (measured:
    1 program), and a third call with it unchanged compiles nothing."""
    global AMPLITUDE, ARRAY
    t = jnp.linspace(0.0, 1e-3, 11)

    def run(load=sine, observe=OBSERVE):
        return jax.block_until_ready(dj.analysis.transient_analysis(damped, None, {"time": t, "tip.z": load},
                                                                    observe=observe).observed["tip"])

    def compiled(call):
        caplog.clear()
        with jax.log_compiles(True), caplog.at_level(logging.WARNING, logger="jax"):
            call()
        return [r.getMessage() for r in caplog.records if "Compiling" in r.getMessage()]

    first = run()
    assert compiled(run) == []
    assert compiled(lambda: run(load=lambda s: -1000.0 * jnp.sin(OMEGA * s)))
    assert compiled(lambda: run(observe={"tip": lambda r: r.displacement[TIP, 2]}))
    np.testing.assert_array_equal(run(), first)

    def scaled(load, change):
        before = dj.analysis.transient_analysis(damped, None, {"time": t, "tip.z": load}, observe=OBSERVE)
        assert compiled(lambda: run(load=load)) == []
        change(-5000.0)
        assert compiled(lambda: run(load=load))
        after = dj.analysis.transient_analysis(damped, None, {"time": t, "tip.z": load}, observe=OBSERVE)
        assert compiled(lambda: run(load=load)) == []
        for new, old in ((after.observed["tip"], before.observed["tip"]), (after.path["tip.z"], before.path["tip.z"])):
            np.testing.assert_allclose(new, 5.0 * np.asarray(old), rtol=0, atol=1e-12 * float(jnp.abs(new).max()))

    try:
        scaled(read_amplitude, lambda value: globals().update(AMPLITUDE=value))
        scaled(read_array, lambda value: globals().update(ARRAY=jnp.asarray(value)))
    finally:
        AMPLITUDE, ARRAY = -1000.0, jnp.asarray(-1000.0)


def test_gradient_and_vmap_through_an_amplitude_closed_in_the_function(damped):
    """The amplitude of the tip force closed in the function of time (a traced value: hoisted out of it), the
    derivatives "both" (``jax.jvp`` needs the forward mode): ``jax.grad``
    of a quadratic loss of the tip against central finite differences (step 1e-3 N: 1e-7, measured 1.1e-10), ``jax.jvp``
    equal to the gradient (1e-10, measured 0); ``jax.vmap`` over two amplitudes equal to the motion of one scaled
    (linear: 1e-12, measured 0)."""
    t = jnp.linspace(0.0, 2e-3, 41)

    def tip(amplitude):
        load = lambda s: amplitude * jnp.sin(OMEGA * s)
        return dj.analysis.transient_analysis(damped, None, {"time": t, "tip.z": load}, observe=OBSERVE,
                                              settings=dj.analysis.transient_settings(derivatives="both")
                                              ).observed["tip"]

    def loss(amplitude):
        return jnp.sum((1e6 * tip(amplitude)) ** 2)

    gradient = float(jax.grad(loss)(-1000.0))
    differences = float((loss(-1000.0 + 1e-3) - loss(-1000.0 - 1e-3)) / 2e-3)
    _, tangent = jax.jvp(loss, (-1000.0,), (1.0,))
    print("gradient against differences:", abs(gradient / differences - 1.0), "jvp:", abs(tangent / gradient - 1))
    assert abs(gradient / differences - 1.0) < 1e-7 and abs(float(tangent) / gradient - 1.0) < 1e-10
    both = jax.vmap(tip)(jnp.array([-500.0, -1000.0]))
    np.testing.assert_allclose(both[1], 2.0 * both[0], rtol=0, atol=1e-12 * float(jnp.abs(both[1]).max()))


def test_a_function_of_a_value_that_is_not_a_load_is_refused(damped):
    """Only the values of the loads (forces, pressures, gravities) and of the imposed motions (the displacements, the
    second members of the linear relations: task TR4, ``test_imposed_motion_function.py``) take a function of time;
    another (here the modulus of the material "steel") is refused, with those values and what to do; a key that is no
    named value (a typo), given a function, is refused as it would be given samples, with its close names."""
    t = jnp.linspace(0.0, 1e-3, 3)
    with raises(ValueError, "transient_analysis: 'tipp.z' is no named value of this structure; close names: 'tip.z'"):
        dj.analysis.transient_analysis(damped, None, {"time": t, "tipp.z": sine})
    with raises(ValueError, "transient_analysis: the values of the path ['steel.E'] are given as functions of time: "
                "only the values of the loads (the forces, the pressures, the gravities) and of the imposed motions "
                "(the displacements, the second members of the linear relations) may be: ['clamp.x', 'clamp.y', "
                "'clamp.z', 'g.z', 'tip.z']; give the others per instant, [n_t, ...]"):
        dj.analysis.transient_analysis(damped, None, {"time": t, "steel.E": lambda s: 210e9 + 0.0 * s})


# ------------------------------------------------------------------------------- the cases of examples 04 and 05
def rms_of_the_tip(structure, scales, settings):
    """The root mean square of the tip deflection under the sine force over 2e-3 s (41 instants), E = 210 GPa times
    ``scales`` (one per cell)."""
    t = jnp.linspace(0.0, 2e-3, 41)
    run = dj.analysis.transient_analysis(structure, {"steel.E": 210e9 * scales}, {"time": t, "tip.z": sine},
                                         settings=settings, observe=OBSERVE)
    return jnp.sqrt(jnp.mean(run.observed["tip"] ** 2))


def test_the_gradient_of_example_04_in_a_field_of_E(damped):
    """Example 04 on the beam: the gradient of the root mean square of the tip deflection in a field of E (one value
    per cell; generalized-alpha rho_inf 0.5, 2 substeps, the derivatives "both") against central finite differences
    along a direction (step 1e-4 of the scales: 1e-6, measured 1.1e-7), and ``jax.jvp`` along it equal to the
    gradient's product (1e-10, measured 2.2e-16). Before task TR1 the example took 8 modes and
    ``integrators.Diffrax(K, M)``: the full model by generalized-alpha gives its value to 1.2e-5 and its gradient to
    3.5e-4 (the modal truncation; measured on the cantilever of the example)."""
    settings = dj.analysis.transient_settings(substeps=2, derivatives="both")
    scales = jnp.linspace(0.9, 1.1, damped.n_cells)
    direction = jnp.cos(jnp.arange(damped.n_cells))
    objective = lambda s: rms_of_the_tip(damped, s, settings)
    gradient = jax.grad(objective)(scales)
    along = float(gradient @ direction)
    differences = float((objective(scales + 1e-4 * direction) - objective(scales - 1e-4 * direction)) / 2e-4)
    _, tangent = jax.jvp(objective, (scales,), (direction,))
    print("example 04 gradient:", abs(along / differences - 1.0), "jvp:", abs(float(tangent) / along - 1.0))
    assert abs(along / differences - 1.0) < 1e-6 and abs(float(tangent) / along - 1.0) < 1e-10


def test_the_cases_of_example_05_under_vmap(damped):
    """Example 05 on the beam: ``jax.vmap`` of the analysis over three fields of E equal to the loop of the three
    (1e-12 of the largest, measured 2.7e-15); before task TR1 the example took 4 modes and
    ``integrators.Diffrax(K, M)``, 3.1e-3 to 4.0e-3 from the full model (the modal truncation; measured on the
    cantilever of the example)."""
    settings = dj.analysis.transient_settings(substeps=2)
    fields = jnp.stack([jnp.full(damped.n_cells, 0.9), jnp.linspace(0.9, 1.1, damped.n_cells),
                        jnp.full(damped.n_cells, 1.1)])
    t = jnp.linspace(0.0, 2e-3, 41)

    def tip(scales):
        return dj.analysis.transient_analysis(damped, {"steel.E": 210e9 * scales}, {"time": t, "tip.z": sine},
                                              settings=settings, observe=OBSERVE).observed["tip"]

    batch = jax.vmap(tip)(fields)
    loop = jnp.stack([tip(f) for f in fields])
    gap = float(jnp.abs(batch - loop).max() / jnp.abs(loop).max())
    print("example 05 vmap against the loop:", gap)
    assert gap < 1e-12


def test_select_reads_a_static_result_and_an_instant(damped):
    """``dj.doe.Select`` reads the attributes of a result: on a static result the deflection of the tip nodes
    (bit for bit the field), and inside ``observe`` of a transient that of each instant (bit for bit the field of the
    run without ``observe``)."""
    select = dj.doe.Select("displacement", nodes="x1", components="z", structure=damped)
    static = dj.analysis.static_analysis(damped)
    t = jnp.linspace(0.0, 1e-3, 6)
    seen = dj.analysis.transient_analysis(damped, None, {"time": t}, observe={"tip": select})
    full = dj.analysis.transient_analysis(damped, None, {"time": t})
    np.testing.assert_array_equal(select(static), static.displacement[MESH.node_sets["x1"], 2])
    np.testing.assert_array_equal(seen.observed["tip"], full.displacement[:, MESH.node_sets["x1"], 2])
