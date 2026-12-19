"""``dj.log(every=, show=)``: the lines of the steps of the analyses while they run (task MD4, decision
2026-12-15-solver-monitoring).

Each line's values (``record.monitored``, full precision) are compared with the result of the same run (its
iterations, its ``ContactState``, its energies, its path) and with the residual recomputed from that result by the
public API (the internal forces by ``jax.grad`` of ``strain_energy``, the mass); the counts of lines with ceil(n / N).
Off, nothing of the lines is traced, and the results are bit for bit those of a run without them.
"""
import io
import logging
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from dyna_jax import _messages
from dyna_jax.analysis import _monitor
from helpers import clamped_beam, pressed_block, reduction

A = dj.analysis
ALL = ["iterations", "residual", "contact", "energy"]
STATUSES = (dj.model.OPEN, dj.model.STUCK, dj.model.SLIDING)


@pytest.fixture(autouse=True)
def switched_off():
    """Every test starts and ends without the command."""
    dj.log("off")
    yield
    dj.log("off")


@pytest.fixture
def lines():
    """The records of the lines (the logger ``dyna_jax.analysis.steps``), in their order."""
    kept = []

    class Kept(logging.Handler):
        def emit(self, record):
            kept.append(record)

    handler, logger = Kept(), logging.getLogger("dyna_jax.analysis.steps")
    logger.addHandler(handler)
    yield kept
    logger.removeHandler(handler)


@pytest.fixture(scope="module")
def block():
    """The block pressed on a rigid line with friction 0.3, of density 1000 (`helpers.pressed_block`)."""
    return pressed_block(friction=0.3, rho=1000.0)[1]


@pytest.fixture(scope="module")
def beam():
    """The clamped beam with its tip force (`helpers.clamped_beam`): no contact, the clamp at rest."""
    return clamped_beam()[1]


def leaves(result):
    return [np.asarray(x) for x in jax.tree.leaves(result)]


def contact_at(contact, k):
    """The `model.ContactState` of the instant (or increment) ``k``."""
    return jax.tree.map(lambda a: a[k], contact)


def contact_checked(record, contact):
    """The columns of the contact of a line are those of ``contact``: the largest penetration max(0, -gap) (relative
    1e-12) and the counts of the statuses (exact)."""
    m = record.monitored
    np.testing.assert_allclose(m["penetration"], np.max(np.maximum(-np.asarray(contact.gap), 0.0)), rtol=1e-12)
    status = np.asarray(contact.status)
    assert (m["open"], m["stuck"], m["sliding"]) == tuple(int(np.sum(status == s)) for s in STATUSES)


@pytest.mark.parametrize("kwargs, words", [
    ({"show": ["residual"]}, "give every=N too"),
    ({"every": 0}, "every must be an integer >= 1"),
    ({"every": True}, "every must be an integer >= 1"),
    ({"every": 2.0}, "every must be an integer >= 1"),
    ({"every": 10, "show": ["residual", "speed"]}, r"show=\['speed'\] unknown"),
    ({"every": 10, "show": []}, "one or several of"),
])
def test_the_settings_that_are_refused(kwargs, words):
    """A show without every, an every that is not an integer >= 1 (a bool, a float), a show unknown or empty: refused,
    the state of before kept; without every, "normal" writes the journal (`_messages.JOURNAL`, task MD7) and "quiet"
    nothing (no tolerance: texts)."""
    with pytest.raises(ValueError, match=words):
        dj.log("normal", stream=io.StringIO(), **kwargs)
    with pytest.raises(ValueError, match="give 'normal' or 'detailed'"):
        dj.log("quiet", every=10)
    assert _monitor.current() is None
    dj.log("normal", stream=io.StringIO(), every=np.int64(5), show="energy")
    assert _monitor.current() == (5, ("energy",), False) and type(_monitor.current().every) is int
    dj.log("normal", stream=io.StringIO(), every=5, show=["energy", "iterations"])
    assert _monitor.current().show == ("iterations", "energy")                 # in the order of SHOWN
    dj.log("normal", stream=io.StringIO())
    assert _monitor.current() is _messages.JOURNAL and _monitor.journal(_monitor.current())
    dj.log("quiet", stream=io.StringIO())
    assert _monitor.current() is None


def test_a_static_path_writes_the_values_of_its_result(block, lines):
    """Increments 1, 4 and 7 of a path of 7 at every=3: the Newton steps those of the result, the contact its
    `ContactState` (relative 1e-12), the strain energy `strain_energy` of its displacement (relative 1e-12, measured
    equal), the energy of the springs that of its contact; the residual the largest free entry of grad W(u) minus the
    contact forces (no force declared), recomputed from the result: within 1e-12 of the largest internal force
    (measured 3e-17 for 0.04), and below the tolerance of the Newton (1e-10 of it). The text: aligned columns."""
    out = io.StringIO()
    dj.log("normal", stream=out, every=3, show=ALL)
    path = jnp.linspace(1.0 / 7.0, 1.0, 7)
    result = A.static_analysis(block, None, {"press.y": -1e-3 * path})
    assert [r.monitored["step"] for r in lines] == [1, 4, 7]
    for record in lines:
        k, m = record.monitored["step"] - 1, record.monitored
        assert record.levelno == logging.INFO and m["case"] is None and m["newton"] == int(result.iterations[k])
        contact = contact_at(result.contact, k)
        contact_checked(record, contact)
        u = result.displacement[k]
        np.testing.assert_allclose(m["strain"], float(block.strain_energy(u)), rtol=1e-12)
        np.testing.assert_allclose(m["springs"], float(contact.energy), rtol=1e-12)
        internal = jax.grad(block.strain_energy)(u)
        scale = float(jnp.max(jnp.abs(internal)))
        residual = float(jnp.max(jnp.abs(block.dofmap.restrict(internal - contact.force))))
        assert abs(m["residual"] - residual) <= 1e-12 * scale and m["residual"] <= 1e-10 * scale, (m, residual)
    texts = [line for line in out.getvalue().splitlines() if "increment " in line]
    assert len(texts) == 3 and texts[0].startswith(" " * 12 + "increment 1/7")     # under the line "Static"
    for label in ("Newton", "residual", "penetration", "open", "stuck", "sliding", "strain", "springs"):
        assert len({text.index(label) for text in texts}) == 1, label                  # aligned


@pytest.mark.parametrize("case", ["augmented", "lagrange"])
def test_the_other_statics_write_their_lines(lines, case):
    """The contacts of methods "augmented" (and the updates of its multipliers) and "lagrange": one line per increment
    at every=1, the Newton steps those of the result, the strain energy that of the result (relative 1e-12), the
    residual below the tolerance of the Newton (1e-10 of the largest internal force, measured 1e-16 to 1e-13
    relative)."""
    structure = pressed_block(friction=0.3, method=case)[1]
    path = {"press.y": -1e-3 * jnp.linspace(0.5, 1.0, 2)}
    dj.log("normal", stream=io.StringIO(), every=1, show=ALL)
    result = A.static_analysis(structure, None, path)
    n = len(next(iter(path.values())))
    assert [r.monitored["step"] for r in lines] == list(range(1, n + 1))
    for record in lines:
        k, m = record.monitored["step"] - 1, record.monitored
        assert m["newton"] == int(result.iterations[k]) and ("updates" in m) == (case == "augmented")
        u = result.displacement[k]
        np.testing.assert_allclose(m["strain"], float(structure.strain_energy(u)), rtol=1e-12)
        scale = float(jnp.max(jnp.abs(jax.grad(structure.strain_energy)(u))))
        assert m["residual"] <= 1e-10 * scale, (m, scale)


@pytest.mark.parametrize("every", [1, 3, 10, 11])
def test_the_count_of_the_lines_of_a_static_path(beam, lines, every):
    """A path of 10 increments: ceil(10 / every) lines, the first and every every-th after it (exact counts)."""
    dj.log("normal", stream=io.StringIO(), every=every)
    A.static_analysis(beam, None, {"tip.z": -1000.0 * jnp.linspace(0.1, 1.0, 10)})
    steps = [r.monitored["step"] for r in lines]
    assert steps == list(range(1, 11, every)) and len(steps) == math.ceil(10 / every)
    assert set(lines[0].monitored) == {"step", "case", "newton", "residual"}     # no contact: no column of it


def test_a_transient_writes_the_values_of_its_result(block, lines):
    """Steps 1, 5 and 9 of 10 of generalized-alpha with contact at every=4: t the instant of the result, the Newton
    steps its iterations, the contact its `ContactState` of the instant (relative 1e-12), the kinetic, strain, contact
    and numerical energies those of ``result.energy`` (relative 1e-12, the numerical one, a balance, within 1e-12 of
    the kinetic energy; measured equal)."""
    dj.log("normal", stream=io.StringIO(), every=4, show=ALL)
    t = jnp.linspace(0.0, 1e-3, 11)
    result = A.transient_analysis(block, None, {"time": t, "press.y": -4e-3 * t / 1e-3})
    assert [r.monitored["step"] for r in lines] == [1, 5, 9]
    for record in lines:
        k, m = record.monitored["step"], record.monitored
        assert m["t"] == float(result.time[k]) and m["newton"] == int(result.iterations[k])
        contact_checked(record, contact_at(result.contact, k))
        for name, key in (("kinetic", "kinetic"), ("strain", "strain"), ("springs", "contact")):
            np.testing.assert_allclose(m[name], float(result.energy[key][k]), rtol=1e-12, err_msg=name)
        assert abs(m["numerical"] - float(result.energy["numerical"][k])) <= 1e-12 * float(result.energy["kinetic"][k])


def test_the_residual_of_a_step_of_generalized_alpha_is_that_of_its_equation(beam, lines):
    """The residual of a step of generalized-alpha (rho_inf 0.8) on the beam under its tip force: the largest free
    entry of (1 - alpha_m) M a_n+1 + alpha_m M a_n + (1 - alpha_f) F_n+1 + alpha_f F_n, recomputed from the states of
    the result (M of `mass`, the clamp at rest, alpha of Chung and Hulbert): within 1e-12 of the largest inertia
    (measured 1e-15 relative), and counts ceil(10 / 4) lines (exact)."""
    dj.log("normal", stream=io.StringIO(), every=4, show=["residual"])
    rho = 0.8
    t = jnp.linspace(0.0, 1e-3, 11)
    result = A.transient_analysis(beam, None, {"time": t}, settings=A.transient_settings(rho_inf=rho))
    alpha_m, alpha_f = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
    M, free = beam.mass(), beam.dofmap.restrict
    assert [r.monitored["step"] for r in lines] == [1, 5, 9]
    for record in lines:
        k = record.monitored["step"]
        a1, a0 = (M @ free(result.state.acceleration[j]) for j in (k, k - 1))
        F1, F0 = (free(result.state.forces[j]) for j in (k, k - 1))
        r = (1.0 - alpha_m) * a1 + alpha_m * a0 + (1.0 - alpha_f) * F1 + alpha_f * F0
        scale = float(jnp.max(jnp.abs(a1)))
        assert abs(record.monitored["residual"] - float(jnp.max(jnp.abs(r)))) <= 1e-12 * scale, record.monitored


def test_central_differences_write_no_newton_and_keep_their_warning(block, lines):
    """Central differences (lumped mass) solve nothing: no column of Newton nor of residual; the kinetic energy that
    of the result (relative 1e-12); the WARNING of their contacts without damping still written (texts)."""
    out = io.StringIO()
    dj.log("normal", stream=out, every=4, show=ALL)
    t = jnp.linspace(0.0, 1e-3, 11)
    result = A.transient_analysis(block, None, {"time": t, "press.y": -4e-3 * t / 1e-3},
                                  settings=A.transient_settings(scheme="central-difference", mass="lumped"))
    assert [r.monitored["step"] for r in lines] == [1, 5, 9]
    for record in lines:
        k, m = record.monitored["step"], record.monitored
        assert "newton" not in m and "residual" not in m
        np.testing.assert_allclose(m["kinetic"], float(result.energy["kinetic"][k]), rtol=1e-12)
        contact_checked(record, contact_at(result.contact, k))
    assert "central differences with the contacts ['touch'] and no damping" in out.getvalue()


def test_a_reduced_model_writes_its_increments_and_its_steps(block, lines):
    """The reduced block (6 modes and the static modes): increments 1 and 3 of 4 at every=2, its contact the
    `ContactState` of the result (relative 1e-12); then steps 1 and 6 of 6 of a transient at every=5, its kinetic
    energy that of the result (relative 1e-12)."""
    reduced = reduction(block, 6)
    dj.log("normal", stream=io.StringIO(), every=2, show=ALL)
    result = A.static_analysis(reduced, None, {"press.y": -1e-3 * jnp.linspace(0.25, 1.0, 4)})
    assert [r.monitored["step"] for r in lines] == [1, 3]
    for record in lines:
        contact_checked(record, contact_at(result.contact, record.monitored["step"] - 1))
    lines.clear()
    dj.log("normal", stream=io.StringIO(), every=5, show=ALL)
    t = jnp.linspace(0.0, 6e-4, 7)
    result = A.transient_analysis(reduced, None, {"time": t, "press.y": -4e-3 * t / 1e-3})
    assert [r.monitored["step"] for r in lines] == [1, 6]
    for record in lines:
        kinetic = float(result.energy["kinetic"][record.monitored["step"]])
        np.testing.assert_allclose(record.monitored["kinetic"], kinetic, rtol=1e-12)


def test_under_vmap_one_callback_per_line_for_every_case(block, lines, monkeypatch):
    """Three cases of a transient under ``jax.vmap`` at every=5 (6 steps): two callbacks to the host, each of the
    three cases at once (no callback per case, the trap ``rappel-debug-vmap``), six lines ``case i of 3`` whose
    kinetic energies are those of each case (relative 1e-12)."""
    calls = []
    inner = _monitor._write

    def counted(*args):
        calls.append(np.shape(args[-1]))
        return inner(*args)

    monkeypatch.setattr(_monitor, "_write", counted)
    out = io.StringIO()
    dj.log("normal", stream=out, every=5, show=["contact", "energy"])
    t = jnp.linspace(0.0, 6e-4, 7)
    E = jnp.array([1e6, 2e6, 4e6])
    timed = {"time": t, "press.y": -4e-3 * t / 1e-3}
    result = jax.vmap(lambda e: A.transient_analysis(block, {"polymer.E": e}, timed))(E)
    assert len(calls) == 2 and all(shape[0] == 3 for shape in calls), calls
    written = sorted((r.monitored["step"], r.monitored["case"]) for r in lines)
    assert written == [(s, c) for s in (1, 6) for c in range(3)]
    for record in lines:
        k, case = record.monitored["step"], record.monitored["case"]
        np.testing.assert_allclose(record.monitored["kinetic"], float(result.energy["kinetic"][case, k]), rtol=1e-12)
    assert "case 3 of 3" in out.getvalue()


@pytest.mark.parametrize("analysis", ["static", "transient"])
def test_under_grad_the_lines_of_the_forward_pass_alone(block, beam, lines, analysis):
    """A gradient through a static path of the block (7 increments, every=3) and through a transient of the beam (10
    steps, every=4): the lines of the forward pass alone (3 each, none again in the reverse one nor in the steps that
    the adjoint of Diffrax makes again), and the gradients bit for bit those without lines."""
    if analysis == "static":
        path = {"press.y": -1e-3 * jnp.linspace(1.0 / 7.0, 1.0, 7)}
        every, steps = 3, [1, 4, 7]

        def function(e):
            return A.static_analysis(block, {"polymer.E": 1e6 * e}, path).reactions.sum()
    else:
        timed = {"time": jnp.linspace(0.0, 1e-3, 11)}
        every, steps = 4, [1, 5, 9]

        def function(e):
            return A.transient_analysis(beam, {"steel.E": 2.1e11 * e}, timed).displacement[-1].sum()

    before = jax.grad(function)(1.0)
    dj.log("normal", stream=io.StringIO(), every=every)
    gradient = jax.grad(function)(1.0)
    assert [r.monitored["step"] for r in lines] == steps, [r.getMessage() for r in lines]
    assert np.array_equal(gradient, before) and float(before) != 0.0


def test_a_failed_increment_is_written_with_its_residual(block, lines):
    """A static Newton of one step at most (max_steps=1): the increment that fails is written at WARNING, "(failed)",
    with its Newton steps and its residual (above the tolerance), before the error is raised (texts and counts)."""
    dj.log("normal", stream=io.StringIO(), every=100)
    with pytest.raises(Exception, match="max_steps=1"):
        A.static_analysis(block, None, {"press.y": -1e-3 * jnp.linspace(1.0 / 7.0, 1.0, 7)}, max_steps=1)
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING, lines
    m = lines[0].monitored
    assert m["failed"] and m["step"] == 1 and lines[0].getMessage().endswith("(failed)") and m["residual"] > 1e-6


@pytest.mark.parametrize("throw", [False, True])
def test_a_failed_step_is_written_with_its_last_residuals(block, lines, throw):
    """A step of generalized-alpha whose Newton cannot reach its tolerance (tol=1e-30, max_steps=3), from the block
    pressed: one line at WARNING, "the step to t", "(failed)", with the Newton steps and the residual of its last
    iterate (finite, 1e-9 measured) and its contact (closed pairs), no line of its NaN state; with throw=False the
    result says it failed, with throw=True the error comes after the line (counts and texts)."""
    start = A.static_analysis(block, None)
    dj.log("normal", stream=io.StringIO(), every=100)
    t = jnp.linspace(0.0, 1e-3, 11)
    settings = A.transient_settings(throw=throw, tol=1e-30, max_steps=3)
    def run():
        return A.transient_analysis(block, None, {"time": t, "press.y": -1e-3 - 4e-3 * t / 1e-3}, start,
                                    settings=settings)

    if throw:
        with pytest.raises(Exception, match="max_steps"):
            run()
    else:
        assert not bool(run().ok)
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING, [r.getMessage() for r in lines]
    m, text = lines[0].monitored, lines[0].getMessage()
    assert m["failed"] and m["step"] is None and "the step to t" in text and text.endswith("(failed)")
    assert m["newton"] >= 3 and 0.0 < m["residual"] < 1.0 and m["open"] == 0


def test_a_failed_case_of_a_batch_and_a_failed_step_under_grad_are_written_once(block, beam, lines):
    """Two cases under ``jax.vmap``, throw=False, tol=1e-30: the case pressed (amplitude 4e-3) fails at its first
    step, the case at rest (amplitude 0, its residual exactly 0) goes on for its 10 steps, and the batch makes the
    step of the stopped case again at each of them: one line "(failed)", of case 1 of 2 (the review of MD4); the
    beam (no contact: the scheme writes its failure) under ``jax.vmap``, its tip force infinite from t = 5e-4 in the
    second case, in generalized-alpha and in central differences: one line "(failed)" of case 2 of 2 each, though the
    stopped case makes its next step again (the second review of MD4: "step 5", then "step 6", before); then
    ``jax.grad`` of a run whose first step fails: one line too, though the adjoint of Diffrax makes that step again
    (exact counts); its derivative NaN or zero (its solve raised on the NaN state of the failure before task T09.7,
    as without lines)."""
    dj.log("normal", stream=io.StringIO(), every=100)
    t = jnp.linspace(0.0, 1e-3, 11)
    settings = A.transient_settings(throw=False, tol=1e-30, max_steps=3)

    def run(amplitude):
        return A.transient_analysis(block, None, {"time": t, "press.y": -amplitude * t / 1e-3}, settings=settings)

    result = jax.vmap(run)(jnp.array([4e-3, 0.0]))
    assert [bool(ok) for ok in result.ok] == [False, True]
    failed = [r for r in lines if r.levelno == logging.WARNING]
    assert len(failed) == 1 and failed[0].monitored["case"] == 0, [r.getMessage() for r in lines]
    assert "case 1 of 2" in failed[0].getMessage()
    for scheme in ({}, {"scheme": "central-difference", "mass": "lumped"}):
        lines.clear()

        def blown(blow, scheme=scheme):
            force = jnp.where((jnp.arange(11) >= 5) & blow, jnp.inf, -1000.0)
            return A.transient_analysis(beam, None, {"time": t, "tip.z": force},
                                        settings=A.transient_settings(throw=False, **scheme))

        assert [bool(ok) for ok in jax.vmap(blown)(jnp.array([False, True])).ok] == [True, False]
        failed = [r for r in lines if r.levelno == logging.WARNING]
        assert len(failed) == 1 and failed[0].monitored["case"] == 1, [r.getMessage() for r in lines]
        assert "case 2 of 2" in failed[0].getMessage(), scheme
    lines.clear()
    derivative = float(jax.grad(lambda a: jnp.nansum(run(a).displacement[-1]))(4e-3))
    assert np.isnan(derivative) or derivative == 0.0, derivative
    assert [r.levelno for r in lines] == [logging.WARNING], [r.getMessage() for r in lines]


def test_a_static_of_one_increment_read_by_its_iterations_alone_keeps_its_line(block, beam, lines):
    """Under ``jax.jit``, a static of one increment whose result is read by its ``iterations`` alone (the block with
    contact, the beam, the block reduced with its contact and the beam reduced, linear): one line each, the token of
    the line folded into the iterations as into the displacements (the second review of MD4: no line before, XLA
    dropped the callback whose token served nothing read) (exact counts)."""
    dj.log("normal", stream=io.StringIO(), every=1)
    cases = [(block, "press.y", -1e-3), (beam, "tip.z", -1e3), (reduction(block, 6), "press.y", -1e-3),
             (reduction(beam, 4), "tip.z", -1e3)]
    for model, name, value in cases:
        lines.clear()
        iterations = jax.jit(lambda e, model=model, name=name: A.static_analysis(model, {name: e}).iterations)(value)
        assert int(iterations) >= 1 and len(lines) == 1, (name, [r.getMessage() for r in lines])


def test_a_matrix_model_says_that_its_static_writes_no_line(lines):
    """The static of a `MatrixModel` is one direct solve per load: no line, and with every= a WARNING says so; with
    the journal (no every=) nothing, its note at DEBUG (texts; the independent review of MD7: main wrote nothing)."""
    out = io.StringIO()
    dj.log("normal", stream=out, every=1)
    model = dj.model.MatrixModel(2.0 * jnp.eye(3), jnp.eye(3), loads={"f": jnp.ones(3)})
    A.static_analysis(model, {"f.scale": 1.0})
    assert lines == [] and "writes no line for a MatrixModel" in out.getvalue()
    out = io.StringIO()
    dj.log("normal", stream=out)                # the journal, never asked for by every=: no row and no WARNING
    A.static_analysis(model, {"f.scale": 1.0})
    assert lines == [] and "Warning" not in out.getvalue() and "MatrixModel" not in out.getvalue(), out.getvalue()
    detailed = io.StringIO()
    dj.log("detailed", stream=detailed)
    A.static_analysis(model, {"f.scale": 1.0})
    assert "no row of the journal for a MatrixModel" in " ".join(detailed.getvalue().split())


def test_off_nothing_of_the_lines_is_traced(block, lines, monkeypatch):
    """Without the steps at INFO (dj.log("quiet") and off; task MD7: "normal" writes the journal): `_monitor.told` and
    `_monitor.opened` are never called while a static path, a transient and a reduced static are traced (the caches
    cleared); with every, and with the journal of "normal", the lowered program changes, and once off again it is the
    text of before (texts: the proof against main is the StableHLO of the decision)."""
    def refused(*args, **kwargs):
        raise AssertionError("a line traced while off")

    jax.clear_caches()
    monkeypatch.setattr(_monitor, "told", refused)
    monkeypatch.setattr(_monitor, "opened", refused)
    path = {"press.y": -1e-3 * jnp.linspace(0.5, 1.0, 2)}
    t = jnp.linspace(0.0, 2e-4, 3)
    for level in ("quiet", "off"):
        dj.log(level, stream=io.StringIO())
        A.static_analysis(block, None, path)
        A.transient_analysis(block, None, {"time": t, "press.y": -4e-3 * t / 1e-3})
    A.static_analysis(reduction(block, 2), None, path)
    monkeypatch.undo()
    assert lines == []

    def lowered():
        return jax.jit(lambda e: A.static_analysis(block, {"polymer.E": e}, path).displacement).lower(1e6).as_text()

    before = lowered()
    dj.log("normal", stream=io.StringIO(), every=2)
    on = lowered()
    dj.log("normal", stream=io.StringIO())
    journal = lowered()
    dj.log("off")
    assert on.count("callback") > before.count("callback") and lowered() == before      # more callbacks: the lines
    assert journal.count("callback") > before.count("callback")


def test_the_results_are_bit_for_bit_those_without_lines(block, lines):
    """A static path and a transient with contact, off, with the journal ("normal", task MD7) and with a line at every
    step (every=1): every array of the results equal bit for bit."""
    path = {"press.y": -1e-3 * jnp.linspace(0.25, 1.0, 4)}
    t = jnp.linspace(0.0, 1e-3, 6)
    timed = {"time": t, "press.y": -4e-3 * t / 1e-3}
    runs = {}
    for level, every in (("off", None), ("normal", None), ("normal", 1)):
        lines.clear()
        dj.log(level, stream=io.StringIO(), every=every, show=None if every is None else ALL)
        runs[level, every] = (leaves(A.static_analysis(block, None, path))
                              + leaves(A.transient_analysis(block, None, timed)))
    assert len(lines) == 4 + 5
    for run in (("normal", None), ("normal", 1)):
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(runs["off", None], runs[run], strict=True))


def test_a_new_call_of_log_compiles_again_but_a_jit_of_the_user_keeps_its_trace(beam, lines):
    """every is a static argument of the compiled parts: a call of `static_analysis` after another dj.log writes the
    lines of the new every (5 then 4 lines of 10 increments); a function of the user under ``jax.jit`` traced off
    writes none after dj.log(every=1) (documented: trace it again) (exact counts)."""
    path = {"tip.z": -1000.0 * jnp.linspace(0.1, 1.0, 10)}
    for every, count in ((2, 5), (3, 4)):
        lines.clear()
        dj.log("normal", stream=io.StringIO(), every=every)
        A.static_analysis(beam, None, path)
        assert len(lines) == count
    dj.log("off")
    traced = jax.jit(lambda e: A.static_analysis(beam, {"steel.E": e}, path).displacement)
    traced(2e11)
    lines.clear()
    dj.log("normal", stream=io.StringIO(), every=1)
    traced(2.1e11)
    assert lines == []


def test_a_solver_of_diffrax_says_that_it_writes_no_line(beam, lines):
    """A solver of Diffrax (Tsit5, its own steps) writes no line of its steps, and with every= a WARNING says so and
    what to take; with the journal (no every=) nothing, its note at DEBUG (texts; the review of MD7)."""
    out = io.StringIO()
    dj.log("normal", stream=out, every=1)
    settings = A.transient_settings(scheme="Tsit5")
    A.transient_analysis(beam, None, {"time": jnp.linspace(0.0, 2e-5, 3)}, settings=settings)
    text = " ".join(out.getvalue().split())                         # the warning folded at 100 columns (MD7)
    assert lines == [] and "writes no line of the steps of a solver of Diffrax (Tsit5)" in text
    out = io.StringIO()
    dj.log("normal", stream=out)                # the journal, never asked for by every=: no row and no WARNING
    A.transient_analysis(beam, None, {"time": jnp.linspace(0.0, 2e-5, 3)}, settings=settings)
    assert "Warning" not in out.getvalue() and "Diffrax" not in out.getvalue()
