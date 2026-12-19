"""Messages of the computation: standard logging under the logger ``dyna_jax``, silent by default
(decision ``docs/decisions/2026-11-18-messages-by-standard-logging.md``).

The expected texts are rebuilt from the results (frequencies, shift of the scale of the spectrum, counts of
the mesh), never copied from a run.
"""
import io
import logging
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from dyna_jax.linalg import eigen
from helpers import STEEL, clamped_beam, pressed_block, reduction
from box import box

ROOT = Path(__file__).resolve().parents[1]
EIGEN, MODAL, BACKENDS = "dyna_jax.linalg.eigen", "dyna_jax.analysis.modal", "dyna_jax.linalg.backends"
#: on the CPU, also with DYNA_JAX_GPU=1 (conftest): the messages are those of the CPU's paths, ending with "on cpu"
#: (those of the GPU, its WARNING among them: ``test_devices.py``)
pytestmark = pytest.mark.usefixtures("on_the_cpu")


@pytest.fixture(autouse=True)
def switched_off():
    """Every test starts and ends without the command (as in `test_log.py`): a journal left on by ``dj.log`` would
    write its rows into the captured logs of the next tests of the process (`test_static_start.py`, task MD7)."""
    dj.log("off")
    yield
    dj.log("off")

#: A unit cube (one hex8) with a ninth node in no cell, in the set of the base (the build drops it); four cards
#: of model setup that the reader does not take.
CUBE = """\
*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
9, 2., 0., 0.
*Element, type=C3D8, elset=CUBE
1, 1, 2, 3, 4, 5, 6, 7, 8
*Nset, nset=BASE
1, 2, 3, 4, 9
*Material, name=STEEL
*Elastic
210e9, 0.3
*Density
7850.
*Boundary
BASE, 1, 3
"""


def messages(caplog, logger: str) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == logger]


def hz(frequencies) -> str:
    return ", ".join("%.5g" % f for f in np.ravel(frequencies))


#: The settings of the dense method.
DENSE = dj.analysis.modal_settings(method="dense")


def shift(K, M) -> str:
    """The default shift as the messages write it, from the scale of the problem (``ModalResult.spectrum_scale``, on
    the host as Lanczos computes it)."""
    return "%.6g" % (-eigen.SHIFT_FRACTION * eigen._scale(K.to_scipy().diagonal(), M.to_scipy().diagonal()))


@pytest.fixture(scope="module")
def matrices():
    _, structure = clamped_beam(nx=3, ny=1, nz=2)
    return structure.stiffness(), structure.mass()


def test_a_modal_analysis_writes_its_settings_then_its_solve(caplog, matrices, monkeypatch):
    """The backend taken by default, named so: SuperLU below `backends.SMALL` rows (54 here), whether MKL is installed
    or not (task E0)."""
    K, M = matrices
    monkeypatch.delenv("DYNA_JAX_SOLVER", raising=False)
    backend = "superlu"
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        result = dj.analysis.modal_analysis(K, M, 3)
    assert messages(caplog, MODAL) == [f"modal analysis: 3 modes, {K.n} dofs, lanczos ({backend}, default), shift "
                                       "auto, mass normalization, on cpu"]
    [solve] = messages(caplog, EIGEN)
    assert solve.startswith(f"lanczos: shift {shift(K, M)}, {backend} factorization ")
    assert " s, eigsh " in solve and " solves); " in solve
    assert solve.endswith(f"; 3 modes: {hz(result.frequencies)} Hz")
    assert [record.name for record in caplog.records] == [MODAL, EIGEN]
    assert {record.levelno for record in caplog.records} == {logging.INFO}


def test_the_settings_message_names_what_was_given(caplog, matrices):
    K, M = matrices
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        dj.analysis.modal_analysis(K, M, 2, settings=dj.analysis.modal_settings(
            sigma=-10.0, tol=1e-10, max_iterations=12_345_678, lanczos_vectors=12, backend="superlu"))
        dj.analysis.modal_analysis(K, M, 2, settings=dj.analysis.modal_settings(method="dense", normalization="max"))
    assert messages(caplog, MODAL) == [
        f"modal analysis: 2 modes, {K.n} dofs, lanczos (superlu), shift -10, mass normalization, tol 1e-10, "
        "max_iterations 12345678, lanczos_vectors 12, on cpu",
        f"modal analysis: 2 modes, {K.n} dofs, dense, shift auto, max normalization, on cpu"]
    assert messages(caplog, EIGEN)[0].startswith("lanczos: shift -10, superlu factorization ")


def test_many_frequencies_are_shortened(caplog, matrices):
    K, M = matrices
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        frequencies = np.asarray(dj.analysis.modal_analysis(K, M, 12).frequencies)
    [solve] = messages(caplog, EIGEN)
    assert solve.endswith(f"; 12 modes: {hz(frequencies[:8])}, ..., {hz(frequencies[-2:])} Hz")


def test_under_jit_the_solve_writes_at_every_execution(caplog, matrices):
    """The host callback runs at every execution; the settings, written by Python code, once per trace."""
    K, M = matrices
    frequencies = jax.jit(lambda scale: dj.analysis.modal_analysis(scale * K, M, 2).frequencies)
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        first, second = np.asarray(frequencies(1.0)), np.asarray(frequencies(4.0))
    solves = messages(caplog, EIGEN)
    assert len(solves) == 2
    assert solves[0].endswith(f"2 modes: {hz(first)} Hz") and solves[1].endswith(f"2 modes: {hz(second)} Hz")
    np.testing.assert_allclose(second, 2.0 * first, rtol=1e-10)          # two different executions
    assert len(messages(caplog, MODAL)) == 1


def test_the_dense_method_writes_at_every_execution_once_per_batch(caplog, matrices):
    """Its host callback sees the whole batch, before the results are ready (they pass through it), and
    runs when only the modes are used."""
    K, M = matrices
    scales = jnp.array([1.0, 4.0])
    run = jax.jit(jax.vmap(lambda s: dj.analysis.modal_analysis(s * K, M, 2, settings=DENSE).frequencies))
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        frequencies = np.asarray(run(scales))
        np.asarray(run(scales))
    summary = f"dense: 2 cases; 2 modes each, from {frequencies.min():.5g} to {frequencies.max():.5g} Hz"
    assert messages(caplog, EIGEN) == [summary, summary]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        np.asarray(run(scales))
    cases = [f"dense, case {i + 1} of 2: shift {shift(s * K, M)}; 2 modes: {hz(f)} Hz"
             for i, (s, f) in enumerate(zip(scales, frequencies))]
    assert [m for m in messages(caplog, EIGEN) if " modes: " in m] == cases
    assert messages(caplog, EIGEN)[-1] == summary
    caplog.clear()
    modes = jax.jit(lambda s: dj.analysis.modal_analysis(s * K, M, 2, settings=DENSE).modes)
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        np.asarray(modes(1.0))
    assert messages(caplog, EIGEN) == [f"dense: shift {shift(K, M)}; 2 modes: {hz(frequencies[0])} Hz"]


def test_a_refused_analysis_writes_no_settings(caplog, matrices):
    K, M = matrices
    with caplog.at_level(logging.INFO, logger="dyna_jax"), pytest.raises(ValueError, match="n_modes < n"):
        dj.analysis.modal_analysis(K, M, K.n)
    assert messages(caplog, MODAL) == []


def test_a_batch_gives_one_summary_and_its_cases_at_debug(caplog, matrices):
    K, M = matrices
    scales = jnp.array([1.0, 4.0, 9.0])
    run = jax.jit(jax.vmap(lambda s: dj.analysis.modal_analysis(s * K, M, 2).frequencies))
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        frequencies = np.asarray(run(scales))
    [summary] = messages(caplog, EIGEN)
    assert summary.startswith("lanczos: 3 cases, ")
    assert summary.endswith(f"; 2 modes each, from {frequencies.min():.5g} to {frequencies.max():.5g} Hz")
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        np.asarray(run(scales))
    cases = [m for m in messages(caplog, EIGEN) if " modes: " in m]
    assert [m.split(":")[0] for m in cases] == [f"lanczos, case {i} of 3" for i in (1, 2, 3)]
    for case, s, f in zip(cases, scales, frequencies):
        assert f"shift {shift(s * K, M)}," in case and case.endswith(f"2 modes: {hz(f)} Hz")
    assert messages(caplog, EIGEN)[-1].startswith("lanczos: 3 cases, ")         # the summary comes last


def test_debug_gives_backward_errors_rigid_modes_included_and_factor_details(caplog):
    """A free structure: its six rigid-body modes have a backward error of round-off too, where
    ``|K phi - lam M phi| / |K phi|`` would be round-off over round-off. (The elastic modes of Lanczos come
    out near 1e-11 here: ARPACK's tolerance is relative to the largest eigenvalue of the shift-invert
    operator, that of the rigid modes.)"""
    setup = dj.model.Setup(box(3, 1, 2, 0.3, 0.1, 0.15))
    setup.material("steel", **STEEL)
    structure = setup.build()                                     # no displacement: free
    K, M = structure.stiffness(), structure.mass()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        lanczos = dj.analysis.modal_analysis(K, M, 8, settings=dj.analysis.modal_settings(backend="superlu"))
        dense = dj.analysis.modal_analysis(K, M, 8, settings=DENSE)
        np.asarray(dense.eigenvalues)
    for result in (lanczos, dense):
        assert np.sum(np.asarray(result.eigenvalues) < 1e-8 * result.spectrum_scale) == 6
    errors = [m for m in messages(caplog, EIGEN) if "backward errors" in m]
    assert [m.split(":")[0] for m in errors] == ["lanczos", "dense"]
    for message in errors:
        values = [float(v) for v in message.split("backward errors ")[1].split(", ")]
        assert len(values) == 8 and max(values[:6]) < 1e-14 and max(values) < 1e-9
    [factors] = messages(caplog, BACKENDS)                                # the shift-invert of Lanczos
    assert factors.startswith(f"superlu: n = {K.n}, nnz {K.nnz}, factors ") and ", pivot ratio " in factors


def test_backward_errors_are_computed_only_at_debug(caplog, matrices, monkeypatch):
    K, M = matrices
    calls = []
    monkeypatch.setattr(eigen, "_backward_errors", lambda *args: calls.append(args))
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        np.asarray(dj.analysis.modal_analysis(K, M, 2).eigenvalues)
        np.asarray(dj.analysis.modal_analysis(K, M, 2, settings=DENSE).eigenvalues)
    assert len(messages(caplog, EIGEN)) == 2 and calls == []


def test_reading_a_deck_and_building_a_structure_write_their_counts(caplog, tmp_path):
    path = tmp_path / "cube.inp"
    path.write_text(CUBE, encoding="ascii")
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        deck = dj.exchange.read_deck(path, units="m")
        mesh = dj.model.Mesh.from_deck(deck)
        setup = dj.model.Setup(mesh)
        setup.material("steel", **STEEL)
        setup.displacement("base", nodes="BASE", x=0.0, y=0.0, z=0.0)
        setup.build()
    read, full, not_read, *each = messages(caplog, "dyna_jax.exchange")
    assert re.fullmatch(r"read: cube\.inp \(abaqus\): 9 nodes, 1 hex8, 1 node set, 1 element set; [\d.]+ s", read)
    assert full == f"read: {path}"                                                      # DEBUG
    assert not_read == ("read: not read from the deck: materials (*MATERIAL, *ELASTIC, *DENSITY), supports "
                        "(*BOUNDARY) (DeckData.unsupported)")
    assert [m.split(" at ")[0] for m in each] == [f"not read: {card.card} x1" for card in deck.unsupported]
    assert each[0].startswith("not read: *MATERIAL x1 at cube.inp:15: ")
    formulation, dropped = messages(caplog, "dyna_jax.model.setup")     # the C3D8 of the file: B-bar (task E7)
    assert formulation == ("Setup: 1 hex8 cells are Abaqus C3D8 elements of the file (selectively reduced integration, "
                           "the dilatation by its mean over the cell: B-bar) and are integrated 'full' here: "
                           "setup.elements(name, cells, integration='bbar') gives them the formulation of the file")
    assert dropped == "Setup: 1 nodes are in no cell, dropped from the model, e.g. [8]"
    built, detail = messages(caplog, "dyna_jax.model.structure")
    assert re.fullmatch(r"structure: 9 nodes, 1 cell \(1 hex8\); 1 node in no cell \(dropped\); 1 material; "
                        r"12 free dofs of 27; [\d.]+ s", built)
    assert detail == "structure: 1 block; 27 dofs, 12 free, 12 prescribed; 144 nonzeros in K and M; 6 named values"


#: A number of the journal, masked by `masked` (``0.42 s``, ``~3.9 s``, ``1.0000e-05``, ``119 186``, ``3/4``).
NUMBER = re.compile(r"(?<![\w.])~?\d[\d.]*(?:e[+-]\d+)?(?: \d{3}(?!\d))*(?: (?:s|min|h)\b)?")


def masked(text: str) -> list[str]:
    """The lines of a journal, their numbers masked (``#``) and their spaces collapsed."""
    return [" ".join(NUMBER.sub("#", line).split()) for line in text.splitlines()]


#: The journal of the pressed block with friction (`helpers.pressed_block`) at "normal", its numbers masked: the
#: model, its contact, a static path of 4 increments (a row per Newton iteration, the predictor the first), a
#: transient of 200 steps (a row every 1/100 of the time and the first step, its time left "-": estimated from the pace
#: since the first row), each with its end (task MD7).
JOURNAL = """\
Model # nodes, # cells (# quad4, plane_strain); # material; # free dofs of #;
# contact, # pairs #
Contact 'touch': # pairs, penalty #, friction #, gap #, on the rigid plane 'floor'
Static # increments, damped Newton (friction), tol #, at most # iterations, SuperLU on cpu
incr iter residual correction open/stuck/sliding elapsed
""" + "#/# # # # #/#/# #\n" * 12 + """\
Static converged in #, # iterations over # increments;
'touch': # of # pairs closed (# stuck, # sliding)
Transient generalized-alpha (rho_inf #), # steps over #, SuperLU on cpu
step t dt iter elapsed left
#/# # # # # -
""" + "#/# # # # # #\n" * 100 + """\
Transient done in #, # steps, # Newton iterations
"""


def test_the_journal_of_a_pressed_block_with_contact():
    """The journal at "normal" of a static path of 4 increments and a transient of 200 steps of the pressed block with
    friction, line by line, numbers aside (`JOURNAL`), every line within 100 columns; its numbers those of the
    results (exact: the counts; the residual of the last row of each increment below tol times the largest force,
    measured 4e-16 for 0.34; the rows of the transient: its first step and every second one, at the instants of its
    time)."""
    out = io.StringIO()
    dj.log("normal", stream=out)
    _, structure, _ = pressed_block("quad4", 0.3, "plane_strain", rho=1000.0)
    static = dj.analysis.static_analysis(structure, None, {"press.y": -1e-3 * jnp.linspace(0.25, 1.0, 4)})
    t = jnp.linspace(0.0, 1e-3, 201)
    transient = dj.analysis.transient_analysis(structure, None, {"time": t, "press.y": -4e-3 * t / 1e-3})
    text = out.getvalue()
    assert masked(text) == JOURNAL.splitlines(), "\n".join(masked(text))
    assert max(len(line) for line in text.splitlines()) <= 100
    lines = text.splitlines()
    rows = [line.split() for line in lines[5:17]]
    iterations = np.asarray(static.iterations)
    assert [row[0] for row in rows] == [f"{k}/4" for k in range(1, 5) for _ in range(iterations[k - 1])]
    assert [int(row[1]) for row in rows] == [i for n in iterations for i in range(1, n + 1)]
    ends = [rows[int(iterations[:k + 1].sum()) - 1] for k in range(4)]
    assert all(float(row[2]) < 1e-10 * float(rows[0][2]) for row in ends), ends
    contact = np.asarray(static.contact["touch"].status)[-1]
    assert ends[-1][4] == "/".join(str(int(np.sum(contact == s))) for s in range(3))
    assert f"{int(iterations.sum())} iterations over 4 increments" in lines[17]
    steps = [line.split() for line in lines[21:122]]
    assert [row[0] for row in steps] == ["1/200"] + [f"{k}/200" for k in range(2, 201, 2)]
    np.testing.assert_allclose([float(row[1]) for row in steps], np.asarray(t)[[1, *range(2, 201, 2)]], rtol=1e-4)
    assert lines[-1].endswith(f", 200 steps, {int(np.asarray(transient.iterations).sum())} Newton iterations")


def test_a_static_that_does_not_converge_says_where_and_raises_the_message_of_dyna_jax():
    """A static path of the pressed block at max_steps=1 (the damped Newton needs 2): the journal says the increment,
    its iteration, its last residual and its pairs at WARNING, once (texts); the error is that of dyna_jax, its message
    first (an ``EquinoxRuntimeError``, not JAX's ``INTERNAL: CpuCallback error...``), and JAX's record of the callback
    that failed is not written; a function of the user under ``eqx.filter_jit`` gets the same message (task MD7)."""
    import equinox as eqx

    out, records = io.StringIO(), []

    class Kept(logging.Handler):
        def emit(self, record):
            records.append(record)

    jax_log = logging.getLogger("jax._src.callback")
    handler = Kept()
    jax_log.addHandler(handler)
    try:
        dj.log("normal", stream=out)
        _, structure, _ = pressed_block("quad4", 0.3, "plane_strain")
        path = {"press.y": -1e-3 * jnp.linspace(0.25, 1.0, 4)}
        with pytest.raises(eqx.EquinoxRuntimeError) as raised:
            dj.analysis.static_analysis(structure, None, path, max_steps=1)
        assert str(raised.value).startswith("static_analysis: no equilibrium within max_steps=1 Newton steps")
        assert records == []
        lines = out.getvalue().splitlines()
        [first] = [i for i, line in enumerate(lines) if line.startswith("Warning")]
        warned = " ".join(masked("\n".join(lines[first:])))          # the warning, folded, is the last line
        assert warned == ("Warning static analysis: increment #/# does not converge (iteration #, residual #, "
                          "open/stuck/sliding #/#/#)")
        with pytest.raises(eqx.EquinoxRuntimeError, match="no equilibrium within max_steps=1"):
            eqx.filter_jit(lambda: dj.analysis.static_analysis(structure, None, path, max_steps=1).displacement)()
    finally:
        jax_log.removeHandler(handler)


def test_a_transient_step_that_does_not_converge_says_where():
    """A transient of the pressed block with friction whose Newton cannot reach its tolerance (tol=1e-30,
    max_steps=3, as `test_monitoring.py`), from the block pressed: the row of the first step is not written, the
    WARNING of the journal says the step, its iteration, its last residual and its pairs, once, before the error of
    dyna_jax (texts); the row and the failure come from the cond of the failure of the step (`_Mechanical._failure`,
    the journal merged into it, task MD7). With ``throw=False`` the end is a WARNING of the instant where it stopped
    (texts)."""
    import equinox as eqx

    _, structure, _ = pressed_block("quad4", 0.3, "plane_strain", rho=1000.0)
    start = dj.analysis.static_analysis(structure, None)
    out = io.StringIO()
    dj.log("normal", stream=out)
    t = jnp.linspace(0.0, 1e-3, 11)
    settings = dj.analysis.transient_settings(tol=1e-30, max_steps=3)
    with pytest.raises(eqx.EquinoxRuntimeError, match="max_steps"):
        dj.analysis.transient_analysis(structure, None, {"time": t, "press.y": -1e-3 - 4e-3 * t / 1e-3}, start,
                                       settings=settings)
    lines = out.getvalue().splitlines()
    warned = [i for i, line in enumerate(lines) if line.startswith("Warning")]
    assert len(warned) == 1, out.getvalue()
    text = " ".join(masked("\n".join(lines[warned[0]:])))
    assert text == ("Warning transient analysis: the step to t = # does not converge (iteration #, residual #, "
                    "open/stuck/sliding #/#/#)"), out.getvalue()
    assert not any(re.match(r"\s+1/10\s", line) for line in lines), out.getvalue()
    # with throw=False the run stops at the failed step: its end a WARNING, where it stopped and why, not "done" at
    # INFO (the independent review of MD7)
    out = io.StringIO()
    dj.log("normal", stream=out)
    settings = dj.analysis.transient_settings(tol=1e-30, max_steps=3, throw=False)
    result = dj.analysis.transient_analysis(structure, None, {"time": t, "press.y": -1e-3 - 4e-3 * t / 1e-3}, start,
                                            settings=settings)
    assert not bool(result.ok)
    text = " ".join(masked(out.getvalue()))
    assert "done" not in text and "Warning transient analysis: stopped at t = # after # step, # Newton iterations, " \
        "in #: transient_analysis: the equilibrium of a time step was not found within max_steps" in text, text
    assert " ".join(out.getvalue().split()).count("stopped at t = 0 after 1 step,") == 1, out.getvalue()


def test_the_journal_needs_the_cpu_and_another_failure_keeps_its_cause(monkeypatch):
    """Without the CPU platform of JAX (`_devices._cpu` False, as under JAX_PLATFORMS=cuda) no journal at "normal"
    (its rows are host callbacks, refused there), said by one INFO in the process (the second review of MD7); a
    RuntimeError of a callback that is not a check of dyna_jax comes out of `_messages.raised` as a RuntimeError of
    its message, the error of JAX as its cause (the review of MD7) (exact)."""
    from dyna_jax import _messages
    from dyna_jax.analysis import _monitor
    from dyna_jax.linalg import _devices

    out = io.StringIO()
    dj.log("normal", stream=out)
    assert _monitor.current() is _messages.JOURNAL
    monkeypatch.setattr(_devices, "_cpu", lambda: False)
    monkeypatch.setattr(_monitor, "_said_no_cpu", [False])
    assert _monitor.current() is None and _monitor.current() is None
    said = [line for line in out.getvalue().splitlines() if "no journal of the steps" in line]
    assert len(said) == 1 and said[0].startswith("Analysis    no journal of the steps without the CPU platform")
    assert "JAX_PLATFORMS=cuda,cpu" in out.getvalue()
    monkeypatch.undo()

    def fails(x):
        raise RuntimeError("the observe of a user fails")

    called = jax.jit(lambda x: _devices.callback("a test", fails, jax.ShapeDtypeStruct((), x.dtype), x))
    with pytest.raises(RuntimeError, match="^the observe of a user fails$") as raised:
        with _messages.raised():
            jax.block_until_ready(called(jnp.ones(())))
    assert raised.value.__cause__ is not None and "Traceback" in str(raised.value.__cause__)


def test_a_table_keeps_its_columns_over_a_run():
    """The rows of a transient (`_monitor._row`, on the host): a step of no Newton iteration (its predictor at the
    equilibrium) after one of 2 keeps the column, written 0, under the one header of the run; the time left is "-" at
    the first row, then from the pace since it (the review of the bench of MD7: the header was written again, the
    time left of the first row 25 min); a first step of none shows it too, and a batch its case latest in time (the
    second review of MD7) (exact texts)."""
    import time

    from dyna_jax.analysis import _monitor

    names = ("t", "dt", "newton", "start", "end")
    seen = {"began": time.perf_counter() - 1.0}
    with caplog_of("dyna_jax.analysis.steps") as kept:
        for k, newton in ((1, 2.0), (2, 0.0), (3, 1.0)):
            row = [k, 0, 1, 0, 1, 1e-3 * k, 1e-3, newton, 0.0, 1e-2]
            _monitor._row("transient analysis", names, 10, 50, [(None, row)], 0, seen)
    texts = [record.getMessage() for record in kept]
    assert [text.split()[2:] for text in texts[:1]] == [["step", "t", "dt", "iter", "elapsed", "left"]]
    rows = [text.split(": ", 1)[1].split() for text in texts[1:]]
    assert len(texts) == 4 and [row[3] for row in rows] == ["2", "0", "1"], texts
    assert rows[0][-1] == "-" and all(row[-2].startswith("~") for row in rows[1:]), texts
    # the second review of MD7: a first step of no Newton iteration (a start at the equilibrium) keeps the column too
    seen = {"began": time.perf_counter() - 1.0}
    with caplog_of("dyna_jax.analysis.steps") as kept:
        for k, newton in ((1, 0.0), (2, 3.0)):
            row = [k, 0, 1, 0, 1, 1e-3 * k, 1e-3, newton, 0.0, 1e-2]
            _monitor._row("transient analysis", names, 10, 50, [(None, row)], 0, seen)
    texts = [record.getMessage() for record in kept]
    assert "iter" in texts[0].split() and [text.split()[5] for text in texts[1:]] == ["0", "3"], texts

    # the second review of MD7: under jax.vmap a transient writes its case latest in time, not that of the largest
    # residual (its rows carry the residual for the WARNING of a failure)
    names = ("t", "dt", "newton", "start", "end", "residual")
    with caplog_of("dyna_jax.analysis.steps") as kept:
        behind = [4, 0, 1, 0, 1, 2e-3, 1e-3, 3.0, 0.0, 1e-2, 1e3]
        ahead = [4, 0, 1, 0, 1, 4e-3, 1e-3, 2.0, 0.0, 1e-2, 1e-9]
        _monitor._row("transient analysis", names, 10, 50, [(0, behind), (1, ahead)], 2, None)
    texts = [record.getMessage().split(": ", 1)[1].split() for record in kept]
    assert texts[-1][:3] == ["4/10", "2/2", "4.0000e-03"], texts


def test_the_columns_widen_with_the_size_of_the_analysis():
    """The columns that grow with an analysis (`_monitor._widths`): the increment past 1000 increments, the step past
    99 999 steps, the statuses past 99 999 pairs, sized before the first row and kept over the run, so that the header
    and the rows stay aligned (the independent review of MD7: "incr" took 7 columns, the statuses 20) (exact
    positions)."""
    import time

    from dyna_jax.analysis import _monitor

    seen = {"began": time.perf_counter() - 1.0}
    with caplog_of("dyna_jax.analysis.steps") as kept:
        for k in (1, 1500):
            row = [k, 1, 1, 0, 1, 1e-3, 1e-2, 120000.0, 3.0, 5.0]
            _monitor._row("static analysis", ("residual", "correction", "open", "stuck", "sliding"), 1500, 50,
                          [(None, row)], 0, seen)
    texts = [record.getMessage().split(": ", 1)[1] for record in kept]
    header, rows = texts[0], texts[1:]
    assert rows[1].startswith("1500/1500 ") and all(row.index("120000/3/5") == header.index("open/stuck/sliding")
                                                    for row in rows), texts
    assert all(row.index("1.00e-03") == header.index("residual") for row in rows), texts      # both 8 characters
    assert all(row.rstrip().endswith("s") and len(row.rstrip()) == len(header.rstrip()) for row in rows), texts
    seen = {"began": time.perf_counter() - 1.0}
    with caplog_of("dyna_jax.analysis.steps") as kept:
        for k in (1, 123456):
            row = [k, 0, 1, 0, 1, 1e-3 * k, 1e-3, 0.0, 200.0]
            _monitor._row("transient analysis", ("t", "dt", "start", "end"), 123456, 50, [(None, row)], 0, seen)
    header, row = (record.getMessage().split(": ", 1)[1] for record in kept[::2])
    assert row.startswith("123456/123456 "), row
    assert row.index("1.2346e+02") + 10 == re.search(r"\st\s", header).start() + 2, (header, row)   # right-aligned
    assert row.index("1.0000e-03") + 10 == header.index(" dt ") + 3, (header, row)


def test_the_journal_of_a_matrix_model_and_of_a_transient_on_the_modes():
    """The transients of a `MatrixModel` (the chain of `test_matrix_model.py`, dense and sparse) and on the modes (the
    held block, 4 modes): their INFO line on one line of at most 100 columns, the rest at DEBUG ("1 load", not
    "1 loads"); their steps solve once, so their rows have no column of iterations, and their end counts no Newton
    iteration (the independent review of MD7: 3 to 4 folded lines, "1 loads", a column of 1) (masked texts)."""
    from test_matrix_model import chain

    _, held, _ = pressed_block("quad4", None, "plane_strain", held=True, rho=1000.0)
    t = jnp.linspace(0.0, 1e-3, 11)
    runs = [(chain(), {"shaker.scale": 1.0}, None, "Transient # dofs, generalized-alpha (rho_inf #), # steps over #, "
             "dense LU on cpu"),
            (chain(sparse=True), {"shaker.scale": 1.0}, None, "Transient # dofs, generalized-alpha (rho_inf #), # "
             "steps over #, SuperLU on cpu"),
            (held, None, dj.analysis.transient_settings(modes=4), "Transient # modes of # free dofs, "
             "generalized-alpha (rho_inf #), # steps over #, on cpu")]
    for model, values, settings, expected in runs:
        out, detailed = io.StringIO(), io.StringIO()
        dj.log("normal", stream=out)
        dj.analysis.transient_analysis(model, values, {"time": t}, settings=settings)
        lines = masked(out.getvalue())
        assert lines[0] == expected and len(out.getvalue().splitlines()[0]) <= 100, out.getvalue()
        heads = [line for line in lines if line.endswith("step t dt elapsed left")]      # under the modal lines too
        assert len(heads) == 1 and lines[-1] == "Transient done in #, # steps", out.getvalue()
        dj.log("detailed", stream=detailed)
        dj.analysis.transient_analysis(model, values, {"time": t}, settings=settings)
        if model is not held:
            assert ", 1 load, " in " ".join(detailed.getvalue().split()), detailed.getvalue()


def test_every_step_whose_newton_says_its_failure_writes_its_row():
    """The transients whose steps write their own failure (`_Mechanical._says_failures`: the Newton of a reduced model
    with contact; the full model with contact: `test_the_journal_of_a_pressed_block_with_contact`) write the row of
    each step due in the cond of that failure (`_Mechanical._failure`, from `_Balanced.step`): 20 steps of 20, each of
    which crosses five hundredths, numbered 1 to 20 under one header, each with its Newton steps, those of the result
    (the second review of MD7) (exact)."""
    _, block, _ = pressed_block("quad4", 0.3, "plane_strain", rho=1000.0)
    t = jnp.linspace(0.0, 1e-3, 21)
    cases = {"reduced with contact": (reduction(block, 6), {"time": t, "press.y": -1e-3 * t / 1e-3})}
    for name, (model, path) in cases.items():
        out = io.StringIO()
        dj.log("normal", stream=out)
        result = dj.analysis.transient_analysis(model, None, path)
        dj.log("off")
        lines = out.getvalue().splitlines()
        heads = [k for k, line in enumerate(lines) if line.split()[:2] == ["step", "t"]]
        assert len(heads) == 1, (name, lines)
        rows = [line.split() for line in lines[heads[0] + 1:heads[0] + 21]]
        assert [row[0] for row in rows] == [f"{k}/20" for k in range(1, 21)], (name, lines)
        assert [int(row[3]) for row in rows] == [int(n) for n in np.asarray(result.iterations)[1:]], (name, lines)
        assert lines[heads[0] + 21].startswith("Transient   done"), (name, lines)


def test_the_warnings_of_the_journal_once_per_cause():
    """The alarms of the rows (`_monitor._alarms`, on the host): a residual that grows over two iterations after the
    whole steps of the damped Newton (the rows from `static.WHOLE_STEPS` + 1; before, the residuals of a sliding
    friction that converges, 3.4e-01 to 23 then 5.4e-15, are no alarm: the independent review of MD7), an increment or
    a time step near its limit (8 of 10, 45 of 50): each once per analysis, saying what to check; a time step that
    falls is no alarm (the steps of the rows are those of the path: the review of MD7) (texts)."""
    from dyna_jax.analysis import _monitor
    from dyna_jax.analysis.static import WHOLE_STEPS

    def rows(what, total, limit, values, seen):
        with caplog_of("dyna_jax.analysis.steps") as kept:
            for value in values:
                _monitor._alarms(what, total, limit, [value], seen)
        return [record.getMessage() for record in kept]

    assert WHOLE_STEPS == 5
    sliding = (3.37e-01, 1.91, 2.33e+01, 1.16e+01, 6e-03, 5e-15)             # its whole steps raise the residual
    whole = [{"step": 1, "case": None, "iteration": i, "residual": r} for i, r in enumerate(sliding, 1)]
    assert rows("static analysis", 1, 50, whole, {}) == []
    grows = [{"step": 1, "case": None, "iteration": i, "residual": r}
             for i, r in enumerate((1.0, 0.5, 0.6, 0.7, 0.8, 1.0, 2.0, 3.0, 4.0), 1)]
    said = rows("static analysis", 4, 12, grows + [{**grows[0], "iteration": 10, "residual": 0.5}], {})
    assert [text.split(":")[1].strip()[:40] for text in said] == ["the residual grows over two iterations o",
                                                                  "increment 1/4 takes 10 Newton iterations"]
    assert "(iterations 6 to 8: 1.00e+00 to 3.00e+00)" in said[0] and "raise max_steps" in said[1]
    steps = [{"step": k, "case": None, "iteration": None, "t": 1e-3 * k, "dt": dt, "newton": newton}
             for k, (dt, newton) in enumerate(((1e-3, 2.0), (5e-4, 2.0), (5e-5, 45.0), (1e-5, 46.0)), 1)]
    said = rows("transient analysis", 4, 50, steps, {})        # the steps of the path: no alarm of a step that falls
    assert len(said) == 1 and "the step to t = 3.0000e-03 takes 45 Newton iterations, near its limit 50" in said[0]


def test_a_sliding_friction_that_converges_raises_no_alarm():
    """The sliding block of `test_contact_friction.test_every_pair_stuck_in_3d_and_a_rigid_that_drags` (hex8, mu 0.1,
    the rigid dragged by 100 x (3e-4, -2e-4)): its whole Newton steps raise the residual (rows 1 to 3 growing,
    measured 3.4e-01, 1.9, 23) before it converges (5.4e-15 at the 7th row); no WARNING at "normal" (the alarm reads
    the rows after the whole steps alone: the independent review of MD7) (exact: no Warning line; the growth
    checked)."""
    from test_contact_friction import solid_block

    _, structure = solid_block("hex8", friction=10.0)
    out = io.StringIO()
    dj.log("normal", stream=out)
    result = dj.analysis.static_analysis(structure, {"floor.point": jnp.asarray([3e-2, -2e-2, 0.0]),
                                                     "touch.friction": 0.1})
    lines = out.getvalue().splitlines()
    rows = [line.split() for line in lines if re.match(r"\s+1/1\s+\d+\s", line)]
    residuals = [float(row[2]) for row in rows]
    assert int(result.iterations) == len(rows) and residuals[0] < residuals[1] < residuals[2], lines
    assert not any(line.startswith("Warning") for line in lines), lines


class caplog_of:
    """The records of a logger at INFO and above while inside (a context)."""

    def __init__(self, name: str):
        self.logger, self.kept = logging.getLogger(name), []
        kept = self.kept

        class Kept(logging.Handler):
            def emit(self, record):
                kept.append(record)

        self.handler = Kept(logging.INFO)

    def __enter__(self):
        self.before = self.logger.level
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.INFO)
        return self.kept

    def __exit__(self, *_):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.before)


def test_silent_unless_the_application_configures_logging():
    """A script that configures nothing prints nothing, a WARNING of dyna_jax included (the NullHandler
    keeps Python's last-resort handler away)."""
    script = textwrap.dedent("""
        import logging, sys
        sys.path[1:1] = ["tests", "meshes"]
        import dyna_jax as dj
        from helpers import clamped_beam
        _, structure = clamped_beam(nx=2, ny=1, nz=1)
        K, M = structure.stiffness(), structure.mass()
        dj.analysis.modal_analysis(K, M, 2).eigenvalues.block_until_ready()
        dense = dj.analysis.modal_settings(method="dense")
        dj.analysis.modal_analysis(K, M, 2, settings=dense).eigenvalues.block_until_ready()
        logging.getLogger("dyna_jax.linalg.eigen").warning("this warning reaches no handler")
    """)
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    run = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=600)
    assert run.returncode == 0, run.stderr
    assert (run.stdout, run.stderr) == ("", "")
    assert any(isinstance(h, logging.NullHandler) for h in logging.getLogger("dyna_jax").handlers)


def test_a_modal_harmonic_path_above_the_last_mode_is_a_warning(caplog):
    """The modal harmonic response on 10 modes of the beam (the last one near 5 kHz) over a path to 9 kHz writes a
    WARNING with the default logging (not only at INFO level), once, with the last mode and the highest frequency;
    a path below it writes none."""
    _, structure = clamped_beam()
    settings = dj.analysis.harmonic_settings(method="modal", modes=10)
    with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.harmonic"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [100.0, 9000.0]}, settings=settings)
    message, = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "the path reaches 9000 Hz, above the last mode kept (modes=10, " in message
    assert "take modes up to 1.5 to 2 times 9000 Hz" in message
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.harmonic"):
        dj.analysis.harmonic_analysis(structure, None, {"frequency": [100.0, 900.0]}, settings=settings)
    assert not caplog.records
