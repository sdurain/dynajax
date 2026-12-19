"""``dj.log``: the messages of the computations, readable (task MD3, decision 2026-12-15-log-command).

The expected texts are rebuilt from the results (the counts of the structure), never copied from a run. No numerical
tolerance: the tests compare texts and the state of the loggers.
"""
import io
import logging
import re

import pytest

import dyna_jax as dj
from dyna_jax import _messages
from helpers import clamped_beam

pytestmark = pytest.mark.usefixtures("on_the_cpu")


@pytest.fixture(autouse=True)
def switched_off():
    """Every test starts and ends without the command: the logger as the library leaves it."""
    dj.log("off")
    yield
    dj.log("off")


def shape(text):
    """The text with its times and its numbers masked (two runs give other times)."""
    return [re.sub(r"[0-9][0-9.e+-]*", "#", line) for line in text.splitlines()]


def run(level, **kwargs):
    """The text written by a build and a modal analysis of a clamped beam at ``level``, and the structure."""
    out = io.StringIO()
    dj.log(level, stream=out, **kwargs)
    _, structure = clamped_beam()
    dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 3)
    return out.getvalue(), structure


def test_without_a_call_nothing_changes(capsys):
    """The library installs a NullHandler alone: nothing is written, the level and the propagation are as before."""
    logger = logging.getLogger("dyna_jax")
    assert [type(h) for h in logger.handlers] == [logging.NullHandler] and logger.propagate
    _, structure = clamped_beam()
    dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 3)
    assert capsys.readouterr() == ("", "")


def test_the_three_levels():
    """quiet writes nothing for a plain run, normal the steps, detailed the steps and the details; each line is a label
    and a text, with no module prefix."""
    quiet, _ = run("quiet")
    normal, structure = run("normal")
    detailed, _ = run("detailed")
    assert quiet == ""
    lines = normal.splitlines()
    assert lines and all(not line.startswith(("INFO", "DEBUG")) and "dyna_jax" not in line for line in lines)
    model = next(line for line in lines if line.startswith("Model"))
    assert f"{structure.mesh.n_nodes} nodes" in model and model.startswith("Model" + " " * 7)
    assert any(line.startswith("Modal") for line in lines)
    assert "pivot ratio" not in normal and "pivot ratio" in detailed
    assert set(shape(normal)) <= set(shape(detailed))
    assert len(detailed.splitlines()) > len(lines)


@pytest.mark.parametrize("level", ["quiet", "normal", "detailed"])
def test_the_warnings_stay_visible_at_every_level(level):
    """A WARNING of the library is written at the three levels, as ``Warning`` and its text unchanged."""
    out = io.StringIO()
    dj.log(level, stream=out)
    logging.getLogger("dyna_jax.analysis.static").warning("static_analysis: a test warning %d", 3)
    assert out.getvalue() == "Warning     static_analysis: a test warning 3\n"


def test_only_the_logger_dyna_jax_is_set():
    """The root logger and JAX's keep their handlers and levels; the lines do not go to the root handlers; ``"off"``
    gives the library's state back."""
    root, jax_logger = logging.getLogger(), logging.getLogger("jax")
    before = (list(root.handlers), root.level, list(jax_logger.handlers), jax_logger.level)
    out = io.StringIO()
    dj.log("detailed", stream=out)
    assert (list(root.handlers), root.level, list(jax_logger.handlers), jax_logger.level) == before
    logger = logging.getLogger("dyna_jax")
    assert logger.level == logging.DEBUG and not logger.propagate
    dj.log("off")
    assert logger.level == logging.NOTSET and logger.propagate
    assert [type(h) for h in logger.handlers] == [logging.NullHandler]


def test_a_second_call_replaces_the_first(tmp_path):
    """Two calls do not write a line twice; ``file=`` writes the same lines in a file, ``console=False`` only there."""
    first, second = io.StringIO(), io.StringIO()
    dj.log("normal", stream=first)
    path = tmp_path / "run.log"
    dj.log("normal", file=path, stream=second)
    _, structure = clamped_beam()
    dj.log("off")
    assert first.getvalue() == "" and second.getvalue() != ""
    assert path.read_text() == second.getvalue()
    only = tmp_path / "only.log"
    quiet = io.StringIO()
    dj.log("normal", file=only, console=False, stream=quiet)
    clamped_beam()
    dj.log("off")
    assert quiet.getvalue() == "" and shape(only.read_text()) == shape(second.getvalue())


def test_console_off_without_a_file_is_refused():
    """Review: nothing would be written, the warnings included."""
    with pytest.raises(ValueError, match="console=False without file="):
        dj.log("normal", console=False)


def test_the_labels_of_the_cases_of_a_batch_and_a_long_label_keep_a_space():
    """Review: "lanczos, case 2 of 3: ..." is a Modal line, a long label is followed by a space at every level."""
    import numpy as np
    out = io.StringIO()
    dj.log("detailed", stream=out)
    logging.getLogger("dyna_jax.linalg.eigen").info("lanczos, case 2 of 3: shift -1")
    logging.getLogger("dyna_jax.analysis.harmonic").info("harmonic analysis: 10 frequencies")
    logging.getLogger("dyna_jax.analysis.transient").debug("transient analysis: a detail")
    first, second, third = out.getvalue().splitlines()
    assert first == "Modal       case 2 of 3: shift -1" and second == "Harmonic    10 frequencies"
    assert third == "  transient a detail" and np.all([len(x.split()[0]) < 12 for x in (first, second, third)])


def test_a_level_that_does_not_exist_is_refused():
    """The refusal leaves the former call as it was (review): its handler stays, its level too."""
    out = io.StringIO()
    dj.log("detailed", stream=out)
    with pytest.raises(ValueError, match="level must be one of"):
        dj.log("loud")
    logger = logging.getLogger("dyna_jax")
    logger.warning("still here")
    assert out.getvalue() == "Warning     still here\n" and logger.level == logging.DEBUG
    with pytest.raises(ValueError, match="level must be one of 'quiet', 'normal', 'detailed' or 'off', got 'loud'"):
        dj.log("loud")


def test_a_plain_run_does_not_warn_of_repeated_eigenvalues():
    """U-04: a square section has pairs of equal frequencies; a plain call is silent, a derivative warns."""
    import warnings

    import jax
    _, square = clamped_beam(nx=6, ny=2, nz=2, ly=0.1, lz=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dj.analysis.modal_analysis(square.stiffness(), square.mass(), 4)
    with pytest.warns(RuntimeWarning, match="repeated eigenvalues"):
        jax.block_until_ready(jax.jit(lambda s: jax.jvp(lambda t: dj.analysis.modal_analysis(
            t * square.stiffness(), square.mass(), 4).eigenvalues, (s,), (s,)))(1.0))


def test_a_static_analysis_without_support_says_what_to_do():
    """U-06: a structure that nothing holds is refused by a ValueError that counts its free rigid-body modes, not by
    the host traceback of a singular factorization."""
    from box import box
    from helpers import STEEL

    setup = dj.model.Setup(box(4, 2, 2, 0.4, 0.05, 0.06))
    setup.material("steel", **STEEL)
    with pytest.raises(ValueError, match="static_analysis: a body of .* is not held by its displacements: 6 of its "
                                         "rigid-body modes .* are free"):
        dj.analysis.static_analysis(setup.build())


def test_a_static_analysis_with_contact_writes_its_blocks():
    """A pressed block (augmented contact): the model, its contact, the analysis, its table (one row per increment:
    the augmented Lagrangian, task MD7) and its end, each its label, every line within `_messages.WIDTH`; the
    details of the contact only at "detailed"; the end line counts the pairs from the result (9 pairs stuck); under
    ``jax.jit`` there is the table but no end line (the results are not values at the call), and the displacements
    agree with the eager run to 1e-9 of their largest (tolerance of a different compilation; measured 2.2e-16); a
    transient under ``jax.jit`` says its span (texts)."""
    import jax
    from helpers import pressed_block

    out = io.StringIO()
    dj.log("normal", stream=out)
    _, structure, _ = pressed_block("quad4", 10.0, "plane_strain", method="augmented")
    result = dj.analysis.static_analysis(structure)
    lines = out.getvalue().splitlines()
    labels = [line[:12].strip() for line in lines]
    assert [label for label in labels if label] == ["Model", "Contact", "Static", "Static"]
    assert max(len(line) for line in lines) <= _messages.WIDTH
    [top] = [i for i, line in enumerate(lines) if line.split()[:1] == ["incr"]]
    assert lines[top].split() == ["incr", "iter", "residual", "open/stuck/sliding", "elapsed"]
    assert lines[top + 1].split()[:2] == ["1/1", str(int(result.iterations))]
    pairs = structure.contact_nodes.size
    last = max(i for i, label in enumerate(labels) if label == "Static")
    end = " ".join(" ".join(line.split()) for line in lines[last:])
    assert end.startswith("Static converged in ") and f"{int(result.iterations)} iterations" in end
    assert f"'touch': {pairs} of {pairs} pairs closed ({pairs} stuck, 0 sliding)" in end
    normal_text = out.getvalue()
    out.truncate(0)
    out.seek(0)
    jitted = jax.jit(lambda: dj.analysis.static_analysis(structure).displacement)()
    assert "converged in" not in out.getvalue() and "1/1" in out.getvalue()
    scale = float(abs(result.displacement).max())
    assert float(abs(jitted - result.displacement).max()) <= 1e-9 * scale
    t = jax.numpy.linspace(0.0, 1e-4, 3)                    # a constant of the trace: its span read on the host
    heavy = pressed_block("quad4", 10.0, "plane_strain", method="augmented", rho=1000.0)[1]
    jax.jit(lambda: dj.analysis.transient_analysis(heavy, None, {"time": t}).displacement)()
    assert "2 steps over 0.0001 s" in out.getvalue() and "done in" not in out.getvalue()
    detailed = io.StringIO()
    dj.log("detailed", stream=detailed)
    _, structure, _ = pressed_block("quad4", 10.0, "plane_strain", method="augmented")
    assert "stiffness of a pair" in detailed.getvalue() and "stiffness of a pair" not in normal_text


def test_a_block_held_by_springs_to_the_ground_is_not_refused_as_unheld():
    """Review: `_unheld` counts the displacements and the cells, not the springs, so a block held by springs alone must
    pass (the check is skipped with springs or trusses): its static analysis solves, the displacement of the loaded node
    being the force over its spring stiffness (4 springs of 1e6 N/m in z, 1000 N: 2.5e-4 m,
    measured to 1e-13 relative; tolerance 1e-3)."""
    import numpy as np
    from box import box
    from helpers import STEEL

    mesh = box(1, 1, 1, 1.0, 1.0, 1.0)
    n = mesh.nodes.shape[0]
    ground = np.c_[mesh.nodes[:4, :2], np.full(4, -1.0)]
    cells = dict(mesh.cells)
    cells["spring"] = np.array([[i, n + i] for i in range(4)])
    held = dj.model.Mesh(np.vstack([mesh.nodes, ground]), cells)
    setup = dj.model.Setup(held)
    setup.material("steel", **STEEL)
    setup.elements("legs", [1, 2, 3, 4], formulation="spring", x=1e6, y=1e6, z=1e6)
    setup.displacement("ground", nodes=list(range(n, n + 4)), x=0.0, y=0.0, z=0.0)
    setup.force("push", nodes=list(range(4)), z=-1000.0, total=True)
    result = dj.analysis.static_analysis(setup.build())
    move = float(np.asarray(result.displacement)[:4, 2].mean())
    assert abs(move + 2.5e-4) < 1e-3 * 2.5e-4


def test_a_structure_with_relations_does_not_go_through_the_check_of_the_free_body(monkeypatch):
    """Review: with linear relations (bonds) the check is skipped (its dense rank cost 7.2 s on 120 glued blocks, 9.19 s
    against 1.97 s at the first call): `_unheld` is not called, the factorization says; without relations it is called
    once per structure, not at each call."""
    from box import box
    from disc import combine
    from helpers import STEEL
    from dyna_jax.analysis import _modal_basis

    calls = []
    real = _modal_basis._unheld
    monkeypatch.setattr(_modal_basis, "_unheld", lambda structure: calls.append(1) or real(structure))
    meshes = {f"b{k}": box(2, 2, 2, 1.0, 1.0, 1.0, origin=(1.0 * k, 0.0, 0.0)) for k in range(3)}
    setup = dj.model.Setup(combine(meshes))
    setup.material("steel", **STEEL)
    for k in (1, 2):
        setup.bond(f"g{k}", slave=f"b{k}.x0", master=f"b{k - 1}.x1")
    setup.displacement("clamp", nodes="b0.x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="b2.x1", z=-1e3, total=True)
    bonded = setup.build()
    assert bonded.dofmap._relations is not None
    dj.analysis.static_analysis(bonded)
    assert calls == []
    free = dj.model.Setup(box(2, 2, 2, 1.0, 1.0, 1.0))
    free.material("steel", **STEEL)
    free.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    held = free.build()
    dj.analysis.static_analysis(held)
    dj.analysis.static_analysis(held)
    assert calls == [1]


def square_beam():
    from helpers import clamped_beam
    return clamped_beam(nx=6, ny=2, nz=2, ly=0.1, lz=0.1)[1]            # a square section: pairs of equal frequencies


def count_warnings(function):
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return sum("repeated eigenvalues" in str(w.message) for w in caught)


def test_the_warning_survives_jit_grad_when_only_the_stiffness_varies():
    """Review: E alone (K varies, M and C do not): the term of the callback did not depend on a tangent, the
    transposition dropped it and XLA the callback (0 warnings against 1 on main); real and complex (dense) modes."""
    import jax
    import jax.numpy as jnp

    structure = square_beam()
    M = structure.mass()

    def real(E):
        K = structure.stiffness({"steel.E": E})
        return dj.analysis.modal_analysis(K, M, 4).eigenvalues.sum()

    def complex_(E):
        K = structure.stiffness({"steel.E": E}).todense()
        lam = dj.analysis.modal_analysis(K, M.todense(), 4, C=1e-3 * M.todense(),
                                         settings=dj.analysis.modal_settings(method="dense")).eigenvalues
        return jnp.sum(lam.real)

    from helpers import STEEL
    for function in (real, complex_):
        jax.block_until_ready(jax.jit(jax.grad(function))(STEEL["E"]))             # compiles; warns
        assert count_warnings(lambda: jax.block_until_ready(jax.jit(jax.grad(function))(STEEL["E"] * 1.01))) >= 1, \
            function.__name__


def test_two_nested_vmaps_of_the_complex_modes_do_not_crash_the_warning():
    """Review: ``jit(vmap_t(vmap_a(grad)))``, K varied by the outer vmap and C by the inner one: the scale of the
    warning had a shape that did not broadcast to the cases ((2,) to (6,))."""
    import jax
    import jax.numpy as jnp

    structure = square_beam()
    M = structure.mass().todense()
    K = structure.stiffness().todense()

    def f(t, a):
        lam = dj.analysis.modal_analysis(t * K, M, 4, C=a * M,
                                         settings=dj.analysis.modal_settings(method="dense")).eigenvalues
        return jnp.sum(lam.real)

    grad = jax.jit(jax.vmap(lambda t: jax.vmap(lambda a: jax.grad(f, 1)(t, a))(jnp.array([1e-3, 2e-3, 3e-3]))))
    out = jax.block_until_ready(grad(jnp.array([1.0, 1.1])))
    assert out.shape == (2, 3) and bool(jnp.isfinite(out).all())
