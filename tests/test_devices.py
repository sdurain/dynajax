"""The device of a computation, CPU or GPU (task T01.1; decision ``docs/decisions/2026-11-28-device-choice.md``): the
rule of `linalg._devices` (the platform of JAX, the table of the paths, ``"auto"``), the WARNING of a fallback to the
host on the GPU, the device at the end of the INFO messages, the refusals, and the pattern "GPU equals CPU" of
``tests/devices.py``.

The tests 1 to 6 run on the CPU (in the GPU mode of the tests too: ``on_the_cpu``); those of the GPU itself are marked
``gpu`` (``tools/check.sh --gpu``). A GPU is simulated on the CPU by replacing `_devices.platform` (every entry reads
the platform through the module): the paths chosen are those of the GPU, the arithmetic that of the CPU, so that the
results equal those of the same paths on the CPU to the round-off.

The models: the hex8 cantilever of the helpers (216 free dofs: K, M, its load), the block pressed on a rigid line by
Lagrange multipliers (`helpers.pressed_block`, and with a density for the transient analysis), a block pressed and
dragged on a base in large sliding (frictionless).
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from devices import gpu_equals_cpu
from helpers import POLYMER, clamped_beam, pressed_block, stack
from dyna_jax.linalg import _devices, backends

#: on the CPU, also with DYNA_JAX_GPU=1 (conftest), but for the tests marked gpu
pytestmark = pytest.mark.usefixtures("on_the_cpu")
STATIC, TRANSIENT, MODAL = "dyna_jax.analysis.static", "dyna_jax.analysis.transient", "dyna_jax.analysis.modal"
LOGGERS = (STATIC, TRANSIENT, MODAL)
YET = "has no path on the GPU yet"
#: the step of the transient analyses of the pressed block (its first period is about 2e-3)
STEP = 1e-4


def messages(caplog, logger, level):
    """The messages of ``logger`` at ``level``; at DEBUG those of the settings in full of the analyses alone, the
    record after their INFO line (task MD7)."""
    return [r.getMessage() for r in caplog.records if r.name == logger and r.levelno == level and (
        level != logging.DEBUG or r.getMessage().startswith(("static analysis: ", "transient analysis: ")))]


def warnings_of(caplog, logger=None):
    """The WARNING of a fallback to the host (`YET`) of ``logger`` (of the three entries with None); the others (the
    damping that central differences with contact ask for) are not those of the device."""
    return [m for name in ((logger,) if logger else LOGGERS) for m in messages(caplog, name, logging.WARNING)
            if YET in m]


@pytest.fixture(autouse=True)
def _without_cudss(monkeypatch):
    """The paths of the host on the GPU, which this module checks: a GPU whose default backend is SuperLU (as
    without cuDSS installed); cuDSS, the default of the GPU when it is installed, is checked by
    `test_device_backend.py` and `test_cudss.py`."""
    monkeypatch.setitem(_devices.DEFAULTS["linalg.backend"], "gpu", "superlu")


def on_a_gpu(monkeypatch):
    """Every computation read as one of the GPU (`_devices.platform`), run on the CPU."""
    monkeypatch.setattr(_devices, "platform", lambda trees: "gpu")


def assert_same(got, expected, rtol=1e-12):
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=0.0)


@pytest.fixture(scope="module")
def beam():
    """``(structure, K, M, f)``: the cantilever, its stiffness, mass and load on the free dofs (built on the CPU, not
    committed: they follow the device of each test)."""
    _, structure = clamped_beam()
    return structure, structure.stiffness(), structure.mass(), structure.load()


@pytest.fixture(scope="module")
def lagrange():
    """The block pressed on the rigid line y = 0 by 1e-3, its contact "touch" of method "lagrange"."""
    return pressed_block(method="lagrange")[1]


def heavy_block(method="lagrange"):
    """The block of `helpers.pressed_block` (8 x 4 quad4, plane strain) with a density: its top ("press") held along x
    and pushed by 1e-3 along -y onto the rigid line y = 0, its bottom the slave of the contact "touch"."""
    setup = dj.model.Setup(rectangle(8, 4, 1.0, 0.5))
    setup.material("polymer", **POLYMER, rho=1e-3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", method=method)
    return setup.build()


#: the path of `heavy_block`: two steps of `STEP` that push its top from 1e-3 to 1.5e-3
HEAVY_PATH = {"time": np.array([0.0, STEP, 2 * STEP]), "press.y": np.array([-1e-3, -1.25e-3, -1.5e-3])}


@pytest.fixture(scope="module")
def sliding():
    """A block 1 x 0.5 (8 x 4 quad4, "upper") on a base 2 x 0.4 from x = -0.5 (20 x 4 quad4, "lower"), plane strain,
    the base held at its bottom ("base"), the top of the block pushed by 1e-3 and dragged by 0.02 ("press"); the
    contact "touch" of its bottom on the top of the base in large sliding, frictionless."""
    return sliding_block()


def sliding_block(**density):
    """The structure of the fixture ``sliding``; ``rho=`` for a transient analysis."""
    mesh = stack(rectangle(20, 4, 2.0, 0.4, origin=(-0.5, -0.4)), rectangle(8, 4, 1.0, 0.5))
    setup = dj.model.Setup(mesh)
    setup.material("polymer", **POLYMER, **density)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.02, y=-1e-3)
    setup.contact("touch", slave="upper_y0", master="lower_y1", sliding="large")
    return setup.build()


def fields(result):
    """The fields of a static or transient result that do not depend on the solver's path (not its iterations)."""
    return result.displacement, result.reactions, result.contact.force


# ------------------------------------------------------------------------------------------------ 1. the platform
def test_the_platform_of_a_computation():
    """`_devices.platform`: a committed array decides; else the default device of JAX, a ``Device`` or a string (the
    context and ``jax.config``, which take ``"cpu"``, ``"gpu"`` and ``"tpu"``; the plugin names ``"cuda"`` and
    ``"rocm"`` are ``"gpu"``); a tracer under ``jax.jit`` carries no device
    (the default one decides); another platform (a TPU, simulated by its name: nothing is computed under it) raises."""
    cpu = jax.devices("cpu")[0]
    assert _devices.platform((jax.device_put(jnp.ones(2), cpu),)) == "cpu"
    loose = jnp.ones(2)                                         # not committed
    with jax.default_device(cpu):
        assert _devices.platform((loose,)) == "cpu"
        assert _devices.platform({"a": np.ones(2), "b": 1.0, "c": None}) == "cpu"
    with jax.default_device("cpu"):
        assert _devices.platform((loose,)) == "cpu"
    previous = jax.config.jax_default_device
    try:
        jax.config.update("jax_default_device", "cpu")
        assert _devices.platform((loose,)) == "cpu"
    finally:
        jax.config.update("jax_default_device", previous)
    with jax.default_device("gpu"):                             # only read: nothing is computed under it
        assert _devices.platform((loose,)) == "gpu"
    assert [_devices._named(name) for name in ("cpu", "gpu", "cuda", "rocm")] == ["cpu", "gpu", "gpu", "gpu"]
    seen = []

    @jax.jit
    def traced(x):
        seen.append(_devices.platform((x,)))
        return 2.0 * x

    with jax.default_device(cpu):
        traced(loose)
    assert seen == ["cpu"]
    with jax.default_device("tpu"), pytest.raises(ValueError, match="^dyna_jax computes on 'cpu' or 'gpu', got 'tpu': "
                                                                    "put the arrays on a CPU or a GPU"):
        _devices.platform((loose,))


@pytest.fixture(scope="module")
def built_on():
    """The platforms of `_devices.platform` and of a new array when this module builds its fixtures."""
    return _devices.platform(()), next(iter(jnp.zeros(2).devices())).platform


def test_a_module_on_the_cpu_builds_its_fixtures_on_the_cpu(built_on):
    """A module on the CPU (``on_the_cpu`` in its ``pytestmark``) builds its module fixtures on the CPU, also in the
    GPU mode, where pytest sets them up before the fixtures of the first test (`conftest._module_on_the_cpu`). Task
    T01.8: with `on_the_cpu` alone, a module fixture of ``test_equilibrium_increment.py`` factorized its matrix by
    cuDSS, refused by its tests on the CPU, and one of ``test_contact_quadratic.py`` built its structure on the GPU,
    so that the analysis with values of the CPU compiled twice."""
    assert built_on == ("cpu", "cpu")


@pytest.mark.gpu
def test_a_test_marked_gpu_of_a_module_on_the_cpu_runs_on_the_gpu(built_on):
    """The same module fixture: on the CPU; a test marked ``gpu`` of the module gets JAX's default device back (the
    GPU)."""
    assert built_on == ("cpu", "cpu")
    assert _devices.platform(()) == "gpu" and jnp.zeros(2).devices() == {jax.devices("gpu")[0]}


# ---------------------------------------------------------------------------------------------- 2. the table
def test_the_table_is_consistent_and_resolved():
    """Every default of `DEFAULTS` is a path of `PATHS` on both platforms; the preconditioners of the static and
    transient analyses and the methods of the modal one are those of `PATHS` (a choice added without its line fails
    here). ``"auto"`` takes the default, a given choice is kept, the fallback only for ``"auto"`` on the GPU to the
    host; ``places`` moves a path for one call (the factorization by a backend of the device: ``"auto"`` keeps Jacobi
    on the GPU); an unknown choice raises, named by its entry. The texts of `suffix` and `fallback_message`."""
    assert set(_devices.PATHS) == set(_devices.DEFAULTS)
    for operation, paths in _devices.PATHS.items():
        assert paths and set(paths.values()) <= {"device", "host"}, operation
        assert set(_devices.DEFAULTS[operation]) == set(_devices.PLATFORMS), operation
        for platform in _devices.PLATFORMS:
            assert _devices.DEFAULTS[operation][platform] in paths, (operation, platform)
    choices = set(dj.analysis.PRECONDITIONERS) - {"auto"}
    assert set(_devices.PATHS["static_analysis.preconditioner"]) == choices
    assert set(_devices.PATHS["transient_analysis.preconditioner"]) == choices
    assert set(_devices.PATHS["modal_analysis.method"]) == set(dj.analysis.METHODS)

    R, resolved = _devices.Resolved, _devices.resolved
    static = "static_analysis.preconditioner"
    assert resolved(static, "auto", "cpu", entry="static_analysis") == R("factorization", "host", False)
    assert resolved(static, "auto", "gpu", entry="static_analysis") == R("jacobi", "device", False)
    assert resolved(static, "factorization", "gpu", entry="static_analysis") == R("factorization", "host", False)
    assert resolved("modal_analysis.method", None, "gpu", entry="modal_analysis") == R("lobpcg", "device", False)
    assert resolved("modal_analysis.method", None, "cpu", entry="modal_analysis") == R("lanczos", "host", False)
    assert resolved("modal_analysis.method", "dense", "gpu", entry="modal_analysis") == R("dense", "device", False)
    assert resolved("contact.lagrange", "auto", "gpu", entry="static_analysis").fallback
    device = {"factorization": "device"}                             # the factorization by cuDSS
    for operation, entry in ((static, "static_analysis"), ("transient_analysis.preconditioner", "transient_analysis")):
        assert resolved(operation, "auto", "gpu", entry=entry, places=device) == R("jacobi", "device", False)
        assert resolved(operation, "factorization", "gpu", entry=entry, places=device) == \
            R("factorization", "device", False)
    with pytest.raises(ValueError, match=r"^static_analysis: preconditioner='ilu' is not a path of "
                                         r"static_analysis.preconditioner; choose among \('auto', 'factorization', "
                                         r"'jacobi', 'multigrid'\)$"):
        resolved(static, "ilu", "cpu", entry="static_analysis")

    assert _devices.suffix("cpu", R("factorization", "host", False)) == ", on cpu"
    assert _devices.suffix("gpu", R("jacobi", "device", False), None) == ", on gpu"
    assert _devices.suffix("gpu", R("factorization", "host", False)) == ", on gpu, the factorization on the host"
    assert _devices.suffix("gpu", R("jacobi", "device", False), R("kdtree", "host", True)) == \
        ", on gpu, the kdtree on the host"
    assert _devices.suffix("gpu", R("factorization", "host", False), R("kdtree", "host", True)) == \
        ", on gpu, the factorization and the kdtree on the host"
    assert _devices.fallback_message("e", "w", "c", "i") == "e: w has no path on the GPU yet: c; i"


# ----------------------------------------------------------------------------- 3 and 4. the WARNING of a fallback
def test_lagrange_on_a_gpu_falls_back_to_the_host_with_one_warning(caplog, monkeypatch, lagrange):
    """The static analysis of the block pressed by Lagrange multipliers: on the CPU no WARNING; on a GPU (simulated)
    its bordered system is factorized on the host as on the CPU (the refusal before T01.1), one WARNING that says so
    and what to take instead, the INFO message ending with the device, the result equal (exactly: measured 0, the
    same computation; tolerance 1e-12); with ``preconditioner="factorization"`` given too (the bordered system has no
    other path: the preconditioner, which it does not use, is no choice of it)."""
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        expected = fields(dj.analysis.static_analysis(lagrange))
    assert warnings_of(caplog) == []
    assert messages(caplog, STATIC, logging.DEBUG)[-1].endswith("at most 50 steps, on cpu")
    caplog.clear()
    on_a_gpu(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        result = fields(dj.analysis.static_analysis(lagrange))
    [warning] = warnings_of(caplog)
    cudss = backends._usable("cudss")             # installed and loading: the bordered system has a path by cuDSS
    advice = " backend='cudss' (the bordered system factorized on the GPU),"
    assert warning == (
        "static_analysis: the bordered system of the contact 'touch' (method 'lagrange')"
        f"{', with backend=None,' if cudss else ''} has no path on the GPU yet: "
        "it is factorized on the host at every Newton step (its matrix and residual go to the host, the Newton step "
        f"comes back); take{advice if cudss else ''}"
        " method='augmented' (the exact contact to contact_tol, on the GPU), or the CPU "
        "(jax.default_device(jax.devices('cpu')[0]))")
    assert messages(caplog, STATIC, logging.DEBUG)[-1].endswith("50 steps, on gpu, the factorization on the host")
    assert_same(result, expected)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):     # the preconditioner: no choice of the system
        dj.analysis.static_analysis(lagrange, preconditioner="factorization")
    assert len(warnings_of(caplog)) == 1


def test_lagrange_in_a_transient_analysis_on_a_gpu_warns_once(caplog, monkeypatch):
    """Two steps of generalized-alpha of the heavy block pressed by Lagrange multipliers (`HEAVY_PATH`), from its
    static equilibrium: on a GPU (simulated) the same factorization on the host, one WARNING (of the transient
    analysis), the INFO message ending with the device, the result equal (measured 0; tolerance 1e-12); the platform
    read on the start as well as on the structure, the values and the path."""
    structure, path = heavy_block(), HEAVY_PATH
    start = dj.analysis.static_analysis(structure)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        expected = fields(dj.analysis.transient_analysis(structure, None, path, start))
    assert warnings_of(caplog) == []
    caplog.clear()
    read = []

    def gpu(trees):
        read.append(jax.tree.leaves(trees))
        return "gpu"

    monkeypatch.setattr(_devices, "platform", gpu)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        result = fields(dj.analysis.transient_analysis(structure, None, path, start))
    # the platform is read on the start too (committed arrays of a run on the GPU decide)
    assert any(np.shape(a) == start.displacement.shape and np.array_equal(a, start.displacement) for a in read[-1])
    [warning] = warnings_of(caplog)
    assert warning.startswith("transient_analysis: the bordered system of the contact 'touch' (method 'lagrange')"
                              f"{', with backend=None,' if backends._usable('cudss') else ''} {YET}: it "
                              "is factorized on the host at every Newton step of every time step")
    assert "method='augmented' (the exact contact" in warning
    assert messages(caplog, TRANSIENT, logging.DEBUG)[-1].endswith(", on gpu, the factorization on the host")
    assert_same(result, expected)


class _Stop(Exception):
    """Raised in place of the computation, once its settings are resolved and written."""


def _stop(*args, **kwargs):
    raise _Stop


def test_the_search_of_large_sliding_on_a_gpu_warns_once(caplog, monkeypatch, sliding):
    """The block dragged on its base in large sliding: on a GPU (simulated) the search of the candidate facets runs on
    the host, one WARNING for it alone, in the static analysis (``preconditioner="factorization"`` given: honoured
    without WARNING, the INFO message naming both paths of the host; ``"auto"``: Jacobi, on the device) and in the
    transient one (central differences); none on the CPU. The computation itself is replaced (`_Stop`: the WARNING is
    written before it, in Python): its results on the GPU are those of the CPU with the same search (test 8)."""
    from dyna_jax.analysis import static, transient

    monkeypatch.setattr(static, "_equilibrium", _stop)
    monkeypatch.setattr(transient, "_transient", _stop)
    explicit = dj.analysis.transient_settings(scheme="central-difference")
    heavy = sliding_block(rho=1e-3)

    def run():
        for call in (lambda: dj.analysis.static_analysis(sliding, preconditioner="factorization"),
                     lambda: dj.analysis.static_analysis(sliding),
                     lambda: dj.analysis.transient_analysis(heavy, None, {"time": np.array([0.0, STEP])},
                                                            settings=explicit)):
            with pytest.raises(_Stop):
                call()

    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        run()
    assert warnings_of(caplog) == []
    caplog.clear()
    on_a_gpu(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        run()
    search = (f"the search of the candidate facets of the contacts ['touch'] (sliding='large') {YET}: SciPy's k-d tree "
              "runs on the host at the start of every")
    assert warnings_of(caplog, STATIC) == [
        f"static_analysis: {search} increment (the positions of the slaves and of the master facets go to the host, "
        "the candidates come back); keep it, or run on the CPU (jax.default_device(jax.devices('cpu')[0]))"] * 2
    [moving] = warnings_of(caplog, TRANSIENT)
    assert moving.startswith(f"transient_analysis: {search} time step of generalized-alpha, and in central differences "
                             "whenever a slave has moved by half the margin of the search")
    assert [m.rsplit("steps", 1)[1] for m in messages(caplog, STATIC, logging.DEBUG)] == [
        ", on gpu, the factorization and the kdtree on the host", ", on gpu, the kdtree on the host"]
    assert messages(caplog, TRANSIENT, logging.DEBUG)[-1].endswith("start rest, on gpu, the kdtree on the host")


def test_the_modes_on_a_gpu_take_lobpcg_by_default_without_warning(caplog, monkeypatch, beam):
    """``modal_analysis`` of sparse matrices: on the CPU no WARNING; on a GPU (simulated) ``method=None`` takes LOBPCG
    on the device (task T01.4: before it, Lanczos on the host with a WARNING), without WARNING, its eigenvalues within
    4.2e-13 of Lanczos on the CPU and its modes within 7.2e-12 of their largest component (tolerances 1e-9 and 1e-8);
    an explicit ``method="lanczos"`` without WARNING, its INFO message saying where it runs; ``method="dense"``
    neither."""
    _, K, M, _ = beam
    lanczos = dj.analysis.modal_settings(method="lanczos")
    dense = dj.analysis.modal_settings(method="dense")
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        expected = dj.analysis.modal_analysis(K, M, 6)
    assert warnings_of(caplog) == []
    caplog.clear()
    on_a_gpu(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        result = dj.analysis.modal_analysis(K, M, 6)
        dj.analysis.modal_analysis(K, M, 6, settings=lanczos)
        dj.analysis.modal_analysis(K, M, 6, settings=dense)
    assert warnings_of(caplog) == []
    infos = messages(caplog, MODAL, logging.INFO)
    assert [m.rsplit("normalization", 1)[1] for m in infos] == [", on gpu", ", on gpu, the lanczos on the host",
                                                                 ", on gpu"]
    assert "lobpcg (jacobi preconditioner, block 10)" in infos[0]
    np.testing.assert_allclose(result.eigenvalues, expected.eigenvalues, rtol=1e-9)
    np.testing.assert_allclose(result.modes, expected.modes, atol=1e-8 * float(np.abs(expected.modes).max()))


def test_one_warning_under_vmap_and_jit(caplog, monkeypatch, beam, lagrange):
    """The WARNING is written in Python, before the compiled program: once under ``jax.vmap`` over 3 cases (the
    penalties of the pressed block), once under a ``jax.jit`` of the user called twice (one trace); the cases equal
    those of the CPU (measured 0; tolerance 1e-12). Without fallback (``preconditioner="factorization"`` given on the
    GPU, a structure without contact) none."""
    penalties = jnp.array([0.1, 1.0, 10.0])

    def swept(structure, c):
        return dj.analysis.static_analysis(structure, {"touch.penalty": c}).displacement

    expected = jax.vmap(swept, in_axes=(None, 0))(lagrange, penalties)
    on_a_gpu(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):
        result = jax.vmap(swept, in_axes=(None, 0))(lagrange, penalties)
    assert len(warnings_of(caplog)) == 1
    assert_same(result, expected)
    caplog.clear()
    once = jax.jit(swept)
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):
        once(lagrange, 1.0)
        once(lagrange, 10.0)
    assert len(warnings_of(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        dj.analysis.static_analysis(beam[0], preconditioner="factorization")
    assert warnings_of(caplog) == []
    assert messages(caplog, STATIC, logging.DEBUG)[-1].endswith(", on gpu, the factorization on the host")


# ------------------------------------------------------------------------------------------------ 5. the refusals
def test_the_refusals_keep_their_sense_in_one_format(monkeypatch, beam, lagrange):
    """``"<entry>: <what is refused> <why>; <what to do>"``: an unknown preconditioner, ``backend=`` with Jacobi,
    ``backend=`` where ``"auto"`` takes Jacobi (a GPU, simulated), Jacobi with the Lagrange multipliers (static and
    transient); another platform than the CPU and the GPU, raised by `_devices.platform`, which every entry reads."""
    structure, K, M, _ = beam
    t = {"time": jnp.array([0.0, STEP])}
    with pytest.raises(ValueError, match=r"^static_analysis: preconditioner='ilu' unknown; choose among"):
        dj.analysis.static_analysis(structure, preconditioner="ilu")
    with pytest.raises(ValueError, match=r"^transient_settings: preconditioner='ilu' unknown; choose among"):
        dj.analysis.transient_settings(preconditioner="ilu")
    with pytest.raises(ValueError, match=r"^static_analysis: backend is the solver of the factorization: it has no "
                                         r"use with preconditioner='jacobi'; give no backend, or "
                                         r"preconditioner='factorization'$"):
        dj.analysis.static_analysis(structure, preconditioner="jacobi", backend="superlu")
    for method, entry in ((dj.analysis.static_analysis, "static_analysis"),
                          (lambda s, **k: dj.analysis.transient_analysis(heavy_block(), None, t, settings=(
                              dj.analysis.transient_settings(**k))), "transient_analysis")):
        with pytest.raises(ValueError, match=f"^{entry}: the contact 'touch' is of method 'lagrange': "
                                             "preconditioner='jacobi' is refused, its bordered system being factorized "
                                             r"at every Newton step \(nothing to precondition\); take 'auto' or "
                                             "'factorization'$"):
            method(lagrange, preconditioner="jacobi")
    with monkeypatch.context() as patch:
        on_a_gpu(patch)
        with pytest.raises(ValueError, match="^static_analysis: backend='superlu' is the solver of the factorization, "
                                             "but the computation runs on gpu, where preconditioner='auto' takes "
                                             r"'jacobi'; give preconditioner='factorization' \(the factorization on "
                                             r"the host\), or no backend$"):
            dj.analysis.static_analysis(structure, backend="superlu")
        with pytest.raises(ValueError, match="^transient_analysis: backend='superlu' is the solver of the "
                                             "factorization, but the computation runs on gpu"):
            dj.analysis.transient_analysis(structure, None, t, settings=dj.analysis.transient_settings(
                backend="superlu"))

    def tpu(trees):
        raise ValueError("dyna_jax computes on 'cpu' or 'gpu', got 'tpu'")

    monkeypatch.setattr(_devices, "platform", tpu)
    for call in (lambda: dj.analysis.static_analysis(structure),
                 lambda: dj.analysis.transient_analysis(structure, None, t),
                 lambda: dj.analysis.modal_analysis(K, M, 2)):
        with pytest.raises(ValueError, match="got 'tpu'"):
            call()


# --------------------------------------------------------------------------------------------------- the GPU
#: The figures of the tests of the GPU, measured on 28/11 (V100S at 0 % before the runs, the machine under a load of 37
#: on 40 cores: other sessions' tests), first call (its compilation included) / second call, CPU then GPU, with the
#: deterministic scatter-adds of the GPU mode of the tests (pessimistic for the GPU).


def scaled(arrays):
    """Each array over its largest |value|: the deviations of the GPU relative to the size of the field (the components
    near zero of a field differ by its round-off, not by theirs)."""
    return tuple(a / jnp.max(jnp.abs(a)) for a in arrays)


@pytest.mark.gpu
def test_lagrange_on_the_gpu_equals_the_cpu(caplog):
    """7. The block pressed by Lagrange multipliers on the GPU (its bordered system factorized on the host) equals the
    CPU: the static analysis (displacement, reactions, contact forces: 7.6e-16, 7.8e-16 and 2.1e-15 of their largest
    value) and two steps of generalized-alpha from its equilibrium (8.7e-16, 2.5e-15, 2.1e-15), tolerance 1e-10; one
    WARNING per call on the GPU, none on the CPU. The static analysis 1.31 s / 4.9 ms on the CPU, 2.93 s / 8.8 ms on
    the GPU; the transient 7.9 s / 17 ms and 18.2 s / 29 ms (the start included)."""
    structure = pressed_block(method="lagrange")[1]
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):
        gpu_equals_cpu(lambda: scaled(fields(dj.analysis.static_analysis(structure))), rtol=0.0, atol=1e-10)
    assert len(warnings_of(caplog, STATIC)) == 2                # run_on calls twice on the GPU
    heavy = heavy_block()

    def moved():
        start = dj.analysis.static_analysis(heavy)
        return scaled(fields(dj.analysis.transient_analysis(heavy, None, HEAVY_PATH, start)))

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):
        gpu_equals_cpu(moved, rtol=0.0, atol=1e-10)
    assert len(warnings_of(caplog, TRANSIENT)) == 2             # the transient's; its start, on the GPU, the static's


@pytest.mark.gpu
@pytest.mark.slow
def test_large_sliding_on_the_gpu_equals_the_cpu(caplog, sliding):
    """8. The block dragged in large sliding: on the GPU Jacobi with the search on the host, on the CPU the
    factorization with the same search, equal (displacement, reactions, contact forces: 5.0e-11, 8.7e-10 and 3.3e-10 of
    their largest value; tolerance 1e-7: Jacobi's Newton stops at tol, as ``test_contact.py``); one WARNING per call on
    the GPU (the search). Slow: 33.7 s / 119 ms on the CPU, 69 s / 303 ms on the GPU (the compilation of large
    sliding)."""
    with caplog.at_level(logging.WARNING, logger="dyna_jax"):
        gpu_equals_cpu(lambda: scaled(fields(dj.analysis.static_analysis(sliding))), rtol=0.0, atol=1e-7)
    assert len(warnings_of(caplog, STATIC)) == 2
    assert all("search of the candidate facets" in m for m in warnings_of(caplog, STATIC))


@pytest.mark.gpu
def test_the_modes_on_the_gpu_equal_the_cpu(caplog, beam):
    """9. The 6 modes of the cantilever on the GPU equal the CPU, without a WARNING: the default (LOBPCG on the GPU,
    Lanczos on the CPU), Lanczos (on the host on both) and the dense method (on the GPU); tolerances 1e-10 on the
    eigenvalues and 1e-8 on the modes, both over their largest value, signs fixed. Measured (11/12, deterministic
    operations): the default 9.8e-15 and 2.8e-11 (0.98 s / 25 ms on the CPU, 4.95 s / 128 ms on the GPU), Lanczos
    3.5e-18 and 1.1e-16 (32 / 24 ms, 30 / 28 ms), dense 9.6e-14 and 3.8e-12 (1.98 s / 49 ms, 4.15 s / 64 ms)."""
    _, K, M, _ = beam
    for method in (None, "lanczos", "dense"):
        settings = dj.analysis.modal_settings(method=method)

        def modes(K, M):
            return scaled(dj.analysis.modal_analysis(K, M, 6, settings=settings)[:2])

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dyna_jax"):
            gpu_equals_cpu(lambda K, M: modes(K, M)[0], K, M, rtol=0.0, atol=1e-10)
            gpu_equals_cpu(lambda K, M: modes(K, M)[1], K, M, rtol=0.0, atol=1e-8)
        assert not warnings_of(caplog, MODAL)


@pytest.mark.gpu
def test_the_pattern_finds_a_result_left_on_the_host():
    """10. `gpu_equals_cpu` on a pure JAX function: its result on the GPU, equal (measured 0); a function that returns a
    NumPy array (a result left on the host) fails the pattern."""
    x = jnp.linspace(0.0, 1.0, 5)
    times = gpu_equals_cpu(jnp.sin, x, rtol=1e-15)
    assert times["gpu"].result.devices() == {jax.devices("gpu")[0]}
    with pytest.raises(AssertionError, match="not a JAX array: a result left on the host"):
        gpu_equals_cpu(lambda x: np.asarray(jnp.sin(x)), x, rtol=1e-15)
