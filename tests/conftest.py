"""Make the out-of-library mesh generators (meshes/) and oracles (oracle/) importable from the tests; skip slow
tests; keep JAX on the CPU; probe the off-screen rendering before the tests that render.

Tests marked ``slow`` (real data, large files) run with ``--slow`` or ``DYNA_JAX_SLOW=1``; tests marked
``gpu`` only with ``DYNA_JAX_GPU=1``. Tests on
the real use cases also need ``HYTWIN_USECASES`` (folder holding ``static_bolt/``,
``structural_dynamic/``...); without it they are skipped with the reason. The tests against the matrices that
ANSYS exported for the pin-disc of the author's thesis need ``HYTWIN_PINDISC``, the folder holding ``ansys/model.cdb``,
``full/K.npz``, ``full/M.npz`` and ``model_info.npz`` (``simulation/data/macro`` of the main clone, untracked).
The test of case 48 of the thesis (``test_cea.py``, its complex eigenvalue analysis) also needs
``HYTWIN_PINDISC_REFERENCE``, the folder of the reference results of the thesis that holds ``case48_reference.npz``
and ``results/macro/case_00048/`` (``~/prototypes/pindisc_transient/reference``, read only, in
``~/.config/dyna_jax/env`` on this machine, required by ``tools/check.sh --full``); without either it is skipped
with the reason.
A test on real data skips with a reason that names its variable (``HYTWIN_...``): under ``DYNA_JAX_REAL_DATA=1``
(``tools/check.sh --full``) such a skip is a failure instead, whose message names ``~/.config/dyna_jax/env``.

The tests that fail on main in the GPU mode, known and not fixed yet, are listed in ``tests/known_failures.toml``
(their reason and the task that saw them). Under ``DYNA_JAX_GPU=1`` each is marked ``xfail(strict=False)``: the run
is green with them alone, red on any other failure, and its summary says how many still fail and which passed (to
remove from the file; decision ``docs/decisions/2026-12-03-check-receipts.md``).

Tests marked ``render`` render with VTK off screen (pyvista, through EGL on this server). A failed render is
not an exception: VTK aborts and takes the whole pytest process with it (no verdict at all). Before the first
``render`` test that is going to run, a probe renders a sphere in a **subprocess** (``_probe_render``, ported
from hytwin's ``tests/conftest.py``); if it fails (non-zero exit, signal, timeout), every ``render`` test is
skipped with the cause. The verdict is kept for the session, and the probe does not run when no ``render``
test is selected. Only the tests that render carry the marker.

The tests run on the CPU (``JAX_PLATFORMS=cpu``) unless ``DYNA_JAX_GPU=1`` (``tools/check.sh --gpu``), the
one switch: a ``JAX_PLATFORMS`` already in the environment is overwritten (``JAX_PLATFORMS=cuda,cpu pytest``
runs on the CPU). With the switch, they run on the GPU, the CPU still available (``cuda,cpu``), with XLA's
deterministic GPU operations (its scatter-adds are otherwise atomic and unordered, and the tests that
compare two runs bit for bit differ at round-off). JAX never preallocates the GPU memory here
(``XLA_PYTHON_CLIENT_PREALLOCATE=false``): the GPU is shared by the sessions and the app's server
(``docs/decisions/2026-11-20-gpu.md``). All are set before anything imports jax.

The modules whose checks to round-off assume the factorization path of the equilibrium (`test_contact.py`,
`test_hertz.py`) stay on the CPU in the GPU mode but for their tests marked ``gpu`` (fixture `on_the_cpu`), their
module fixtures included (`_module_on_the_cpu`).

Each test module releases the programs it compiled when it ends (``jax.clear_caches``): every XLA
executable keeps memory mappings, and the whole suite in one pytest process would otherwise exceed the
kernel's limit (``vm.max_map_count``, 65 530 here) and abort in a compilation. Within a module, a budget does the
same before a test (`MappingsBudget`, decision ``docs/decisions/2026-11-30-check-watchdog.md``): a process that holds
more than `MAPS_BUDGET` mappings (``DYNA_JAX_MAPS_BUDGET``) releases JAX's compiled programs first and says so (an
INFO of the logger ``tests.conftest``, in the captured log of a test that fails). The summary gives the peak of the
mappings at the end of a test, and the number of releases, per run (under ``-q`` too).

In several processes, a process of tests that dies (``node down``: an abort, most often XLA at the limit of the
mappings) is not replaced (``tools/check.sh`` passes ``--max-worker-restart 0``: a replacement could wait without end,
pytest-xdist 3.8.0), and the summary says which test it ran, on which process, how many tests were not run and what
to do (`WorkerDeaths`); the run then fails even if no test failed.

In several processes (``tools/check.sh --jobs N``: pytest-xdist, ``-n N --dist loadgroup``), a unit of work is
a whole test module, so that its module caches are computed once, but for the tests marked ``gpu`` and those
marked ``render``: each of these two groups is one unit (``pytest.mark.xdist_group``), run in series by one
process (the GPU tests compare the GPU with the CPU, some of them in time; EGL renders fail at times side by
side). The module fixtures that such a test uses are computed again in that process (39 s at most in the quick
suite: ``test_contact_view.py``, ``test_transient_view.py``...). The units start longest first, by the time of
their module in ``tools/test_durations.json`` (decision ``docs/decisions/2026-11-28-parallel-check.md``). In one
process nothing changes: same tests, same order.

JAX's persistent compilation cache is on for the tests (decision ``docs/decisions/2026-11-28-compile-cache.md``):
JAX writes each program it compiles in `COMPILE_CACHE` (``JAX_COMPILATION_CACHE_DIR``), one folder shared by the
checkouts (other code gives other keys), and a later test module or process that compiles the same program reads
it back (``jax.clear_caches`` leaves the disk alone). The tracing and the lowering are not kept: only XLA's
compilation. Every program is written, however fast it compiled (``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS``,
`COMPILE_CACHE_MIN_SECONDS`). Both are defaults (``os.environ.setdefault``): a value in the environment wins, and
``JAX_ENABLE_COMPILATION_CACHE=false`` (``tools/check.sh --no-compile-cache``) turns the cache off. JAX bounds the
folder only with the package filelock and a maximal size, and then scans the whole folder at every write (0.8 s at
20 000 entries): instead, a session that finds JAX's entries of the folder above ``DYNA_JAX_COMPILE_CACHE_MAX_GB``
(default `COMPILE_CACHE_MAX_GB`) deletes them first and says so (`guard_compile_cache`). It then deletes the
entries written since the last session that cannot be read back (`repair_compile_cache`: a process stopped while
JAX wrote one, which JAX would otherwise warn about and compile again at every run).
"""
import importlib.util
import json
import logging
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

#: The folder of JAX's persistent compilation cache of the tests, unless ``JAX_COMPILATION_CACHE_DIR`` is set.
COMPILE_CACHE = Path.home() / ".cache" / "dyna_jax" / "jax-compilation-cache"
#: JAX writes a program only if it compiled for at least so many seconds (its default: 1): most programs of the tests
#: compile in less, and each is read back faster than compiled (the decision).
COMPILE_CACHE_MIN_SECONDS = "0"
#: Beyond so many GB (``DYNA_JAX_COMPILE_CACHE_MAX_GB`` otherwise), a session starts by deleting JAX's entries.
COMPILE_CACHE_MAX_GB = 20.0
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(COMPILE_CACHE))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", COMPILE_CACHE_MIN_SECONDS)

if os.environ.get("DYNA_JAX_GPU") == "1":
    os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_deterministic_ops" not in flags:
        os.environ["XLA_FLAGS"] = f"{flags} --xla_gpu_deterministic_ops=true".strip()
else:
    os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                  # verification/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "meshes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oracle"))     # the oracles written by hand
sys.path.insert(0, str(Path(__file__).resolve().parent))      # helpers, from tests/exchange too


def compile_cache_enabled() -> bool:
    """False when ``JAX_ENABLE_COMPILATION_CACHE`` says no (the false values of JAX's boolean options)."""
    return os.environ.get("JAX_ENABLE_COMPILATION_CACHE", "true").strip().lower() not in ("0", "false", "f", "n",
                                                                                           "no", "off")


#: The sub-folder where JAX keeps the autotuning of the GPU next to its entries
#: (``jax_persistent_cache_enable_xla_caches``).
AUTOTUNE_FOLDER = "xla_gpu_per_fusion_autotune_cache_dir"
#: The marker of the last check of the entries (`repair_compile_cache`): the time it started, its time of modification.
CHECKED = ".dyna_jax-checked"


def _names(folder: Path) -> list[str]:
    """The names in ``folder``, none if another process deleted it meanwhile (the folder is shared)."""
    try:
        return os.listdir(folder)
    except FileNotFoundError:
        return []


def _size(path) -> int:
    """The size of a file, 0 if another process deleted it meanwhile."""
    try:
        return os.stat(path).st_size
    except FileNotFoundError:
        return 0


def guard_compile_cache(folder, max_gb: float) -> str | None:
    """Delete the entries of JAX's compilation cache in ``folder`` when they hold more than ``max_gb`` GB, and say
    so; None otherwise (also without the folder, or with an empty name). Only what JAX writes there: the files
    ``*-cache`` (an entry: one program) and ``*-atime`` and the autotuning of the GPU (`AUTOTUNE_FOLDER`), nothing
    else of a folder given by mistake. All of them: JAX keeps no access time without filelock, so there is no least
    recently used entry to evict first; the next compilations fill the folder again. A file that another session
    deletes meanwhile (the folder is shared) is passed over."""
    if not str(folder).strip() or not Path(folder).is_dir():
        return None
    folder = Path(folder)
    files = [folder / name for name in _names(folder) if name.endswith(("-cache", "-atime"))]
    tuned = [Path(top) / name for top, _, names in os.walk(folder / AUTOTUNE_FOLDER) for name in names]
    held = sum(_size(path) for path in files + tuned)
    if held <= max_gb * 2**30:
        return None
    for path in files:
        path.unlink(missing_ok=True)
    shutil.rmtree(folder / AUTOTUNE_FOLDER, ignore_errors=True)
    entries = sum(path.name.endswith("-cache") for path in files)
    return (f"JAX's compilation cache {folder} held {held / 2**30:.1f} GB, more than {max_gb:g} GB "
            f"(DYNA_JAX_COMPILE_CACHE_MAX_GB): its {entries} entries deleted"
            + (f", and {len(tuned)} files of the autotuning of the GPU" if tuned else ""))


def _readable(data: bytes) -> bool:
    """False for an entry that JAX could not read back: empty, or a zlib stream that does not end or is broken (JAX
    compresses its entries by zlib without the package zstandard). Another stream (zstandard) is not checked."""
    if not data:
        return False
    if data[:1] != b"\x78":                                          # the first byte of a zlib stream
        return True
    stream = zlib.decompressobj()
    try:
        stream.decompress(data)
    except zlib.error:
        return False
    return stream.eof


def repair_compile_cache(folder) -> list[str]:
    """Delete the entries of ``folder`` written since the last check that cannot be read back (`_readable`), and give
    their names. Without filelock JAX writes an entry in one ``write_bytes`` and never writes a key again: a process
    stopped while it wrote (TaskStop, a timeout, Ctrl-C) would leave a truncated entry that every later process warns
    about and compiles again. The last check is the time of modification of `CHECKED`, set to the time this one
    started: an entry written during it is checked by the next one (an entry still being written by another session
    and deleted here is only compiled and written again later). The first check reads every entry."""
    if not str(folder).strip() or not Path(folder).is_dir():
        return []
    folder = Path(folder)
    marker = folder / CHECKED
    try:
        since = marker.stat().st_mtime
    except FileNotFoundError:
        since = 0.0
    started = time.time()
    deleted = []
    for name in _names(folder):
        path = folder / name
        if not name.endswith("-cache"):
            continue
        try:
            if path.stat().st_mtime < since:
                continue
            data = path.read_bytes()
        except (FileNotFoundError, IsADirectoryError):
            continue
        if not _readable(data):
            path.unlink(missing_ok=True)
            deleted.append(name)
    marker.touch()
    os.utime(marker, (started, started))
    return deleted


def compile_cache_max_gb() -> float:
    """``DYNA_JAX_COMPILE_CACHE_MAX_GB`` (`COMPILE_CACHE_MAX_GB` when unset or empty); anything but a number >= 0
    stops the session with that message (``pytest.UsageError``, exit 4)."""
    text = os.environ.get("DYNA_JAX_COMPILE_CACHE_MAX_GB", "").strip()
    if not text:
        return COMPILE_CACHE_MAX_GB
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not value >= 0.0:
        raise pytest.UsageError(f"DYNA_JAX_COMPILE_CACHE_MAX_GB={text!r}: expected a number of GB >= 0 (default "
                                f"{COMPILE_CACHE_MAX_GB:g})")
    return value


def pytest_sessionstart(session):
    """The guard of the size of the compilation cache, then the check of its new entries, once per session (not in
    the processes of pytest-xdist); each says what it deleted."""
    if hasattr(session.config, "workerinput") or not compile_cache_enabled():
        return
    folder = os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
    messages = [guard_compile_cache(folder, compile_cache_max_gb())]
    deleted = repair_compile_cache(folder)
    if deleted:
        messages.append(f"JAX's compilation cache {folder}: {len(deleted)} entries that could not be read back "
                        f"deleted (a process stopped while it wrote them)")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    for message in filter(None, messages):
        if reporter is not None:
            reporter.write_line(message)
        else:
            print(message, file=sys.stderr)


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_programs():
    yield
    import gc

    import jax
    jax.clear_caches()
    gc.collect()


#: The memory mappings that a test process may hold before a test (``DYNA_JAX_MAPS_BUDGET`` otherwise): beyond, it
#: releases JAX's compiled programs first. The kernel's limit per process is ``vm.max_map_count`` (65 530 here): the
#: budget leaves the room of the largest test that does not release them itself (34 342 measured, 30/11:
#: ``test_equilibrium_increment.py``, large sliding), and 6 000 more (decision
#: ``docs/decisions/2026-11-30-check-watchdog.md``).
MAPS_BUDGET = 25_000
_log = logging.getLogger("tests.conftest")
_log.setLevel(logging.INFO)                     # its INFO reach pytest's captured log (the root stays at WARNING)


def memory_mappings() -> int | None:
    """The memory mappings of this process (the lines of ``/proc/self/maps``), None without ``/proc``. 0.8 ms at
    2 000 of them, 27 ms at 40 000, 46 ms at 60 000 (measured)."""
    try:
        with open("/proc/self/maps", "rb") as file:
            return file.read().count(b"\n")
    except OSError:
        return None


def max_map_count() -> int | None:
    """The kernel's limit of memory mappings per process (``/proc/sys/vm/max_map_count``), None without it."""
    try:
        return int(Path("/proc/sys/vm/max_map_count").read_text())
    except (OSError, ValueError):
        return None


def maps_budget() -> int:
    """``DYNA_JAX_MAPS_BUDGET`` (`MAPS_BUDGET` when unset or empty); anything but an integer >= 0 stops the session
    with that message (``pytest.UsageError``, exit 4)."""
    text = os.environ.get("DYNA_JAX_MAPS_BUDGET", "").strip()
    if not text:
        return MAPS_BUDGET
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise pytest.UsageError(f"DYNA_JAX_MAPS_BUDGET={text!r}: expected a number of memory mappings >= 0 (default "
                                f"{MAPS_BUDGET})")
    return value


class MappingsBudget:
    """The memory mappings of a test process. Before a test (`before`), over ``budget``: ``jax.clear_caches()`` and
    ``gc.collect()``, and an INFO that names the test and the counts before and after. At the end of a test (`after`,
    before its fixtures end): the peak and its test. Nothing before JAX is imported (it is never imported here) nor
    without ``/proc``."""

    def __init__(self, budget: int):
        self.budget, self.peak, self.test, self.releases = budget, 0, "", 0

    def before(self, nodeid: str) -> None:
        if "jax" not in sys.modules:
            return
        count = memory_mappings()
        if count is None or count <= self.budget:
            return
        import gc

        sys.modules["jax"].clear_caches()
        gc.collect()
        self.releases += 1
        _log.info("%s: %d memory mappings, over the budget of %d (DYNA_JAX_MAPS_BUDGET): JAX's compiled programs "
                  "released, %s left", nodeid, count, self.budget, memory_mappings())

    def after(self, nodeid: str) -> None:
        if "jax" not in sys.modules:
            return
        count = memory_mappings()
        if count is not None and count > self.peak:
            self.peak, self.test = count, nodeid

    def output(self) -> dict:
        """What a process of pytest-xdist sends to the controller (``workeroutput``)."""
        return {"peak": self.peak, "test": self.test, "releases": self.releases, "budget": self.budget}


_MAPS = pytest.StashKey[MappingsBudget]()


def pytest_configure(config):
    """The budget of memory mappings of this process; the report of the runs (`WorkerDeaths`) in the controller of
    pytest-xdist or the single process, not in its workers."""
    config.stash[_MAPS] = MappingsBudget(maps_budget())
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(WorkerDeaths(config), "dyna_jax_worker_deaths")
        if os.environ.get("DYNA_JAX_GPU") == "1":
            config.pluginmanager.register(KnownFailures(), "dyna_jax_known_failures")


@pytest.hookimpl(tryfirst=True)                 # before the fixtures of the test end
def pytest_runtest_teardown(item, nextitem):
    item.config.stash[_MAPS].after(item.nodeid)


def pytest_sessionfinish(session):
    """A worker of pytest-xdist sends its peak of memory mappings to the controller."""
    if hasattr(session.config, "workeroutput"):
        session.config.workeroutput["dyna_jax_maps"] = session.config.stash[_MAPS].output()


@pytest.fixture
def on_the_cpu(request):
    """JAX's default device set to the CPU for the test, also in the GPU mode (``DYNA_JAX_GPU=1``), unless the
    test is marked ``gpu``. For the modules whose checks to round-off (1e-10) assume the factorization path of
    `analysis.static_analysis`: on the GPU ``preconditioner="auto"`` takes Jacobi, whose Newton stops at
    ``tol`` (measured in that mode: test_contact.py's exact cases at 1e-9, its finite differences at 4e-6,
    test_hertz.py's balance at 3e-8), and XLA's deterministic scatter-adds make it 4 to 6 times slower. The
    tests marked ``gpu`` compare the GPU with the CPU: they get JAX's default device back, also inside a module on
    the CPU (`_module_on_the_cpu`). Use with ``pytestmark = pytest.mark.usefixtures("on_the_cpu")``: the module
    fixtures then run on the CPU too. Asked by a class or a test only, it leaves the module fixtures on JAX's default
    device (the GPU in the GPU mode)."""
    import jax
    device = None if request.node.get_closest_marker("gpu") is not None else jax.devices("cpu")[0]
    with jax.default_device(device):
        yield


def _on_the_cpu_module(module) -> bool:
    """Whether the test module asks for `on_the_cpu` for all its tests (``pytestmark``)."""
    return any("on_the_cpu" in mark.args for mark in module.iter_markers("usefixtures"))


@pytest.fixture(autouse=True, scope="module")
def _module_on_the_cpu(request):
    """In the GPU mode, JAX's default device set to the CPU for the whole of a module that runs on the CPU
    (``pytestmark = pytest.mark.usefixtures("on_the_cpu")``), its module fixtures included. pytest sets up the
    fixtures of a module before those of its first test, so that `on_the_cpu` alone left them on the GPU: a
    factorization of cuDSS built by a module fixture was refused in a test that runs on the CPU, a jitted analysis
    called with arrays of both devices compiled twice, a stiffness assembled on the GPU changed bits from one process
    to the next (task T01.8, 03/12/2026; ``test_pardiso.py`` and ``test_devices.py`` built theirs on the CPU by hand
    before). Autouse and of the module's scope, it is set up before the module's own fixtures (pytest orders the
    autouse fixtures first within a scope)."""
    if os.environ.get("DYNA_JAX_GPU") != "1" or not _on_the_cpu_module(request.node):
        yield
        return
    import jax
    with jax.default_device(jax.devices("cpu")[0]):
        yield


#: Timeout of the render probe. It takes 1.1 s here (three runs, pyvista's import included); 60 s only cut a render
#: that hangs, never a slow but possible one.
RENDER_PROBE_TIMEOUT = 60.0

#: The smallest off-screen render on the path of the viewer's images: ``Plotter(off_screen=True)``, a mesh,
#: ``screenshot``. No core file (RLIMIT_CORE at 0): the failure is expected where there is no rendering.
_RENDER_PROBE = r"""
import sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import pyvista as pv
pv.OFF_SCREEN = True
plotter = pv.Plotter(off_screen=True, window_size=(64, 64))
plotter.add_mesh(pv.Sphere())
plotter.screenshot(sys.argv[1])
plotter.close()
"""

_RENDER = pytest.StashKey[str | None]()


def _probe_render(timeout: float = RENDER_PROBE_TIMEOUT, code: str = _RENDER_PROBE) -> str | None:
    """``None`` if an off-screen render succeeds in a subprocess, else the reason. ``code`` (a script that
    writes the image named by its first argument) is a parameter for the tests of the probe.

    A subprocess, because the failure is not an exception: VTK calls ``abort`` and the pytest process would
    die with the test.
    """
    with tempfile.TemporaryDirectory(prefix="dyna_jax_render_probe_") as folder:
        target = Path(folder) / "probe.png"
        try:
            done = subprocess.run([sys.executable, "-c", code, str(target)], cwd=folder, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"no off-screen VTK rendering: the probe rendered nothing in {timeout:.0f} s"
        if done.returncode == 0 and target.is_file() and target.stat().st_size > 0:
            return None
    if done.returncode < 0:
        try:
            cause = f"killed by {signal.Signals(-done.returncode).name}"
        except ValueError:
            cause = f"killed by signal {-done.returncode}"
    elif done.returncode:
        cause = f"exit code {done.returncode}"
    else:
        cause = "no image written"
    lines = [line.strip() for line in (done.stderr or "").splitlines() if line.strip()]
    if lines:
        cause += f"; {lines[-1][:200]}"
    return f"no off-screen VTK rendering (probe in a subprocess {cause})"


def _render_verdict(config) -> str | None:
    """The verdict of the probe, computed at the first ``render`` test, then kept; without pyvista, that reason
    (the probe would fail on its import and blame the display)."""
    if _RENDER not in config.stash:
        if importlib.util.find_spec("pyvista") is None:
            config.stash[_RENDER] = "pyvista is not installed (extra view of pyproject.toml)"
        else:
            config.stash[_RENDER] = _probe_render()
    return config.stash[_RENDER]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """The budget of memory mappings (`MappingsBudget`), then the render probe before a ``render`` test, both ahead
    of the test's fixtures (``tryfirst``): a skip raised here stops the setup, and the test is reported skipped
    before it renders anything."""
    item.config.stash[_MAPS].before(item.nodeid)
    if item.get_closest_marker("render") is not None and item.get_closest_marker("skip") is None:
        reason = _render_verdict(item.config)                     # a test already skipped needs no probe
        if reason is not None:
            pytest.skip(reason)


@pytest.fixture
def plotters():
    """pyvista, for a test that renders; the test checks that it left open no plotter that was not open before it
    (``test_render.py``, ``test_view_style.py``)."""
    pv = pytest.importorskip("pyvista")
    from pyvista.plotting.plotter import _ALL_PLOTTERS

    before = set(_ALL_PLOTTERS)
    yield pv
    assert set(_ALL_PLOTTERS) <= before, "a plotter was left open"


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", help="run the tests marked slow")


#: The markers whose tests form one unit of work each in several processes, run in series by one process: the GPU
#: tests (they compare the GPU with the CPU, some of them in time; with ``--gpu --jobs N`` every process has its own
#: CUDA context all the same), the off-screen renders (EGL fails at times side by side).
SERIAL_GROUPS = ("gpu", "render")
#: The test modules (paths from the root) whose tests may be spread over several processes, one unit of work per
#: test: only a module without a costly module cache gains from it. None measured worth it (the decision).
SPLIT_MODULES: frozenset[str] = frozenset()
#: Seconds per test module of a serial ``--slow`` run (``tools/test_durations.py``): the longest units start first.
DURATIONS = Path(__file__).resolve().parents[1] / "tools" / "test_durations.json"


def _serial_group(item) -> str | None:
    """The group of `SERIAL_GROUPS` that the test belongs to, or ``None``."""
    return next((name for name in SERIAL_GROUPS if item.get_closest_marker(name) is not None), None)


def _module(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


def _unit(item) -> str:
    """The unit of work of a test in several processes: its serial group, else its module, else (a module of
    `SPLIT_MODULES`) the test itself. The scheduler of `pytest_xdist_make_scheduler` cuts the same units."""
    module = _module(item.nodeid)
    return _serial_group(item) or (item.nodeid if module in SPLIT_MODULES else module)


def _longest_first(items, durations: dict[str, float]) -> None:
    """Sort the tests in place by unit of work (`_unit`), the longest expected first, the tests of a unit in their
    order. A test costs the time of its module over the number of its tests that are not skipped at collection (a
    module unknown to `durations`: the median module); a skipped one costs nothing."""
    skipped = [item.get_closest_marker("skip") is not None for item in items]
    counts = Counter(_module(item.nodeid) for item, skip in zip(items, skipped) if not skip)
    median = statistics.median(durations.values()) if durations else 0.0
    cost, first = defaultdict(float), {}
    for index, (item, skip) in enumerate(zip(items, skipped)):
        unit, module = _unit(item), _module(item.nodeid)
        first.setdefault(unit, index)
        if not skip:
            cost[unit] += durations.get(module, median) / counts[module]
    order = {id(item): (-cost[_unit(item)], first[_unit(item)], index) for index, item in enumerate(items)}
    items.sort(key=lambda item: order[id(item)])


@pytest.hookimpl(tryfirst=True)          # before pytest-xdist reads the groups (its own modifyitems)
def pytest_collection_modifyitems(config, items):
    slow = config.getoption("--slow") or os.environ.get("DYNA_JAX_SLOW") == "1"
    gpu = os.environ.get("DYNA_JAX_GPU") == "1"
    skip_slow = pytest.mark.skip(reason="slow test: pass --slow or set DYNA_JAX_SLOW=1")
    skip_gpu = pytest.mark.skip(reason="GPU test: set DYNA_JAX_GPU=1 (tools/check.sh --gpu)")
    known = known_failures() if gpu else {}
    for item in items:
        if "slow" in item.keywords and not slow:
            item.add_marker(skip_slow)
        if "gpu" in item.keywords and not gpu:
            item.add_marker(skip_gpu)
        if item.nodeid in known:
            item.add_marker(pytest.mark.xfail(reason=known[item.nodeid], strict=False))
        group = _serial_group(item)
        if group is not None:
            item.add_marker(pytest.mark.xdist_group(group))
    if hasattr(config, "workerinput") and config.getvalue("loadgroup"):     # an xdist worker of --dist loadgroup
        durations = json.loads(DURATIONS.read_text()) if DURATIONS.is_file() else {}
        _longest_first(items, durations)          # the same order in every worker: the controller checks it


#: The known failures of the GPU mode: ``[[gpu]]`` tables of ``test`` (the pytest id), ``reason``, ``seen_by``.
KNOWN_FAILURES = Path(__file__).resolve().parent / "known_failures.toml"
#: The start of the reason of their xfail, by which the summary finds them.
KNOWN = "known failure of the GPU mode"


def known_failures(path: Path = KNOWN_FAILURES) -> dict[str, str]:
    """The known failures of the GPU mode: pytest id -> the reason of its xfail; none without the file."""
    if not path.is_file():
        return {}
    import tomllib
    return {entry["test"]: f"{KNOWN} (tests/known_failures.toml, seen by {entry['seen_by']}): {entry['reason']}"
            for entry in tomllib.loads(path.read_text()).get("gpu", [])}


class KnownFailures:
    """In the GPU mode, in the controller of pytest-xdist or the single process: how many known failures still fail,
    and those that passed (fixed: to remove from the file)."""

    def __init__(self):
        self.failing, self.fixed = set(), set()

    def pytest_runtest_logreport(self, report):
        if not getattr(report, "wasxfail", "").startswith(KNOWN):
            return
        if report.skipped:
            self.failing.add(report.nodeid)
        elif report.passed and report.when == "call":
            self.fixed.add(report.nodeid)

    def pytest_terminal_summary(self, terminalreporter):
        if self.failing or self.fixed:
            terminalreporter.write_line(f"known failures of the GPU mode (tests/known_failures.toml): "
                                        f"{len(self.failing)} still fail, {len(self.fixed)} fixed")
        for nodeid in sorted(self.fixed):
            terminalreporter.write_line(f"fixed, to remove from tests/known_failures.toml: {nodeid}", green=True)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Under ``DYNA_JAX_REAL_DATA=1`` (``tools/check.sh --full``), a skip for lack of real data (its reason names a
    variable ``HYTWIN_...``) is a failure."""
    report = yield
    if report.skipped and os.environ.get("DYNA_JAX_REAL_DATA") == "1" and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        if "HYTWIN_" in reason:
            report.outcome = "failed"
            report.longrepr = (f"{reason}\n--full runs the tests on the real data (DYNA_JAX_REAL_DATA=1): write the "
                               f"variable in {os.environ.get('DYNA_JAX_ENV_FILE') or '~/.config/dyna_jax/env'} "
                               f"(a line NAME=value), or export it")
    return report


@pytest.hookimpl(optionalhook=True)      # a hook of pytest-xdist, when it is installed
def pytest_xdist_make_scheduler(config, log):
    """With ``--dist loadgroup``: xdist's group scheduler, whose units of work are those of `_unit` (a test
    without a group is a unit of its own there), in the order of the collection (`_longest_first`), not
    reordered by their number of tests unless ``--loadscope-reorder`` is on the command line. Only the tests of
    `SERIAL_GROUPS` carry a group, so the other test ids stay as they are (xdist appends ``@<group>`` to a
    grouped test's id)."""
    if config.getvalue("dist") != "loadgroup":
        return None
    from xdist.scheduler import LoadGroupScheduling

    class _ModuleOrGroup(LoadGroupScheduling):
        def _split_scope(self, nodeid: str) -> str:
            scope = super()._split_scope(nodeid)
            if scope != nodeid:                                        # a group: gpu, render
                return scope
            return nodeid if _module(nodeid) in SPLIT_MODULES else _module(nodeid)

        def schedule(self) -> None:
            if "--loadscope-reorder" not in self.config.invocation_params.args:
                self.config.option.loadscopereorder = False            # the collection is longest first
            super().schedule()

    return _ModuleOrGroup(config, log)


class WorkerDeaths:
    """The report of a run, in its single process or in the controller of pytest-xdist (never in a worker): a process
    of tests that died (``node down``), the test it was running, and how many tests were not run (the collected ones
    without any report): the session then fails even if no test failed; and the peak of the memory mappings of the
    processes that ended (`MappingsBudget`: at the end of each test, so not a peak inside a test whose programs are
    released when it returns). In the summary, under ``-q`` too. pytest-xdist's own line (``worker gw2 crashed and
    worker restarting disabled``) needs ``-v`` or none of ``-q``; its ``[gw2] node down: ...`` comes as it happens. A
    Ctrl-C (``keyboard-interrupt``) is not a death."""

    def __init__(self, config):
        self.config = config
        self.collected = 0
        self.reported: set[str] = set()
        self.deaths: list[list] = []                   # [worker, error, the test it ran or None]
        self.maps: dict[str, dict] = {}                # worker: its `MappingsBudget.output`

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collected = max(self.collected, len(ids))

    def pytest_runtest_logreport(self, report):
        self.reported.add(report.nodeid)

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        """Called with ``error`` None when a worker ends its run, then (pytest-xdist 3.8.0) a second time with
        ``"keyboard-interrupt"`` after a Ctrl-C; with the cause when it died."""
        worker = node.gateway.id
        if error is None:
            if "dyna_jax_maps" in getattr(node, "workeroutput", {}):
                self.maps[worker] = node.workeroutput["dyna_jax_maps"]
        elif error != "keyboard-interrupt":
            self.deaths.append([worker, str(error), None])

    @pytest.hookimpl(optionalhook=True)
    def pytest_handlecrashitem(self, crashitem, report, sched):
        """After `pytest_testnodedown` of the same worker: the test it was running."""
        worker = report.node.gateway.id
        for death in reversed(self.deaths):
            if death[0] == worker and death[2] is None:
                death[2] = crashitem
                break

    def pytest_sessionfinish(self, session):
        if self.deaths and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter, exitstatus):
        write = terminalreporter.write_line
        limit = max_map_count()
        limit_text = f"vm.max_map_count = {limit}" if limit is not None else "vm.max_map_count"
        if self.deaths:
            terminalreporter.write_sep("=", "a test process died", red=True)
            for worker, error, test in self.deaths:
                where = f"while running {test}" if test else "between two tests (or in a module's teardown)"
                write(f"node down: {error}, on {worker}, {where}", red=True)
            not_run = max(0, self.collected - len(self.reported))
            write(f"the run stopped there: pytest-xdist does not replace a dead process (--max-worker-restart 0), "
                  f"the others ended the modules they had begun; {not_run} of {self.collected} tests not run",
                  red=True)
            budget = self.config.stash[_MAPS].budget
            if exitstatus == pytest.ExitCode.INTERRUPTED:
                write("the run was interrupted (SIGINT: a Ctrl-C, or tools/watchdog.py after a stall, said above): "
                      "its processes were stopped with it")
            else:
                write(f"a likely cause: the process reached the kernel's limit of memory mappings ({limit_text}; the "
                      f"budget of tests/conftest.py is {budget}, DYNA_JAX_MAPS_BUDGET) and XLA aborted in a "
                      f"compilation or in JAX's compilation cache (\"Fatal Python error: Aborted\" above)")
            modules = sorted({test.split("::")[0] for _, _, test in self.deaths if test})
            module = " ".join(modules) or "<the module>"
            write(f"to see XLA's message, run the module alone: python -m pytest -s -p no:cacheprovider --slow "
                  f"{module}")
        runs = list(self.maps.items()) or [("", self.config.stash[_MAPS].output())]
        worker, peak = max(runs, key=lambda run: run[1]["peak"])
        if peak["peak"]:
            releases = sum(output["releases"] for _, output in runs)
            on = f" on {worker}" if worker else ""
            unknown = "; the processes that died sent nothing: their peak is unknown" if self.deaths else ""
            write(f"memory mappings: peak {peak['peak']}{on} at the end of {peak['test']}; {releases} releases over "
                  f"the budget of {peak['budget']} (DYNA_JAX_MAPS_BUDGET; {limit_text}){unknown}")
