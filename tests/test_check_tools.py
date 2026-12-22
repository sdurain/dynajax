"""The tools of the test gates (decision docs/decisions/2026-11-28-parallel-check.md): ``tools/test_durations.py``
(the time of each test file from a JUnit report), the units of work and their order in several processes
(``tests/conftest.py`` with pytest-xdist) and the options of ``tools/check.sh`` (``CHECK_DRY_RUN=1`` prints the
test command and runs nothing). Then the run that never hangs (decision docs/decisions/2026-11-30-check-watchdog.md):
a dead process of tests ends the run with its report, ``tools/watchdog.py`` stops a run that stalls, and the budget of
memory mappings releases JAX's compiled programs.

Then the snapshot and its receipts (decision docs/decisions/2026-12-03-check-receipts.md): check.sh tests HEAD in a
detached worktree that an edit or a commit during the run does not touch, removed at the end (also on SIGTERM, and by
``tools/checks.py prune`` after a check that died); the receipts written, read by ``--status`` from another worktree;
``--full`` without its real data; the known failures of the GPU mode; ``--changed``; ``tools/locks.py``.

The runs of pytest are subprocesses on a small project written in ``tmp_path``, with a copy of this conftest; the
runs of check.sh on a clone of this repository (its objects shared) or on a small repository of their own.
"""
import datetime
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = ROOT / "tools" / "test_durations.py"
WATCHDOG = ROOT / "tools" / "watchdog.py"


def _environment(**extra) -> dict[str, str]:
    """The environment of a nested pytest or check.sh: none of the switches of this run (GPU, slow, the watchdog's
    delay, the budget of memory mappings, the real data and the file of the machine's variables) nor of its xdist
    worker."""
    switches = ("DYNA_JAX_GPU", "DYNA_JAX_SLOW", "CHECK_DRY_RUN", "CHECK_IDLE_MINUTES", "CHECK_IDLE_SECONDS",
                "DYNA_JAX_MAPS_BUDGET", "DYNA_JAX_REAL_DATA", "HYTWIN_USECASES", "HYTWIN_REPO", "HYTWIN_PINDISC",
                "HYTWIN_PINDISC_REFERENCE")
    keep = {key: value for key, value in os.environ.items() if not key.startswith("PYTEST_") and key not in switches}
    return {**keep, "JAX_PLATFORMS": "cpu", "DYNA_JAX_ENV_FILE": os.devnull + "/none", **extra}


def _durations(report: Path, *options) -> dict[str, float]:
    done = subprocess.run([sys.executable, str(DURATIONS), *options, str(report)], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_durations_sum_the_tests_of_each_file_longest_first(tmp_path):
    """Hand-written JUnit: the times of a file's tests summed (skipped and failed ones too), a class and a nested
    folder found from the classname, the ``file`` attribute of xunit1 used when present, xdist's ``@<group>``
    dropped from a test's id but not an ``@`` inside a parameter."""
    report = tmp_path / "report.xml"
    report.write_text(textwrap.dedent("""\
        <?xml version="1.0" encoding="utf-8"?>
        <testsuites><testsuite name="pytest" tests="6">
        <testcase classname="tests.test_a" name="test_one" time="1.2"/>
        <testcase classname="tests.test_a" name="test_two[x@y]" time="0.5"/>
        <testcase classname="tests.exchange.test_b.TestCards" name="test_three@render" time="3.0"><skipped/></testcase>
        <testcase classname="tests.exchange.test_b" name="test_four" time="2.0"/>
        <testcase classname="tests.test_a" name="test_five" time="0.0"><failure message="no"/></testcase>
        <testcase file="tests/test_c.py" classname="tests.test_c" name="test_six" time="4.0"/>
        </testsuite></testsuites>
        """))
    files = _durations(report)
    assert files == {"tests/exchange/test_b.py": 5.0, "tests/test_c.py": 4.0, "tests/test_a.py": 1.7}
    assert list(files) == ["tests/exchange/test_b.py", "tests/test_c.py", "tests/test_a.py"]
    tests = _durations(report, "--tests")
    assert tests == {"tests/test_c.py::test_six": 4.0, "tests/exchange/test_b.py::TestCards::test_three": 3.0,
                     "tests/exchange/test_b.py::test_four": 2.0, "tests/test_a.py::test_one": 1.2,
                     "tests/test_a.py::test_two[x@y]": 0.5, "tests/test_a.py::test_five": 0.0}


def test_the_time_of_a_file_counts_the_setup_of_its_fixtures(tmp_path):
    """A real JUnit report of pytest: a module fixture that sleeps 0.3 s at setup and a test that sleeps 0.1 s, so
    the file takes at least 0.4 s (measured 0.4 s, the resolution of the output)."""
    (tmp_path / "test_setup.py").write_text(textwrap.dedent("""\
        import time
        import pytest

        @pytest.fixture(scope="module")
        def slow_setup():
            time.sleep(0.3)

        def test_first(slow_setup):
            time.sleep(0.1)

        def test_second(slow_setup):
            pass
        """))
    report = tmp_path / "report.xml"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                           f"--junitxml={report}", "test_setup.py"], cwd=tmp_path, capture_output=True, text=True,
                          env=_environment(), timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _durations(report)["test_setup.py"] >= 0.4


#: A small test project: three modules, a test marked render, one marked gpu, and the recorded durations of two of
#: the modules (test_b_mid.py is unknown: it counts for the median, 50.5 s).
_PROJECT = {
    "pytest.ini": """\
        [pytest]
        testpaths = tests
        markers =
            slow: slow
            gpu: gpu
            render: render
            xdist_group: xdist
        """,
    "tests/test_a_short.py": """\
        import pytest

        def test_1():
            pass

        def test_2():
            pass

        @pytest.mark.render
        def test_drawn():
            pass
        """,
    "tests/test_b_mid.py": """\
        import pytest

        def test_1():
            pass

        @pytest.mark.gpu
        def test_on_the_gpu():
            pass

        def test_2():
            pass
        """,
    "tests/test_c_long.py": """\
        def test_1():
            pass

        def test_2():
            pass
        """,
    "tools/test_durations.json": '{"tests/test_c_long.py": 100.0, "tests/test_a_short.py": 1.0}',
}


def _project(tmp_path: Path, files: dict[str, str] = _PROJECT) -> Path:
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(textwrap.dedent(text))
    shutil.copy(ROOT / "tests" / "conftest.py", tmp_path / "tests" / "conftest.py")
    return tmp_path


def _ran(tmp_path: Path, *options) -> list[tuple[str, str, str]]:
    """(worker or "", outcome, test id) of each test, in the order of the report of ``pytest -v``."""
    done = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", *options], cwd=tmp_path,
                          capture_output=True, text=True, env=_environment(), timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    xdist = re.findall(r"^\[(gw\d+)\] \[ *\d+%\] (PASSED|SKIPPED) (\S+)", done.stdout, re.M)
    serial = re.findall(r"^(tests/\S+) (PASSED|SKIPPED)", done.stdout, re.M)
    return xdist or [("", outcome, test) for test, outcome in serial]


def test_in_one_process_the_order_and_the_test_ids_do_not_change(tmp_path):
    ran = _ran(_project(tmp_path), "-p", "no:xdist")
    assert [test for _, _, test in ran] == [
        "tests/test_a_short.py::test_1", "tests/test_a_short.py::test_2", "tests/test_a_short.py::test_drawn",
        "tests/test_b_mid.py::test_1", "tests/test_b_mid.py::test_on_the_gpu", "tests/test_b_mid.py::test_2",
        "tests/test_c_long.py::test_1", "tests/test_c_long.py::test_2"]
    assert [outcome for _, outcome, _ in ran].count("SKIPPED") == 1                      # the GPU test


def test_in_several_processes_a_module_and_a_serial_group_run_in_one_process_longest_first(tmp_path):
    """pytest-xdist with ``--dist loadgroup``. One process runs the units in the order of their expected time:
    test_c_long.py (100 s), test_b_mid.py (50.5 s, the median), test_a_short.py (2/3 s: 1 s over its three tests
    that run), the render group (1/3 s), the GPU group (skipped, 0 s); a test of a group carries it in its id.
    Three processes run each unit in one process: the two tests of a module side by side would pass the test of
    one process too, so the modules here have two or three tests each."""
    pytest.importorskip("xdist")
    project = _project(tmp_path)
    one = [test for _, _, test in _ran(project, "-n", "1", "--dist", "loadgroup")]
    assert one == [
        "tests/test_c_long.py::test_1", "tests/test_c_long.py::test_2",
        "tests/test_b_mid.py::test_1", "tests/test_b_mid.py::test_2",
        "tests/test_a_short.py::test_1", "tests/test_a_short.py::test_2",
        "tests/test_a_short.py::test_drawn@render", "tests/test_b_mid.py::test_on_the_gpu@gpu"]
    ran = _ran(project, "-n", "3", "--dist", "loadgroup")
    assert sorted(test for _, _, test in ran) == sorted(one)
    workers: dict[str, set[str]] = {}
    for worker, _, test in ran:
        unit = test.rsplit("@", 1)[1] if "@" in test else test.split("::")[0]
        workers.setdefault(unit, set()).add(worker)
    assert set(workers) == {"tests/test_a_short.py", "tests/test_b_mid.py", "tests/test_c_long.py", "render", "gpu"}
    assert all(len(used) == 1 for used in workers.values()), workers
    assert len({worker for used in workers.values() for worker in used}) == 3


def _check(*options, **environment) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(ROOT / "tools" / "check.sh"), *options], cwd=ROOT, capture_output=True,
                          text=True, env=_environment(CHECK_DRY_RUN="1", PYTHON=sys.executable, **environment),
                          timeout=60)


def _command(done: subprocess.CompletedProcess) -> list[str]:
    assert done.returncode == 0, done.stderr
    return shlex.split(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("options, message", [
    (["--jobs", "0"], "--jobs 0: expected an integer >= 1 or auto"),
    (["--jobs", "abc"], "--jobs abc: expected an integer >= 1 or auto"),
    (["--jobs=-2"], "--jobs -2: expected an integer >= 1 or auto"),
    (["--jobs"], "--jobs needs a value"),
    (["--fast"], "unknown option --fast: expected --full, --gpu, --jobs N"),
])
def test_check_refuses_a_bad_option(options, message):
    done = _check(*options)
    assert done.returncode == 2
    assert message in done.stderr


def test_check_runs_the_tests_in_series_or_in_processes(tmp_path):
    """pytest under the watchdog (15 min by default, 30 with --gpu; whatever the CPU three times that, 45 min at
    least); in several processes, a dead process of tests is not replaced (``--max-worker-restart 0``). --full with
    its four folders of real data."""
    data = {name: str(tmp_path) for name in ("HYTWIN_USECASES", "HYTWIN_REPO", "HYTWIN_PINDISC",
                                             "HYTWIN_PINDISC_REFERENCE")}
    serial = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    xdist = ["--dist", "loadgroup", "--max-worker-restart", "0"]

    def watched(idle: int, *tests: str) -> list[str]:
        return [sys.executable, str(WATCHDOG), "--idle", str(idle), "--max-silence", str(max(3 * idle, 2700)), "--",
                *serial, *tests]

    assert _command(_check("--jobs", "1")) == watched(900, "--durations=30")
    assert _command(_check("--jobs=3", "--full", **data)) == watched(900, "--slow", "-n", "3", *xdist,
                                                                      "--durations=30")
    available = int(subprocess.run(["nproc"], capture_output=True, text=True, check=True).stdout)
    auto = max(1, min(8, (available + 2) // 4))
    expected = watched(900, "-n", str(auto), *xdist, "--durations=30") if auto > 1 else \
        watched(900, "--durations=30")
    assert _command(_check()) == expected
    assert _command(_check("--gpu")) == watched(1800, "--durations=30")         # the GPU: one process by default
    assert _command(_check("--gpu", "--jobs", "2")) == watched(1800, "-n", "2", *xdist, "--durations=30")
    assert _command(_check("--jobs", "1", CHECK_IDLE_MINUTES="30")) == watched(1800, "--durations=30")
    assert _command(_check("--gpu", "--jobs", "1", CHECK_IDLE_MINUTES="5")) == watched(300, "--durations=30")
    assert _command(_check("--jobs", "1", CHECK_IDLE_MINUTES="30", CHECK_IDLE_SECONDS="3")) == \
        watched(3, "--durations=30")


@pytest.mark.parametrize("name, value", [("CHECK_IDLE_MINUTES", "0"), ("CHECK_IDLE_MINUTES", "1.5"),
                                         ("CHECK_IDLE_MINUTES", "1000000"), ("CHECK_IDLE_SECONDS", "abc"),
                                         ("CHECK_IDLE_SECONDS", "-3")])
def test_check_refuses_a_bad_delay_of_the_watchdog(name, value):
    done = _check(**{name: value})
    assert done.returncode == 2
    assert f"{name}={value}: expected an integer from 1 to 999999" in done.stderr


def test_check_without_xdist_runs_in_series_or_refuses_an_explicit_number(tmp_path):
    """A Python whose ``import xdist`` fails (a package on its path that raises ImportError), on a machine of 32
    processors (an ``nproc`` first on the path: under 6 of them, auto is one process and xdist is not asked for)."""
    fake = tmp_path / "site" / "xdist"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("raise ImportError('no xdist here')\n")
    done = _check("--jobs", "2", PYTHONPATH=str(tmp_path / "site"))
    assert done.returncode == 2
    assert f"pytest-xdist is not installed in {sys.executable}:" in done.stderr
    assert "or --jobs 1" in done.stderr
    nproc = tmp_path / "bin" / "nproc"
    nproc.parent.mkdir()
    nproc.write_text("#!/bin/sh\necho 32\n")
    nproc.chmod(0o755)
    done = _check(PYTHONPATH=str(tmp_path / "site"), PATH=f"{nproc.parent}:{os.environ['PATH']}")
    assert "pytest-xdist is not installed" in done.stdout and "the tests run in series" in done.stdout
    assert "-n" not in _command(done)


#: The toy case of the decision: a module whose second test aborts its process (no core file), between two modules
#: whose tests take 0.5 to 1 s. pytest-xdist 3.8.0 without ``--max-worker-restart 0`` waited without end there.
_DEAD_PROCESS = {
    "pytest.ini": _PROJECT["pytest.ini"],
    "tests/test_a.py": """\
        import time

        def test_a0():
            time.sleep(0.5)

        def test_a1():
            time.sleep(1.0)
        """,
    "tests/test_b.py": """\
        import os
        import resource

        def test_b0():
            pass

        def test_b1():
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            os.abort()

        def test_b2():
            pass
        """,
    "tests/test_c.py": """\
        import time

        def test_c0():
            time.sleep(0.5)

        def test_c1():
            time.sleep(1.0)
        """,
}


def _run_check(project: Path, *options) -> tuple[subprocess.CompletedProcess, float]:
    """The command of ``tools/check.sh`` with ``options`` (the watchdog and pytest), run in ``project``; its time."""
    start = time.monotonic()
    done = subprocess.run(_command(_check(*options)), cwd=project, capture_output=True, text=True,
                          env=_environment(JAX_ENABLE_COMPILATION_CACHE="false"), timeout=120)
    return done, time.monotonic() - start


def test_a_dead_process_of_tests_ends_the_run_with_its_report(tmp_path):
    """The command of ``tools/check.sh --jobs 2``: it ends, failed, within 60 s (measured 5.6 to 7.9 s), and its
    summary names the test, the process, the cause and how many tests were not run: the rest of the dead process's
    module (test_b2), so the tests passed, failed and not run make the 7 collected."""
    pytest.importorskip("xdist")
    done, elapsed = _run_check(_project(tmp_path, _DEAD_PROCESS), "--jobs", "2")
    output = done.stdout + done.stderr
    assert done.returncode == 1, output
    assert elapsed < 60
    assert re.search(r"node down: Not properly terminated, on gw\d, while running tests/test_b\.py::test_b1", output)
    assert "the processes that died sent nothing: their peak is unknown" in output
    passed, failed = (int(re.search(rf"(\d+) {word}", output)[1]) for word in ("passed", "failed"))
    not_run = int(re.search(r"(\d+) of 7 tests not run", output)[1])
    assert failed == 1 and not_run >= 1 and passed + failed + not_run == 7, output
    assert "vm.max_map_count" in output
    assert "run the module alone: python -m pytest -s -p no:cacheprovider --slow tests/test_b.py" in output


def test_a_test_that_kills_pytest_in_one_process_is_said(tmp_path):
    """``--jobs 1``: the abort takes pytest with it (no summary); the watchdog says so and exits with 128 + 6, as
    a shell says it."""
    done, _ = _run_check(_project(tmp_path, _DEAD_PROCESS), "--jobs", "1")
    assert done.returncode == 128 + signal.SIGABRT, done.stdout + done.stderr
    assert "watchdog: pytest died: signal 6 (SIGABRT)" in done.stdout


#: Run a command with SIGINT ignored, as a non-interactive shell starts one in the background (``command &``); by a
#: shell, not a ``preexec_fn``: no ``fork`` of this process, where JAX's threads may run.
_SIGINT_IGNORED = ["sh", "-c", 'trap "" INT; exec "$@"', "sh"]


def _watch(*command: str, idle: float = 2, grace: float = 10, kill_after: float = 2, max_silence: float = 60):
    """``tools/watchdog.py`` on ``command``, started with SIGINT ignored; its time."""
    start = time.monotonic()
    done = subprocess.run([*_SIGINT_IGNORED, sys.executable, str(WATCHDOG), "--idle", str(idle), "--grace", str(grace),
                           "--kill-after", str(kill_after), "--max-silence", str(max_silence), "--", *command],
                          capture_output=True, text=True, timeout=120)
    return done, time.monotonic() - start


def _alive(pids) -> list[int]:
    """Those of ``pids`` still running (neither gone nor zombies)."""
    running = []
    for pid in pids:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            continue
        if state not in "ZX":
            running.append(pid)
    return running


#: A command that starts a child (``sleep``), writes the two pids in the file given, writes a line, then waits:
#: SIGINT (Python's KeyboardInterrupt, pytest's too) makes it write "summary" and exit 2, leaving its child.
_WAITS = """\
import os, subprocess, sys, time
child = subprocess.Popen(["sleep", "60"])
open(sys.argv[1], "w").write(f"{os.getpid()} {child.pid}")
print("one line", flush=True)
try:
    time.sleep(60)
except KeyboardInterrupt:
    print("summary", flush=True)
    sys.exit(2)
"""

#: The same that ignores SIGINT, its child SIGTERM.
_STUBBORN = """\
import os, signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                          "time.sleep(60)"])
open(sys.argv[1], "w").write(f"{os.getpid()} {child.pid}")
print("one line", flush=True)
time.sleep(60)
"""


def test_the_watchdog_interrupts_a_run_that_stalls_and_relays_its_summary(tmp_path):
    """A command silent and idle for the delay (3 s), started with SIGINT ignored (inherited by the command but for
    the watchdog's handler): SIGINT within 30 s (measured 3.6 s; 5.1 s in all), its summary relayed, exit 124, no
    process of its tree left (its child, orphaned, stopped by the watchdog, their subreaper)."""
    pids = tmp_path / "pids"
    done, elapsed = _watch(sys.executable, "-c", _WAITS, str(pids), idle=3)
    assert done.returncode == 124, done.stdout + done.stderr
    assert elapsed < 30
    lines = done.stdout.splitlines()
    assert lines[0] == "one line" and "summary" in lines
    stalled = next(line for line in lines if line.startswith("watchdog: no output"))
    assert "no output for 3 s and less than 1 s of CPU per minute in the 2 processes of python: it stalled" in stalled
    assert lines.index(stalled) < lines.index("summary")
    assert "watchdog: python stalled and was stopped (exit 124)" in lines
    assert _alive(int(pid) for pid in pids.read_text().split()) == []


def test_the_watchdog_stops_the_tree_of_a_run_that_ignores_sigint(tmp_path):
    """The command ignores SIGINT and its child SIGTERM: SIGTERM 1 s after SIGINT, SIGKILL 1 s later, exit 124, no
    process left (measured 5.8 s in all)."""
    pids = tmp_path / "pids"
    done, elapsed = _watch(sys.executable, "-c", _STUBBORN, str(pids), idle=2, grace=1, kill_after=1)
    assert done.returncode == 124, done.stdout + done.stderr
    assert elapsed < 30
    assert "watchdog: python did not end within 1 s of SIGINT: SIGTERM to the 2 processes left of its tree" in \
        done.stdout
    assert _alive(int(pid) for pid in pids.read_text().split()) == []


def test_sigterm_to_the_watchdog_stops_its_tree_even_twice(tmp_path):
    """SIGTERM to the watchdog, then SIGTERM again while it stops the command (which ignores SIGINT, its child
    SIGTERM): the second changes nothing; the tree is stopped (SIGKILL 1 s later) and the exit is 128 + 15."""
    pids = tmp_path / "pids"
    watchdog = subprocess.Popen([sys.executable, str(WATCHDOG), "--idle", "60", "--kill-after", "1", "--",
                                 sys.executable, "-c", _STUBBORN, str(pids)], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
    assert watchdog.stdout.readline() == "one line\n"
    watchdog.send_signal(signal.SIGTERM)
    time.sleep(0.2)
    watchdog.send_signal(signal.SIGTERM)
    output, _ = watchdog.communicate(timeout=60)
    assert watchdog.returncode == 128 + signal.SIGTERM, output
    assert "watchdog: SIGTERM to the watchdog: SIGTERM to the 2 processes of python" in output
    assert _alive(int(pid) for pid in pids.read_text().split()) == []


#: A command that computes without a word for 6 s (a loop on the CPU), then says so.
_COMPUTES = "import time\nt = time.time()\nwhile time.time() - t < 6: pass\nprint('computed')"


def test_the_watchdog_lets_a_silent_computation_and_a_talkative_run_go_on():
    """Two commands for 6 s, three times the delay of 2 s (the limit of silence whatever the CPU at 60 s): one silent
    that computes, one idle that writes every 0.5 s; neither interrupted, their status and output relayed (the two
    side by side: 6 s)."""
    talks = "import time\nfor _ in range(12):\n    print('.', end='', flush=True); time.sleep(0.5)\nraise SystemExit(3)"
    runs = [subprocess.Popen([sys.executable, str(WATCHDOG), "--idle", "2", "--max-silence", "60", "--",
                              sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for code in (_COMPUTES, talks)]
    (computed, _), (talked, _) = (run.communicate(timeout=60) for run in runs)
    assert runs[0].returncode == 0 and computed == "computed\n"
    assert runs[1].returncode == 3 and talked == "." * 12


def test_the_watchdog_interrupts_a_silence_longer_than_its_limit_whatever_the_cpu():
    """A command that spins without a word (as a synchronisation of CUDA may spin while the run waits): SIGINT after
    the limit of silence (2 s, the delay 1 s), not before; exit 124 (measured 2.1 s in all)."""
    done, elapsed = _watch(sys.executable, "-c", _COMPUTES, idle=1, max_silence=2)
    assert done.returncode == 124, done.stdout + done.stderr
    assert "watchdog: no output for 2 s, whatever the CPU of its 1 process: it stalled. SIGINT to python" in done.stdout
    assert "computed" not in done.stdout
    assert 2 <= elapsed < 30


#: A test module that compiles a function, and a test after it that sees JAX's cache of that function and the INFO of
#: the budget in its setup: released with the budget 0, kept with a budget of 10**9.
_BUDGET = {
    "pytest.ini": _PROJECT["pytest.ini"],
    "tests/test_budget.py": """\
        import os

        import jax
        import jax.numpy as jnp


        @jax.jit
        def f(x):
            return x + 1


        def test_compile():
            f(jnp.ones(3))
            assert f._cache_size() == 1


        def test_next(caplog):
            released = [record.getMessage() for record in caplog.get_records("setup")
                        if record.name == "tests.conftest"]
            if os.environ["DYNA_JAX_MAPS_BUDGET"] == "0":
                assert f._cache_size() == 0
                assert len(released) == 1, released
                assert released[0].startswith("tests/test_budget.py::test_next: ")
                assert "over the budget of 0 (DYNA_JAX_MAPS_BUDGET): JAX's compiled programs released" in released[0]
            else:
                assert f._cache_size() == 1 and released == []
        """,
}


@pytest.mark.parametrize("budget, releases", [("0", 2), (str(10**9), 0)])
def test_the_budget_of_memory_mappings_releases_the_compiled_programs(tmp_path, budget, releases):
    """The oracle is JAX's cache of the compiled function (``_cache_size``): emptied before the next test with the
    budget 0 (two releases: before each test, JAX imported), kept with 10**9; the summary gives the peak (about 1 160
    mappings here) and the number of releases."""
    project = _project(tmp_path, _BUDGET)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist"],
                          cwd=project, capture_output=True, text=True, timeout=120,
                          env=_environment(DYNA_JAX_MAPS_BUDGET=budget, JAX_ENABLE_COMPILATION_CACHE="false"))
    assert done.returncode == 0, done.stdout + done.stderr
    peak = re.search(rf"memory mappings: peak (\d+) at the end of tests/test_budget.py::test_\w+; {releases} "
                     rf"releases over the budget of {budget} \(DYNA_JAX_MAPS_BUDGET; vm.max_map_count", done.stdout)
    assert peak and 100 < int(peak[1]) < 40_000, done.stdout


def test_the_budget_of_memory_mappings_refuses_a_bad_value(tmp_path):
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist"],
                          cwd=_project(tmp_path), capture_output=True, text=True, timeout=60,
                          env=_environment(DYNA_JAX_MAPS_BUDGET="many"))
    assert done.returncode == 4
    assert "DYNA_JAX_MAPS_BUDGET='many': expected a number of memory mappings >= 0" in done.stdout + done.stderr


# ------------------------------------------------------------------------------------- the snapshot and the receipts
CHECKS = ROOT / "tools" / "checks.py"
LOCKS = ROOT / "tools" / "locks.py"
#: The tools of this checkout that a repository of a test needs to run check.sh (they replace those of its HEAD).
_TOOLS = ("tools/check.sh", "tools/checks.py", "tools/watchdog.py", "tools/test_durations.py", "tests/conftest.py")
_IDENTITY = {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.org", "GIT_COMMITTER_NAME": "test",
             "GIT_COMMITTER_EMAIL": "test@example.org"}


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=folder, capture_output=True, text=True,
                          check=True, env=dict(os.environ, **_IDENTITY)).stdout.strip()


def _commit(folder: Path, files: dict[str, str], message: str = "change") -> str:
    """Write ``files`` (a path from ``folder``: its text) and commit all; the commit."""
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(textwrap.dedent(text))
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "-m", message)
    return _git(folder, "rev-parse", "HEAD")


def _repository(folder: Path, files: dict[str, str]) -> Path:
    """A git repository of its own, whose branch ``main`` holds ``files``."""
    folder.mkdir(parents=True)
    _git(folder, "init", "-q")
    _git(folder, "symbolic-ref", "HEAD", "refs/heads/main")
    _commit(folder, files, "first")
    return folder


#: A test that says it started (a file ``started`` in $PROBE, with the path of its file), waits for a file ``go`` of
#: $PROBE (60 s at most), then reads the text next to it.
_PROBE = {
    "tests/test_probe.py": """\
        import os
        import time
        from pathlib import Path


        def test_reads_the_committed_text():
            probe = Path(os.environ["PROBE"])
            (probe / "started").write_text(__file__)
            end = time.monotonic() + 60
            while not (probe / "go").exists() and time.monotonic() < end:
                time.sleep(0.05)
            assert Path(__file__).with_name("probe.txt").read_text() == "committed\\n"
        """,
    "tests/probe.txt": "committed\n",
}


@pytest.fixture(scope="module")
def clone(tmp_path_factory) -> Path:
    """A clone of this repository (sharing its objects) on its HEAD, with the tools of this checkout and `_PROBE`
    committed on a branch ``probe``."""
    folder = tmp_path_factory.mktemp("clone") / "repo"
    subprocess.run(["git", "clone", "--shared", "--no-checkout", "-q", str(ROOT), str(folder)], check=True)
    _git(folder, "checkout", "-q", "-b", "probe", _git(ROOT, "rev-parse", "HEAD"))
    _commit(folder, {**{name: (ROOT / name).read_text() for name in _TOOLS}, **_PROBE}, "the tools and the probe")
    return folder


def _snapshots(folder: Path) -> list[str]:
    """The worktrees of the repository of ``folder`` but its own."""
    listing = _git(folder, "worktree", "list", "--porcelain").splitlines()
    return [line.split(" ", 1)[1] for line in listing if line.startswith("worktree ")][1:]


def _start_check(folder: Path, probe: Path, *options: str) -> subprocess.Popen:
    """check.sh in ``folder`` on the probe alone (``-- tests/test_probe.py``), in one process; started when the probe
    says so. A SIGINT to check.sh alone stops the tests 1 s later (``CHECK_STOP_SECONDS``)."""
    probe.mkdir()
    check = subprocess.Popen(["bash", str(folder / "tools" / "check.sh"), "--jobs", "1", *options, "--",
                              "tests/test_probe.py"], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env=_environment(PYTHON=sys.executable, PROBE=str(probe),
                                                         CHECK_STOP_SECONDS="1", JAX_ENABLE_COMPILATION_CACHE="false"))
    end = time.monotonic() + 120
    while not (probe / "started").exists():
        assert check.poll() is None and time.monotonic() < end, check.communicate()[0] if check.poll() else "late"
        time.sleep(0.05)
    return check


def test_the_check_tests_a_snapshot_of_head_not_the_folder(clone, tmp_path):
    """check.sh on the probe: while it waits, a commit changes the text next to it, then an edit in the checkout, and
    a file is added; the probe reads the text of HEAD at the start all the same, in the snapshot
    (``dyna_jax-check.<pid>.*/tree``), where every gate ran (dyna_jax imported from it); the uncommitted work is said;
    after the check, no snapshot left and no receipt (a run of chosen tests). check.sh itself rewritten in place (its
    inode kept, as an editor or ``write_text`` does) changes nothing either: bash read all of it at the start (a check
    of 03/12 read the new text where it stood and ran its tests again). Measured 12 s."""
    check = _start_check(clone, tmp_path / "probe")
    tested = Path((tmp_path / "probe" / "started").read_text())
    assert re.fullmatch(r"dyna_jax-check\.\d+\.\w+", tested.parents[2].name) and tested.parents[1].name == "tree"
    assert _snapshots(clone) == [str(tested.parents[1])]
    _commit(clone, {"tests/probe.txt": "committed later\n"}, "a commit during the check")
    (clone / "tests" / "probe.txt").write_text("edited\n")
    (clone / "tools" / "new.txt").write_text("not committed\n")
    script = clone / "tools" / "check.sh"
    inode = script.stat().st_ino
    script.write_text("exit 7\n" * (len(script.read_text()) // 7 + 10))      # read where bash stands: exit 7
    assert script.stat().st_ino == inode
    (tmp_path / "probe" / "go").touch()
    output = check.communicate(timeout=120)[0]
    assert check.returncode == 0, output
    assert f"== snapshot of HEAD {_git(clone, 'rev-parse', '--short', 'HEAD~1')} (probe) in {tested.parents[1]}" \
        in output
    assert "not tested: the uncommitted work of" in output and "?? tools/new.txt" in output
    assert re.search(r"not tested: HEAD of \S+ moved during the check \(\w{7} tested, \w{7} now\)", output)
    assert "dyna_jax is imported from the folder tested" in output and "all gates passed" in output
    assert not tested.parents[2].exists() and _snapshots(clone) == []
    assert not list((clone / ".git" / "dyna_jax-checks").glob("*.json"))
    _git(clone, "reset", "-q", "--hard", "HEAD~1")
    (clone / "tools" / "new.txt").unlink()


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_to_the_check_alone_stops_its_tests_and_removes_the_snapshot(clone, tmp_path, stop):
    """SIGTERM, or SIGINT, to check.sh alone (not to its tests, as a Ctrl-C would) while the probe waits, never told
    to go: the tests are stopped (SIGTERM to the watchdog, which stops its tree; for SIGINT after
    ``CHECK_STOP_SECONDS``, 1 s here), the snapshot removed, exit 128 + n, within 30 s (measured 0.07 and 1.07 s)."""
    check = _start_check(clone, tmp_path / "probe")
    tested = Path((tmp_path / "probe" / "started").read_text())
    start = time.monotonic()
    check.send_signal(stop)
    output = check.communicate(timeout=60)[0]
    assert check.returncode == 128 + stop, output
    assert time.monotonic() - start < 30
    assert f"stopped by {signal.Signals(stop).name}" in output
    assert not tested.parents[2].exists() and _snapshots(clone) == []


def test_prune_removes_the_snapshots_of_checks_that_died_only(tmp_path):
    """Three snapshots: one of a live check.sh (this process), one of a dead one, one of a dead one where a process
    still works: ``checks.py prune`` removes the second only; the third once its process ended."""
    repository = _repository(tmp_path / "repo", {"a.txt": "a\n"})
    dead = subprocess.Popen(["true"])
    dead.wait()
    folders = {name: tmp_path / f"dyna_jax-check.{pid}.{name}" / "tree"
               for name, pid in (("alive", os.getpid()), ("dead", dead.pid), ("used", dead.pid))}
    for folder in folders.values():
        _git(repository, "worktree", "add", "--detach", "-q", str(folder), "HEAD")
    worker = subprocess.Popen(["sleep", "60"], cwd=folders["used"])

    def prune():
        done = subprocess.run([sys.executable, str(CHECKS), "prune"], cwd=repository, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout

    assert prune() == f"removed the snapshot of a check that died: {folders['dead']}\n"
    # git lists the worktrees by path: the pid of a process started after the pids wrapped around sorts first
    assert sorted(_snapshots(repository)) == sorted([str(folders["alive"]), str(folders["used"])])
    assert not folders["dead"].parent.exists()
    worker.kill()
    worker.wait()
    assert prune() == f"removed the snapshot of a check that died: {folders['used']}\n"
    assert _snapshots(repository) == [str(folders["alive"])]


#: A JUnit report as pytest writes it (xunit2): two passed, one failed, one error, a skip for lack of real data, two
#: skips of the GPU, a known failure (xfail) and a known failure that passed, another xfail and another xpass.
_JUNIT = """\
    <?xml version="1.0" encoding="utf-8"?>
    <testsuites><testsuite name="pytest" tests="9">
    <testcase classname="tests.test_a" name="test_one" time="1.0"/>
    <testcase classname="tests.test_a" name="test_two" time="1.0"/>
    <testcase classname="tests.test_a" name="test_bad" time="1.0"><failure message="no"/></testcase>
    <testcase classname="tests.exchange.test_b.TestCards" name="test_broken" time="1.0"><error message="x"/></testcase>
    <testcase classname="tests.test_c" name="test_data" time="0.0"><skipped type="pytest.skip"
        message="real data absent: set HYTWIN_PINDISC to the folder"/></testcase>
    <testcase classname="tests.test_c" name="test_gpu_1" time="0.0"><skipped type="pytest.skip"
        message="GPU test: set DYNA_JAX_GPU=1"/></testcase>
    <testcase classname="tests.test_c" name="test_gpu_2" time="0.0"><skipped type="pytest.skip"
        message="GPU test: set DYNA_JAX_GPU=1"/></testcase>
    <testcase classname="tests.test_d" name="test_known@gpu" time="1.0"><skipped type="pytest.xfail"
        message="known failure of the GPU mode (tests/known_failures.toml, seen by P11): no"/></testcase>
    <testcase classname="tests.test_d" name="test_fixed" time="1.0"><skipped
        message="xfail-marked test passes unexpectedly"/></testcase>
    <testcase classname="tests.test_d" name="test_marked" time="1.0"><skipped type="pytest.xfail"
        message="a bug of a library"/></testcase>
    <testcase classname="tests.test_d" name="test_marked_passes" time="1.0"><skipped
        message="xfail-marked test passes unexpectedly"/></testcase>
    </testsuite></testsuites>
    """


def _receipts(folder: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CHECKS), *args], cwd=folder, capture_output=True, text=True)


def test_a_receipt_is_written_read_by_status_and_found_from_another_worktree(tmp_path):
    """``checks.py begin`` then ``end`` (as check.sh calls them) with the report `_JUNIT`: the receipt of the tree of
    HEAD in ``<git-common-dir>/dyna_jax-checks``, ``running`` with its pid between the two, then its counts, failures,
    fixed known failures and skips; ``status`` green (exit 0) for the flags of the run or fewer, not for more (exit 1),
    from another worktree of the same commit too, and after a commit that keeps the tree (a rebase that changes
    nothing in it). A run whose process is gone reads ``died``. Only the xfail of a known failure counts as
    ``known``, the xpass of a test of ``tests/known_failures.toml`` as ``fixed``."""
    known = '[[gpu]]\ntest = "tests/test_d.py::test_fixed"\nreason = "r"\nseen_by = "P11"\n'
    repository = _repository(tmp_path / "repo", {"a.txt": "a\n", "tests/known_failures.toml": known})
    commit = _git(repository, "rev-parse", "HEAD")
    tree = _git(repository, "rev-parse", "HEAD^{tree}")
    begun = _receipts(repository, "begin", "--commit", commit, "--branch", "main", "--checkout", str(repository),
                      "--pid", str(os.getpid()), "--jobs", "8", "--full")
    assert begun.returncode == 0, begun.stderr
    path = repository / ".git" / "dyna_jax-checks" / f"{tree}.json"
    run = json.loads(path.read_text())["runs"][0]
    assert run["id"] == begun.stdout.strip() and run["result"] == "running" and run["pid"] == os.getpid()
    assert run["flags"] == {"full": True, "gpu": False, "jobs": 8, "compile_cache": True}
    report = tmp_path / "junit.xml"
    report.write_text(textwrap.dedent(_JUNIT))
    ended = _receipts(repository, "end", "--id", run["id"], "--commit", commit, "--status", "0", "--junit",
                      str(report), "--failed")
    assert ended.returncode == 0 and ended.stdout == f"receipt: {path} (passed)\n", ended.stderr
    run = json.loads(path.read_text())["runs"][0]
    assert run["result"] == "passed" and run["pid"] is None and run["duration_s"] >= 0
    assert run["counts"] == {"passed": 2, "failed": 1, "errors": 1, "skipped": 3, "known": 1, "fixed": 1,
                             "xfailed": 1, "xpassed": 1}
    assert run["failures"] == ["tests/test_a.py::test_bad", "tests/exchange/test_b.py::TestCards::test_broken"]
    assert run["fixed"] == ["tests/test_d.py::test_fixed"]
    assert run["skips"] == {"GPU test: set DYNA_JAX_GPU=1": 2, "real data absent: set HYTWIN_PINDISC to the folder": 1}
    other = tmp_path / "other"
    _git(repository, "worktree", "add", "-q", "-b", "other", str(other), "HEAD")
    for folder in (repository, other):
        shown = _receipts(folder, "status", "--full")
        assert shown.returncode == 0, shown.stdout + shown.stderr
        assert f"HEAD {commit[:7]} (tree {tree[:7]}): 1 receipt" in shown.stdout
        assert re.search(rf"green with --full: passed +--full +{commit[:7]} main, ", shown.stdout)
        assert "2 passed, 3 skipped, 2 failed, 1 known failures, 1 fixed" in shown.stdout
    assert _receipts(other, "status").returncode == 0
    assert _receipts(other, "status", "--gpu").returncode == 1
    _git(other, "commit", "-q", "--allow-empty", "-m", "the same tree")
    assert _receipts(other, "status", "--full").returncode == 0
    (other / "a.txt").write_text("changed\n")
    shown = _receipts(other, "status", "--full")
    assert "the working tree has uncommitted changes: the receipts are those of HEAD" in shown.stdout
    dead = subprocess.Popen(["true"])
    dead.wait()
    _receipts(repository, "begin", "--commit", commit, "--checkout", str(repository), "--pid", str(dead.pid),
              "--jobs", "1", "--gpu")
    shown = _receipts(repository, "status", "--gpu")
    assert shown.returncode == 1 and re.search(rf"\n  died +--gpu +{commit[:7]} \(detached\), since ", shown.stdout)


def test_a_run_that_failed_or_was_stopped_is_not_green(tmp_path):
    """``end`` with a gate failed (pyflakes), and a run stopped by SIGTERM without a report: ``failed`` and
    ``interrupted``, neither green."""
    repository = _repository(tmp_path / "repo", {"a.txt": "a\n"})
    commit = _git(repository, "rev-parse", "HEAD")
    for options, result in ((["--status", "1", "--failed", "pyflakes"], "failed"),
                            (["--status", "143", "--signal", "TERM"], "interrupted")):
        run = _receipts(repository, "begin", "--commit", commit, "--checkout", str(repository), "--pid",
                        str(os.getpid()), "--jobs", "1").stdout.strip()
        ended = _receipts(repository, "end", "--id", run, "--commit", commit, *options)
        assert ended.stdout.endswith(f"({result})\n"), ended.stderr
    shown = _receipts(repository, "status")
    assert shown.returncode == 1 and "gates failed: pyflakes" in shown.stdout and "interrupted" in shown.stdout


# ------------------------------------------------------------------------------------- the real data of --full
def test_full_without_real_data_stops_at_once_and_reads_the_file_of_the_machine(tmp_path):
    """--full without the four variables nor the file: exit 2 at once, the message names the file; the file (a
    comment on its line and after a value, a blank line, quotes, a leading ~) sets them, but not one already set; a
    relative folder is made absolute from the checkout (the tests run in the snapshot); a line that is not NAME=value
    is refused with its number."""
    done = _check("--full", DYNA_JAX_ENV_FILE=str(tmp_path / "env"))
    assert done.returncode == 2
    assert "--full runs the tests on the real data:\n  HYTWIN_USECASES is not set\n" in done.stderr
    assert f"write the four folders in {tmp_path / 'env'}, one line NAME=value each" in done.stderr
    for name in ("cases", "repo", "disc", "other", "reference"):
        (tmp_path / name).mkdir()
    (tmp_path / "env").write_text(f"# the real data\n\nHYTWIN_USECASES=~/cases   # a comment\n"
                                  f"  HYTWIN_REPO=\"{tmp_path}/repo\" # quoted\nHYTWIN_PINDISC={tmp_path}/disc\n"
                                  f"HYTWIN_PINDISC_REFERENCE={tmp_path}/reference\n")
    done = _check("--full", DYNA_JAX_ENV_FILE=str(tmp_path / "env"), HOME=str(tmp_path),
                  HYTWIN_PINDISC=str(tmp_path / "other"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[:4] == [f"HYTWIN_USECASES={tmp_path}/cases", f"HYTWIN_REPO={tmp_path}/repo",
                                            f"HYTWIN_PINDISC={tmp_path}/other",
                                            f"HYTWIN_PINDISC_REFERENCE={tmp_path}/reference"]
    relative = os.path.relpath(tmp_path / "other", ROOT)                  # from the checkout: made absolute
    done = _check("--full", DYNA_JAX_ENV_FILE=str(tmp_path / "env"), HOME=str(tmp_path), HYTWIN_PINDISC=relative)
    assert done.returncode == 0 and f"HYTWIN_PINDISC={tmp_path}/other" in done.stdout.splitlines(), done.stderr
    done = _check("--full", DYNA_JAX_ENV_FILE=str(tmp_path / "env"), HYTWIN_REPO=str(tmp_path / "nowhere"))
    assert done.returncode == 2 and f"HYTWIN_REPO={tmp_path}/nowhere is not a folder" in done.stderr
    (tmp_path / "env").write_text("HYTWIN_USECASES=/x\nexport HYTWIN_REPO /y\n")
    done = _check(DYNA_JAX_ENV_FILE=str(tmp_path / "env"))
    assert done.returncode == 2 and f"{tmp_path / 'env'}, line 2: expected NAME=value, not: export" in done.stderr


_REAL_DATA = {
    "pytest.ini": _PROJECT["pytest.ini"],
    "tests/test_data.py": """\
        import pytest

        def test_on_real_data():
            pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")

        @pytest.mark.gpu
        def test_on_the_gpu():
            pass
        """,
}


def test_under_full_a_test_skipped_for_lack_of_real_data_fails(tmp_path):
    """``DYNA_JAX_REAL_DATA=1`` (what check.sh --full exports): the skip that names a variable HYTWIN_ fails with a
    message that names the file of the machine; the skip of the GPU test stays a skip. Without it, two skips."""
    project = _project(tmp_path, _REAL_DATA)
    for real, outcome in (("1", "1 failed, 1 skipped"), ("", "2 skipped")):
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist"],
                              cwd=project, capture_output=True, text=True, timeout=120,
                              env=_environment(DYNA_JAX_REAL_DATA=real, JAX_ENABLE_COMPILATION_CACHE="false",
                                               DYNA_JAX_ENV_FILE="/the/env"))
        assert outcome in done.stdout, done.stdout
        if real:
            assert "FAILED tests/test_data.py::test_on_real_data" in done.stdout
            assert "--full runs the tests on the real data (DYNA_JAX_REAL_DATA=1): write the variable in /the/env" \
                in done.stdout


# ------------------------------------------------------------------------------------- the known failures of the GPU
_KNOWN = {
    "pytest.ini": _PROJECT["pytest.ini"],
    "tests/known_failures.toml": """\
        [[gpu]]
        test = "tests/test_gpu_mode.py::test_known"
        reason = "a round-off on the GPU"
        seen_by = "P11"

        [[gpu]]
        test = "tests/test_gpu_mode.py::test_fixed[2]"
        reason = "fixed since"
        seen_by = "E8"
        """,
    "tests/test_gpu_mode.py": """\
        import pytest

        def test_known():
            assert 1 + 1 == 3

        @pytest.mark.parametrize("n", [1, 2])
        def test_fixed(n):
            pass

        @pytest.mark.gpu
        def test_new():
            assert False, "a new failure"
        """,
}


@pytest.mark.parametrize("processes", [[], ["-n", "2", "--dist", "loadgroup"]])
def test_a_known_failure_of_the_gpu_mode_is_green_a_new_one_red(tmp_path, processes):
    """``DYNA_JAX_GPU=1``: the known failure is an xfail and the known one that passes is fixed (the summary counts
    them and names the fixed one): green without the new failure (``-k "not new"``), red with it; in one process
    and in two. On the CPU the known failure fails (red). JAX is not imported by these tests."""
    if processes:
        pytest.importorskip("xdist")
    project = _project(tmp_path, _KNOWN)

    def run(gpu, *options):
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                               *(processes or ["-p", "no:xdist"]), *options], cwd=project, capture_output=True,
                              text=True, timeout=120, env=_environment(DYNA_JAX_GPU=gpu,
                                                                       JAX_ENABLE_COMPILATION_CACHE="false"))

    done = run("1", "-k", "not new")
    assert done.returncode == 0, done.stdout
    assert "known failures of the GPU mode (tests/known_failures.toml): 1 still fail, 1 fixed" in done.stdout
    assert "fixed, to remove from tests/known_failures.toml: tests/test_gpu_mode.py::test_fixed[2]" in done.stdout
    assert re.search(r"\n1 passed, (1 deselected, )?1 xfailed, 1 xpassed in", done.stdout)
    done = run("1")
    assert done.returncode == 1 and "FAILED tests/test_gpu_mode.py::test_new" in done.stdout, done.stdout
    done = run("", "-k", "not new")
    assert done.returncode == 1 and "FAILED tests/test_gpu_mode.py::test_known" in done.stdout, done.stdout


def test_the_known_failures_of_the_repository_are_well_formed():
    """Each entry of ``tests/known_failures.toml``: a test id of an existing file of tests/, a reason and a task; no
    test twice. The file may hold none (task T01.8 fixed the 12 of 03/12/2026)."""
    import tomllib
    entries = tomllib.loads((ROOT / "tests" / "known_failures.toml").read_text()).get("gpu", [])
    assert len({entry["test"] for entry in entries}) == len(entries)
    for entry in entries:
        assert set(entry) == {"test", "reason", "seen_by"}, entry
        assert (ROOT / entry["test"].split("::")[0]).is_file(), entry["test"]
        assert entry["reason"].strip() and entry["seen_by"].strip()


# ----------------------------------------------------------------------------------------------- --changed
_CHANGED = {
    "dyna_jax/__init__.py": "",
    "dyna_jax/solve/__init__.py": "",
    "dyna_jax/solve/_core.py": "def solve_it():\n    return 1\n\n\ndef _helper():\n    return 2\n",
    "dyna_jax/other.py": "def other_thing():\n    return 3\n",
    "tools/helper.py": "X = 1\n",
    "tests/test_a.py": "import dyna_jax as dj\n\n\ndef test_a():\n    assert dj.solve_it\n",
    "tests/test_b.py": "def test_b():\n    pass\n",
    "tests/test_c.py": "def test_c():\n    pass\n",
    "tests/test_d.py": "from helper import X\n",
    "tests/exchange/test_e.py": "from dyna_jax.other import other_thing\n",
}


def test_changed_selects_the_tests_that_name_what_the_branch_changed(tmp_path):
    """A branch changes a private helper of ``dyna_jax/solve/_core.py`` (its public ``solve_it`` named by test_a),
    test_c itself and ``tools/helper.py`` (imported by test_d): those three; with ``--worktree`` and an uncommitted
    change of ``dyna_jax/other.py``, test_e too; tests/conftest.py changed is said, not selected. check.sh --changed
    passes them to pytest (dry run)."""
    repository = _repository(tmp_path / "repo", _CHANGED)
    _git(repository, "checkout", "-q", "-b", "task")
    _commit(repository, {"dyna_jax/solve/_core.py": _CHANGED["dyna_jax/solve/_core.py"].replace("2", "4"),
                         "tests/test_c.py": "def test_c():\n    assert True\n", "tools/helper.py": "X = 2\n",
                         "tests/conftest.py": "\n"})
    done = _receipts(repository, "changed")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["tests/test_a.py", "tests/test_c.py", "tests/test_d.py"]
    assert "tests/conftest.py changed: it acts on every test, none selected" in done.stderr
    assert "4 files changed since" in done.stderr
    (repository / "dyna_jax" / "other.py").write_text("def other_thing():\n    return 5\n")
    done = _receipts(repository, "changed", "--worktree")
    assert done.stdout.split() == ["tests/exchange/test_e.py", "tests/test_a.py", "tests/test_c.py",
                                   "tests/test_d.py"]
    for name in ("tools/check.sh", "tools/checks.py", "tools/test_durations.py"):
        (repository / name).write_text((ROOT / name).read_text())
    done = subprocess.run(["bash", "tools/check.sh", "--changed", "--worktree"], cwd=repository, capture_output=True,
                          text=True, env=_environment(CHECK_DRY_RUN="1", PYTHON=sys.executable), timeout=60)
    assert done.returncode == 0, done.stderr
    assert _command(done)[-5:] == ["--durations=30", "tests/exchange/test_e.py", "tests/test_a.py",
                                   "tests/test_c.py", "tests/test_d.py"]


# ------------------------------------------------------------------------------------------------------- locks.py
def test_locks_shows_the_holder_and_the_queue_of_a_lock(tmp_path):
    """This process holds ``perf.lock`` (with the line ``since`` a holder writes), two ``flock(1)`` wait for it in
    turn: ``tools/locks.py --folder`` names the holder and its time, then the two waiters in their order; a text that
    names another process is said to be an earlier holder's, and its time is not taken; ``free`` once released (the
    waiters then take it in turn and end). Another lock of the folder is free."""
    lock = tmp_path / "perf.lock"
    (tmp_path / "integrate.lock").touch()
    since = datetime.datetime.fromisoformat("2026-12-03T09:00:00+01:00")
    with open(lock, "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        held.write(f"pid {os.getpid()} in {ROOT} (a test) since {since.isoformat()}\n")
        held.flush()
        waiters = []
        for _ in range(2):
            waiters.append(subprocess.Popen(["flock", "-w", "60", str(lock), "true"]))
            end = time.monotonic() + 30
            while f" {waiters[-1].pid} " not in Path("/proc/locks").read_text():
                assert time.monotonic() < end
                time.sleep(0.05)
        done = subprocess.run([sys.executable, str(LOCKS), "--folder", str(tmp_path)], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert lines[0] == f"{tmp_path / 'integrate.lock'}: free"
        assert lines[1] == f"{lock}: held"
        assert lines[2].startswith(f"  held by pid {os.getpid()} since {since.astimezone():%d/%m %H:%M} (")
        assert sys.executable in lines[2]
        assert lines[3] == f"  its text: pid {os.getpid()} in {ROOT} (a test) since 2026-12-03T09:00:00+01:00"
        for rank, waiter in enumerate(waiters, 1):
            assert re.fullmatch(rf"  waiting {rank}: pid {waiter.pid}, started \d\d/\d\d \d\d:\d\d \(\d+ min ago\): "
                                rf"flock -w 60 {re.escape(str(lock))} true", lines[3 + rank]), lines
        assert lines[6].startswith("checks running (")
        held.seek(0)
        held.truncate()
        held.write("pid 1 in /elsewhere since 2026-12-01T08:00:00+01:00\n")      # an earlier holder's text
        held.flush()
        lines = subprocess.run([sys.executable, str(LOCKS), "--folder", str(tmp_path)], cwd=ROOT,
                               capture_output=True, text=True, timeout=60).stdout.splitlines()
        assert "since 01/12 08:00" not in lines[2], lines
        assert lines[3] == "  the text of the lock is an earlier holder's: pid 1 in /elsewhere since " \
                           "2026-12-01T08:00:00+01:00"
    for waiter in waiters:
        assert waiter.wait(timeout=60) == 0
    done = subprocess.run([sys.executable, str(LOCKS), "--folder", str(tmp_path)], capture_output=True, text=True)
    assert f"{lock}: free" in done.stdout


def test_the_queue_of_a_lock_reads_the_blocked_lines_of_proc_locks(tmp_path):
    """`queue` on a table of ``/proc/locks`` written by hand: the holder, then the blocked (``->``) in their order;
    the locks of other files left out."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import locks
    finally:
        sys.path.pop(0)
    path = tmp_path / "perf.lock"
    path.touch()
    here = locks.where(path)
    table = textwrap.dedent(f"""\
        1: POSIX  ADVISORY  READ 813283 103:03:98249414 128 128
        2: FLOCK  ADVISORY  WRITE 111 {here} 0 EOF
        2: -> FLOCK  ADVISORY  WRITE 333 {here} 0 EOF
        2: -> FLOCK  ADVISORY  WRITE 222 {here} 0 EOF
        3: FLOCK  ADVISORY  WRITE 444 103:03:1 0 EOF
        3: -> FLOCK  ADVISORY  WRITE 555 103:03:1 0 EOF
        """)
    assert locks.queue(path, table) == ([111], [333, 222])
