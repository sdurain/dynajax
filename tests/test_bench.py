"""The performance suite (`bench/suite.py`, `bench/cases.py`, `bench/compare.py`) and the harness (`tools/perf.sh`):
the comparison of two campaigns on files written by hand, the format, the baseline of main, the bench lock, the
speed oracle of the explicit cases (the loop by hand equals dyna_jax), and real tiny campaigns (slow): the format,
the statuses, the value of control equal to the analysis itself, the budget, the GPU.

`bench/` is not on the path of the tests: its modules are imported by file (`_module`) or run in a subprocess, from
the root of this checkout (they import its dyna_jax).
"""
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _module(name):
    """``bench/<name>.py`` imported by file, once (its dataclasses need it in ``sys.modules``)."""
    if f"bench_{name}" in sys.modules:
        return sys.modules[f"bench_{name}"]
    spec = importlib.util.spec_from_file_location(f"bench_{name}", ROOT / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare = _module("compare")


def run_line(case="static", warm=(0.4, 0.4, 0.4), check=-1e-3, n=4, device="cpu", status="ok", **more):
    line = {"case": case, "variant": {"preconditioner": "auto"}, "n": n, "device": device, "free_dofs": 1200,
            "nnz": 69966, "build_s": 0.5, "first_s": 2.0, "warm_s": list(warm), "iterations": 2, "steps": None,
            "memory": {"host_peak_bytes": 2**30, "device_peak_bytes": None},
            "settings": ["static analysis: 1200 free dofs"], "warnings": [], "check": check, "status": status,
            "reason": None}
    line.update(more)
    return line


def campaign(runs, commit="abc1234", date="2026-11-28T10:00:00+01:00", dirty=False):
    return {"schema": "dyna_jax-bench/1", "date": date, "commit": commit, "dirty": dirty, "machine": {},
            "versions": {}, "environment": {}, "gpu_load": [], "runs": runs}


def write(path, data):
    path.write_text(json.dumps(data))
    return path


# ------------------------------------------------------------------------------------------------- compare.py
def test_compare_flags_the_slower_measure_and_the_changed_result(tmp_path):
    """Three measures in common: one 1.5 times slower by 0.2 s (slower), one slower by 0.01 s only (no flag: within the
    0.05 s of noise), one whose value of control changes by 1e-6 relative (result changed, above the 1e-8 of a direct
    path); one missing from B. The exit status is 1; without the first and the third, 0."""
    A = campaign([run_line(n=4, warm=(0.4,) * 3), run_line(n=8, warm=(0.01,) * 3),
                  run_line(n=12, check=-1e-3), run_line(n=16)])
    B = campaign([run_line(n=4, warm=(0.6,) * 3), run_line(n=8, warm=(0.02,) * 3),
                  run_line(n=12, check=-1e-3 * (1 + 1e-6))], commit="def5678")
    table, bad = compare.compare(A, B)
    rows = {line.split(" | ")[2]: line for line in table.splitlines() if line.startswith("| static")}
    assert "slower" in rows["4"] and "result changed" not in rows["4"]
    assert "slower" not in rows["8"] and "faster" not in rows["8"]
    assert "result changed" in rows["12"] and "slower" not in rows["12"]
    assert "Only in A (missing from B):" in table and "static {\"preconditioner\": \"auto\"} 16 cpu" in table
    assert bad
    a, b = write(tmp_path / "a.json", A), write(tmp_path / "b.json", B)
    assert compare.main([str(a), str(b)]) == 1
    B["runs"] = [B["runs"][1]]
    assert compare.main([str(a), str(write(tmp_path / "b.json", B))]) == 0


@pytest.mark.parametrize("factor, flagged", [(1.3, True), (1.1, False)])
def test_compare_detects_a_slowdown_of_1_3_and_says_nothing_at_1_1(factor, flagged):
    """A measure of 1 s made ``factor`` times slower: flagged slower at 1.3 (threshold 1.25), nothing at 1.1."""
    A = campaign([run_line(warm=(1.0, 1.0, 1.0))])
    B = campaign([run_line(warm=(factor,) * 3)], commit="def5678")
    table, bad = compare.compare(A, B)
    assert bad is flagged and ("slower" in table) is flagged


def test_compare_flags_a_status_that_regresses_and_a_path_that_changes():
    """ok in A, timeout in B, or refused by the library in B (a ValueError: noted skipped): regressions; a GPU missing
    in B (skipped otherwise): said, not a regression; another INFO message of the first call: path changed, not a
    regression either."""
    A = campaign([run_line(n=4), run_line(n=8), run_line(n=12), run_line(n=16)])
    B = campaign([run_line(n=4, warm=(), status="timeout", check=None),
                  run_line(n=8, settings=["static analysis: 1200 free dofs, on gpu"]),
                  run_line(n=12, warm=(), status="skipped", check=None, reason="refused by the library: bad shape"),
                  run_line(n=16, warm=(), status="skipped", check=None, reason="no GPU: none found")],
                 commit="def5678")
    table, bad = compare.compare(A, B)
    assert bad
    rows = {line.split(" | ")[2]: line for line in table.splitlines() if line.startswith("| static")}
    assert "status changed (ok -> timeout)" in rows["4"] and "path changed" in rows["8"]
    assert "status changed (ok -> skipped, refused)" in rows["12"]
    assert "status ok -> skipped" in rows["16"] and "changed" not in rows["16"]
    assert not compare.compare(A, dict(B, runs=B["runs"][1:2] + B["runs"][3:]))[1]


def test_compare_flags_a_value_of_control_that_is_no_longer_finite():
    """A value of control that becomes NaN (a run that diverges) is a result changed; NaN on both sides is not."""
    A = campaign([run_line(n=4), run_line(n=8, check=float("nan"))])
    B = campaign([run_line(n=4, check=float("nan")), run_line(n=8, check=float("nan"))], commit="def5678")
    table, bad = compare.compare(A, B)
    rows = {line.split(" | ")[2]: line for line in table.splitlines() if line.startswith("| static")}
    assert bad and "result changed (-0.001 -> nan)" in rows["4"] and "result changed" not in rows["8"]


def test_compare_refuses_a_missing_field_and_an_unknown_schema(tmp_path):
    """A campaign without ``runs[0]["warm_s"]`` is refused with a message that names the field (exit 2), and so is
    an unknown schema."""
    good = write(tmp_path / "good.json", campaign([run_line()]))
    broken = campaign([run_line()])
    del broken["runs"][0]["warm_s"]
    with pytest.raises(compare.FormatError, match=r'runs\[0\]\["warm_s"\] is missing'):
        compare.load(write(tmp_path / "broken.json", broken))
    assert compare.main([str(tmp_path / "broken.json"), str(good)]) == 2
    other = dict(campaign([run_line()]), schema="dyna_jax-bench/0")
    with pytest.raises(compare.FormatError, match="schema 'dyna_jax-bench/0'"):
        compare.load(write(tmp_path / "other.json", other))


@pytest.fixture
def history(tmp_path):
    """A git repository of its own, so that these tests never read the main of this checkout, which the other tasks
    move during a check (two failures in 19 tasks up to 03/12, task H2): ``main`` has three commits, the library
    (``dyna_jax/``) changed by the second and not by the third, and the branch ``task`` checked out (HEAD) has one
    commit more. Returns ``git(*args)`` in it; its folder is ``git.root``."""
    root = tmp_path / "history"
    root.mkdir()
    identity = {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.org", "GIT_COMMITTER_NAME": "test",
                "GIT_COMMITTER_EMAIL": "test@example.org"}

    def git(*args):
        return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=root, capture_output=True, text=True,
                              check=True, env=dict(os.environ, **identity)).stdout.strip()

    git("init", "-q")
    git("symbolic-ref", "HEAD", "refs/heads/main")
    (root / "dyna_jax").mkdir()
    for library, note in (("one", "1"), ("two", "2"), ("two", "3"), ("two", "task")):
        if note == "task":
            git("checkout", "-q", "-b", "task")
        (root / "dyna_jax" / "core.py").write_text(f"VERSION = {library!r}\n")
        (root / "notes.txt").write_text(note)
        git("add", "-A")
        git("commit", "-q", "-m", f"commit {note}")
    git.root = root
    return git


def test_the_baseline_is_the_latest_campaign_of_main_per_device(tmp_path, history):
    """B on HEAD: its baseline per device is the latest (by date) campaign whose commit is an ancestor of HEAD and of
    main, not dirty, with measures ok on that device: main~1 for the CPU (newer than main~2), main~2 for the GPU
    (main~1 has none); a newer dirty campaign, one on a commit outside the history and a newer partial one (a few
    cases or sizes) are left out. On the repository of `history`."""
    git = history
    old, new = git("rev-parse", "--short", "main~2"), git("rev-parse", "--short", "main~1")
    write(tmp_path / "old.json", campaign([run_line(), run_line(device="gpu")], commit=old,
                                          date="2026-11-01T10:00:00+01:00"))
    write(tmp_path / "new.json", campaign([run_line()], commit=new, date="2026-11-02T10:00:00+01:00"))
    write(tmp_path / "dirty.json", campaign([run_line(), run_line(device="gpu")], commit=new, dirty=True,
                                            date="2026-11-03T10:00:00+01:00"))
    write(tmp_path / "stranger.json", campaign([run_line(), run_line(device="gpu")], commit="0123456",
                                               date="2026-11-04T10:00:00+01:00"))
    write(tmp_path / "partial.json", dict(campaign([run_line(), run_line(device="gpu")], commit=new,
                                                   date="2026-11-04T11:00:00+01:00"), mode="partial"))
    b = write(tmp_path / "b.json", campaign([run_line(), run_line(device="gpu")], commit=git("rev-parse", "HEAD"),
                                            date="2026-11-05T10:00:00+01:00"))
    found = compare.baselines(b, root=history.root)
    assert {device: path.name for device, path in found.items()} == {"cpu": "new.json", "gpu": "old.json"}


def test_a_campaign_of_a_branch_that_kept_the_library_of_main_is_a_baseline(tmp_path, history):
    """A campaign whose commit is not on main (a branch rebased since, a commit unknown here) is a baseline when its
    library (the tree of ``dyna_jax/``) is that of the commit of main it started from (``base``): that of a task that
    changes nothing in the library (P1, P8); with another library, it is not. On the repository of `history`, whose
    main~2 has another library than main~1."""
    git = history
    base = git("rev-parse", "--short", "main~1")
    tree = git("rev-parse", "main~1:dyna_jax")
    kept = dict(campaign([run_line()], commit="0123456", date="2026-11-02T10:00:00+01:00"), base=base, library=tree)
    changed = dict(campaign([run_line(device="gpu")], commit="0123456", date="2026-11-03T10:00:00+01:00"), base=base,
                   library=git("rev-parse", "main~2:dyna_jax"))
    assert changed["library"] != tree
    assert compare.of_main(history.root, kept) == base and compare.of_main(history.root, changed) is None
    write(tmp_path / "kept.json", kept)
    write(tmp_path / "changed.json", changed)
    b = write(tmp_path / "b.json", campaign([run_line(), run_line(device="gpu")], commit=git("rev-parse", "HEAD"),
                                            date="2026-11-05T10:00:00+01:00"))
    assert {device: path.name for device, path in compare.baselines(b, root=history.root).items()} == \
        {"cpu": "kept.json"}


def test_the_objectives_read_the_ratio_of_the_explicit_loop_against_the_loop_by_hand():
    """`compare.objectives`: dyna_jax 1.5 times the loop by hand on the GPU (above 1.3: not met), the tip equal."""
    extra = {"steps_per_call": 1000}
    B = campaign([run_line("explicit_hand", warm=(0.15,), n=4, device="gpu", variant={"loop": "dyna_jax"},
                           extra=extra),
                  run_line("explicit_hand", warm=(0.10,), n=4, device="gpu", variant={"loop": "hand"}, extra=extra)])
    text = compare.objectives(B)
    assert "explicit gpu n = 4 (1200 dofs), dyna_jax / by hand (0.15 / 0.1 ms per step; the tip within 0.0e+00): " \
           "1.50 (target <= 1.3): NOT met" in text


def test_the_objectives_read_the_batch_at_equal_steps_and_each_case_its_steps():
    """`compare.objectives` on ``explicit_batch`` (task P6): the target at equal steps read on the variant with the
    floor (``substeps=k``: 1.1 times the loop by hand, met; its throughput 2.8e5 case-steps per s at 1024 cases,
    met), the default (each case its steps: 1.5 times, not met) on its own line."""
    extra = {"case_steps_per_call": 1024 * 1000}
    B = campaign([run_line("explicit_batch", warm=(5.5,), n=1024, device="gpu", variant={"loop": "dyna_jax"},
                           extra=extra),
                  run_line("explicit_batch", warm=(4.0,), n=1024, device="gpu",
                           variant={"loop": "dyna_jax", "floor": True}, extra=extra),
                  run_line("explicit_batch", warm=(3.6,), n=1024, device="gpu", variant={"loop": "hand"},
                           extra=extra)])
    text = compare.objectives(B)
    assert "vmap gpu of 1024 cases at equal steps (the floor, substeps=k), dyna_jax / by hand (2.56e+05 and " \
           "2.84e+05 case-steps per s): 1.11 (target <= 1.3): met" in text
    assert "vmap gpu of 1024 cases each case its steps, dyna_jax / by hand (1.86e+05 and 2.84e+05 case-steps per " \
           "s): 1.53 (target <= 1.3): NOT met" in text
    assert "vmap gpu of 1024 cases at equal steps (the floor), dyna_jax throughput (case-steps per s): 2.56e+05 " \
           "(target >= 2.5e5): met" in text


def test_the_objective_of_a_batch_of_16_cases_reads_microseconds_per_step():
    """`compare.objectives` on ``explicit_batch`` of 16 cases on the GPU with the floor (task P12): the seconds of a
    call over the steps of a case, 0.085 s over 1000 steps, 85 us per step (met, target <= 90); 0.114 s, not met;
    without ``steps_per_case``, not measured."""
    for warm, value, state in ((0.085, "85", "met"), (0.114, "114", "NOT met")):
        B = campaign([run_line("explicit_batch", warm=(warm,), n=16, device="gpu",
                               variant={"loop": "dyna_jax", "floor": True},
                               extra={"steps_per_case": 1000, "case_steps_per_call": 16000})])
        assert f"vmap gpu of 16 cases at equal steps, us per step (a step of the batch; 114 before task P12): " \
               f"{value} (target <= 90): {state}" in compare.objectives(B)
    B = campaign([run_line("explicit_batch", warm=(0.085,), n=16, device="gpu",
                           variant={"loop": "dyna_jax", "floor": True})])
    assert "vmap gpu of 16 cases at equal steps, us per step (a step of the batch; 114 before task P12): - (target " \
           "<= 90): not measured" in compare.objectives(B)


def test_the_objectives_of_the_internal_force_without_its_steps_are_not_measured():
    """`compare.objectives` on ``internal_force`` of the cell matrices at n = 32 on the GPU without ``steps_per_call``
    (a campaign of before the field, or written by hand): its two targets "not measured", no error (task P5)."""
    B = campaign([run_line("internal_force", warm=(0.8,), n=32, device="gpu", variant={"path": "cells"})])
    text = compare.objectives(B)
    assert "internal force gpu n = 32 by the cell matrices, ms per step (the scatter of the audit 4.88): - (target " \
           "<= 1.95): not measured" in text
    assert "internal force gpu n = 32 by the cell matrices against Warp's kernel of the cells (1.30 ms per step, " \
           "audit): - (target <= 1.3): not measured" in text


def test_the_objectives_read_the_first_call_of_a_second_process_with_the_compilation_cache():
    """`compare.objectives` on ``compile_cache``: its first call without the cache over the best first call of a
    process on the warm folder, against 3 (task P7): 2.0 s over 0.5 s is met, 2.0 s over 1.0 s is not."""
    B = campaign([run_line("compile_cache", warm=(0.6, 0.5), variant={"of": "static"}),
                  run_line("compile_cache", warm=(1.0, 1.2), device="gpu", variant={"of": "modal"})])
    text = compare.objectives(B)
    assert "compilation cache, static cpu n = 4 (without / warm: 2 / 0.5 s): 4.00 (target >= 3): met" in text
    assert "compilation cache, modal gpu n = 4 (without / warm: 2 / 1 s): 2.00 (target >= 3): NOT met" in text


# ------------------------------------------------------------------------------------------------- the lock
def test_a_second_bench_waits_for_the_lock_and_says_so(tmp_path):
    """The lock held (``flock``, as a running campaign or ``flock(1)`` holds it): suite.py says who holds it (its pid
    and command line, read in ``/proc/locks``) and waits; with ``--lock-wait 1`` it gives up (exit 3) without
    measuring."""
    lock = tmp_path / "perf.lock"
    with open(lock, "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        done = subprocess.run([PYTHON, "bench/suite.py", "--devices", "cpu", "--cases", "assembly", "--sizes", "2",
                               "--lock-wait", "1", "--out", str(tmp_path / "c.json")], cwd=ROOT, capture_output=True,
                              text=True, env=dict(os.environ, DYNA_JAX_PERF_LOCK=str(lock)), timeout=120)
    assert done.returncode == 3, done.stderr
    assert "waiting for the bench lock" in done.stdout and f"pid {os.getpid()} (" in done.stdout
    assert not (tmp_path / "c.json").exists()


def test_a_bench_waits_for_the_lock_blocked_in_its_queue(tmp_path):
    """The lock held by this process: suite.py waits blocked in the kernel's queue of the lock (a line ``->`` of
    ``/proc/locks`` with its pid), as a ``flock(1)`` waits, not by polling it, which lost against them (task H2), and
    ``tools/locks.py`` shows it waiting; stopped by SIGTERM there."""
    lock = tmp_path / "perf.lock"
    with open(lock, "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        bench = subprocess.Popen([PYTHON, "bench/suite.py", "--devices", "cpu", "--cases", "assembly", "--sizes", "2",
                                  "--lock-wait", "300", "--out", str(tmp_path / "c.json")], cwd=ROOT,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env=dict(os.environ, DYNA_JAX_PERF_LOCK=str(lock)))
        try:
            stat = os.stat(lock)
            blocked = f"-> FLOCK  ADVISORY  WRITE {bench.pid} {os.major(stat.st_dev):02x}:" \
                      f"{os.minor(stat.st_dev):02x}:{stat.st_ino} "
            end = time.monotonic() + 120
            while blocked not in Path("/proc/locks").read_text():
                assert bench.poll() is None and time.monotonic() < end, bench.communicate()[0]
                time.sleep(0.1)
            shown = subprocess.run([PYTHON, "tools/locks.py", "--folder", str(tmp_path)], cwd=ROOT,
                                   capture_output=True, text=True, timeout=60).stdout
            assert f"  waiting 1: pid {bench.pid}, started " in shown and "bench/suite.py --devices cpu" in shown
        finally:
            bench.terminate()
            output = bench.communicate(timeout=60)[0]
    assert "waiting for the bench lock" in output and "(tools/locks.py shows the queue)" in output
    assert not (tmp_path / "c.json").exists()


def test_the_machine_readings_tolerate_a_missing_gpu_and_the_socket_option_wins(monkeypatch):
    """No reading of nvidia-smi (missing, ``[N/A]``): the GPU counts as calm, the campaign goes on; ``--socket none``
    wins over ``PERF_SOCKET`` (the option given, then the environment, then auto)."""
    import types

    suite = _module("suite")

    def smi(output):
        return lambda *args, **kwargs: types.SimpleNamespace(stdout=output)

    monkeypatch.setattr(suite.subprocess, "run", smi("[N/A], 12\n"))
    assert suite.gpu_query() is None and suite.gpu_calm() == (True, "no reading of nvidia-smi")
    monkeypatch.setattr(suite.subprocess, "run", smi("75, 1234\n"))
    assert suite.gpu_calm() == (False, "75 %")
    monkeypatch.undo()
    monkeypatch.setenv("PERF_SOCKET", "1")
    socket, cpus = suite.choose_socket(types.SimpleNamespace(socket="none"))
    assert socket is None and cpus == sorted(os.sched_getaffinity(0))


def test_perf_sh_refuses_an_unknown_option():
    done = subprocess.run(["tools/perf.sh", "--bogus"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 2 and "unknown option --bogus" in done.stderr


# ------------------------------------------------------------------------------------------------- the speed oracle
@pytest.mark.slow
def test_the_loop_by_hand_equals_dyna_jax_on_the_beam_of_2():
    """`cases.HandLeapfrog`, the speed oracle of the explicit cases: the tip deflection at the 10 saved instants of
    the beam of n = 2 (216 free dofs, the steps of dyna_jax: `cases.explicit_path`, about 200) equals that of
    `transient_analysis` in central differences, within 1e-12 of its largest value (measured 3.5e-16), and so does its
    gradient in E through 1000 steps (`explicit_grad`, within 1e-10: measured 1.9e-13). On the CPU in both modes of
    the tests (30 s)."""
    cases = _module("cases")
    import jax

    with jax.default_device(jax.devices("cpu")[0]):         # the CPU in the GPU mode of the tests too
        _hand_against_dyna_jax(cases)


def _hand_against_dyna_jax(cases):
    import jax

    model = cases.beam(2)
    hand = cases.CASES["explicit_hand"].prepare(2, {"loop": "hand"}, "cpu")
    by_hand = np.asarray(jax.block_until_ready(hand.run()))
    library = cases.CASES["explicit_hand"].prepare(2, {"loop": "dyna_jax"}, "cpu")
    out = library.run()
    library.check(out)                                       # its steps are those of the probe
    reference = np.asarray(out.observed["tip"])[1:]
    assert by_hand.shape == reference.shape == (cases.N_SAVE,)
    assert np.abs(by_hand - reference).max() <= 1e-12 * np.abs(reference).max()
    assert hand.extra["steps_per_call"] == library.extra["steps_per_call"] <= 200
    gradients = [float(cases.CASES["explicit_grad"].prepare(2, {"loop": loop}, "cpu").run())
                 for loop in ("dyna_jax", "hand")]
    assert gradients[1] == pytest.approx(gradients[0], rel=1e-10)
    assert model.free_dofs == cases.beam_free_dofs(2) == 216


def test_every_variant_of_matvec_runs_and_meets_its_oracle_on_small_models():
    """The case ``matvec`` (task P3) on the hollow cube of h = 0.1 (723 free dofs) and the beam of n = 2 (216): each of
    its variants, prepared and run on the CPU, meets its oracle (100 chained products against SciPy's within 1e-12:
    measured 0 to 1e-15; 100 iterations of JAX's CG on dyna_jax's product against SciPy's, f . u within 1e-6:
    measured 0 to 6e-14), and says its products or iterations per call (10 s)."""
    cases = _module("cases")
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        for size in (0.1, 2):
            for variant in cases.CASES["matvec"].variants:
                measured = cases.CASES["matvec"].prepare(size, dict(variant), "cpu")
                out = jax.block_until_ready(measured.run())
                oracle = measured.oracle(out)
                assert oracle["gap"] <= oracle["tol"], (size, variant, oracle)
                assert np.isfinite(measured.check(out)), (size, variant)
                per_call = measured.extra.get("iterations_per_call") or measured.extra.get("products_per_call")
                assert per_call == (cases.KRYLOV_ITERATIONS if "krylov" in variant else
                                    cases.PRODUCTS * (cases.MATVEC_BATCH if variant.get("batch") else 1))


def test_the_objectives_read_the_krylov_of_matvec_against_scipy():
    """`compare.objectives`: JAX's CG on dyna_jax's product 1.5 times SciPy's at the same iterations, at h = 0.04 (met,
    the target is 2), and 2.5 times on the beam of 8 (not met)."""
    B = campaign([run_line("matvec", warm=(0.15,), n=0.04, variant={"over": "dyna_jax", "krylov": "cg"},
                           free_dofs=23058),
                  run_line("matvec", warm=(0.10,), n=0.04, variant={"over": "scipy", "krylov": "cg"}),
                  run_line("matvec", warm=(0.25,), n=8, variant={"over": "dyna_jax", "krylov": "cg"}, free_dofs=7776),
                  run_line("matvec", warm=(0.10,), n=8, variant={"over": "scipy", "krylov": "cg"})])
    text = compare.objectives(B)
    assert "Krylov cpu h = 0.04 (23058 dofs), JAX's CG on the product of dyna_jax / SciPy's CG, the same iterations: " \
           "1.50 (target <= 2): met" in text
    assert "Krylov cpu n = 8 (7776 dofs), JAX's CG on the product of dyna_jax / SciPy's CG, the same iterations: " \
           "2.50 (target <= 2): NOT met" in text


def test_the_objective_of_the_static_end_to_end_reads_the_default_and_not_the_jacobi_variant():
    """`compare.objectives`: the static of the hollow cube of h = 0.04 end to end is the variant ``{"solver":
    "static_analysis"}`` (the factorization on the CPU), even when the variant with ``"preconditioner": "jacobi"``
    (which contains it) comes first in the campaign."""
    B = campaign([run_line("tm_static", warm=(1.0,), n=0.04, variant={"solver": "static_analysis",
                                                                       "preconditioner": "jacobi"}),
                  run_line("tm_static", warm=(5.0,), n=0.04, variant={"solver": "static_analysis"})])
    assert "static of the hollow cube h = 0.04 on the cpu, end to end (s; 53 s in the audit): 5 (target <= 5.3): " \
           "met" in compare.objectives(B)


@pytest.mark.parametrize("seconds, state", [(0.0385, "met"), (0.0649, "NOT met")])
def test_the_objective_of_the_topology_gradient_reads_its_variant_auto_on_the_cpu(seconds, state):
    """`compare.objectives`: the gradient of the compliance of the 60 x 30 cantilever on the CPU, its variant ``auto``
    (the factorization there), at most 40 ms (task P11), whatever its variant ``multigrid`` that comes first."""
    B = campaign([run_line("topology_gradient", warm=(0.01,), n=60, variant={"preconditioner": "multigrid"}),
                  run_line("topology_gradient", warm=(seconds,), n=60, variant={"preconditioner": "auto"})])
    assert f"topology gradient cpu n = 60 (3 720 dofs; 64.9 ms on main f170195, task P8), ms: {1e3 * seconds:.1f} " \
           f"(target <= 40): {state}" in compare.objectives(B)


# ------------------------------------------------------------------------------------------------- real campaigns
def _suite(tmp_path, *args, timeout=600, device="cpu", env=None):
    """``bench/suite.py`` with ``args`` (``env``: variables added to the environment of the suite and its measures)."""
    out = tmp_path / f"campaign_{device}.json"
    done = subprocess.run([PYTHON, "bench/suite.py", "--devices", device, "--no-lock", "--no-wait", "--socket", "none",
                           "--out", str(out), *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                          env=None if env is None else {**os.environ, **env})
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return compare.load(out), done.stdout


def _deflection_of_the_beam_of_2():
    """The tip deflection of the beam of n = 2 by `static_analysis` on the CPU (its factorization), in this process."""
    cases = _module("cases")
    import jax

    import dyna_jax as dj
    model = cases.beam(2)
    with jax.default_device(jax.devices("cpu")[0]):
        return float(dj.analysis.static_analysis(model.structure).displacement[model.observed, 2])


@pytest.mark.slow
def test_a_tiny_campaign_on_the_cpu(tmp_path):
    """``suite.py --devices cpu --cases static,modal,transient_explicit,explicit_hand --sizes 2 --repeats 1`` (measured
    70 s under a load of 40; 71 s with the variant ``"lobpcg"`` of the modal case, task T01.4, 11/12): its 10 measures
    (the modal case has three variants: the default, ``"dense"`` and ``"lobpcg"``), the
    file has the format (`compare.load`), every measure ``"ok"`` with its times, its memory, its value of control,
    the settings of the static say ``"static analysis: "``, the machine and the versions are noted (dyna_jax from this
    checkout), and the value of control of ``static`` equals the deflection that `static_analysis` gives in this
    process on the same model (rtol 1e-12: the suite changes nothing to the computation); the loop by hand of
    ``explicit_hand`` takes the probe of its loop of dyna_jax (the same path, no probe of its own) and equals it to
    1e-12; each first call has its ``compilation``: programs traced and compiled, no hit nor write of the persistent
    cache (the measures are cold)."""
    data, _ = _suite(tmp_path, "--cases", "static,modal,transient_explicit,explicit_hand", "--sizes", "2",
                     "--repeats", "1")
    assert [r["status"] for r in data["runs"]] == ["ok"] * 10, [r.get("reason") for r in data["runs"]]
    for run in data["runs"]:
        assert run["first_s"] > 0 and len(run["warm_s"]) == 1 and run["memory"]["host_peak_bytes"] > 0
        assert run["free_dofs"] == 216 and np.isfinite(run["check"])
        stages = run["compilation"]                     # the first call: traced, lowered, compiled, no cache
        assert stages["programs"] >= 1 and stages["compile_s"] > 0 and stages["trace_s"] > 0
        assert stages["cache_hits"] == stages["cache_writes"] == 0
        assert stages["trace_s"] + stages["lower_s"] + stages["compile_s"] < 2 * run["first_s"]
    static = [r for r in data["runs"] if r["case"] == "static"]
    assert all(any(s.startswith("static analysis: ") for s in r["settings"]) for r in static)
    assert str(ROOT) in data["versions"]["dyna_jax"] and data["machine"]["cores"] == os.cpu_count()
    assert data["mode"] == "partial" and data["environment"]["OPENBLAS_NUM_THREADS"] == "1"
    reference = _deflection_of_the_beam_of_2()
    for run in static:
        iterative = "jacobi" in json.dumps(run) or "multigrid" in json.dumps(run)
        assert run["check"] == pytest.approx(reference, rel=1e-6 if iterative else 1e-12)
    explicit = next(r for r in data["runs"] if r["case"] == "transient_explicit")
    assert explicit["steps"] == explicit["extra"]["steps_per_call"] <= 200
    library, hand = [r for r in data["runs"] if r["case"] == "explicit_hand"]
    assert hand["extra"]["probe"] == dict(library["extra"]["probe"], hint=True)       # no probe of its own
    assert hand["check"] == pytest.approx(library["check"], rel=1e-12)


@pytest.mark.slow
def test_the_scaling_cases_time_their_phases_apart(tmp_path):
    """The four cases ``scaling_*`` (the page Performance of the site) on the models of n = 2, on the CPU: each has its
    phases (setup, forward, recorded forward, backward), at least three calls after the first of each, a compilation,
    and growing peaks of memory; the path taken is in its settings; its gradient meets its oracle (tolerance 1e-5;
    measured 2.6e-9 at most) and the forward value of the static is that of `static_analysis` in this process (rtol
    1e-12)."""
    cases = ("scaling_static", "scaling_modal", "scaling_transient", "scaling_contact")
    data, _ = _suite(tmp_path, "--cases", ",".join(cases), "--sizes", "2", "--variants", "{}")
    found = [r for r in data["runs"] if r["status"] != "skipped"]
    assert [(r["case"], r["status"]) for r in found] == [(c, "ok") for c in cases], [r["reason"] for r in found]
    for run in found:
        phases, peaks = run["extra"]["phases"], run["extra"]["peaks"]
        assert list(phases) == ["setup", "forward", "recorded", "backward"]
        for times in phases.values():
            assert len(times["warm_s"]) >= 3 and min(times["warm_s"]) > 0 and 0 < times["compile_s"] < times["first_s"]
        host = [peaks[name]["host_peak_bytes"] for name in ("start", "setup", "forward", "backward")]
        assert host == sorted(host) and host[0] > 0
        assert run["warm_s"] == phases["forward"]["warm_s"]
        assert run["settings"] and "on cpu" in run["settings"][0], run["settings"]
        assert run["oracle"]["gap"] <= run["oracle"]["tol"] == 1e-5
    assert found[0]["check"] == pytest.approx(_deflection_of_the_beam_of_2(), rel=1e-12)


@pytest.mark.slow
def test_a_scaling_case_stops_at_the_first_size_over_the_budget(tmp_path):
    """``--budget 2`` (less than the import of JAX): the first size is killed, the second is skipped, not measured, and
    its reason names the first and why it ended. The suite without ``--cases`` runs none of these cases."""
    data, _ = _suite(tmp_path, "--cases", "scaling_modal", "--sizes", "2,4", "--budget", "2")
    assert [(r["n"], r["status"]) for r in data["runs"]] == [(2, "timeout"), (4, "skipped")]
    assert data["runs"][1]["reason"] == "not measured: n = 2 ended by over the budget of 2 s (killed)"
    suite, cases = _module("suite"), _module("cases")
    args = type("Args", (), dict(cases=None, devices="cpu,gpu", variants=None, sizes=None, quick=False))
    assert not [m for m in suite.plan(cases, args) if m[0].startswith("scaling_")]


@pytest.mark.slow
def test_a_measure_over_its_budget_is_noted_timeout_and_the_campaign_goes_on(tmp_path):
    """``--budget 40`` on the static of n = 20 (105 840 free dofs) by SuperLU (``DYNA_JAX_SOLVER=superlu``: its
    factorization alone takes about 95 s; PARDISO, the default when MKL is installed since task E0, makes the whole
    measure within the budget) then of n = 2: the first is killed and noted ``"timeout"`` with the budget in its
    reason, the second is ``"ok"``."""
    data, _ = _suite(tmp_path, "--cases", "static", "--variants", '{"preconditioner": "factorization"}',
                     "--sizes", "20,2", "--repeats", "1", "--budget", "40", env={"DYNA_JAX_SOLVER": "superlu"})
    assert [(r["n"], r["status"]) for r in data["runs"]] == [(20, "timeout"), (2, "ok")]
    assert "budget of 40 s" in data["runs"][0]["reason"]


def test_the_subprocesses_of_a_measure_turn_the_compilation_cache_off(monkeypatch):
    """`suite.child_environment` turns JAX's persistent compilation cache off on both devices, whatever the
    environment of the campaign (the cache on, as ``tests/conftest.py`` sets it): ``first_s`` stays cold (task P7)."""
    suite = _module("suite")
    monkeypatch.setenv("JAX_ENABLE_COMPILATION_CACHE", "true")
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/nowhere")
    assert [suite.child_environment(d)["JAX_ENABLE_COMPILATION_CACHE"] for d in ("cpu", "gpu")] == ["false"] * 2


@pytest.mark.slow
def test_the_case_compile_cache_measures_a_cold_process_then_warm_ones(tmp_path):
    """``--cases compile_cache`` of the static and of the central differences at n = 2 (measured: 64 s under a load
    of 20): each measure is ``"ok"``; its ``first_s`` is the first call in a process without the cache, its two
    ``warm_s`` those of two processes on the folder that a third one filled (``cold_first_s``), which wrote entries
    (``entries``, ``bytes``) and read none, the warm ones read and wrote none; their values of control equal that of
    the process without the cache bit for bit (the oracle, tolerance 0 on the CPU). The explicit one probes its stable
    step once, in a process of its own, and the four measured processes take that probe (``hinted``). The folders are
    its own: the folder of ``JAX_COMPILATION_CACHE_DIR`` around the campaign gets nothing."""
    user = tmp_path / "user_cache"
    out = tmp_path / "campaign.json"
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(user), JAX_ENABLE_COMPILATION_CACHE="true")
    done = subprocess.run([PYTHON, "bench/suite.py", "--devices", "cpu", "--cases", "compile_cache", "--variants",
                           '{"of": "static"}', "--variants", '{"of": "transient_explicit"}', "--sizes", "2",
                           "--no-lock", "--no-wait", "--socket", "none", "--out", str(out)], cwd=ROOT,
                          capture_output=True, text=True, env=env, timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    static, explicit = compare.load(out)["runs"]
    for run in (static, explicit):
        assert run["status"] == "ok", run["reason"]
        assert run["first_s"] > 0 and len(run["warm_s"]) == 2 and run["extra"]["cold_first_s"] > 0
        assert run["oracle"]["gap"] == 0.0 and run["check"] == run["oracle"]["reference"]
        stages = run["extra"]["compilation"]
        assert stages["off"]["cache_hits"] == stages["off"]["cache_writes"] == 0
        assert stages["cold"]["cache_writes"] >= 1 and run["extra"]["entries"] >= stages["cold"]["cache_writes"]
        assert stages["warm"]["cache_hits"] >= 1 and stages["warm"]["cache_writes"] == 0 and run["extra"]["bytes"] > 0
        assert run["extra"]["speedup"] == pytest.approx(run["first_s"] / min(run["warm_s"]))
    assert static["extra"]["shared_probe"] is None and static["extra"]["hinted"] == [False] * 4
    assert set(explicit["extra"]["shared_probe"]) == {"tau", "k"} and explicit["extra"]["hinted"] == [True] * 4
    assert not user.exists() or not list(user.glob("*-cache"))


@pytest.mark.slow
def test_the_measures_stay_cold_with_the_compilation_cache_on_around_them(tmp_path):
    """A campaign started where JAX's persistent compilation cache is on (its folder, every program written, as
    ``tests/conftest.py`` and a user would set them) writes nothing there: its subprocesses run with
    ``JAX_ENABLE_COMPILATION_CACHE=false``, so that ``first_s`` stays cold, as the baseline of 28/11 was measured
    (task P7; a warm cache would show a gain of several times that the library did not make). The campaign is that
    of the assembly of the beam of 2 (measured: 9 s under a load of 29); `tests/test_compile_cache.py` checks that the
    same variables, the cache on, write entries."""
    folder = tmp_path / "cache"
    out = tmp_path / "campaign.json"
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(folder), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               JAX_ENABLE_COMPILATION_CACHE="true")
    done = subprocess.run([PYTHON, "bench/suite.py", "--devices", "cpu", "--cases", "assembly", "--sizes", "2",
                           "--repeats", "1", "--no-lock", "--no-wait", "--socket", "none", "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    data = compare.load(out)
    assert [r["status"] for r in data["runs"]] == ["ok"]
    assert data["environment"]["JAX_ENABLE_COMPILATION_CACHE"] == "false"
    assert not folder.exists() or not list(folder.glob("*-cache"))


@pytest.mark.slow
def test_perf_sh_compares_a_campaign_with_the_one_before(tmp_path):
    """``tools/perf.sh`` twice on the assembly of n = 2: the first finds no campaign of main in its folder (nothing to
    compare, exit 0), the second ``--against`` the first: the same values of control (no result changed), the table
    and the targets printed; exit 0 (both are fast: below the 0.05 s of noise)."""
    lock = str(tmp_path / "perf.lock")
    common = ["tools/perf.sh", "--devices", "cpu", "--cases", "assembly", "--sizes", "2", "--repeats", "2",
              "--socket", "none", "--no-wait"]
    env = dict(os.environ, DYNA_JAX_PERF_LOCK=lock)
    first = subprocess.run(common + ["--out", str(tmp_path / "a.json")], cwd=ROOT, capture_output=True, text=True,
                           env=env, timeout=300)
    assert first.returncode == 0 and "nothing to compare" in first.stdout, first.stdout + first.stderr
    second = subprocess.run(common + ["--out", str(tmp_path / "b.json"), "--against", str(tmp_path / "a.json")],
                            cwd=ROOT, capture_output=True, text=True, env=env, timeout=300)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "| assembly | {} | 2 | cpu |" in second.stdout and "Targets of the plan of 28/11" in second.stdout
    assert "result changed" not in second.stdout


@pytest.mark.slow
def test_a_slower_measure_is_measured_again_before_it_is_flagged(tmp_path):
    """Against a campaign that says the dense modes of n = 4 took 0.3 s (they take about 0.9 s): flagged slower, the
    suite measures them again under its lock (``"confirmed"``, its warm calls joined to the first one), and the flag
    holds (exit 1)."""
    A = write(tmp_path / "a.json", campaign([run_line("modal", warm=(0.3,), check=None, n=4,
                                                      variant={"method": "dense"})]))
    out = tmp_path / "b.json"
    done = subprocess.run([PYTHON, "bench/suite.py", "--devices", "cpu", "--cases", "modal", "--variants",
                           '{"method": "dense"}', "--sizes", "4", "--repeats", "1", "--compare", str(A),
                           "--no-lock", "--no-wait", "--socket", "none", "--out", str(out)], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 1, done.stdout[-2000:] + done.stderr[-2000:]
    assert "1 measures slower than the baseline: measured again to confirm" in done.stdout
    (run,) = compare.load(out)["runs"]
    assert len(run["confirmed"]["warm_s"]) == 1 and len(run["warm_s"]) == 2
    assert "slower" in done.stdout.split("Summary")[-1]


@pytest.mark.gpu
@pytest.mark.slow
def test_a_tiny_campaign_on_the_gpu(tmp_path):
    """``suite.py --devices gpu --cases static --sizes 2 --repeats 1``: ``"device": "gpu"``, the load of the GPU
    noted before the measure, the settings say jacobi (the default of ``"auto"`` on the GPU), and the value of control
    equals the deflection of the CPU within 1e-8 (Jacobi stops at its tolerance: measured 3.2e-14)."""
    data, _ = _suite(tmp_path, "--cases", "static", "--variants", '{"preconditioner": "auto"}', "--sizes", "2",
                     "--repeats", "1", device="gpu")
    (run,) = data["runs"]
    assert run["status"] == "ok" and run["device"] == "gpu", run.get("reason")
    assert data["gpu_load"] and "utilization_percent" in data["gpu_load"][0]
    assert any("jacobi" in s for s in run["settings"])
    assert run["check"] == pytest.approx(_deflection_of_the_beam_of_2(), rel=1e-8)


# ---------------------------------------------------------------------------------------------- the topology benchmark
# Task P8: TensorMesh's SIMP cantilever (`bench/bench_topology.py`), the gradient by jax.grad through static_analysis.
def _topology():
    return _module("bench_topology")


def _square_stiffness(nu):
    """K of the unit square bilinear element in plane stress at E = 1, thickness 1, in closed form (E. Andreassen et
    al., "Efficient topology optimization in MATLAB using 88 lines of code", SMO 43 (2011), its ``lk``): the corners
    counter-clockwise from (0, 0), the dofs (x0, y0, x1, y1, ...). A square of any side has this K in plane."""
    k = [1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8, -1 / 4 + nu / 12, -1 / 8 - nu / 8,
         nu / 6, 1 / 8 - 3 * nu / 8]
    order = [[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4],
             [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6], [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]]
    return np.array(k)[np.array(order)] / (1 - nu ** 2)


def _hand_compliance(rho, nx=60, ny=30):
    """C = f . u of the cantilever of nx x ny unit squares by NumPy and SciPy alone: K = sum_e E(rho_e) KE assembled
    by hand (node (i, j) = i + (nx + 1) j), the nodes of x = 0 clamped, the forces -50, -100, -100, -50 along y on
    the nodes (nx, 0..3) (the traction -100 on 0 <= y <= 3), ``scipy.sparse.linalg.spsolve``."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
    node = lambda i, j: i + (nx + 1) * j                                                   # noqa: E731
    corners = np.stack([node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)], axis=1)
    dofs = np.stack([2 * corners, 2 * corners + 1], axis=-1).reshape(-1, 8)
    E = 70.0 + np.asarray(rho) ** 3 * (70e3 - 70.0)
    n = 2 * (nx + 1) * (ny + 1)
    K = sp.coo_matrix(((E[:, None, None] * _square_stiffness(0.3)).ravel(),
                       (np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel())), shape=(n, n)).tocsc()
    f = np.zeros(n)
    f[2 * node(nx, np.arange(4)) + 1] = [-50.0, -100.0, -100.0, -50.0]
    free = np.ones(n, bool)
    free[2 * node(0, np.arange(ny + 1))] = free[2 * node(0, np.arange(ny + 1)) + 1] = False
    u = np.zeros(n)
    u[free] = spla.spsolve(K[free][:, free], f[free])
    return float(f @ u)


def test_the_compliances_of_control_of_the_topology_benchmark():
    """C(rho = 1) and C(rho = 0.5) of the 60 x 30 cantilever (3720 free dofs) by dyna_jax (`bench_topology.GRADIENT`,
    the factorization) against NumPy written here (`_hand_compliance`: the closed-form stiffness of the square,
    SciPy's spsolve, nothing of dyna_jax nor of the script) within 1e-9 (measured 2.4e-12 and 1.2e-12); NumPy against
    the numbers of control of the task, 53.708088 and 426.67796 (given to 8 digits: within 1e-8, measured 2.8e-9 and
    1.2e-9), and against TensorMesh's published 53.71 within 1e-4 (3.6e-5). The script's element stiffness by Gauss
    points equals the closed form within 1e-15 (measured 1.1e-16) on a square of side 1 and 0.5."""
    import jax
    import jax.numpy as jnp

    topology = _topology()
    for side in (1.0, 0.5):
        square = side * np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
        assert np.abs(topology.element_stiffness(square)[0] - _square_stiffness(0.3)).max() <= 1e-15
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(60, 30)
        assert (model.n_cells, int(model.structure.dofmap.n_free)) == (1800, 3720)
        for rho0, reference in ((1.0, 53.708088), (0.5, 426.67796)):
            rho = np.full(model.n_cells, rho0)
            (C, _), _ = topology.GRADIENT(model.structure, jnp.asarray(rho))
            hand = _hand_compliance(rho)
            assert float(C) == pytest.approx(hand, rel=1e-9)
            assert hand == pytest.approx(reference, rel=1e-8)
        assert _hand_compliance(np.ones(1800)) == pytest.approx(topology.PUBLISHED["tensormesh"]["full_compliance"],
                                                                rel=1e-4)


def test_the_gradient_of_the_compliance_is_the_closed_form_and_the_finite_differences():
    """At a random design rho in [1e-3, 1] (seed 0) of the 60 x 30 cantilever, jax.grad through static_analysis
    (`GRADIENT`) against the closed form -p rho^(p-1) (E_max - E_min) u_e^T K0_e u_e (`closed_form`, K0_e written by
    hand, u of dyna_jax): max |gap| / max |dC| within 1e-8 (measured 1e-12 to 4e-12); against centered finite
    differences of the compliance on 5 random cells, the step 1e-4 times rho_e, within 1e-6 of max |dC| (measured
    1.6e-7: the step 1e-6 of the task is below the round-off of C, cond(K) ~ 1e8 as rho reaches 1e-3: 4.7e-6);
    jax.jvp in a random direction equal to dC . v within 1e-10 (measured 1.4e-12)."""
    import jax
    import jax.numpy as jnp

    topology = _topology()
    rng = np.random.default_rng(0)
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(60, 30)
        structure = model.structure
        rho = rng.uniform(1e-3, 1.0, model.n_cells)
        (C, (u, _)), dC = topology.GRADIENT(structure, jnp.asarray(rho))
        dC = np.asarray(dC)
        scale = np.abs(dC).max()
        assert np.abs(dC - topology.closed_form(model, rho, np.asarray(u))).max() <= 1e-8 * scale
        for cell in rng.choice(model.n_cells, 5, replace=False):
            h = 1e-4 * rho[cell]
            up, down = rho.copy(), rho.copy()
            up[cell] += h
            down[cell] -= h
            fd = (float(topology.EQUILIBRIUM(structure, jnp.asarray(up))[0])
                  - float(topology.EQUILIBRIUM(structure, jnp.asarray(down))[0])) / (2 * h)
            assert abs(fd - dC[cell]) <= 1e-6 * scale, (cell, fd, dC[cell])
        v = rng.standard_normal(model.n_cells)
        _, tangent = jax.jvp(lambda r: topology.compliance(structure, r)[0], (jnp.asarray(rho),), (jnp.asarray(v),))
        assert float(tangent) == pytest.approx(float(dC @ v), rel=1e-10)


def test_the_sensitivity_filter_of_tensormesh():
    """`sensitivity_filter` on a 6 x 3 grid of unit cells, r_min = 1.5: H against a double loop written here,
    H_ij = max(0, 1.5 - |c_i - c_j|), within 1e-15 (measured 0; its row sums 4.4e-16); an interior cell weighs
    itself 1.5, its four sides 0.5, its four corners 1.5 - sqrt(2) = 0.0858; the filter of a constant sensitivity
    gives the constant within 1e-15 (measured 1.2e-16)."""
    import jax

    from box import rectangle                                  # meshes/ (tests/conftest.py)

    topology = _topology()

    centers = rectangle(6, 3, 6.0, 3.0).cell_centers()[:, :2]
    H, Hs = topology.sensitivity_filter(centers, 1.5)
    loop = np.array([[max(0.0, 1.5 - np.hypot(*(a - b))) for b in centers] for a in centers])
    assert np.abs(H.toarray() - loop).max() <= 1e-15
    assert np.abs(Hs - loop.sum(axis=1)).max() <= 1e-14
    inner = 1 + 6 * 1                                           # the cell (1, 1)
    weights = sorted(H.toarray()[inner][H.toarray()[inner] > 0])
    np.testing.assert_allclose(weights, [1.5 - np.sqrt(2)] * 4 + [0.5] * 4 + [1.5], rtol=1e-15)
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(12, 6)
    np.testing.assert_allclose(model.filtered(np.full(model.n_cells, -3.7)), -3.7, rtol=1e-15)


def test_the_method_of_moving_asymptotes_on_a_known_convex_problem():
    """`MMA` on min sum_j c_j / x_j under sum_j x_j <= V (c_j = 1..10, V = 3, x in [1e-3, 1], from x = 0.3): the
    solution x_j = V sqrt(c_j) / sum sqrt(c) within 1e-6 in at most 50 iterations (measured: 1e-6 reached at iteration
    14, 3.4e-14 at 50); at the first step, the KKT conditions of its subproblem within 1e-10: the derivative of the
    approximation zero where x_j is inside [alpha_j, beta_j] (measured 6.2e-16 of its terms; the 10 inside) and of
    the sign of its bound otherwise, the approximated constraint zero for 0 < lam < c (complementarity: lam = 178,
    measured 5.8e-14)."""
    topology = _topology()
    c, V = np.arange(1.0, 11.0), 3.0
    exact = V * np.sqrt(c) / np.sqrt(c).sum()
    mma = topology.MMA(10)
    x = np.full(10, 0.3)
    reached = None
    for k in range(50):
        x = mma.step(x, float(np.sum(c / x)), -c / x ** 2, x.sum() / V - 1.0, np.full(10, 1.0 / V))
        if k == 0:
            s = mma.last
            P, Q = s["p0"] + s["lam"] * s["p1"], s["q0"] + s["lam"] * s["q1"]
            slope = P / (s["upp"] - x) ** 2 - Q / (x - s["low"]) ** 2
            scale = P / (s["upp"] - x) ** 2
            inside = (x > s["alpha"]) & (x < s["beta"])
            assert np.all(np.abs(slope[inside]) <= 1e-10 * scale[inside])
            assert np.all(slope[x == s["alpha"]] >= -1e-10 * scale[x == s["alpha"]])
            assert np.all(slope[x == s["beta"]] <= 1e-10 * scale[x == s["beta"]])
            approx = np.sum(s["p1"] / (s["upp"] - x) + s["q1"] / (x - s["low"])) + s["r1"]
            assert 0.0 < s["lam"] < mma.c and abs(approx) <= 1e-10
        if reached is None and np.abs(x - exact).max() <= 1e-6:
            reached = k + 1
    assert reached is not None and reached <= 50 and np.abs(x - exact).max() <= 1e-6


def test_the_optimality_criteria_meet_the_volume_within_the_move_limits():
    """`oc_step` (Sigmund 2001) from random densities and negative sensitivities: the new densities within the move
    limit 0.1 of the old ones and within [1e-3, 1], their mean the volume 0.5 within 1e-8 (measured 6.8e-11: the
    bisection on the multiplier to 1e-9 relative), also with sensitivities 1e12 times larger (a multiplier beyond the
    first bracket); a uniform sensitivity from a uniform design leaves it unchanged; a volume out of reach within the
    move limits gives the largest design within them, finite (its cells of zero sensitivity at their lower limit)."""
    topology = _topology()
    rng = np.random.default_rng(5)
    x = rng.uniform(0.2, 0.8, 500)
    new = topology.oc_step(x, -rng.uniform(0.1, 10.0, 500), np.full(500, 1.0 / 250))
    assert np.all(np.abs(new - x) <= 0.1 + 1e-15) and new.min() >= 1e-3 and new.max() <= 1.0
    assert abs(new.mean() - 0.5) <= 1e-8
    np.testing.assert_allclose(topology.oc_step(np.full(500, 0.5), np.full(500, -2.0), np.full(500, 1.0 / 250)), 0.5,
                               rtol=1e-8)
    huge = topology.oc_step(x, -rng.uniform(0.1, 10.0, 500) * 1e12, np.full(500, 1.0 / 250))  # multiplier >> 1e9
    assert abs(huge.mean() - 0.5) <= 1e-8
    low = np.full(500, 0.2)                     # the volume 0.5 out of reach within the move limit 0.1 from 0.2
    dc = -rng.uniform(0.1, 10.0, 500)
    dc[:50] = 0.0                               # cells of zero sensitivity stay at their lower limit
    reached = topology.oc_step(low, dc, np.full(500, 1.0 / 250))
    assert np.isfinite(reached).all() and np.allclose(reached[:50], 0.1) and np.allclose(reached[50:], 0.3)


def test_the_topology_script_refuses_its_wrong_options_and_never_replaces_a_result(tmp_path):
    """``bench_topology.py --iterations 1`` (the mean leaves the first iteration out), ``--campaigns 0`` and a socket
    that does not exist exit with a message, before any computation; `default_out` names the options that are not at
    their default (the cores placed on a socket, when not 8) and adds a time suffix rather than replace a file;
    `oc_step` refuses sensitivities that are not finite."""
    for wrong, said in ((["--iterations", "1"], "--iterations is at least 2"),
                        (["--campaigns", "0"], "--campaigns and --cores at least 1"),
                        (["--socket", "7"], "--socket 7")):
        done = subprocess.run([PYTHON, "bench/bench_topology.py", "--no-lock", *wrong], cwd=ROOT, capture_output=True,
                              text=True, timeout=300)
        assert done.returncode != 0 and said in done.stderr, (wrong, done.stderr[-500:])
    import argparse

    topology = _topology()
    args = argparse.Namespace(device="cpu", nx=60, ny=30, optimizer="mma", sensitivities="autodiff",
                              preconditioner="auto", iterations=21, tol=topology.TOL, cores=4)
    path = topology.default_out(args, "abc1234", True)
    assert path.name.endswith("_abc1234-dirty_cpu_it21.json")             # 8 cores placed: not named
    assert topology.default_out(args, "abc1234", False, None).name.endswith("_abc1234_cpu_it21.json")
    assert topology.default_out(args, "abc1234", False, 4).name.endswith("_abc1234_cpu_it21_cores4.json")
    with pytest.raises(ValueError, match="not finite"):
        topology.oc_step(np.full(4, 0.5), np.array([-1.0, np.nan, -1.0, -1.0]), np.full(4, 0.5))
    original = topology.RESULTS
    try:
        topology.RESULTS = tmp_path
        first = topology.default_out(args, "abc1234", False)
        first.write_text("{}")
        assert topology.default_out(args, "abc1234", False) != first
    finally:
        topology.RESULTS = original


def test_the_two_sensitivities_give_the_same_design():
    """10 iterations of MMA on the 12 x 6 cantilever (its traction on 0 <= y <= 3 shared by the nodes y = 0 and 5 of
    the edge: -210 and -90), by jax.grad (``autodiff``) and by the closed form (``adjoint``): the same compliances
    within 1e-8 (measured 9.8e-14) and the same densities within 1e-6 (measured 4.8e-13); the volume of the last
    design at most 0.5 + 1e-6 (measured 0.4989)."""
    import jax

    topology = _topology()
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(12, 6)
        np.testing.assert_allclose(model.forces[np.flatnonzero(model.forces)], [-210.0, -90.0], rtol=1e-14)
        runs = [topology.optimize(model, 10, "mma", how) for how in ("autodiff", "adjoint")]
    np.testing.assert_allclose(runs[0]["compliance"], runs[1]["compliance"], rtol=1e-8)
    assert np.abs(runs[0]["rho"] - runs[1]["rho"]).max() <= 1e-6
    assert runs[0]["rho"].mean() <= 0.5 + 1e-6


@pytest.mark.slow
def test_the_topology_benchmark_of_tensormesh_on_the_cpu(tmp_path):
    """``bench/bench_topology.py`` (60 x 30, 51 iterations of MMA, one campaign, on the CPU), run by jax.grad and by
    the closed form: the volume of the final design at most 0.5 + 1e-6 (measured 0.499997), the compliance of the last
    iteration within 2 % of TensorMesh's published 83.75 (measured 83.807, 0.07 %; JAX-FEM's 84.03), the full
    compliance 53.708088 within 1e-8; the two sensitivities give the same design within 1e-6 (measured 2e-11). The
    JSON holds the 51 compliances, the times of the gradient and of the update, the setup and the device (30 s)."""
    designs = []
    for how in ("autodiff", "adjoint"):
        out = tmp_path / f"{how}.json"
        done = subprocess.run([PYTHON, "bench/bench_topology.py", "--no-lock", "--socket", "none", "--campaigns", "1",
                               "--sensitivities", how, "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
                              timeout=600)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        data = json.loads(out.read_text())
        assert data["device"] == "cpu" and data["settings"]["sensitivities"] == how
        assert len(data["compliance"]) == len(data["campaigns"][0]["gradient_s"]) == 51
        assert data["final"]["volume_final_design"] <= 0.5 + 1e-6
        assert data["final"]["compliance_last_iteration"] == pytest.approx(83.75, rel=0.02)
        assert data["final"]["full_compliance"] == pytest.approx(53.708088, rel=1e-8)
        assert data["setup_s"]["total"] > 0 and data["best"]["mean_iteration_s"] > 0
        designs.append(np.asarray(data["final"]["rho"]))
    assert np.abs(designs[0] - designs[1]).max() <= 1e-6


def test_vmap_of_the_gradient_of_the_compliance_equals_the_loop():
    """jax.vmap of the value_and_grad of the compliance over 4 random designs of the 60 x 30 cantilever (the
    structure shared, ``in_axes=(None, 0)``: one factorization per design) equals a loop of `GRADIENT` within 1e-11
    of C (measured 8.5e-13) and of the largest |dC| (1.2e-12): the round-off of the factorized solves, not a
    difference of path (each of the two is 7e-13 to 1.5e-12 from the closed form; the 1e-12 of the task is that
    round-off)."""
    import jax
    import jax.numpy as jnp

    topology = _topology()
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(60, 30)
        rhos = jnp.asarray(np.random.default_rng(3).uniform(1e-3, 1.0, (4, model.n_cells)))
        batched = jax.jit(jax.vmap(jax.value_and_grad(topology.compliance, argnums=1, has_aux=True),
                                   in_axes=(None, 0)))
        (C, _), dC = batched(model.structure, rhos)
        for k in range(4):
            (Ck, _), dCk = topology.GRADIENT(model.structure, rhos[k])
            assert float(C[k]) == pytest.approx(float(Ck), rel=1e-11)
            assert np.abs(np.asarray(dC[k]) - np.asarray(dCk)).max() <= 1e-11 * np.abs(np.asarray(dCk)).max()


def test_the_case_topology_gradient_of_the_harness_meets_its_oracle():
    """The case ``topology_gradient`` of `bench/cases.py` at 60 x 30 on the CPU: its gradient against the closed form
    within 1e-8 (measured 1.9e-12), its compliance against 426.67796 (1.2e-9), its value of control that compliance."""
    import jax

    cases = _module("cases")
    with jax.default_device(jax.devices("cpu")[0]):
        measured = cases.CASES["topology_gradient"].prepare(60, {"preconditioner": "auto"}, "cpu")
        out = jax.block_until_ready(measured.run())
        oracle = measured.oracle(out)
    assert oracle["gap"] <= oracle["tol"] == 1e-8, oracle
    assert measured.check(out) == pytest.approx(426.67796, rel=1e-8) and measured.free_dofs == 3720


@pytest.mark.gpu
def test_the_gradient_of_the_compliance_on_the_gpu_equals_the_cpu():
    """C and dC of the 60 x 30 cantilever at rho = 0.5 on the GPU (``"auto"``: Jacobi, tol 1e-12) against the CPU
    (the factorization) within 1e-8 (dC relative to its largest value; measured 2.1e-13 and 1.1e-12, 30/11 under the
    bench lock), the results on the GPU. Times (V100S idle; CPU 8 cores of socket 0, a check running on socket 1):
    first call 7.2 s on the GPU, 3.4 s on the CPU; warm 0.060 s on the GPU, 0.068 s on the CPU."""
    import jax
    import jax.numpy as jnp

    from devices import run_on

    topology = _topology()
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(60, 30)
    rho = jnp.full(model.n_cells, 0.5)
    cpu = run_on("cpu", lambda s, r: topology.GRADIENT(s, r, tol=1e-12), model.structure, rho)
    gpu = run_on("gpu", lambda s, r: topology.GRADIENT(s, r, tol=1e-12), model.structure, rho)
    (C, _), dC = gpu.result
    (C0, _), dC0 = cpu.result
    assert next(iter(dC.devices())).platform == "gpu"
    assert float(C) == pytest.approx(float(C0), rel=1e-8)
    assert np.abs(np.asarray(dC) - np.asarray(dC0)).max() <= 1e-8 * np.abs(np.asarray(dC0)).max()
    print(f"cpu first {cpu.first_s:.2f} s warm {cpu.warm_s:.4f} s; "
          f"gpu first {gpu.first_s:.2f} s warm {gpu.warm_s:.4f} s; "
          f"C {abs(float(C) / float(C0) - 1):.1e}, dC "
          f"{np.abs(np.asarray(dC) - np.asarray(dC0)).max() / np.abs(np.asarray(dC0)).max():.1e}")


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["cudss", "superlu"])
def test_the_gradient_of_the_compliance_by_the_factorization_on_the_gpu_equals_the_cpu(solver):
    """C and dC of the 60 x 30 cantilever at rho = 0.5 by ``preconditioner="factorization"`` on the GPU (cuDSS on the
    card, or SuperLU's factors on the host by ``backend="superlu"``: the exact solves of task P11, 3 host solves
    with SuperLU; ``DYNA_JAX_SOLVER`` no longer chooses the solver of the GPU, task E0) against the CPU within 1e-11
    (C, and dC relative to its largest value; measured 1.4e-12 with cuDSS, 1.2e-12 with SuperLU: two factorizations,
    their round-off), the results on the GPU."""
    import jax
    import jax.numpy as jnp

    import dyna_jax as dj
    from devices import run_on

    if solver not in dj.linalg.backend_names():
        pytest.skip(f"{solver} is not installed")
    topology = _topology()
    with jax.default_device(jax.devices("cpu")[0]):
        model = topology.problem(60, 30)
    rho = jnp.full(model.n_cells, 0.5)
    cpu = run_on("cpu", lambda s, r: topology.GRADIENT(s, r, preconditioner="factorization"), model.structure, rho)
    gpu = run_on("gpu", lambda s, r: topology.GRADIENT(s, r, preconditioner="factorization", backend=solver),
                 model.structure, rho)
    (C, _), dC = gpu.result
    (C0, _), dC0 = cpu.result
    assert next(iter(dC.devices())).platform == "gpu"
    gap = max(abs(float(C) / float(C0) - 1), float(np.abs(np.asarray(dC) - np.asarray(dC0)).max()
                                                    / np.abs(np.asarray(dC0)).max()))
    print(f"{solver}: {gap:.1e}; cpu first {cpu.first_s:.2f} s warm {cpu.warm_s:.4f} s; gpu first {gpu.first_s:.2f} s "
          f"warm {gpu.warm_s:.4f} s")
    assert gap <= 1e-11


@pytest.mark.slow
def test_the_bench_of_the_host_callbacks_runs_its_variants_and_prints_its_table(tmp_path):
    """``bench/host_callbacks.py`` (task P11) on the CPU at 12 x 6 (168 free dofs), two calls a variant, the affinity
    as it is: the solve alone (and the caches flushed), a solve by callback in each writing, the gradient with its host
    calls counted (1 factorization and 3 solves, each timed by its rank), made null, without callbacks (traced again,
    the host functions made to fail, its answers looked up in JAX: the same gradient), under the profiler in two
    writings, on 4 CPUs; the table and the decomposition of the gradient; an unknown variant refused (3 min on a loaded
    machine)."""
    host_callbacks = _module("host_callbacks")
    out = tmp_path / "callbacks.jsonl"
    variants = "C0,C0c,C1,C2b,C3,C3p,C4bf,C5,C6,C6f,C6j,C7,C7p,C5@4"
    done = subprocess.run([PYTHON, "bench/host_callbacks.py", "time", "--no-lock", "--socket", "none", "--sizes", "12",
                           "--variants", variants, "--calls", "2", "--out", str(out)], cwd=ROOT, capture_output=True,
                          text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    rows = {r["variant"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert set(rows) == set(variants.split(",")) and all(r["status"] == "ok" for r in rows.values()), rows
    assert rows["C0"]["free_dofs"] == 168 and rows["C0"]["check"] <= 1e-12 and rows["C3"]["gap_to_C0"] <= 1e-15
    assert rows["C5"]["solves_per_gradient"] == 3 and rows["C5"]["factorizations_per_gradient"] == 1
    assert len(rows["C5"]["python_solve_by_rank_ms"]) == 3 and rows["C5"]["python_solve_cpu_median_ms"] > 0
    for name in ("C5", "C6", "C6f", "C6j", "C7", "C7p", "C5@4"):
        assert rows[name]["gap_to_closed_form"] <= 1e-8 and rows[name]["newton_steps"] == 2, name
    assert rows["C6j"]["compliance"] == pytest.approx(rows["C5"]["compliance"], rel=1e-12)
    assert rows["C7"]["callbacks_per_gradient"] == rows["C7p"]["callbacks_per_gradient"] == 4
    assert rows["C5@4"]["cpus"] == min(4, rows["C5"]["cpus"]) and rows["C0c"]["best_ms"] > 0
    table = subprocess.run([PYTHON, "bench/host_callbacks.py", "table", str(out)], cwd=ROOT, capture_output=True,
                           text=True, timeout=60)
    assert "the part in JAX" in table.stdout and "solves of" in table.stdout, table.stdout
    refused = subprocess.run([PYTHON, "bench/host_callbacks.py", "time", "--variants", "C9"], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
    assert refused.returncode == 2 and "unknown variants" in refused.stderr
    assert host_callbacks.VARIANTS[0] == "C0"
