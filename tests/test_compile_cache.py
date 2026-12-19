"""JAX's persistent compilation cache as the tools of dyna_jax set it (task P7, decision
``docs/decisions/2026-11-28-compile-cache.md``): the library sets nothing; `conftest.py` turns it on for the tests,
with its guard of size; ``tools/check.sh --no-compile-cache`` turns it off.

Each check runs fresh processes (``sys.executable`` from the root of this checkout, its dyna_jax, ``JAX_PLATFORMS``
of the mode, a cache folder of ``tmp_path``, every program written: threshold 0): a cache in the memory of one
process would hide the disk. The oracle of a process that reads the cache is the first process, which compiled.
"""
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import pytest

from conftest import AUTOTUNE_FOLDER, CHECKED, guard_compile_cache, repair_compile_cache

ROOT = Path(__file__).resolve().parents[1]
MARK = "@@compile-cache@@ "

#: A static analysis of the clamped beam of the tests (`helpers.clamped_beam`, 252 free dofs) with ``preconditioner``
#: (argv[1]), the gradient of its deflection in ``"steel.E"``, and 50 steps of central differences (50 intervals of
#: 2e-9 s, each below the stable step): the cache hits of each, and the bytes of every leaf of its result.
ANALYSES = r"""
import json, sys
sys.path[1:1] = ["tests", "meshes"]
import jax
import jax.numpy as jnp
import numpy as np
import dyna_jax as dj
from helpers import STEEL, clamped_beam

hits = []
jax.monitoring.register_event_listener(
    lambda event, **_: hits.append(event) if event == "/jax/compilation_cache/cache_hits" else None)
_, structure = clamped_beam()


def deflection(E):
    result = dj.analysis.static_analysis(structure, {"steel.E": E}, preconditioner=sys.argv[1])
    return result.displacement[:, 2].sum()


central = dj.analysis.transient_settings(scheme="central-difference")
path = {"time": jnp.linspace(0.0, 1e-7, 51)}
analyses = {"static": lambda: deflection(STEEL["E"]), "gradient": lambda: jax.grad(deflection)(STEEL["E"]),
            "explicit": lambda: dj.analysis.transient_analysis(structure, None, path, settings=central)}
out, results = {}, {}
for name, analysis in analyses.items():
    before = len(hits)
    results[name] = jax.block_until_ready(analysis())
    out[name] = {"hits": len(hits) - before, "bytes": [np.asarray(leaf).tobytes().hex()
                                                       for leaf in jax.tree_util.tree_leaves(results[name])]}
out["explicit"]["steps"] = int(np.sum(np.asarray(results["explicit"].steps)))
print("@@compile-cache@@ " + json.dumps(out))
"""

#: One small program, compiled in a few milliseconds: written only because the threshold is 0.
TINY = "import jax, jax.numpy as jnp; print(float(jax.jit(lambda x: jnp.sin(x) * 2.0)(1.0)))"


def environment(folder: Path, **more) -> dict:
    """The environment of a fresh process: the cache in ``folder``, every program written; the platforms of the mode
    (``conftest.py`` set them in this process), the other variables of this one."""
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(folder), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               JAX_ENABLE_COMPILATION_CACHE="true", XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1")
    env.update(more)
    return env


def python(code: str, env: dict, *args, timeout=600) -> subprocess.CompletedProcess:
    done = subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=timeout)
    assert done.returncode == 0, done.stderr[-3000:]
    return done


def entries(folder: Path) -> list[str]:
    """The entries that JAX wrote in ``folder`` (none if it does not exist)."""
    return sorted(p.name for p in folder.glob("*-cache")) if folder.is_dir() else []


def analyses(folder: Path, preconditioner: str, **more) -> dict:
    done = python(ANALYSES, environment(folder, **more), preconditioner)
    lines = [line[len(MARK):] for line in done.stdout.splitlines() if line.startswith(MARK)]
    assert lines, done.stdout[-2000:] + done.stderr[-2000:]
    return json.loads(lines[-1])


def _a_second_process_reads_what_the_first_compiled(folder: Path, preconditioner: str, **more):
    first = analyses(folder, preconditioner, **more)
    written = entries(folder)
    assert written, "the first process wrote no entry"
    second = analyses(folder, preconditioner, **more)
    for name in ("static", "gradient", "explicit"):
        assert second[name]["hits"] >= 1, f"{name}: no cache hit in the second process"
        assert second[name]["bytes"] == first[name]["bytes"], f"{name}: the second process differs"
    assert first["explicit"]["steps"] == second["explicit"]["steps"] == 50
    assert entries(folder) == written                                      # the second process wrote nothing new


@pytest.mark.slow
def test_a_second_process_reads_the_programs_of_the_first(tmp_path):
    """The static analysis by SuperLU (``preconditioner="factorization"``: its factorization and solves are host
    callbacks compiled in the programs), the gradient of its deflection in E and 50 steps of central differences, in
    two processes on one empty folder: the first writes its programs (measured: 30 entries, 0.54 MB), the second reads
    them back, at least one cache hit per analysis (measured: 8, 8 and 2) and nothing written, and its results equal
    those of the first bit for bit (every leaf, the gradient too: the same executables, the host callbacks of the
    second process given to them). Measured on the CPU under a load of 29: 12.2 s for the first process, 6.5 s for
    the second, 19 s for the test."""
    _a_second_process_reads_what_the_first_compiled(tmp_path / "cache", "factorization")


def test_turned_off_the_cache_writes_nothing(tmp_path):
    """``JAX_ENABLE_COMPILATION_CACHE=false`` (``tools/check.sh --no-compile-cache``): a process that compiles writes
    no entry in the folder of ``JAX_COMPILATION_CACHE_DIR``; the same process with the cache on writes one (the
    variables are those JAX reads). Measured: 2.5 s for the two."""
    python(TINY, environment(tmp_path / "on"))
    assert len(entries(tmp_path / "on")) == 1
    python(TINY, environment(tmp_path / "off", JAX_ENABLE_COMPILATION_CACHE="false"))
    assert entries(tmp_path / "off") == []


def test_the_guard_deletes_the_entries_beyond_its_size(tmp_path):
    """`conftest.guard_compile_cache`: at its limit the folder is kept as it is; beyond, the entries of JAX
    (``*-cache``, ``*-atime``, the autotuning of the GPU) are deleted with a message that names the folder, and
    nothing else of the folder (a file of the user stays); no folder, or an empty name, nothing to do."""
    folder = tmp_path / "cache"
    (folder / AUTOTUNE_FOLDER).mkdir(parents=True)
    for k in range(3):
        (folder / f"key{k}-cache").write_bytes(b"x" * 1000)
    (folder / "key0-atime").write_bytes(b"12345678")
    (folder / AUTOTUNE_FOLDER / "tuned.textproto").write_bytes(b"y" * 500)
    (folder / "notes.txt").write_text("not written by JAX")
    held = 3 * 1000 + 8 + 500
    before = sorted(p.relative_to(folder) for p in folder.rglob("*"))
    assert guard_compile_cache(folder, held / 2**30) is None
    assert sorted(p.relative_to(folder) for p in folder.rglob("*")) == before
    message = guard_compile_cache(str(folder), (held - 1) / 2**30)
    assert message is not None and str(folder) in message
    assert "its 3 entries deleted, and 1 files of the autotuning of the GPU" in message
    assert sorted(p.name for p in folder.iterdir()) == ["notes.txt"]
    assert guard_compile_cache(tmp_path / "missing", 0.0) is None
    assert guard_compile_cache("", 0.0) is None


def test_the_check_deletes_the_new_entries_that_cannot_be_read_back(tmp_path):
    """`conftest.repair_compile_cache`: at its first check every entry is read; a truncated zlib stream (a process
    stopped while JAX wrote it), an empty file and a broken stream are deleted, a whole one, a stream of another format
    (zstandard's magic number) and the files that are not entries stay; then only the entries written since the last
    check are read (an old truncated one is left, a new one deleted); no folder, nothing."""
    folder = tmp_path / "cache"
    folder.mkdir()
    whole = zlib.compress(b"an executable and its compile time" * 50)
    files = {"whole-cache": whole, "truncated-cache": whole[: len(whole) // 2], "empty-cache": b"",
             "broken-cache": whole[:2] + b"\x00" * (len(whole) - 2), "zstd-cache": b"\x28\xb5\x2f\xfd" + whole,
             "whole-atime": b"12345678", "notes.txt": b""}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    assert sorted(repair_compile_cache(folder)) == ["broken-cache", "empty-cache", "truncated-cache"]
    assert sorted(p.name for p in folder.iterdir()) == sorted([CHECKED, "notes.txt", "whole-atime", "whole-cache",
                                                               "zstd-cache"])
    checked = (folder / CHECKED).stat().st_mtime
    old, new = folder / "old-cache", folder / "new-cache"
    old.write_bytes(whole[:10])
    os.utime(old, (checked - 60, checked - 60))                        # written before the last check
    new.write_bytes(whole[:10])
    os.utime(new, (time.time() + 1, time.time() + 1))
    assert repair_compile_cache(str(folder)) == ["new-cache"] and old.exists()
    assert repair_compile_cache(tmp_path / "missing") == [] and repair_compile_cache("") == []


def test_a_truncated_entry_is_deleted_by_the_next_session(tmp_path):
    """A real entry of JAX cut in half (a process stopped while it wrote): JAX warns at each process that reads it
    ("Error reading persistent compilation cache entry") and never writes it again; the next pytest session (here
    one that collects this module) deletes it and says so, and the process after it compiles and writes the program
    again without a warning. Measured: 4 s."""
    folder = tmp_path / "cache"
    python(TINY, environment(folder))
    (entry,) = [folder / name for name in entries(folder)]
    data = entry.read_bytes()
    entry.write_bytes(data[: len(data) // 2])
    assert "Error reading persistent compilation cache entry" in python(TINY, environment(folder)).stderr
    collect = [sys.executable, "-m", "pytest", "-q", "--co", "-p", "no:cacheprovider", "tests/test_compile_cache.py"]
    done = subprocess.run(collect, cwd=ROOT, capture_output=True, text=True, timeout=300, env=environment(folder))
    assert done.returncode == 0 and "1 entries that could not be read back deleted" in done.stdout, done.stdout
    assert entries(folder) == []
    again = python(TINY, environment(folder))
    assert "persistent compilation cache" not in again.stderr and entries(folder) == [entry.name]
    assert entry.read_bytes() == data


def test_a_wrong_size_of_the_guard_stops_the_session_with_a_message(tmp_path):
    """``DYNA_JAX_COMPILE_CACHE_MAX_GB`` that is not a number >= 0 stops the session before any test (exit 4, the
    usage error of pytest) with a message that names the variable; empty, it is the default."""
    collect = [sys.executable, "-m", "pytest", "-q", "--co", "-p", "no:cacheprovider", "tests/test_compile_cache.py"]
    for value, code in (("20GB", 4), ("-1", 4), ("", 0)):
        done = subprocess.run(collect, cwd=ROOT, capture_output=True, text=True, timeout=300,
                              env=environment(tmp_path / "cache", DYNA_JAX_COMPILE_CACHE_MAX_GB=value))
        assert done.returncode == code, done.stdout[-1000:] + done.stderr[-1000:]
        assert ("DYNA_JAX_COMPILE_CACHE_MAX_GB" in done.stderr) == (code == 4)


def test_the_guard_runs_at_the_start_of_a_session(tmp_path):
    """A pytest session (here one that only collects this module) whose cache folder is above
    ``DYNA_JAX_COMPILE_CACHE_MAX_GB`` starts by deleting its entries and says so; with
    ``JAX_ENABLE_COMPILATION_CACHE=false`` it leaves them. Measured: 1.9 s for the two."""
    folder = tmp_path / "cache"
    folder.mkdir()
    collect = [sys.executable, "-m", "pytest", "-q", "--co", "-p", "no:cacheprovider", "tests/test_compile_cache.py"]
    for enabled in ("false", "true"):
        (folder / "key-cache").write_bytes(b"x" * 2000)
        done = subprocess.run(collect, cwd=ROOT, capture_output=True, text=True, timeout=300,
                              env=environment(folder, DYNA_JAX_COMPILE_CACHE_MAX_GB="1e-6",
                                              JAX_ENABLE_COMPILATION_CACHE=enabled))
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        said = f"JAX's compilation cache {folder} held" in done.stdout
        assert said == (enabled == "true") and (folder / "key-cache").exists() == (enabled == "false")


@pytest.mark.gpu
def test_a_second_process_reads_the_programs_of_the_first_on_the_gpu(tmp_path):
    """The check of `test_a_second_process_reads_the_programs_of_the_first` on the GPU (``JAX_PLATFORMS=cuda,cpu``, the
    static analysis by Jacobi's conjugate gradient, XLA's deterministic operations of ``--gpu``): hits in the second
    process, its results equal to the first's bit for bit (the autotuning of the first kept in the folder too).
    Measured: 38 s for the two processes (the GPU idle)."""
    _a_second_process_reads_what_the_first_compiled(tmp_path / "cache", "jacobi", JAX_PLATFORMS="cuda,cpu")


def test_check_sh_names_its_switch_of_the_cache():
    """``tools/check.sh`` accepts ``--no-compile-cache`` (``CHECK_DRY_RUN=1``: the test command printed, nothing run),
    lists it among its options (the usage of a wrong one, exit 2, before any gate) and in its header, which says what
    it exports."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    done = subprocess.run(["tools/check.sh", "--no-compile-cache"], cwd=ROOT, capture_output=True, text=True,
                          timeout=120, env=dict(env, CHECK_DRY_RUN="1"))
    assert done.returncode == 0 and "pytest" in done.stdout, done.stderr
    done = subprocess.run(["tools/check.sh", "--bogus"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "--no-compile-cache" in done.stderr
    header = (ROOT / "tools" / "check.sh").read_text().split("set -u")[0]
    assert "--no-compile-cache" in header and "JAX_ENABLE_COMPILATION_CACHE=false" in header
