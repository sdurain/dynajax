"""The cost of a host callback of a sparse solve on the CPU (task P11 of the plan
``docs/plans/2026-11-28-performance.md``, decision ``docs/decisions/2026-11-30-host-callbacks.md``): the solve alone,
the callback mechanisms, a solve by callback alone, in a loop and in context (the gradient of the compliance of
TensorMesh's SIMP cantilever, ``bench_topology``), with the callbacks made null or removed, under the profiler, and on
4 to 10 CPUs of a socket.

    python bench/host_callbacks.py time              # every variant, n = 60 then 120 (3 720 and 14 640 free dofs)
    python bench/host_callbacks.py time --sizes 60 --variants C0,C3,C3p,C3b
    ABLATION_TREE=<a checkout of main> python bench/host_callbacks.py time ...      # the dyna_jax of main
    python bench/host_callbacks.py table bench/results/host_callbacks/<file>.jsonl

As ``bench/batch_ablations.py`` (task P6): the bench lock of the suite (``flock`` on ``~/.cache/dyna_jax/perf.lock``,
or ``--no-lock`` under ``flock -w``), one socket (the least busy, or ``--socket``), each variant in its own subprocess
(``OPENBLAS_NUM_THREADS=1``, ``JAX_PLATFORMS=cpu``, JAX's compilation cache off), the median and the best of the warm
calls after ``jax.block_until_ready`` (a few calls of warm-up first), its load noted; a variant patches the library
in its child only. The matrix: K of ``bench_topology.problem(n, n // 2)`` at rho = 0.5 (n = 60: 3 720 free dofs, 64 864
entries; n = 120: 14 640), factorized as the statics does (`linalg.factorization._factorize` with ``definite=True``:
SuperLU's symmetric mode), b its load.

The variants (the table of the task, section 5.1). The **writings** of the callback of a solve (``Factorization.
_solve_vector`` on the host, patched in the child): ``tree`` the library's own; ``p`` ``jax.pure_callback`` of the host
function of main (`_solve_today`: ``np.unique`` of the handles, a mask, ``b[mask].T``); ``f`` ``jax.pure_callback`` of
the short host function (`_solve_fast`, remedy R1: one handle, b solved as it is); ``b`` the host function of main in a
`jax.experimental.buffer_callback` that writes the solution into XLA's buffer (R2); ``bf`` both.

* ``C0`` ``lu.solve(b)`` alone (SciPy's SuperLU object of the factorization): the floor; ``C0c`` the same, the
  caches flushed before each solve (64 MB read, not timed): the factors read from the memory;
* ``C1`` the host function of the tree called in Python (``_solve_host("N", handle, b)``), ``C1p`` that of main,
  ``C1f`` the short one;
* ``C2n`` ``jax.jit`` of ``b + 0`` (the dispatch alone), ``C2p``, ``C2i``, ``C2b`` an identity callback of b and a
  handle: ``pure_callback``, ``io_callback``, ``buffer_callback`` (the mechanism alone);
* ``C3`` ``jax.jit(fac.solve)`` in the tree's writing, ``C3p``, ``C3f``, ``C3b``, ``C3bf`` in the others;
* ``C4`` (and ``C4p``...) nine solves chained in a ``lax.while_loop`` (each right-hand side the previous solution plus
  b), the time per solve: the callback in a loop;
* ``C5`` (and ``C5p``...) ``bench_topology.GRADIENT`` (``jax.value_and_grad`` of the compliance at rho = 0.5): its
  time, its host calls counted (a spy) and the time in Python of each (median of the solves, the factorization; the
  CPU time of the thread beside: below the time, the thread waited), the solves by their rank in a gradient;
* ``C5r6`` C5 with one Newton step fewer (remedy R6, a prototype: ``optx.Newton`` tests its start, the predictor, and
  stops there when it meets its test; ``StaticResult.iterations`` 1): what the step that confirms the predictor costs;
* ``C6`` C5 with null solves (the host function returns the answers recorded at a first call, in their order: the
  mechanism of the callbacks and no SuperLU), ``C6f`` C5 with a null factorization (its callback returns the handle of
  a first call), ``C6j`` C5 without any callback (the solves looked up in JAX among the recorded answers, the handle a
  constant; the host functions made to fail): the part in JAX alone; each of them traced again after the recording
  (``jax.clear_caches``: a compiled program keeps the host functions of its trace);
* ``C7`` (and ``C7p``...) C5 under ``jax.profiler`` (perfetto): the duration of each callback as XLA sees it, and the
  profiler's cost;
* ``C8`` C3 and C5 at 4, 8 and 10 CPUs of the socket (``C3@4``, ``C5@8``...: the affinity of the child, which sizes
  XLA's pool of threads) and with ``--xla_cpu_multi_thread_eigen=false`` (``C3@e``, ``C5@e``).

The in-context cost of one solve by callback is (C5 - C6j - (C5 - C6f)) / (the solves): the gradient less its part in
JAX and its factorization, per solve; ``table`` prints it beside C0 (the target of the task: at most 1.3 times C0), and
the share of the mechanism, (C6 - C6j - (C5 - C6f)) / (the solves).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = Path(os.environ.get("ABLATION_TREE", ROOT)).resolve()
sys.path.insert(0, str(TREE / "bench"))
MARK = "@@callbacks@@"
WRITINGS = ("", "p", "f", "b", "bf")
VARIANTS = ("C0", "C0c", "C1", "C1p", "C1f", "C2n", "C2p", "C2i", "C2b", *(f"C3{w}" for w in WRITINGS),
            *(f"C4{w}" for w in WRITINGS), *(f"C5{w}" for w in WRITINGS), "C5r6", "C6", "C6f", "C6j",
            *(f"C7{w}" for w in WRITINGS), "C3@4", "C3@8", "C3@10", "C3@e", "C5@4", "C5@8", "C5@10", "C5@e")
#: The calls timed per variant (after `WARMUP`): the solves and the callbacks alone, the loops, the gradients.
CALLS = {"C0": 300, "C1": 300, "C2": 300, "C3": 300, "C4": 100, "C5": 30, "C6": 30, "C7": 20}
#: C0c: the bytes read between two solves, to flush the caches (the L3 of a socket of the Xeon Gold 5215: 13.75 MB).
FLUSH_BYTES = 64 << 20
WARMUP = 3
#: ``--calls`` of the command (the tests: a tiny run), every count of `CALLS` replaced.
_CALLS: dict = {}
#: The solves chained in the loop of C4 (as many as the gradient of main makes).
LOOP = 9


# ------------------------------------------------------------------------------------------------ the writings
def _solve_today(trans, handles, b):
    """The host function of main ``0a68731`` (``linalg.factorization._solve_host``), its copy."""
    import numpy as np

    from dyna_jax.linalg.factor_cache import STORE
    handles, b = np.asarray(handles), np.asarray(b)
    handles = np.broadcast_to(handles.reshape(handles.shape + (1,) * (b.ndim - 1 - handles.ndim)), b.shape[:-1])
    out = np.empty_like(b)
    for handle in np.unique(handles):
        mask = handles == handle
        out[mask] = STORE.get(int(handle)).solve(b[mask].T, trans=trans).T
    return out


def _solve_fast(trans, handles, b):
    """Remedy R1: one handle (no ``jax.vmap`` over the matrix), b solved as it is; else main's."""
    import numpy as np

    from dyna_jax.linalg.factor_cache import STORE
    handles, b = np.asarray(handles), np.asarray(b)
    if handles.size != 1:
        return _solve_today(trans, handles, b)
    factors = STORE.get(int(handles.reshape(-1)[0]))
    if b.ndim == 1:
        return factors.solve(b, trans=trans)
    return factors.solve(b.reshape(-1, b.shape[-1]).T, trans=trans).T.reshape(b.shape)


def _host_of(writing: str):
    """The host function of a writing (`WRITINGS`), and whether it runs in a ``buffer_callback``."""
    if writing in ("p", "b"):
        return _solve_today, writing == "b"
    if writing in ("f", "bf"):
        return _solve_fast, writing == "bf"
    return None, False


def _write(writing: str, spy=None) -> None:
    """Patch ``Factorization._solve_vector`` (the host's branch: this bench is on the CPU) to the ``writing``; ``spy``
    wraps the host function (counts and times)."""
    import jax
    from functools import partial

    from dyna_jax.linalg import factorization as F
    host, buffered = _host_of(writing)
    if host is None:                                          # the tree's own: its host function, spied
        if spy is not None:
            F._solve_host = spy(F._solve_host)
        return
    host = spy(host) if spy is not None else host

    def call(trans, handle, rhs):
        shape = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)
        if not buffered:
            return jax.pure_callback(partial(host, trans), shape, handle, rhs, vmap_method="expand_dims")
        from jax.experimental.buffer_callback import buffer_callback
        import numpy as np

        def into(ctx, out, handles, b):
            np.copyto(np.asarray(out), host(trans, np.asarray(handles), np.asarray(b)))
        return buffer_callback(into, shape, vmap_method="expand_dims")(handle, rhs)

    def _solve_vector(self, b):
        def solve(trans):
            return lambda _matvec, rhs: call(trans, self.handle, rhs)
        return jax.lax.custom_linear_solve(lambda x: self.matrix @ x, b, solve("N"), solve("T"))
    F.Factorization._solve_vector = _solve_vector


# ------------------------------------------------------------------------------------------------ the child
def _timed(run, calls: int) -> dict:
    """The warm calls of ``run`` (``block_until_ready`` inside): median and best in ms, after `WARMUP` calls."""
    import numpy as np

    calls = _CALLS.get("all") or calls
    for _ in range(WARMUP):
        run()
    times = []
    for _ in range(calls):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    times = np.asarray(times) * 1e3
    return {"median_ms": float(np.median(times)), "best_ms": float(times.min()), "calls": calls}


def _timed_flushed(run, calls: int) -> dict:
    """As `_timed`, the caches flushed before each call (`FLUSH_BYTES` read, not timed)."""
    import numpy as np

    calls = _CALLS.get("all") or calls
    flush = np.ones(FLUSH_BYTES // 8)
    times = []
    for k in range(WARMUP + calls):
        flush.sum()
        start = time.perf_counter()
        run()
        if k >= WARMUP:
            times.append(time.perf_counter() - start)
    times = np.asarray(times) * 1e3
    return {"median_ms": float(np.median(times)), "best_ms": float(times.min()), "calls": calls}


class _Spy:
    """Counts the calls of the host functions and their time in Python (ms)."""

    def __init__(self):
        self.solves, self.factorizations, self.solves_cpu = [], [], []

    def solve(self, fn):
        def spied(trans, handles, b):
            start, cpu = time.perf_counter(), time.thread_time()
            out = fn(trans, handles, b)
            self.solves.append(1e3 * (time.perf_counter() - start))
            self.solves_cpu.append(1e3 * (time.thread_time() - cpu))
            return out
        return spied

    def factorize(self, fn):
        def spied(*args):
            start = time.perf_counter()
            out = fn(*args)
            self.factorizations.append(1e3 * (time.perf_counter() - start))
            return out
        return spied

    def reset(self):
        self.solves.clear()
        self.factorizations.clear()
        self.solves_cpu.clear()


def _recorded(gradient, structure, rho):
    """One gradient with the host functions recording their answers: ``(solves [(trans, b, x)], handle)``."""
    import jax
    import numpy as np

    from dyna_jax.linalg import factorization as F
    solve, factorize = F._solve_host, F._factorize_host
    solves, handles = [], []

    def record_solve(trans, h, b):
        x = solve(trans, h, b)
        solves.append((trans, np.array(b), np.array(x)))
        return x

    def record_factorize(*args):
        h = factorize(*args)
        handles.append(np.array(h))
        return h

    F._solve_host, F._factorize_host = record_solve, record_factorize
    jax.block_until_ready(gradient(structure, rho))
    F._solve_host, F._factorize_host = solve, factorize
    return solves, handles[0]


def _null_solves(solves) -> None:
    """C6: the host function of the solves returns the recorded answers, in their order (no SuperLU)."""
    import numpy as np

    from dyna_jax.linalg import factorization as F
    count = [0]

    def null(trans, h, b):
        x = solves[count[0] % len(solves)][2]
        count[0] += 1
        return np.array(x)
    F._solve_host = null


def _null_factorization(handle) -> None:
    """C6f: the callback of the factorization returns the handle of the first call (no SuperLU)."""
    import numpy as np

    from dyna_jax.linalg import factorization as F
    F._factorize_host = lambda *args: np.array(handle)


def _without_callbacks(solves, handle) -> None:
    """C6j: no host callback in the gradient: the handle a constant, each solve the recorded answer whose right-hand
    side is the closest in direction to its own, times their ratio (the same flow, the same numbers to round-off)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from dyna_jax.analysis import static
    from dyna_jax.linalg import factorization as F
    B = jnp.asarray(np.stack([s[1] for s in solves]))
    X = jnp.asarray(np.stack([s[2] for s in solves]))
    norms = jnp.sum(B * B, axis=1)

    def lookup(rhs):
        dots = B @ rhs
        i = jnp.argmax(jnp.abs(dots) / jnp.sqrt(norms * jnp.maximum(jnp.vdot(rhs, rhs), 1e-300)))
        return dots[i] / norms[i] * X[i]

    def _solve_vector(self, b):
        return jax.lax.custom_linear_solve(lambda x: self.matrix @ x, b, lambda _m, r: lookup(r),
                                           lambda _m, r: lookup(r))

    def _factorize(A, backend=None, *, definite=False):
        return F.Factorization(A, jnp.asarray(handle, jnp.int64), "superlu")

    def forbidden(*args):
        raise RuntimeError("C6j: a host callback was called")
    F.Factorization._solve_vector = _solve_vector
    static._factorize = _factorize
    F._solve_host = F._factorize_host = forbidden


def _one_newton_step() -> None:
    """C5r6 (remedy R6, a prototype outside the library): ``optx.Newton`` evaluates the residual at its start and
    takes it as its last one with a zero step, so that its test of Cauchy passes there when the start (the linear
    predictor of `analysis.static`) meets it: no Newton step for a linear equilibrium."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optimistix as optx

    class Started(optx.Newton):
        def init(self, fn, y, args, options, f_struct, aux_struct, tags):
            state = super().init(fn, y, args, options, f_struct, aux_struct, tags)
            f, _ = fn(y, args)
            return eqx.tree_at(lambda s: (s.f, s.diff), state, (f, jax.tree.map(jnp.zeros_like, y)))
    optx.Newton = Started


def _profiled(gradient, structure, rho, calls: int) -> dict:
    """C7: ``calls`` gradients under ``jax.profiler`` (perfetto): the callbacks as XLA sees them (ms)."""
    import glob
    import gzip
    import tempfile

    import jax
    import numpy as np
    folder = tempfile.mkdtemp(prefix="host_callbacks_")
    start = time.perf_counter()
    with jax.profiler.trace(folder, create_perfetto_trace=True):
        for _ in range(calls):
            jax.block_until_ready(gradient(structure, rho))
    total = (time.perf_counter() - start) / calls
    events = json.load(gzip.open(glob.glob(f"{folder}/**/*perfetto_trace.json.gz", recursive=True)[0]))
    events = events["traceEvents"] if isinstance(events, dict) else events
    durations = [e["dur"] / 1e3 for e in events if e.get("ph") == "X" and e.get("dur") is not None
                 and e["name"].split(".")[0] in ("pure_callback", "buffer_callback")]
    per = len(durations) // calls if calls else 0
    durations = np.sort(np.asarray(durations))
    solves = durations[:-calls] if per > 1 else durations           # the longest of each gradient: the factorization
    return {"profiled_ms": 1e3 * total, "callbacks_per_gradient": per,
            "profiled_solve_median_ms": float(np.median(solves)) if solves.size else None,
            "profiled_solve_range_ms": [float(solves.min()), float(solves.max())] if solves.size else None,
            "profiled_factorization_median_ms": float(np.median(durations[-calls:])) if per > 1 else None,
            "profiled_callbacks_ms": float(durations.sum()) / calls}


def child(spec: dict) -> None:
    """One measure in this fresh process (``{"variant", "n"}``); prints MARK + json."""
    if spec.get("cpus"):                                      # before JAX starts: XLA sizes its pool on the affinity
        os.sched_setaffinity(0, spec["cpus"])
    _CALLS["all"] = spec.get("calls")
    import logging

    import jax
    import jax.numpy as jnp
    import numpy as np

    import bench_topology as topology
    import dyna_jax as dj
    from dyna_jax.linalg import factorization as F
    from dyna_jax.linalg.factor_cache import STORE

    logging.getLogger("dyna_jax").setLevel(logging.WARNING)
    variant, n = spec["variant"], spec["n"]
    family = variant.split("@")[0][:2]
    writing = variant.split("@")[0][2:] if family in ("C3", "C4", "C5", "C7") else ""
    line = {"variant": variant, "n": n, "dyna_jax": str(Path(dj.__file__).parents[1]),
            "cpus": len(os.sched_getaffinity(0)), "xla_flags": os.environ.get("XLA_FLAGS", "")}
    model = topology.problem(n, n // 2)
    structure = model.structure
    rho = jnp.full(model.n_cells, topology.VOLUME)
    values = {"simp.E": topology.moduli(rho)}
    K = structure.stiffness(values)
    b = structure.load(values)
    line.update(free_dofs=int(K.n), nnz=int(K.values.shape[-1]))
    spy = _Spy()
    if family in ("C3", "C4", "C5", "C7"):
        _write(writing, spy.solve if family == "C5" else None)
    if family in ("C0", "C1", "C3", "C4"):
        fac = F._factorize(K, "superlu", definite=True)
        handle = np.asarray(fac.handle)
        b_host = np.asarray(b)
        lu = STORE.get(int(handle))
        x = lu.solve(b_host)
        line["check"] = float(np.abs(np.asarray(K @ jnp.asarray(x)) - b_host).max() / np.abs(b_host).max())
    if variant == "C0":
        line.update(_timed(lambda: lu._lu.solve(b_host), CALLS["C0"]))
    elif variant == "C0c":
        line.update(_timed_flushed(lambda: lu._lu.solve(b_host), CALLS["C0"]))
    elif family == "C1":
        host = {"C1": F._solve_host, "C1p": _solve_today, "C1f": _solve_fast}[variant]
        line.update(_timed(lambda: host("N", handle, b_host), CALLS["C1"]))
    elif family == "C2":
        h = jnp.asarray(0, jnp.int64)
        shape = jax.ShapeDtypeStruct(b.shape, b.dtype)
        if variant == "C2n":
            f = jax.jit(lambda h, b: b + 0.0)
        elif variant == "C2p":
            f = jax.jit(lambda h, b: jax.pure_callback(lambda h, b: b, shape, h, b, vmap_method="expand_dims"))
        elif variant == "C2i":
            from jax.experimental import io_callback
            f = jax.jit(lambda h, b: io_callback(lambda h, b: np.asarray(b), shape, h, b))
        else:
            from jax.experimental.buffer_callback import buffer_callback

            def into(ctx, out, h, b):
                np.copyto(np.asarray(out), np.asarray(b))
            f = jax.jit(lambda h, b: buffer_callback(into, shape, vmap_method="expand_dims")(h, b))
        line.update(_timed(lambda: jax.block_until_ready(f(h, b)), CALLS["C2"]))
    elif family == "C3":
        f = jax.jit(lambda fac, b: fac.solve(b))
        out = f(fac, b)
        line["gap_to_C0"] = float(np.abs(np.asarray(out) - x).max() / np.abs(x).max())
        line.update(_timed(lambda: jax.block_until_ready(f(fac, b)), CALLS["C3"]))
    elif family == "C4":
        def chained(fac, b):
            def body(carry):
                k, z = carry
                return k + 1, fac.solve(b + 1e-3 * z)
            return jax.lax.while_loop(lambda c: c[0] < LOOP, body, (0, jnp.zeros_like(b)))[1]
        f = jax.jit(chained)
        line.update(_timed(lambda: jax.block_until_ready(f(fac, b)), CALLS["C4"]))
        line["per_solve_ms"] = line["best_ms"] / LOOP
        line["per_solve_median_ms"] = line["median_ms"] / LOOP
    else:                                                     # the gradient: C5, C6*, C7
        gradient = topology.GRADIENT
        if family == "C5":
            F._factorize_host = spy.factorize(F._factorize_host)
        if variant == "C5r6":
            _one_newton_step()
        if variant in ("C6", "C6f", "C6j"):
            solves, h0 = _recorded(gradient, structure, rho)
            line["recorded_solves"] = len(solves)
            if variant == "C6":
                _null_solves(solves)
            elif variant == "C6f":
                _null_factorization(h0)
            else:
                _without_callbacks(solves, h0)
            jax.clear_caches()                                # traced again: the patches of the host functions
        out = jax.block_until_ready(gradient(structure, rho))
        (C, (u, steps)), dC = out
        exact = topology.closed_form(model, np.full(model.n_cells, topology.VOLUME), np.asarray(u))
        line.update(compliance=float(C), newton_steps=int(steps),
                    gap_to_closed_form=float(np.abs(np.asarray(dC) - exact).max() / np.abs(exact).max()))
        spy.reset()
        if family == "C7":
            line.update(_profiled(gradient, structure, rho, CALLS["C7"]))
            line.update(_timed(lambda: jax.block_until_ready(gradient(structure, rho)), CALLS["C7"]))
        else:
            line.update(_timed(lambda: jax.block_until_ready(gradient(structure, rho)), CALLS["C5"]))
        if spy.solves or spy.factorizations:
            gradients = WARMUP + (_CALLS.get("all") or CALLS["C5"])
            per = len(spy.solves) // gradients
            line.update(solves_per_gradient=len(spy.solves) / gradients,
                        factorizations_per_gradient=len(spy.factorizations) / gradients,
                        python_solve_median_ms=float(np.median(spy.solves)) if spy.solves else None,
                        python_solve_cpu_median_ms=float(np.median(spy.solves_cpu)) if spy.solves else None,
                        python_solve_by_rank_ms=[round(float(np.median(spy.solves[k::per])), 4) for k in range(per)]
                        if per and len(spy.solves) == per * gradients else None,
                        python_factorization_median_ms=float(np.median(spy.factorizations))
                        if spy.factorizations else None)
    print(MARK + json.dumps(line, default=float), flush=True)


# ------------------------------------------------------------------------------------------------ the parent
def _spec(variant: str, n: int, cpus: list[int], calls: int | None = None) -> tuple[dict, dict]:
    """The spec of the child and its extra environment (C8: its CPUs, or Eigen's threads off)."""
    spec, env = {"variant": variant, "n": n, "calls": calls}, {}
    if "@" in variant:
        what = variant.split("@")[1]
        if what == "e":
            env["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_cpu_multi_thread_eigen=false").strip()
        else:
            spec["cpus"] = cpus[:int(what)]
    return spec, env


def spawn(spec: dict, extra: dict, timeout: float) -> dict:
    import suite
    env = suite.child_environment("cpu")
    env.update(extra)
    env["ABLATION_TREE"] = str(TREE)
    env["PYTHONPATH"] = os.pathsep.join([str(TREE), str(TREE / "bench"), str(TREE / "meshes")])
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "child", json.dumps(spec)]
    try:
        done = subprocess.run(command, cwd=TREE, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {**spec, "status": "timeout"}
    found = [x[len(MARK):] for x in done.stdout.splitlines() if x.startswith(MARK)]
    if not found:
        return {**spec, "status": "failed", "error": " | ".join(done.stderr.strip().splitlines()[-4:])}
    return {**json.loads(found[-1]), "status": "ok"}


def timings(args) -> None:
    import suite

    lock = None if args.no_lock else suite.hold_lock(None)
    found = suite.sockets()
    if args.socket == "none":                                 # the affinity as it is (the tests)
        socket, cpus = None, sorted(os.sched_getaffinity(0))
        found = {None: cpus}
    else:
        if args.socket is None:
            busy = suite.busy_cpus(1.0)
            socket = min(found, key=lambda s: sum(busy.get(c, 0.0) for c in found[s]))
        else:
            socket = int(args.socket)
        cpus = found[socket][:args.cores]
        os.sched_setaffinity(0, cpus)
        if not args.no_wait:                                  # as bench/suite.py: up to 10 min for a calm socket
            note = suite.wait_until(lambda: (lambda load: (load["busy_cpus"] <= suite.SOCKET_BUSY,
                                                           f"{load['busy_cpus']} busy CPUs on socket {socket}"))(
                suite.socket_load(found[socket], 1.0)), f"socket {socket}")
            if note:
                print(note, flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=TREE, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "dyna_jax", "bench"], cwd=TREE,
                                capture_output=True, text=True).stdout.strip())
    out = Path(args.out) if args.out else ROOT / "bench" / "results" / "host_callbacks" / \
        f"{datetime.date.today().isoformat()}_{commit}{'-dirty' if dirty else ''}_cpu.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"tree {TREE} ({commit}{', dirty' if dirty else ''}), socket {socket}, CPUs {cpus}, out {out}", flush=True)
    try:
        for n in args.sizes:
            for variant in args.variants:
                spec, extra = _spec(variant, n, cpus, args.calls)          # C8: among the CPUs given
                load = {"socket": socket, **suite.socket_load(found[socket])}
                result = {**spawn(spec, extra, args.timeout), "load": load, "tree": str(TREE), "commit": commit,
                          "dirty": dirty, "date": datetime.datetime.now().isoformat(timespec="seconds")}
                with out.open("a") as handle:
                    handle.write(json.dumps(result, default=float) + "\n")
                nan = float("nan")
                shown = {k: result[k] for k in ("solves_per_gradient", "python_solve_median_ms", "per_solve_ms",
                                                 "profiled_solve_median_ms") if k in result}
                print(f"{variant:6s} n={n:<4d} {result.get('status')} best {result.get('best_ms', nan):.4f} ms "
                      f"median {result.get('median_ms', nan):.4f} ms cpus {result.get('cpus')} {shown} "
                      f"busy {load.get('busy_cpus')} {result.get('error', '')}", flush=True)
    finally:
        if lock is not None:
            lock.close()


# ------------------------------------------------------------------------------------------------ the table
def table(args) -> None:
    """The measures of the files, per tree and size, and the in-context cost of a solve by callback."""
    rows = [json.loads(x) for f in args.files for x in Path(f).read_text().splitlines() if x.strip()]
    for key in sorted({(r.get("commit"), r.get("dirty"), r["n"]) for r in rows}, key=str):
        commit, dirty, n = key
        mine = {r["variant"]: r for r in rows if (r.get("commit"), r.get("dirty"), r["n"]) == key and
                r.get("status") == "ok"}
        if not mine:
            continue
        dofs = next(iter(mine.values())).get("free_dofs")
        print(f"\n{commit}{' (dirty)' if dirty else ''}, n = {n} ({dofs} free dofs): best (median) ms")
        for variant in VARIANTS:
            r = mine.get(variant)
            if r is None:
                continue
            more = {k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in r.items()
                    if k in ("per_solve_ms", "solves_per_gradient", "python_solve_median_ms",
                             "python_solve_cpu_median_ms", "python_solve_by_rank_ms",
                             "python_factorization_median_ms", "profiled_solve_median_ms",
                             "profiled_factorization_median_ms", "profiled_ms", "gap_to_closed_form", "gap_to_C0")}
            print(f"  {variant:6s} {r['best_ms']:9.4f} ({r['median_ms']:9.4f})  busy {r['load'].get('busy_cpus')}  "
                  f"{more}")
        c0, c5, c6, c6f, c6j = (mine.get(v) for v in ("C0", "C5", "C6", "C6f", "C6j"))
        if c5 and c6f and c6j and c5.get("solves_per_gradient"):
            solves = c5["solves_per_gradient"]
            factorization = c5["best_ms"] - c6f["best_ms"]
            per = (c5["best_ms"] - c6j["best_ms"] - factorization) / solves
            print(f"  the gradient {c5['best_ms']:.2f} ms: the part in JAX {c6j['best_ms']:.2f}, the factorization "
                  f"{factorization:.2f}, {solves:g} solves of {per:.3f} ms in context"
                  + (f" ({per / c0['best_ms']:.2f} times C0 = {c0['best_ms']:.3f} ms)" if c0 else ""))
            if c6:
                mechanism = (c6["best_ms"] - c6j["best_ms"] - factorization) / solves
                print(f"  of which the mechanism of a null callback {mechanism:.3f} ms per solve")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("time", help="the timings of the variants, under the bench lock")
    t.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[60, 120])
    t.add_argument("--variants", type=lambda s: s.split(","), default=list(VARIANTS))
    t.add_argument("--socket", help="0 or 1 (default: the least busy), or none (the affinity as it is)")
    t.add_argument("--no-wait", action="store_true", help="no wait for a calm socket at the start")
    t.add_argument("--cores", type=int, default=10, help="the CPUs of the socket given to the children (C8: fewer)")
    t.add_argument("--timeout", type=float, default=1800.0)
    t.add_argument("--calls", type=int, help="the warm calls of every variant (default: CALLS; the tests: a few)")
    t.add_argument("--out")
    t.add_argument("--no-lock", action="store_true", help="the caller holds the bench lock (flock -w)")
    a = sub.add_parser("table", help="the table of the measures (.jsonl)")
    a.add_argument("files", nargs="+")
    h = sub.add_parser("child")
    h.add_argument("spec")
    args = parser.parse_args(argv)
    unknown = [v for v in getattr(args, "variants", []) if v not in VARIANTS]
    if unknown:
        parser.error(f"unknown variants {unknown}; choose among {VARIANTS}")
    if args.command == "time":
        timings(args)
    elif args.command == "table":
        table(args)
    else:
        child(json.loads(args.spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
