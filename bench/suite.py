"""The performance suite of dyna_jax: times the main paths (assembly, statics with and without contact, modes, implicit
and explicit transients with and without contact, batches, gradients, TensorMesh's hollow cubes, the factorization)
on models of growing sizes, on the CPU and the GPU, and writes one campaign, a JSON file of
``bench/results/suite/`` (schema ``dyna_jax-bench/1``, `bench/compare.py`). The cases are those of `bench/cases.py`
(``--list``); the decision ``docs/decisions/2026-11-28-performance-harness.md`` (tasks T11.3 and P1) says what is
measured and why.

    python bench/suite.py --quick                     # every case at its two smallest sizes, CPU and GPU
    python bench/suite.py                             # the whole campaign (--full), in the background
    python bench/suite.py --devices cpu --cases static,modal --sizes 4,8 --repeats 3
    python bench/suite.py --list                      # the cases, their variants, their sizes
    python bench/compare.py <before>.json <after>.json
    tools/perf.sh --quick                             # what an agent runs: lock, socket, suite, comparison

Before and after a change (from the worktree of the task, which imports its own dyna_jax):

    tools/perf.sh --quick                             # at the start of the task: HEAD is main
    ... the change ...
    tools/perf.sh --quick                             # compared with the latest campaign of main

**One subprocess per measure** (a case, a variant, a size, a device): ``python bench/suite.py --child '<json>'``,
from the root of this checkout (``cwd`` and ``PYTHONPATH``), with its environment set before jax is imported
(``JAX_PLATFORMS=cpu`` for the CPU, ``cuda,cpu`` for the GPU, ``XLA_PYTHON_CLIENT_PREALLOCATE=false``,
``OPENBLAS_NUM_THREADS=1``, no ``--xla_gpu_deterministic_ops``: the time of production;
``JAX_ENABLE_COMPILATION_CACHE=false``: ``first_s`` cold, as the baseline was measured, whatever the environment of
the campaign: JAX's persistent compilation cache would read back the programs of an earlier process). It builds the
model (``build_s``, not timed with the calls), calls the measured function once (``first_s``, the compilation
included; ``compilation``: the time spans of JAX's tracing, lowering to MLIR and XLA's compilation during that call,
their union per stage as jax.monitoring reports them, and the hits and writes of the persistent cache), then
``--repeats`` times (``warm_s``, each until ``jax.block_until_ready``; fewer once the warm calls took
``--repeat-s`` seconds, 60, or when the next one would exceed 80 % of ``--budget``: said by ``"repeats_cut"``), and
prints one JSON line: the measure, its value of control, its
iterations and steps, its memory peaks (the host's ``ru_maxrss``; the device's ``peak_bytes_in_use``), the INFO
messages of dyna_jax during the first call (``settings``: the path taken) and its WARNINGs. A measure that exceeds
``--budget`` is killed (by its PID, ``subprocess.run(timeout=)``) and noted ``"timeout"``; a variant that the library
refuses (a ValueError) ``"skipped"`` with its message; an exception ``"failed"`` with its last line; an oracle beyond
its tolerance ``"failed"`` too. The campaign goes on. The two ``loop`` of an explicit case (dyna_jax, by hand) share
the probe of their path (``extra.probe``: the steps of dyna_jax, `cases.explicit_path`): the second measure is given the
probe of the first (``"hint"``), the same path, without probing dyna_jax again. With ``--compare``, a measure that the
comparison flags slower is measured again before the lock is released (``"confirmed"``: its warm calls join the
first ones; the comparison takes the best). The case ``compile_cache`` measures in subprocesses of its own (the first
call of another case without the cache, then with a cache, task P7): its ``first_s`` and ``warm_s`` are theirs
(``Measured.timed``), not the time of its call.

**The machine** (the skill of performance, its section 2): one bench at a time (``flock`` on
``~/.cache/dyna_jax/perf.lock``, or ``$DYNA_JAX_PERF_LOCK``: a second campaign says who holds it and waits in the
kernel's queue of the lock, blocked as ``flock(1)`` waits, not by polling it, which lost against every blocked waiter;
``tools/locks.py`` shows the holder and the queue; ``--no-lock`` for the tests only); the measures on one socket
(``--socket auto``: the least busy one, or ``PERF_SOCKET=0|1``; the children inherit the affinity, as ``taskset -c``),
the busy CPUs of the socket (sampled from ``/proc/stat``) and the load average noted before each measure, and a wait of
up to 10 min at the start while the socket has more than 8 busy CPUs; the GPU shared: ``nvidia-smi`` before each GPU
measure (``gpu_load``), a wait of up to 10 min at the start of the GPU measures while it is busy beyond 50 %.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results" / "suite"
SCHEMA = "dyna_jax-bench/1"
MARK = "@@dyna_jax-bench@@ "
LOCK = Path(os.environ.get("DYNA_JAX_PERF_LOCK", "~/.cache/dyna_jax/perf.lock")).expanduser()
#: At the start, wait (at most WAIT_S) while the chosen socket has more busy CPUs than this, or the GPU is busier.
SOCKET_BUSY, GPU_BUSY, WAIT_S = 8.0, 50.0, 600.0
#: Under ``--calm``, before every measure: at most so many busy CPUs on the socket (4 busy CPUs of its 20 slowed the
#: measures of the CPU by 5 to 21 %, task RS4, 22/12/2026).
CALM_BUSY = 1.0
VERSIONS = ("jax", "jaxlib", "numpy", "scipy", "diffrax", "lineax", "optimistix", "equinox")


# ------------------------------------------------------------------------------------------------- the machine
def sockets() -> dict[int, list[int]]:
    """The CPUs of each socket (``physical_package_id``), of those this process may run on."""
    found: dict[int, list[int]] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        try:
            package = int(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id").read_text())
        except OSError:
            package = 0
        found.setdefault(package, []).append(cpu)
    return found


def _cpu_times() -> dict[int, tuple[int, int]]:
    times = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            name, *fields = line.split()
            values = [int(v) for v in fields]
            idle = values[3] + values[4]                                 # idle and iowait
            times[int(name[3:])] = (sum(values[:8]), idle)
    return times


def busy_cpus(interval: float = 0.5) -> dict[int, float]:
    """The busy fraction of each CPU over ``interval`` seconds (``/proc/stat``)."""
    before = _cpu_times()
    time.sleep(interval)
    after = _cpu_times()
    busy = {}
    for cpu, (total, idle) in after.items():
        total0, idle0 = before.get(cpu, (total, idle))
        span = max(total - total0, 1)
        busy[cpu] = 1.0 - (idle - idle0) / span
    return busy


def socket_load(cpus: list[int], interval: float = 0.5) -> dict:
    busy = busy_cpus(interval)
    return {"busy_cpus": round(sum(busy.get(c, 0.0) for c in cpus), 2),
            "loadavg": [float(v) for v in Path("/proc/loadavg").read_text().split()[:3]]}


def gpu_query() -> dict | None:
    """Utilization (%) and memory used (MiB) of the GPU by ``nvidia-smi``, None without it."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return None
    try:
        utilization, memory = (float(v) for v in out[0].split(","))
    except (IndexError, ValueError):                       # no line, or "[N/A]"
        return None
    return {"utilization_percent": utilization, "memory_used_mib": memory}


def gpu_calm() -> tuple[bool, str]:
    """The GPU at most `GPU_BUSY` % used (calm when nvidia-smi gives no reading), and the reading."""
    query = gpu_query()
    if query is None:
        return True, "no reading of nvidia-smi"
    return query["utilization_percent"] <= GPU_BUSY, f"{query['utilization_percent']:g} %"


def machine() -> dict:
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    ram = next((int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemTotal")), None)
    gpu = driver = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        if out:
            gpu, driver = (v.strip() for v in out[0].split(","))
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"host": platform.node(), "cpu": cpu, "cores": os.cpu_count(), "ram_bytes": ram, "gpu": gpu,
            "driver": driver}


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------- the child
def blank(spec: dict, status: str = "ok", reason: str | None = None) -> dict:
    """The line of a measure, its fields empty (the format of the module docstring)."""
    return {"case": spec["case"], "variant": spec["variant"], "n": spec["n"], "device": spec["device"],
            "free_dofs": None, "nnz": None, "build_s": None, "first_s": None, "warm_s": [], "iterations": None,
            "steps": None, "memory": {"host_peak_bytes": None, "device_peak_bytes": None}, "settings": [],
            "warnings": [], "check": None, "check_rtol": None, "oracle": None, "extra": {}, "status": status,
            "reason": reason}


class Compilation:
    """What JAX reports of its compilations through jax.monitoring (its events of JAX 0.11.2): the time spans of the
    tracing, the lowering to MLIR and the compilation by XLA (or the reading of the persistent cache) of each program,
    and the hits and writes of the persistent compilation cache, since `reset`."""

    STAGES = {"/jax/core/compile/jaxpr_trace_duration": "trace_s",
              "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower_s",
              "/jax/core/compile/backend_compile_duration": "compile_s"}
    EVENTS = {"/jax/compilation_cache/cache_hits": "cache_hits",
              "/jax/compilation_cache/cache_misses": "cache_writes"}     # recorded when JAX writes an entry

    def __init__(self):
        from jax import monitoring
        self.reset()
        monitoring.register_event_time_span_listener(self._span)
        monitoring.register_event_listener(self._event)

    def reset(self):
        self.spans = {name: [] for name in self.STAGES.values()}
        self.counts = {name: 0 for name in self.EVENTS.values()}

    def _span(self, event, start, end, **_):
        if event in self.STAGES:
            self.spans[self.STAGES[event]].append((start, end))

    def _event(self, event, **_):
        if event in self.EVENTS:
            self.counts[self.EVENTS[event]] += 1

    @staticmethod
    def union(spans) -> float:
        """The length of the union of the intervals (a nested tracing counted once)."""
        total, reached = 0.0, -math.inf
        for start, end in sorted(spans):
            if end > reached:
                total += end - max(start, reached)
                reached = end
        return total

    def summary(self) -> dict:
        return {**{name: round(self.union(spans), 4) for name, spans in self.spans.items()},
                "programs": len(self.spans["compile_s"]), **self.counts}


def child(spec: dict) -> None:
    """One measure (or ``{"probe": device}``), in this fresh process; prints one line ``MARK + json``."""
    import logging

    if "probe" in spec:
        import jax

        import dyna_jax
        try:
            devices = [str(d) for d in jax.devices(spec["probe"])]
        except RuntimeError as err:
            devices, error = [], str(err).splitlines()[-1]
        else:
            error = None
        print(MARK + json.dumps({"devices": devices, "error": error, "jax": jax.__version__,
                                 "dyna_jax": str(Path(dyna_jax.__file__).resolve().parents[1])}), flush=True)
        return

    line = blank(spec)

    class Records(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO)
            self.phase, self.settings, self.warnings = "prepare", [], []

        def emit(self, record):
            text = record.getMessage()
            if record.levelno >= logging.WARNING:
                self.warnings.append(text)
            elif self.phase == "first":
                self.settings.append(text)

    records = Records()
    logger = logging.getLogger("dyna_jax")
    logger.setLevel(logging.INFO)
    logger.addHandler(records)
    budget = float(spec["budget"])
    began = time.perf_counter()
    try:
        import jax

        import cases
        compilation = Compilation()
        case = cases.CASES[spec["case"]]
        device = cases.on(spec["device"])
        cases.HINT = spec.get("hint")                                  # the probe of the other loop, if any
        cases.BUDGET = budget                                          # for the subprocesses of compile_cache
        with jax.default_device(device):
            measured = case.prepare(spec["n"], dict(spec["variant"]), spec["device"])
            line.update(free_dofs=measured.free_dofs, nnz=measured.nnz, check_rtol=measured.check_rtol,
                        build_s=measured.extra.get("build_s"))
            records.phase = "first"
            compilation.reset()
            start = time.perf_counter()
            out = jax.block_until_ready(measured.run())
            line["first_s"] = time.perf_counter() - start
            records.phase = "warm"
            if measured.timed is not None:                     # measured in its own subprocesses (compile_cache)
                line["first_s"], warm = measured.timed(out)
            else:
                line["compilation"] = compilation.summary()
                warm = [line["first_s"]] if not measured.compiles else []
                last = line["first_s"]
                while len(warm) < spec["repeats"]:
                    spent = warm and sum(warm) >= spec.get("repeat_s", 60.0)
                    if spent or time.perf_counter() - began + last > 0.8 * budget:
                        line["repeats_cut"] = True
                        break
                    start = time.perf_counter()
                    out = jax.block_until_ready(measured.run())
                    last = time.perf_counter() - start
                    warm.append(last)
            line["warm_s"] = warm
            line["compiles"] = measured.compiles
            line["check"] = measured.check(out)
            if not math.isfinite(line["check"]):
                line["status"], line["reason"] = "failed", f"the value of control is not finite ({line['check']})"
            line["iterations"] = measured.iterations(out) if measured.iterations else None
            line["steps"] = measured.steps(out) if measured.steps else None
            line["extra"] = {k: v for k, v in cases.extra_of(measured, out).items() if k != "build_s"}
            if cases.PROBED is not None:
                line["extra"]["probe"] = cases.PROBED
            if measured.oracle is not None:
                line["oracle"] = measured.oracle(out)
                if not line["oracle"]["gap"] <= line["oracle"]["tol"]:
                    line["status"] = "failed"
                    line["reason"] = (f"oracle ({line['oracle']['name']}): gap {line['oracle']['gap']:.3g} > "
                                      f"{line['oracle']['tol']:g}")
        stats = device.memory_stats() if hasattr(device, "memory_stats") else None
        line["memory"]["device_peak_bytes"] = (stats or {}).get("peak_bytes_in_use")
    except Exception as err:                                            # noqa: BLE001 - every failure is noted
        message = (str(err).strip().splitlines() or [type(err).__name__])[-1]
        module = sys.modules.get("cases")
        if module is not None and isinstance(err, module.Skip):
            line["status"], line["reason"] = "skipped", str(err)
        elif isinstance(err, ValueError):
            line["status"], line["reason"] = "skipped", f"refused by the library: {message}"
        else:
            line["status"], line["reason"] = "failed", f"{type(err).__name__}: {message}"
    line["memory"]["host_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    line["settings"], line["warnings"] = records.settings, records.warnings
    print(MARK + json.dumps(line, default=float), flush=True)


# ------------------------------------------------------------------------------------------------- the parent
def child_environment(device: str, cache: dict | None = None) -> dict:
    """The environment of a measure on ``device`` (the module docstring): without JAX's persistent compilation cache,
    or with ``cache``, its variables (``JAX_COMPILATION_CACHE_DIR``... : the case ``compile_cache`` only)."""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu" if device == "cpu" else "cuda,cpu"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["JAX_ENABLE_COMPILATION_CACHE"] = "false"          # first_s cold: the baseline of 28/11 was measured so
    env.update(cache or {})
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    flags = [f for f in env.get("XLA_FLAGS", "").split() if "xla_gpu_deterministic_ops" not in f]
    env["XLA_FLAGS"] = " ".join(flags)
    return env


def spawn(spec: dict, device: str, timeout: float, cache: dict | None = None) -> tuple[dict | None, str]:
    """Run one child (with the variables ``cache`` of a compilation cache, `child_environment`); its JSON line (None if
    it printed none) and the tail of its error stream."""
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", json.dumps(spec)]
    done = subprocess.run(command, cwd=ROOT, env=child_environment(device, cache), capture_output=True, text=True,
                          timeout=timeout)
    found = [line[len(MARK):] for line in done.stdout.splitlines() if line.startswith(MARK)]
    tail = " | ".join(done.stderr.strip().splitlines()[-3:])
    if not found:
        return None, f"exit {done.returncode}: {tail}"
    return json.loads(found[-1]), tail


def parse_size(text: str):
    value = float(text)
    return int(value) if value.is_integer() and value >= 1 else value


def plan(cases_module, args) -> list[tuple]:
    """The measures (case, variant, n, device, skip reason or None), device by device, in the order of the cases."""
    names = args.cases.split(",") if args.cases else [n for n, c in cases_module.CASES.items() if not c.stops]
    unknown = [n for n in names if n not in cases_module.CASES]
    if unknown:
        raise SystemExit(f"unknown cases {unknown}: {list(cases_module.CASES)}")
    measures = []
    for device in args.devices.split(","):
        for name in names:
            case = cases_module.CASES[name]
            if device not in case.devices:
                continue
            variants = case.variants
            if args.variants:
                chosen = [json.loads(v) for v in args.variants]
                variants = [v for v in variants if any(all(v.get(k) == c[k] for k in c) for c in chosen)]
            sizes = [parse_size(s) for s in args.sizes.split(",")] if args.sizes else case.plan(device, args.quick)
            for variant in variants:
                for n in sizes:
                    reason = case.when(n, variant, device) if case.when else None
                    measures.append((name, variant, n, device, reason))
    return measures


def campaign_path(commit: str, dirty: bool, quick: bool) -> Path:
    stem = f"{datetime.date.today().isoformat()}_{commit}{'-dirty' if dirty else ''}{'-quick' if quick else ''}"
    path = RESULTS / f"{stem}.json"
    if path.exists():
        path = RESULTS / f"{stem}-{datetime.datetime.now().strftime('%H%M%S')}.json"
    return path


def lock_holders() -> str:
    """The processes that hold `LOCK` (``/proc/locks``: a campaign of the suite, or ``flock`` of a script), each by its
    pid and its command line."""
    try:
        stat = os.stat(LOCK)
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return ""
    where_lock = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
    holders = []
    for line in lines:
        fields = line.split()
        if "->" in fields or len(fields) < 6:
            continue                                                   # a waiter, or not a lock line
        pid, where = fields[4], fields[5]
        if where == where_lock:
            try:
                command = Path(f"/proc/{pid}/cmdline").read_text().replace("\0", " ").strip()[:160]
            except OSError:
                command = "?"
            holders.append(f"pid {pid} ({command})")
    return "; ".join(holders)


class _Expired(Exception):
    """The delay of the wait for the lock ran out (``SIGALRM``)."""


def _expire(signum, frame):
    raise _Expired


def hold_lock(wait: float | None):
    """``flock`` on `LOCK`: one bench at a time on the machine. Says who holds it, then waits blocked in the kernel's
    queue of the lock, as the ``flock(1)`` of a script waits (task H2, 03/12: polling with ``LOCK_NB`` every 5 s lost
    the lock to them every time, 13 h 45 in the queue for P2); at most ``wait`` seconds when given (a timer
    interrupts the wait: exit 3)."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"waiting for the bench lock {LOCK}, held by {lock_holders() or 'another process'} (tools/locks.py "
              f"shows the queue)", flush=True)
        if wait is not None and wait <= 0:
            print("the bench lock is held: giving up (--lock-wait 0)", flush=True)
            raise SystemExit(3)
        previous = signal.signal(signal.SIGALRM, _expire) if wait is not None else None
        try:
            if wait is not None:
                signal.setitimer(signal.ITIMER_REAL, wait)
            fcntl.flock(handle, fcntl.LOCK_EX)
            signal.setitimer(signal.ITIMER_REAL, 0)        # a timer that fires before this: the except below
        except _Expired:
            try:                                           # the delay ran out just as the lock came: kept
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"the bench lock is still held after {wait:g} s: giving up", flush=True)
                raise SystemExit(3)
        finally:
            if wait is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, signal.SIG_DFL if previous is None else previous)
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid {os.getpid()} in {ROOT} since {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    handle.flush()
    return handle


def wait_until(test, what: str, limit: float = WAIT_S) -> str | None:
    """Poll ``test() -> (calm, text)`` every 30 s until calm or ``limit`` s; the note to keep (None if calm)."""
    began = time.monotonic()
    calm, text = test()
    if calm:
        return None
    print(f"{what} is busy ({text}): waiting up to {limit / 60:g} min", flush=True)
    while time.monotonic() - began < limit:
        time.sleep(30)
        calm, text = test()
        if calm:
            return f"{what} was busy; calm after {time.monotonic() - began:.0f} s ({text})"
    print(f"{what} still busy ({text}): measuring anyway, noted", flush=True)
    return f"{what} busy beyond {limit:g} s ({text}): measured under that load"


def choose_socket(args) -> tuple[int | None, list[int]]:
    found = sockets()
    choice = args.socket or os.environ.get("PERF_SOCKET") or "auto"            # the option, then the environment
    if choice == "none" or len(found) < 1:
        return None, sorted(os.sched_getaffinity(0))
    if choice == "auto":
        busy = busy_cpus(1.0)
        choice = min(found, key=lambda s: sum(busy.get(c, 0.0) for c in found[s]))
    choice = int(choice)
    if choice not in found:
        raise SystemExit(f"socket {choice} not found: {sorted(found)}")
    return choice, found[choice]


def wait_for_calm(socket: int | None, cpus: list[int], device: str, busy: float = SOCKET_BUSY) -> str | None:
    """Wait (at most `WAIT_S`) until the socket (at most ``busy`` busy CPUs), then the GPU for a measure on it, are
    calm: the notes, or None."""
    def calm():
        load = socket_load(cpus, 1.0)
        return load["busy_cpus"] <= busy, f"{load['busy_cpus']} busy CPUs on socket {socket}"

    notes = [wait_until(calm, f"socket {socket}") if socket is not None else None,
             wait_until(gpu_calm, "the GPU") if device == "gpu" else None]
    return "; ".join(note for note in notes if note) or None


def run_campaign(args) -> Path:
    import cases as cases_module                 # its metadata only: jax on the CPU in this process, no GPU

    measures = plan(cases_module, args)
    lock = None if args.no_lock else hold_lock(args.lock_wait)
    socket, cpus = choose_socket(args)
    os.sched_setaffinity(0, cpus)                                   # the children inherit it, as taskset -c
    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = bool(git("status", "--porcelain", "--untracked-files=no")
                 or git("status", "--porcelain", "--", "dyna_jax", "bench", "meshes", ":!bench/results"))
    base = git("merge-base", "HEAD", "main")[:7] or None                    # the commit of main it starts from
    library = git("rev-parse", "HEAD:dyna_jax") or None                       # the tree of the library measured
    out = Path(args.out) if args.out else campaign_path(commit, dirty, args.quick)
    out.parent.mkdir(parents=True, exist_ok=True)
    from importlib import metadata
    versions = {}
    for name in VERSIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    probe, _ = spawn({"probe": "cpu"}, "cpu", 300)
    if probe is None or Path(probe["dyna_jax"]) != ROOT:
        raise SystemExit(f"the measures would import dyna_jax from {probe and probe['dyna_jax']}, not {ROOT}")
    versions["dyna_jax"] = f"{metadata.version('dyna_jax')} ({probe['dyna_jax']})"
    campaign = {"schema": SCHEMA, "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "commit": commit, "dirty": dirty, "base": base, "library": library,
                "mode": "quick" if args.quick else ("partial" if args.cases or args.sizes or args.variants else "full"),
                "machine": machine(), "versions": versions,
                "environment": {"OPENBLAS_NUM_THREADS": "1", "JAX_ENABLE_COMPILATION_CACHE": "false",
                                "XLA_FLAGS": child_environment("gpu")["XLA_FLAGS"],
                                "DYNA_JAX_SOLVER": os.environ.get("DYNA_JAX_SOLVER"),
                                "socket": socket, "cpus": ",".join(map(str, cpus)), "repeats": args.repeats,
                                "repeat_s": args.repeat_s,
                                "budget_s": args.budget},
                "load_notes": [], "gpu_load": [], "runs": []}
    if args.check_seconds is not None:
        campaign["check_s"] = args.check_seconds
    if socket is not None and not args.no_wait:
        note = wait_for_calm(socket, cpus, "cpu")
        if note:
            campaign["load_notes"].append(note)
    gpu_ok = gpu_reason = None
    probes = {}                     # the probe of the explicit path per case, size, device and variant but its loop
    stopped = {}                    # the size at which a case that `stops` gave up, per case, variant and device
    began = time.monotonic()
    print(f"campaign {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {len(measures)} measures, "
          f"socket {socket}", flush=True)
    for index, (name, variant, n, device, reason) in enumerate(measures):
        shared = (name, json.dumps({k: v for k, v in variant.items() if k != "loop"}, sort_keys=True), n, device)
        spec = {"case": name, "variant": variant, "n": n, "device": device, "repeats": args.repeats,
                "repeat_s": args.repeat_s, "budget": args.budget, "hint": probes.get(shared)}
        load = socket_load(cpus) if socket is not None else {"loadavg": [float(v) for v in
                                                                        Path("/proc/loadavg").read_text().split()[:3]]}
        if device == "gpu" and gpu_ok is None:
            probe, tail = spawn({"probe": "gpu"}, "gpu", 300)
            gpu_ok = bool(probe and probe["devices"])
            gpu_reason = None if gpu_ok else f"no GPU: {probe['error'] if probe else tail}"
            if gpu_ok and not args.no_wait:
                note = wait_until(gpu_calm, "the GPU")
                if note:
                    campaign["load_notes"].append(note)
        if device == "gpu" and not gpu_ok:
            reason = reason or gpu_reason
        series = (name, json.dumps(variant, sort_keys=True), device)
        if reason is None and series in stopped and n > stopped[series][0]:
            reason = f"not measured: n = {stopped[series][0]} ended by {stopped[series][1]}"
        if reason is None and args.calm:
            note = wait_for_calm(socket, cpus, device, CALM_BUSY)
            if note:
                campaign["load_notes"].append(f"before {name} {n} {device}: {note}")
            load = socket_load(cpus) if socket is not None else load
        if reason is not None:
            line = blank(spec, "skipped", reason)
        else:
            if device == "gpu":
                campaign["gpu_load"].append({"before": f"{name} {json.dumps(variant)} {n} {device}",
                                             **(gpu_query() or {})})
            start = time.monotonic()
            try:
                line, tail = spawn(spec, device, args.budget)
                if line is None:
                    line = blank(spec, "failed", tail)
            except subprocess.TimeoutExpired:
                line = blank(spec, "timeout", f"over the budget of {args.budget:g} s (killed)")
            line["wall_s"] = round(time.monotonic() - start, 2)
            probe = (line.get("extra") or {}).get("probe")
            if line["status"] == "ok" and probe and "loop" in variant:
                probes.setdefault(shared, {"tau": probe["tau"], "k": probe["k"]})
        if cases_module.CASES[name].stops and line["status"] in ("failed", "timeout"):
            stopped.setdefault(series, (n, line["reason"]))
        line["load"] = load
        campaign["runs"].append(line)
        out.write_text(json.dumps(campaign, indent=1) + "\n")
        warm = sorted(line.get("warm_s") or [])
        median = f"{warm[len(warm) // 2]:.4g} s" if warm else "-"
        first = f"{line['first_s']:.3g} s" if line.get("first_s") is not None else "-"
        print(f"[{index + 1}/{len(measures)} {time.monotonic() - began:6.0f} s] {name} {json.dumps(variant)} "
              f"{n} {device}: {line['status']} warm {median} first {first}"
              f"{'  (' + line['reason'] + ')' if line.get('reason') else ''}", flush=True)
    campaign["duration_s"] = round(time.monotonic() - began, 1)
    out.write_text(json.dumps(campaign, indent=1) + "\n")
    if args.compare:
        confirm(campaign, out, args)
    print(f"campaign written: {out} ({campaign['duration_s'] / 60:.1f} min)", flush=True)
    if lock is not None:
        lock.close()
    return out


def confirm(campaign: dict, out: Path, args) -> None:
    """Measure again, once, each measure that the comparison flags slower (`compare.slower_measures`), still under the
    lock: its warm calls join those of the first subprocess (``"confirmed"``), so that a slower flag holds on two."""
    import compare
    keys = compare.slower_measures(([] if args.compare == "auto" else [args.compare]) + [str(out)])
    if not keys:
        return
    print(f"{len(keys)} measures slower than the baseline: measured again to confirm", flush=True)
    for run in campaign["runs"]:
        if compare.key(run) not in keys:
            continue
        spec = {"case": run["case"], "variant": run["variant"], "n": run["n"], "device": run["device"],
                "repeats": args.repeats, "repeat_s": args.repeat_s, "budget": args.budget,
                "hint": (lambda p: p and {"tau": p["tau"], "k": p["k"]})((run.get("extra") or {}).get("probe"))
                if "loop" in run["variant"] else None}
        try:
            again, _ = spawn(spec, run["device"], args.budget)
        except subprocess.TimeoutExpired:
            again = None
        if again is not None and again["status"] == "ok":
            run["confirmed"] = {"warm_s": again["warm_s"], "first_s": again["first_s"]}
            run["warm_s"] = run["warm_s"] + again["warm_s"]
        best = f"{min(run['warm_s']):.4g} s" if run["warm_s"] else "-"
        print(f"  {run['case']} {json.dumps(run['variant'])} {run['n']} {run['device']}: best {best} over "
              f"{len(run['warm_s'])} warm calls", flush=True)
    out.write_text(json.dumps(campaign, indent=1) + "\n")


def list_cases(args) -> None:
    import cases as cases_module
    for name, case in cases_module.CASES.items():
        print(f"{name}: {case.what}")
        print(f"    size {case.size}; devices {', '.join(case.devices)}")
        for variant in case.variants:
            print(f"    variant {json.dumps(variant)}")
        for device in case.devices:
            print(f"    {device}: full {case.sizes.get(device)}, quick {case.quick.get(device)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--list", action="store_true", help="the cases, their variants and sizes")
    parser.add_argument("--quick", action="store_true", help="every case at its quick sizes (the two smallest)")
    parser.add_argument("--full", action="store_true", help="every case at all its sizes (the default)")
    parser.add_argument("--devices", default="cpu,gpu")
    parser.add_argument("--cases", help="comma-separated case names (default: all)")
    parser.add_argument("--variants", action="append", help="a JSON object: the variants that contain it (repeatable)")
    parser.add_argument("--sizes", help="comma-separated sizes, for every chosen case (default: the case's)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--repeat-s", type=float, default=60.0, help="no more repeat once the warm calls of a "
                        "measure took so many seconds (default 60; at least one warm call)")
    parser.add_argument("--budget", type=float, default=600.0, help="seconds per measure (default 600)")
    parser.add_argument("--out", help="the campaign file (default bench/results/suite/<date>_<commit>.json)")
    parser.add_argument("--socket", help="auto (the least busy, the default), 0, 1 or none; without it PERF_SOCKET")
    parser.add_argument("--no-lock", action="store_true", help="no bench lock (the tests of the suite only)")
    parser.add_argument("--no-wait", action="store_true", help="no wait for a calm socket or GPU at the start (the "
                        "load is still noted; --calm still waits before each measure)")
    parser.add_argument("--calm", action="store_true", help="wait for a calm socket (at most CALM_BUSY busy CPUs) "
                        "and GPU (10 min at most, noted) before every measure, not at the start only")
    parser.add_argument("--lock-wait", type=float, help="give up after waiting so many seconds for the lock (exit 3)")
    parser.add_argument("--compare", help="after the campaign, compare it (bench/compare.py): 'auto' (the latest "
                        "campaign of main per device) or a campaign file; the exit status is compare's")
    parser.add_argument("--check-seconds", type=float, help="the duration of tools/check.sh, kept and reported")
    args = parser.parse_args(argv)
    if args.child:
        child(json.loads(args.child))
        return 0
    os.environ["JAX_PLATFORMS"] = "cpu"                     # this process reads the cases only, never the GPU
    if args.list:
        list_cases(args)
        return 0
    out = run_campaign(args)
    if args.compare:
        import compare
        return compare.main(([] if args.compare == "auto" else [args.compare]) + [str(out), "--objectives"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
