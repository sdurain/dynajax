"""The parts of the time of a batch of central differences under ``jax.vmap`` (task P6 of the plan
``docs/plans/2026-11-28-performance.md``, decision ``docs/decisions/2026-11-30-batch-transient.md``): the masked steps,
the saves at other turns, the selects of the loop, the stable step, against the ``vmap`` of the loop by hand
(`cases.HandLeapfrog`), on the beam of n = 4 of the case ``explicit_batch`` (1200 free dofs), its B moduli
``linspace(0.8, 1.2, B)`` times 210 GPa, the steps of the stiffest case (E = 1.2 times 210 GPa: ``STEPS`` per call).

    python bench/batch_ablations.py time --device gpu --sizes 1,16,64,256,1024
    python bench/batch_ablations.py time --device cpu --sizes 16,256 --variants M0,M1,M2,M3,M4
    python bench/batch_ablations.py counts --device gpu --sizes 16          # the selects and fusions of the loop
    python bench/batch_ablations.py time --tree <a checkout of main> ...    # the dyna_jax of main (no M3: no floor)
    python bench/batch_ablations.py table bench/results/batch_ablations/<file>.jsonl     # the table of the parts

As ``bench/explicit_ablations.py`` (task P4), whose helpers it takes: the bench lock of the suite (``flock`` on
``~/.cache/dyna_jax/perf.lock``, or ``--no-lock`` under ``flock -w``), one socket (the least busy, or ``--socket``),
each variant in its own subprocess (cold), its first call (compilation included) and the best of ``--repeats`` warm
calls, until ``jax.block_until_ready``; its result the mean tip deflection of the last instant over the batch; the
GPU load (``nvidia-smi``) noted before each measure. A variant monkeypatches in its child only, never the library.

The variants (the table of the task, section 5.1):

* ``M0`` the loop by hand under ``jax.vmap`` over E, at the stable step of the stiffest case (the case
  ``explicit_batch``, variant ``hand``): the speed oracle;
* ``M1`` dyna_jax under ``jax.vmap`` over E, the default settings: each case its steps (``steps`` of each case
  returned: the share of the masked steps, 1 - sum n_i / (B max n_i), and the turns where a case saves);
* ``M2`` dyna_jax under ``jax.vmap`` over the amplitude ``tip.z`` in [0.8, 1.2] times the force, E = 1.2 times 210
  GPa shared: the steps of M0 for every case and no masked step, the predicate of the loop per case all the same (the
  status of each case);
* ``M3`` M1 with ``substeps=k``, k the steps per interval of the stiffest case (the floor of task P6): every case k
  steps, the saves at the same turn;
* ``M4`` ``jax.jit(jax.vmap(...))`` of the stable step alone (`_explicit._stable_step`, the element stiffness
  included) over E;
* ``M5`` M2 on 10 times the instants (the same steps): the cost of a turn of the saves, (M5 - M2) / (9 N_SAVE);
* ``M6g`` M2 with the guards of the masked steps neutralized (`integrators._schemes._guarded` keeps the new state, in
  the scheme and in `_Balanced`), ``M6e`` M2 with equinox's selects of the loop under ``vmap`` neutralized
  (``select_if_vmap`` keeps its new value: right only when no case stops before the others, as in M2), ``M6ge`` both;
  ``M3g``, ``M3e``, ``M3ge`` the same on M3 (every case the same steps: the measure of the target);
* ``M1s``, ``M3s`` M1 and M3 with the interpolation of the saves (`integrators._schemes._StepEnds`) as (1 - s) a + s
  b: without its b - a, which XLA hoists out of the loop of the saves into every step;
* ``M4b`` M4 with the largest eigenvalue of the cells by the tridiagonal form and Sturm's bisection on every device
  (`_explicit._largest` takes it on the CPU only: ``eigvalsh`` elsewhere), ``M4k`` M4 without the element stiffness
  (given, as the analysis gives it: Irons' bound alone; since task P12 the unit K_e of the isotropic law, one for
  the batch, and E of each case: ``model.structure._Scaled``);
* ``A2v`` the floor of Diffrax's loop of task P4 (``bench/explicit_ablations.py``, A2: a solver that makes y <- y + h,
  dyna_jax's controller and saves) under ``jax.vmap`` over B stable steps (equal, but one per case: the predicate per
  case);
* ``M7`` M1 (``M7f``: M3) compiled apart: XLA's memory analysis, and the peak of the device after a call;
* ``D1``, ``D3``: ``doe.run`` of 1024 points of the design in explicit of ``tests/test_transient_batches.py`` (the
  cantilever with friction, its Latin hypercube in E, beta, mu, F; one batch of ``--doe-batch``), by default and with
  the floor k of its stiffest corner (E 230 GPa, beta 2e-7 s): the time per point and step (``doe.run``'s
  ``info["seconds"]``, without its compilation).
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
MARK = "@@batch@@"
#: The variants that time the stable step alone (one call, not a loop of steps): ``table`` prints them in ms.
STABLE_STEP = ("M4", "M4b", "M4k")
VARIANTS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6g", "M6e", "M6ge", "M3g", "M3e", "M3ge", "M1s", "M3s", "M4b", "M4k",
            "A2v")
#: The modulus of the stiffest case of the batch, over that of steel (the probe of the steps).
STIFFEST = 1.2


def _moduli(B):
    import jax.numpy as jnp

    import cases
    return jnp.linspace(0.8, STIFFEST, B) * cases.STEEL["E"] if B > 1 else jnp.asarray([STIFFEST * cases.STEEL["E"]])


def _neutral_guards():
    """M6g: the guards of the masked steps keep the new state (the scheme and `_Balanced`)."""
    from dyna_jax.analysis import _transient_system
    from dyna_jax.integrators import _schemes

    def kept(live, new, old):
        return new
    _schemes._guarded = kept
    _transient_system._guarded = kept


def _ends_without_difference():
    """M1s, M3s: the interpolation of the saves `_StepEnds` as (1 - s) a + s b, whose terms depend on the instant of
    the save: no b - a that XLA hoists out of the loop of the saves into every step."""
    import jax
    import jax.numpy as jnp
    from diffrax._misc import linear_rescale

    from dyna_jax.integrators import _schemes

    def evaluate(self, t0, t1=None, left=True):
        if t1 is not None:
            return jax.tree.map(lambda a, b: a - b, self.evaluate(t1), self.evaluate(t0))
        s = linear_rescale(self.t0, t0, self.t1)
        def between(a, b):
            return jnp.where(t0 == self.t1, b, jnp.where(t0 == self.t0, a, (1.0 - s) * a + s * b))
        return jax.tree.map(between, self.y0, self.y1)
    _schemes._StepEnds.evaluate = evaluate


def _neutral_selects():
    """M6e: equinox's selects of a while loop under ``vmap`` keep the new value (`select_if_vmap`)."""
    from equinox.internal._loop import common

    def select(pred, x, y, makes_false_steps):
        return __import__("jax").lax.select(pred, x, y) if makes_false_steps else x
    common._select_if_vmap = select


def _cantilever():
    """The cantilever of the designs of ``tests/test_transient_batches.py`` (its docstring): steel in plane stress,
    10 x 2 quad4, damped, the bottom of its last 30 % on a rigid ground with friction, its tip pushed."""
    import numpy as np

    import dyna_jax as dj
    from box import rectangle
    mesh = rectangle(10, 2, 100.0, 10.0)
    sole = np.intersect1d(mesh.node_sets["y0"], np.flatnonzero(mesh.nodes[:, 0] >= 70.0))
    tip = np.intersect1d(mesh.node_sets["x1"], mesh.node_sets["y1"])
    setup = dj.model.Setup(mesh.with_sets(node_sets={"SOLE": sole, "TIP": tip}))
    setup.material("steel", E=210e3, nu=0.3, rho=7.85e-9)
    setup.elements("beam", formulation="plane_stress", thickness=10.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.damping(stiffness=1e-7)
    setup.force("push", nodes="x1", x=0.0, y=0.0, total=True)
    setup.rigid("ground", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="SOLE", master="ground", friction=0.3)
    return setup.build()


#: The space and the path of the design of ``tests/test_transient_batches.py`` in explicit.
SPACE = {"E": (190e3, 230e3), "beta": (5e-8, 2e-7), "mu": (0.1, 0.4), "F": (1000.0, 3000.0)}
DURATION, N_T = 5e-4, 21


def _design(spec, line):
    """D1 and D3: ``doe.run`` of 1024 points, twice (the second timed: ``info["seconds"]``)."""
    import jax.numpy as jnp
    import numpy as np

    import dyna_jax as dj
    structure = _cantilever()
    t = jnp.linspace(0.0, DURATION, N_T)
    w = 2.0 * np.pi / DURATION
    observe = {"tip": dj.doe.Select("displacement", nodes="TIP", components="xy", structure=structure)}
    corner = {"steel.E": SPACE["E"][1], "damping.stiffness": SPACE["beta"][1], "touch.friction": SPACE["mu"][0]}
    default = dj.analysis.transient_settings(scheme="central-difference", throw=False)
    k = int(dj.analysis.transient_analysis(structure, corner, {"time": t[:2]}, settings=default).steps[1])
    floor = 1 if spec["variant"] == "D1" else k
    settings = dj.analysis.transient_settings(scheme="central-difference", throw=False, substeps=floor) \
        if floor > 1 else default

    def model(sample):
        values = {"steel.E": sample["E"], "damping.stiffness": sample["beta"], "touch.friction": sample["mu"]}
        path = {"time": t, "push.x": sample["F"] * jnp.sin(w * t), "push.y": -sample["F"] * (1.0 - jnp.cos(w * t))}
        run = dj.analysis.transient_analysis(structure, values, path, settings=settings, observe=observe)
        return {"tip": run.observed["tip"], "status": run.status, "steps": jnp.sum(run.steps),
                "longest": jnp.max(run.steps)}

    design = dj.doe.lhs(SPACE, spec["points"], key=1)
    outputs = {"tip": "tip", "status": "status", "steps": "steps", "longest": "longest"}
    runs = []
    for _ in range(2):
        results = dj.doe.run(model, design, outputs=outputs, batch_size=spec["batch"])
        runs.append((results.info["seconds"], results.info["compile_seconds"]))
    steps = int(np.asarray(results["steps"]).sum())
    longest = int(np.asarray(results["longest"]).max())
    seconds = min(r[0] for r in runs)
    line.update(k=k, floor=floor, points=spec["points"], batch=spec["batch"], steps=steps,
                compile_s=runs[0][1], seconds=seconds, warm_s=[r[0] for r in runs], best_s=seconds,
                us_per_point_step=1e6 * seconds / steps, successful=int((np.asarray(results["status"]) == 0).sum()),
                us_per_point_longest=1e6 * seconds / (spec["points"] * longest * (N_T - 1)),
                tip=float(np.nanmean(np.asarray(results["tip"])[:, -1, 0, 1])))


def child(spec: dict) -> None:
    """One measure in this fresh process (``{"variant", "device", "B", "repeats", "hint"}``); prints MARK + json."""
    import logging

    import jax
    import jax.numpy as jnp
    import numpy as np

    import cases
    import dyna_jax as dj
    from dyna_jax.analysis import _explicit

    logging.getLogger("dyna_jax").setLevel(logging.WARNING)
    variant, B = spec["variant"], spec["B"]
    line = {**{k: spec[k] for k in ("variant", "device", "B")}, "dyna_jax": str(Path(dj.__file__).parents[1])}
    device = cases.on(spec["device"])
    with jax.default_device(device):
        if variant in ("D1", "D3"):
            _design(spec, line)
            print(MARK + json.dumps(line, default=float), flush=True)
            return
        if variant in ("M6g", "M6ge", "M3g", "M3ge"):
            _neutral_guards()
        if variant in ("M6e", "M6ge", "M3e", "M3ge"):
            _neutral_selects()
        if variant in ("M1s", "M3s"):
            _ends_without_difference()
        model = cases.beam(4)
        structure = model.structure
        observe = cases.observe_tip(model.observed)
        stiff = STIFFEST * cases.STEEL["E"]
        cases.HINT = spec.get("hint")
        path, k, dt = cases.explicit_path(structure, observe, {"steel.E": stiff}, cases.STEPS[spec["device"]],
                                          cases.N_SAVE)
        line.update(free_dofs=model.free_dofs, k=k, steps_per_case=cases.N_SAVE * k, dt=dt, probe=cases.PROBED)
        E = _moduli(B)
        F = jnp.linspace(0.8, 1.2, B) * cases.TIP_FORCE if B > 1 else jnp.asarray([cases.TIP_FORCE])
        floor = dj.analysis.transient_settings(scheme="central-difference", substeps=k) \
            if variant in ("M3", "M3g", "M3e", "M3ge", "M3s", "M7f") else None
        settings = cases.central() if floor is None else floor
        counted = variant in ("M1", "M3", "M3g", "M3e", "M3ge", "M1s", "M3s", "M7", "M7f")
        if variant == "M0":
            batch = jax.jit(jax.vmap(cases.HandLeapfrog(model).runner(dt, k, cases.N_SAVE)))
            run, tip = (lambda: batch(E)), (lambda out: out[:, -1])
        elif variant in ("M4", "M4b"):
            if variant == "M4b":
                def bisected(A):
                    _, d, e, _ = jax.lax.linalg.tridiagonal(A, lower=True)
                    return _explicit._sturm_largest(d, e)
                _explicit._largest = bisected

            def stable(structure, E):
                params = structure._merged({"steel.E": E}, "bench")[0]
                return _explicit._stable_step(structure, params, lumped=True)
            batch = jax.jit(jax.vmap(stable, in_axes=(None, 0)))
            run, tip = (lambda: batch(structure, E)), (lambda out: out)
        elif variant == "M4k":
            from dyna_jax.model import structure as structure_module
            scaled = getattr(structure_module, "_Scaled", None)   # task P12: the unit K_e, one for the batch

            def element(structure, E):
                params = structure._merged({"steel.E": E}, "bench")[0]
                return structure._element_stiffness(params, **({} if scaled is None else {"scaled": True}))
            shapes = jax.eval_shape(element, structure, E[0])        # one entry per block: K_e, or K_e(1) and E
            axes = [scaled(None, 0) if scaled is not None and isinstance(entry, scaled) else 0 for entry in shapes]
            stiffness = jax.jit(jax.vmap(element, in_axes=(None, 0), out_axes=axes))(structure, E)

            def stable(structure, E, stiffness):
                params = structure._merged({"steel.E": E}, "bench")[0]
                return _explicit._stable_step(structure, params, lumped=True, stiffness=stiffness)
            batch = jax.jit(jax.vmap(stable, in_axes=(None, 0, axes)))
            run, tip = (lambda: batch(structure, E, stiffness)), (lambda out: out)
        elif variant == "A2v":
            import explicit_ablations as ea
            shape = (structure.dofmap.n_nodes, structure.dofmap.dofs_per_node)
            floor_of = jax.jit(jax.vmap(ea._floor(model, path), in_axes=(0, None)))
            steps_of = jnp.full((B,), dt)
            run, tip = (lambda: floor_of(steps_of, jnp.zeros(shape))), (lambda out: out[:, -1])
        elif variant in ("M1", "M3", "M3g", "M3e", "M3ge", "M1s", "M3s", "M7", "M7f"):
            def one(structure, E):
                result = dj.analysis.transient_analysis(structure, {"steel.E": E}, path, settings=settings,
                                                        observe=observe)
                return result.observed["tip"][-1], result.steps
            batch = jax.jit(jax.vmap(one, in_axes=(None, 0)))
            run, tip = (lambda: batch(structure, E)), (lambda out: out[0])
        else:                                                   # M2, M5, M6*: the amplitudes, the steps shared
            times = path["time"]
            if variant == "M5":
                times = jnp.linspace(times[0], times[-1], 10 * cases.N_SAVE + 1)

            def one(structure, F):
                result = dj.analysis.transient_analysis(structure, {"steel.E": stiff, "tip.z": F}, {"time": times},
                                                        settings=settings, observe=observe)
                return result.observed["tip"][-1], result.steps
            batch = jax.jit(jax.vmap(one, in_axes=(None, 0)))
            run, tip = (lambda: batch(structure, F)), (lambda out: out[0])
            counted = True
        if variant in ("M7", "M7f"):
            compiled = batch.lower(structure, E).compile()
            memory = compiled.memory_analysis()
            line["memory"] = {name: int(getattr(memory, name)) for name in
                              ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes",
                               "generated_code_size_in_bytes")}
        start = time.perf_counter()
        out = jax.block_until_ready(run())
        line["first_s"] = time.perf_counter() - start
        warm = []
        for _ in range(spec["repeats"]):
            start = time.perf_counter()
            out = jax.block_until_ready(run())
            warm.append(time.perf_counter() - start)
        line["warm_s"], line["best_s"] = warm, min(warm)
        if spec["device"] == "gpu":
            stats = device.memory_stats() or {}
            line["device_peak_bytes"] = stats.get("peak_bytes_in_use")
        line["tip"] = float(jnp.mean(tip(out)))
        steps_of_cases = B * line["steps_per_case"]
        if counted and variant != "M4":
            steps = np.asarray(out[1])                          # [B, n_t]
            n = steps[:, 1:]
            line["sum_steps"] = int(n.sum())
            line["max_steps"] = int(n.sum(axis=1).max())
            line["masked_share"] = 1.0 - n.sum() / (B * n.sum(axis=1).max())
            turns = np.cumsum(n, axis=1)                         # the turn of the loop where each case saves
            line["save_turns"] = int(len(np.unique(turns)))
            steps_of_cases = B * line["max_steps"]
        line["case_steps_per_s"] = steps_of_cases / line["best_s"]
        if "sum_steps" in line:
            line["useful_steps_per_s"] = line["sum_steps"] / line["best_s"]
        line["us_per_step"] = 1e6 * line["best_s"] / line["steps_per_case"]
    print(MARK + json.dumps(line, default=float), flush=True)


# ------------------------------------------------------------------------------------------------ the counts
def _steps_body(comps: dict):
    """The body of the time loop of a compiled module: the while loop whose body runs another (Diffrax's saves)."""
    import explicit_ablations as ea
    for lines in comps.values():
        for line in lines:
            found = ea._WHILE.search(line)
            if found and any(ea._WHILE.search(x) for x in ea._reached(comps, found.group(2))):
                return found.group(2)
    return None


def counts(args) -> None:
    """The top-level fusions, copies and selects of the body of the time loop (and the selects fused into its
    fusions) of the compiled batch: one case, B cases by default (M1), with the floor (M3), M2, with the guards
    neutralized (M6g, M3g), on each device of ``--devices``."""
    import re
    from collections import Counter

    import explicit_ablations as ea
    import jax
    import jax.numpy as jnp

    import cases
    import dyna_jax as dj
    from dyna_jax.analysis import _transient_system
    from dyna_jax.integrators import _schemes

    guards = _schemes._guarded
    results = {}
    for device in args.devices:
        with jax.default_device(jax.devices(device)[0]):
            model = cases.beam(4)
            structure, observe = model.structure, cases.observe_tip(model.observed)
            stiff = STIFFEST * cases.STEEL["E"]
            path = {"time": jnp.linspace(0.0, 1e-3, cases.N_SAVE + 1)}
            for B in args.sizes:
                for variant in ("one", "M1", "M3", "M2", "M6g", "M3g"):
                    if variant.endswith("g"):
                        _neutral_guards()
                    jax.clear_caches()                   # the trace of `_transient` (eqx.filter_jit) made again
                    floor = dj.analysis.transient_settings(scheme="central-difference", substeps=40) \
                        if variant.startswith("M3") else cases.central()
                    amplitude = variant in ("M2", "M6g")

                    def one(structure, x, amplitude=amplitude, floor=floor):
                        values = {"steel.E": stiff, "tip.z": x} if amplitude else {"steel.E": x}
                        return dj.analysis.transient_analysis(structure, values, path, settings=floor,
                                                              observe=observe).observed["tip"]
                    x = jnp.full((B,), cases.TIP_FORCE if amplitude else stiff)
                    fn = jax.jit(one) if variant == "one" else jax.jit(jax.vmap(one, in_axes=(None, 0)))
                    text = fn.lower(structure, x[0] if variant == "one" else x).compile().as_text()
                    comps = ea._computations(text)
                    body = _steps_body(comps)
                    fused = Counter()
                    for line in ([] if body is None else ea._reached(comps, body)):
                        for called in re.findall(r"calls=%?([\w.\-]+)", line):
                            fused.update(ea._op(x) for x in comps.get(called, []))
                    key = f"{device} B={B} {variant}"
                    results[key] = {"loops": ea.hlo_counts(text), "selects_in_fusions": fused["select"]}
                    print(json.dumps({key: results[key]}), flush=True)
                    _schemes._guarded = _transient_system._guarded = guards
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


# ------------------------------------------------------------------------------------------------ the timings
def spawn(spec: dict, timeout: float) -> dict:
    import suite
    env = suite.child_environment(spec["device"])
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
    if args.socket is None:
        busy = suite.busy_cpus(1.0)
        socket = min(found, key=lambda s: sum(busy.get(c, 0.0) for c in found[s]))
    else:
        socket = args.socket
    os.sched_setaffinity(0, found[socket])
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=TREE, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "dyna_jax", "bench"], cwd=TREE,
                                capture_output=True, text=True).stdout.strip())
    out = Path(args.out) if args.out else ROOT / "bench" / "results" / "batch_ablations" / \
        f"{datetime.date.today().isoformat()}_{commit}{'-dirty' if dirty else ''}_{args.device}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"tree {TREE} ({commit}{', dirty' if dirty else ''}), socket {socket}, out {out}", flush=True)
    try:
        for B in args.sizes:
            hint = None
            for variant in args.variants:
                spec = {"variant": variant, "device": args.device, "B": B, "repeats": args.repeats, "hint": hint,
                        "points": args.doe_points, "batch": args.doe_batch}
                load = {"socket": socket, **suite.socket_load(found[socket])}
                if args.device == "gpu":
                    load["gpu"] = suite.gpu_query()
                result = {**spawn(spec, args.timeout), "load": load, "tree": str(TREE), "commit": commit,
                          "dirty": dirty, "date": datetime.datetime.now().isoformat(timespec="seconds")}
                if hint is None and result.get("probe") and not result["probe"].get("hint"):
                    hint = {"tau": result["probe"]["tau"], "k": result["probe"]["k"]}
                with out.open("a") as handle:
                    handle.write(json.dumps(result, default=float) + "\n")
                shown = {k: result.get(k) for k in ("masked_share", "save_turns", "sum_steps", "max_steps",
                                                    "us_per_point_step", "device_peak_bytes") if k in result}
                nan = float("nan")
                print(f"{variant:5s} B={B:<5d} {result.get('status')} first {result.get('first_s', nan):.2f} s best "
                      f"{result.get('best_s', nan):.4f} s {result.get('us_per_step', nan):.2f} us/step "
                      f"{result.get('case_steps_per_s', nan):.3g} case-steps/s {shown} tip "
                      f"{result.get('tip')} busy {load.get('busy_cpus')} gpu {load.get('gpu')} "
                      f"{result.get('error', '')}", flush=True)
    finally:
        if lock is not None:
            lock.close()


def table(args) -> None:
    """The table of the parts from measures (``.jsonl``): per B, microseconds per step of each variant, the ratio of
    M1, M3 (and M3s) to M0, the masked share and the save turns of M1, the throughput, the cost of a turn of the
    saves (M5 - M2) / (9 N_SAVE), and what the save turns of M1 above those of M3 would cost at that price."""
    import cases

    runs = {}
    for path in args.files:
        for line in Path(path).read_text().splitlines():
            run = json.loads(line)
            if run.get("status") == "ok":
                runs[(run["B"], run["variant"])] = run          # the last measure of a variant wins
    sizes = sorted({B for B, _ in runs})
    shown = [v for v in (*VARIANTS, "M7", "M7f") if any((B, v) in runs for B in sizes)]
    print("| variant | " + " | ".join(f"B = {B}" for B in sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for variant in shown:
        cells = []
        for B in sizes:
            run = runs.get((B, variant))
            cells.append("" if run is None else (f"{1e3 * run['best_s']:.3g} ms" if variant in STABLE_STEP else
                                                 f"{run['us_per_step']:.4g}"))
        print(f"| {variant} | " + " | ".join(cells) + " |")
    for B in sizes:
        base, m1, m2, m3, m5 = (runs.get((B, v)) for v in ("M0", "M1", "M2", "M3", "M5"))
        if base is None:
            continue
        line = [f"B = {B}:"]
        for name, run in (("M1", m1), ("M2", m2), ("M3", m3), ("M3s", runs.get((B, "M3s")))):
            if run is not None:
                line.append(f"{name}/M0 {run['best_s'] / base['best_s']:.2f}")
        if m1 is not None:
            line.append(f"masked {100 * m1['masked_share']:.1f} %, save turns {m1['save_turns']}, "
                        f"M1 {m1['case_steps_per_s']:.3g} case-steps/s ({m1['useful_steps_per_s']:.3g} useful)")
        if m3 is not None:
            line.append(f"M3 {m3['case_steps_per_s']:.3g} case-steps/s")
        if m5 is not None and m2 is not None:
            turn = (m5["best_s"] - m2["best_s"]) / (9 * cases.N_SAVE)
            line.append(f"a turn of the saves {1e6 * turn:.1f} us")
            if m1 is not None:
                extra = m1["save_turns"] - cases.N_SAVE
                line.append(f"M1's {extra} turns more {100 * extra * turn / m1['best_s']:.1f} % of M1")
        for name in ("M7", "M7f"):
            run = runs.get((B, name))
            if run is not None and "memory" in run:
                line.append(f"{name} temporaries {run['memory']['temp_size_in_bytes'] / 2**20:.0f} MiB, peak "
                            f"{(run.get('device_peak_bytes') or 0) / 2**20:.0f} MiB")
        print(" ".join(line))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("counts", help="the fusions and selects of the loop under vmap (no timing)")
    c.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[16])
    c.add_argument("--devices", type=lambda s: s.split(","), default=["cpu"])
    c.add_argument("--out")
    t = sub.add_parser("time", help="the timings of the variants, under the bench lock")
    t.add_argument("--device", choices=("cpu", "gpu"), required=True)
    t.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[1, 16, 64, 256, 1024])
    t.add_argument("--variants", type=lambda s: s.split(","), default=list(VARIANTS))
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--socket", type=int)
    t.add_argument("--timeout", type=float, default=1800.0)
    t.add_argument("--doe-points", type=int, default=1024)
    t.add_argument("--doe-batch", type=int, default=1024)
    t.add_argument("--out")
    t.add_argument("--no-lock", action="store_true", help="the caller holds the bench lock (flock -w)")
    a = sub.add_parser("table", help="the table of the parts from measures (.jsonl)")
    a.add_argument("files", nargs="+")
    h = sub.add_parser("child")
    h.add_argument("spec")
    args = parser.parse_args(argv)
    if args.command == "counts":
        counts(args)
    elif args.command == "table":
        table(args)
    elif args.command == "time":
        timings(args)
    else:
        child(json.loads(args.spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
