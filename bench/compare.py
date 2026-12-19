"""Compare two campaigns of the performance suite (`bench/suite.py`, schema ``dyna_jax-bench/1``).

    python bench/compare.py A.json B.json                  # B (after) against A (before)
    python bench/compare.py B.json                         # against the latest campaign of main, per device
    python bench/compare.py A.json B.json --threshold 1.25 --markdown table.md --objectives

The measures are joined by (``case``, ``variant``, ``n``, ``device``); the table gives, for each, the best of
``warm_s`` of A and of B (the fastest warm call: a shared machine only adds time), their ratio B / A, the medians,
``first_s`` of both, the iterations and the peak of host memory, and a flag:

* **slower**: the ratio of the best calls is above ``--threshold`` (1.25) and B is slower by more than 0.05 s (below,
  the noise of a shared machine); `bench/suite.py` measures such a measure again before it says so (its warm calls
  join the first ones), so that a slower flag holds on two subprocesses. The best and not the median of T11.3: on two
  campaigns of the same library under a load of 30 (the quick one against the baseline), the medians flagged one of
  47 measures slower (1.26 times, 0.14 s), the best calls none (at most 1.22);
* **faster**: the ratio is below 1 / threshold (0.8) and B faster by more than 0.05 s;
* **result changed**: the values of control (``check``) differ by more than ``rtol`` relative (or one is not
  finite), rtol the larger of
  the ``check_rtol`` of the two measures (1e-8 when not given): 1e-8 for the direct paths, 1e-6 for those whose value
  depends on a tolerance (the conjugate gradient of Jacobi, the Newton of the penalty contact, the Krylov solves of
  the hollow cubes), as the case sets it (`bench/cases.py`);
* **status changed**: ok in A and failed, over its budget, or refused by the library (a ValueError, noted
  ``"skipped"`` as T11.3 asks) in B: a regression too; the other changes of status (a GPU missing) are said without
  counting;
* **path changed**: the INFO messages of the first call (``settings``: the solver, the device) differ, their
  durations aside (``... factorization 0.0027 s``).

The measures of one side only are listed after the table. The exit status is 1 when a measure is slower, its result
changed or its status regressed, 0 otherwise (for a review: a slower case that is not the one of the task blocks its
delivery, plan of 28/11).

**The baseline** (B alone): for each device of B, the most recent campaign of the folder of B (by its ``date``) that
measured the library of a commit of ``main`` (`of_main`: its commit is on main, the one a task measured at its start or
the one committed by the previous task; or its library is that of the commit of main it started from, a branch that
changed nothing in ``dyna_jax/``, or a campaign measured before its branch was rebased), that commit an ancestor of
B's, not dirty, a ``quick`` or ``full`` campaign (a partial one, of a few cases or sizes, only by name), with
measures ``ok`` on that device: for a full B the latest full one if any; none: nothing to compare, exit 0.

``--objectives`` prints the ratios of the targets of the plan of 28/11 (`docs/plans/2026-11-28-performance.md`) read
in B: the explicit loop of dyna_jax against the loop by hand (``explicit_hand``), the internal force alone by the cell
matrices on the GPU against the audit (``internal_force``, task P5), the batches (``explicit_batch``),
the SuperLU factorization of the hollow cube h = 0.04 (``superlu_factor``), the static of TensorMesh's cube on the
CPU, the Krylov solves on the CPU against SciPy, and the duration of ``tools/check.sh`` when given
(``suite.py --check-seconds``), the first call of a second process with JAX's persistent compilation cache
(``compile_cache``: its first call without the cache over the best first call on the warm folder, >= 3), and the
gradient of TensorMesh's SIMP cantilever on the CPU (``topology_gradient`` n = 60, ``"auto"``: at most 40 ms, task
P11). Each line says the measured value, the target and whether it is met.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

SCHEMA = "dyna_jax-bench/1"
#: The fields every run must have (the format of `bench/suite.py`).
RUN_FIELDS = ("case", "variant", "n", "device", "first_s", "warm_s", "check", "status", "settings")
CAMPAIGN_FIELDS = ("schema", "date", "commit", "dirty", "runs")
NOISE_S = 0.05
#: The start of the reason of a variant that the library refuses (a ValueError: `bench/suite.py`).
REFUSED = "refused by the library"
#: Beyond so many measures of one side only, their number and their cases (a quick campaign against a full one).
MISSING_LISTED = 20
DEFAULT_RTOL = 1e-8
#: The numbers of the audit of 28/11 (main 16d8c2a, the skill of performance, its section 3) that the targets use.
AUDIT = {"superlu tet4 h=0.04 s": 102.0, "static cpu tet4 h=0.04 s": 53.0, "warp ms/step 418176": 1.31,
         "dyna_jax gpu ms/step 55488": 0.92, "warp elements ms/step 418176": 1.30,
         "scatter gpu ms/step": {16: 0.597, 24: 2.03, 32: 4.88}}             # the force of dyna_jax, its leapfrog


class FormatError(ValueError):
    """A campaign file that is not of the schema ``dyna_jax-bench/1``."""


def load(path) -> dict:
    """A campaign, checked: its schema, the fields of the campaign and of each run (the message names the field)."""
    path = Path(path)
    try:
        campaign = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise FormatError(f"{path}: not JSON ({err})") from None
    if campaign.get("schema") != SCHEMA:
        raise FormatError(f"{path}: schema {campaign.get('schema')!r}, expected {SCHEMA!r}")
    for name in CAMPAIGN_FIELDS:
        if name not in campaign:
            raise FormatError(f"{path}: the field {name!r} is missing")
    for index, run in enumerate(campaign["runs"]):
        for name in RUN_FIELDS:
            if name not in run:
                raise FormatError(f'{path}: runs[{index}]["{name}"] is missing')
        if not isinstance(run["warm_s"], list):
            raise FormatError(f'{path}: runs[{index}]["warm_s"] is not a list')
    return campaign


def size(n):
    value = float(n)
    return int(value) if value.is_integer() and value >= 1 else value


def key(run) -> tuple:
    return run["case"], json.dumps(run["variant"], sort_keys=True), size(run["n"]), run["device"]


def median(run):
    return statistics.median(run["warm_s"]) if run["warm_s"] else None


def best(run):
    return min(run["warm_s"]) if run["warm_s"] else None


def _seconds(value) -> str:
    return "-" if value is None else (f"{value:.3g}" if value >= 1e-3 else f"{value:.2e}")


def _bytes(run) -> str:
    peak = (run.get("memory") or {}).get("host_peak_bytes")
    return "-" if peak is None else f"{peak / 2**20:.0f}"


def flags_of(a: dict, b: dict, threshold: float) -> list[str]:
    """The flags of B against A (module docstring)."""
    flags = []
    refused = b["status"] == "skipped" and str(b.get("reason") or "").startswith(REFUSED)
    if a["status"] == "ok" and (b["status"] in ("failed", "timeout") or refused):
        flags.append(f"status changed ({a['status']} -> {b['status']}{', refused' if refused else ''})")
    elif a["status"] != b["status"]:
        flags.append(f"status {a['status']} -> {b['status']}")
    ba, bb = best(a), best(b)
    if a["status"] == b["status"] == "ok" and ba and bb is not None:
        ratio = bb / ba
        if ratio > threshold and bb - ba > NOISE_S:
            flags.append("slower")
        elif ratio < 1.0 / threshold and ba - bb > NOISE_S:
            flags.append("faster")
    ca, cb = a.get("check"), b.get("check")
    if ca is not None and cb is not None:
        rtol = max(a.get("check_rtol") or DEFAULT_RTOL, b.get("check_rtol") or DEFAULT_RTOL)
        if not (math.isfinite(ca) and math.isfinite(cb)):
            if not (ca == cb or (math.isnan(ca) and math.isnan(cb))):
                flags.append(f"result changed ({ca} -> {cb})")
        elif abs(cb - ca) > rtol * max(abs(ca), abs(cb)):
            flags.append(f"result changed ({abs(cb - ca) / max(abs(ca), abs(cb)):.1e} > {rtol:g})")
    if a["status"] == b["status"] == "ok" and _path(a) != _path(b):
        flags.append("path changed")
    return flags


_DURATION = re.compile(r"[-+]?\d+(\.\d*)?([eE][-+]?\d+)? s\b")


def _path(run) -> list[str]:
    """The settings without the durations that some messages hold (``superlu factorization 0.0027 s``)."""
    return [_DURATION.sub("<t> s", text) for text in run.get("settings") or []]


def regressions(flags: list[str]) -> bool:
    return any(f == "slower" or f.startswith("result changed") or f.startswith("status changed") for f in flags)


def compare(A: dict, B: dict, threshold: float = 1.25) -> tuple[str, bool]:
    """The Markdown table of B against A, and whether it has a regression (slower, result or status changed)."""
    runs_a = {key(r): r for r in A["runs"]}
    runs_b = {key(r): r for r in B["runs"]}
    lines = [f"B `{B['commit']}`{' (dirty)' if B['dirty'] else ''} ({B['date']}) against A `{A['commit']}`"
             f"{' (dirty)' if A['dirty'] else ''} ({A['date']}), threshold {threshold:g}", "",
             "| case | variant | size | device | A best s | B best s | B / A | A median s | B median s | A first s "
             "| B first s | iterations A, B | host MB A, B | flags |", "|" + "---|" * 14]
    bad = False
    for k in [k for k in runs_b if k in runs_a]:
        a, b = runs_a[k], runs_b[k]
        flags = flags_of(a, b, threshold)
        bad |= regressions(flags)
        ba, bb = best(a), best(b)
        ratio = f"{bb / ba:.2f}" if ba and bb is not None else "-"
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {_seconds(ba)} | {_seconds(bb)} | {ratio} | "
                     f"{_seconds(median(a))} | {_seconds(median(b))} | "
                     f"{_seconds(a.get('first_s'))} | {_seconds(b.get('first_s'))} | {a.get('iterations')}, "
                     f"{b.get('iterations')} | {_bytes(a)}, {_bytes(b)} | {'; '.join(flags)} |")
    only_a = [k for k in runs_a if k not in runs_b]
    only_b = [k for k in runs_b if k not in runs_a]
    for title, keys in (("Only in A (missing from B)", only_a), ("Only in B (missing from A)", only_b)):
        if len(keys) > MISSING_LISTED:
            cases = sorted({k[0] for k in keys})
            lines += ["", f"{title}: {len(keys)} measures, of {', '.join(cases)} (a campaign of other sizes)"]
        elif keys:
            lines += ["", f"{title}:"] + [f"- {k[0]} {k[1]} {k[2]} {k[3]}" for k in keys]
    counts = {}
    for k in runs_b:
        if k in runs_a:
            for flag in flags_of(runs_a[k], runs_b[k], threshold):
                name = flag.split(" (")[0]
                counts[name] = counts.get(name, 0) + 1
    summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no flag"
    lines += ["", f"Summary: {sum(k in runs_a for k in runs_b)} measures in common, {summary}; "
                  f"{'REGRESSION' if bad else 'no regression'}."]
    return "\n".join(lines), bad


# ------------------------------------------------------------------------------------------------- the baseline
def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def _root(path: Path) -> Path:
    found = _git(path.parent, "rev-parse", "--show-toplevel").stdout.strip()
    return Path(found) if found else path.parent


def is_ancestor(root: Path, older: str, newer: str) -> bool:
    return _git(root, "merge-base", "--is-ancestor", older, newer).returncode == 0


def baselines(path_b, folder=None, main_ref: str = "main", root=None) -> dict[str, Path]:
    """For each device of B, the latest campaign of main before it (module docstring); ``root`` the git checkout
    (default: that of B's file)."""
    path_b = Path(path_b).resolve()
    B = load(path_b)
    folder = Path(folder) if folder else path_b.parent
    root = Path(root) if root else _root(path_b)
    devices = sorted({r["device"] for r in B["runs"]})
    candidates = []
    for path in folder.glob("*.json"):
        if path.resolve() == path_b:
            continue
        try:
            A = load(path)
        except FormatError:
            continue
        effective = of_main(root, A, main_ref)
        if A["dirty"] or effective is None or not is_ancestor(root, effective, B["commit"]):
            continue
        if A.get("mode", "full") not in ("quick", "full"):
            continue                                       # a partial campaign: one case, some sizes
        candidates.append((datetime.datetime.fromisoformat(A["date"]), path, A))
    found = {}
    preferred = ("full",) if B.get("mode") == "full" else ("quick", "full")
    for device in devices:
        ranked = sorted(candidates, key=lambda c: (c[2].get("mode", "full") in preferred, c[0]), reverse=True)
        for _, path, A in ranked:
            if any(r["device"] == device and r["status"] == "ok" for r in A["runs"]):
                found[device] = path
                break
    return found


def of_main(root: Path, A: dict, main_ref: str = "main") -> str | None:
    """The commit of main whose library campaign A measured: its commit when it is on main; else, when its library
    (``"library"``, the tree of ``dyna_jax/`` it measured) is that of the commit of main it started from (``"base"``,
    a branch that changed nothing in the library, or a campaign made before its branch was rebased), that commit;
    None otherwise."""
    if is_ancestor(root, A["commit"], main_ref):
        return A["commit"]
    base, library = A.get("base"), A.get("library")
    if base and library and is_ancestor(root, base, main_ref) \
            and _git(root, "rev-parse", f"{base}:dyna_jax").stdout.strip() == library:
        return base
    return None


def restricted(campaign: dict, device: str) -> dict:
    return dict(campaign, runs=[r for r in campaign["runs"] if r["device"] == device])


# ------------------------------------------------------------------------------------------------- the objectives
def _find(B, case, n=None, device=None, **variant):
    for r in B["runs"]:
        if r["case"] == case and (n is None or size(r["n"]) == size(n)) and (device is None or r["device"] == device) \
                and all(r["variant"].get(k) == v for k, v in variant.items()) and r["status"] == "ok" \
                and r["warm_s"]:
            return r
    return None


def _per_step(run):
    steps = (run.get("extra") or {}).get("steps_per_call")
    return best(run) / steps * 1e3 if steps else None


def objectives(B: dict) -> str:
    """The targets of the plan of 28/11 measured in B (module docstring)."""
    lines = ["Targets of the plan of 28/11 (best of the warm calls):"]

    def line(text, value, target, met):
        state = "not measured" if value is None else ("met" if met else "NOT met")
        lines.append(f"- {text}: {value if value is not None else '-'} (target {target}): {state}")

    for device, target in (("gpu", 1.3), ("cpu", 2.0)):
        sizes = sorted({size(r["n"]) for r in B["runs"] if r["case"] == "explicit_hand" and r["device"] == device})
        for n in sizes:
            dj_run = _find(B, "explicit_hand", n, device, loop="dyna_jax")
            hand = _find(B, "explicit_hand", n, device, loop="hand")
            if dj_run and hand:
                ratio = best(dj_run) / best(hand)
                gap = abs(dj_run["check"] - hand["check"]) / abs(hand["check"])
                line(f"explicit {device} n = {n} ({dj_run['free_dofs']} dofs), dyna_jax / by hand "
                     f"({_per_step(dj_run):.3g} / {_per_step(hand):.3g} ms per step; the tip within {gap:.1e})",
                     f"{ratio:.2f}", f"<= {target}", ratio <= target and gap <= 1e-12)
            else:
                line(f"explicit {device} n = {n}, dyna_jax / by hand", None, f"<= {target}", False)
    big = _find(B, "explicit_hand", 32, "gpu", loop="dyna_jax")
    line("explicit gpu n = 32 (418 176 dofs) against Warp (1.31 ms per step, audit)",
         None if big is None else f"{_per_step(big) / AUDIT['warp ms/step 418176']:.2f}", "<= 1.3",
         big is not None and _per_step(big) / AUDIT["warp ms/step 418176"] <= 1.3)
    mid = _find(B, "explicit_hand", 16, "gpu", loop="dyna_jax")
    line("explicit gpu n = 16 (55 488 dofs), speed-up on the audit (0.92 ms per step)",
         None if mid is None else f"{AUDIT['dyna_jax gpu ms/step 55488'] / _per_step(mid):.2f}", ">= 2.5",
         mid is not None and AUDIT["dyna_jax gpu ms/step 55488"] / _per_step(mid) >= 2.5)
    for n, scatter in AUDIT["scatter gpu ms/step"].items():               # task P5: the force by the cell matrices
        force = _find(B, "internal_force", n, "gpu", path="cells")
        per = None if force is None else _per_step(force)
        line(f"internal force gpu n = {n} by the cell matrices, ms per step (the scatter of the audit {scatter})",
             None if per is None else f"{per:.3g}", f"<= {scatter / 2.5:.3g}", per is not None and per <= scatter / 2.5)
    force = _find(B, "internal_force", 32, "gpu", path="cells")
    per = None if force is None else _per_step(force)                  # None too without its steps per call
    line("internal force gpu n = 32 by the cell matrices against Warp's kernel of the cells (1.30 ms per step, audit)",
         None if per is None else f"{per / AUDIT['warp elements ms/step 418176']:.2f}", "<= 1.3",
         per is not None and per / AUDIT["warp elements ms/step 418176"] <= 1.3)
    for device in ("gpu", "cpu"):
        for B_cases in sorted({size(r["n"]) for r in B["runs"] if r["case"] == "explicit_batch"
                               and r["device"] == device}):
            hand = _find(B, "explicit_batch", B_cases, device, loop="hand")
            for floor, how in ((True, "at equal steps (the floor, substeps=k)"), (None, "each case its steps")):
                dj_run = _find(B, "explicit_batch", B_cases, device, loop="dyna_jax", floor=floor)
                if dj_run and hand:
                    per = dj_run["extra"]["case_steps_per_call"]
                    line(f"vmap {device} of {B_cases} cases {how}, dyna_jax / by hand ({per / best(dj_run):.3g} and "
                         f"{per / best(hand):.3g} case-steps per s)", f"{best(dj_run) / best(hand):.2f}", "<= 1.3",
                         best(dj_run) / best(hand) <= 1.3)
    for floor, how in ((True, "at equal steps (the floor)"), (None, "each case its steps")):
        batch = _find(B, "explicit_batch", 1024, "gpu", loop="dyna_jax", floor=floor)
        rate = None if batch is None else batch["extra"]["case_steps_per_call"] / best(batch)
        line(f"vmap gpu of 1024 cases {how}, dyna_jax throughput (case-steps per s)",
             None if rate is None else f"{rate:.3g}", ">= 2.5e5", rate is not None and rate >= 2.5e5)
    small = _find(B, "explicit_batch", 16, "gpu", loop="dyna_jax", floor=True)          # task P12: one K_e for all
    steps = None if small is None else (small.get("extra") or {}).get("steps_per_case")
    per = None if not steps else 1e6 * best(small) / steps
    line("vmap gpu of 16 cases at equal steps, us per step (a step of the batch; 114 before task P12)",
         None if per is None else f"{per:.3g}", "<= 90", per is not None and per <= 90.0)
    factors = [r for r in B["runs"] if r["case"] == "superlu_factor" and size(r["n"]) == 0.04 and r["status"] == "ok"
               and r["warm_s"]]
    for factor in factors or [None]:
        variant = "" if factor is None else f" {json.dumps(factor['variant'])}"
        line(f"SuperLU factorization of the hollow cube h = 0.04{variant} (s; 102 s in the audit)",
             None if factor is None else f"{best(factor):.3g}", f"<= {AUDIT['superlu tet4 h=0.04 s'] / 10:g}",
             factor is not None and best(factor) <= AUDIT["superlu tet4 h=0.04 s"] / 10)
    static = _find(B, "tm_static", 0.04, "cpu", solver="static_analysis", preconditioner=None)    # not the Jacobi one
    line("static of the hollow cube h = 0.04 on the cpu, end to end (s; 53 s in the audit)",
         None if static is None else f"{best(static):.3g}", f"<= {AUDIT['static cpu tet4 h=0.04 s'] / 10:g}",
         static is not None and best(static) <= AUDIT["static cpu tet4 h=0.04 s"] / 10)
    for h in sorted({size(r["n"]) for r in B["runs"] if r["case"] == "tm_static" and r["device"] == "cpu"},
                    reverse=True):
        jax_cg = _find(B, "tm_static", h, "cpu", solver="jax_cg")
        scipy_cg = _find(B, "tm_static", h, "cpu", solver="scipy_cg")
        if jax_cg and scipy_cg:
            line(f"Krylov cpu h = {h:g} ({jax_cg['free_dofs']} dofs), the CG of JAX / of SciPy",
                 f"{best(jax_cg) / best(scipy_cg):.2f}", "<= 2", best(jax_cg) / best(scipy_cg) <= 2.0)
    for run in sorted((r for r in B["runs"] if r["case"] == "compile_cache" and r["status"] == "ok" and r["warm_s"]),
                      key=lambda r: (r["device"], r["variant"]["of"], size(r["n"]))):
        ratio = run["first_s"] / best(run)
        line(f"first call of a second process with the compilation cache, {run['variant']['of']} {run['device']} "
             f"n = {run['n']} (without / warm: {run['first_s']:.3g} / {best(run):.3g} s)", f"{ratio:.2f}", ">= 3",
             ratio >= 3.0)
    for n in sorted({size(r["n"]) for r in B["runs"] if r["case"] == "matvec" and r["device"] == "cpu"}, reverse=True):
        ours = _find(B, "matvec", n, "cpu", over="dyna_jax", krylov="cg")
        scipy_cg = _find(B, "matvec", n, "cpu", over="scipy", krylov="cg")
        if ours and scipy_cg:
            name = f"h = {n:g}" if n < 1 else f"n = {n:g}"
            line(f"Krylov cpu {name} ({ours['free_dofs']} dofs), JAX's CG on the product of dyna_jax / SciPy's CG, the "
                 "same iterations", f"{best(ours) / best(scipy_cg):.2f}", "<= 2", best(ours) / best(scipy_cg) <= 2.0)
    gradient = _find(B, "topology_gradient", 60, "cpu", preconditioner="auto")      # task P11: its host solves
    line("topology gradient cpu n = 60 (3 720 dofs; 64.9 ms on main f170195, task P8), ms",
         None if gradient is None else f"{1e3 * best(gradient):.1f}", "<= 40",
         gradient is not None and best(gradient) <= 0.040)
    check = B.get("check_s")
    line("tools/check.sh (min)", None if check is None else f"{check / 60:.0f}", "< 45 (--full)",
         check is not None and check < 45 * 60)
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------- the command
def pairs_of(campaigns) -> tuple[dict, list]:
    """B (the last of ``campaigns``) and its pairs ``(device or None, A, B, path of A)``: against the campaign given,
    or against the baseline of main of each device."""
    B = load(campaigns[-1])
    if len(campaigns) == 2:
        return B, [(None, load(campaigns[0]), B, campaigns[0])]
    found = baselines(campaigns[-1])
    return B, [(device, restricted(load(path), device), restricted(B, device), path)
               for device, path in sorted(found.items())]


def slower_measures(campaigns, threshold: float = 1.25) -> list[tuple]:
    """The keys of the measures of B flagged slower (`bench/suite.py` measures them again to confirm)."""
    _, pairs = pairs_of(campaigns)
    found = []
    for _, A, B, _ in pairs:
        runs_a = {key(r): r for r in A["runs"]}
        found += [key(r) for r in B["runs"] if key(r) in runs_a and "slower" in flags_of(runs_a[key(r)], r, threshold)]
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("campaigns", nargs="+", help="A.json B.json, or B.json alone (the baseline of main)")
    parser.add_argument("--threshold", type=float, default=1.25)
    parser.add_argument("--markdown", help="also write the tables to this file")
    parser.add_argument("--objectives", action="store_true", help="the targets of the plan of 28/11, read in B")
    args = parser.parse_args(argv)
    if len(args.campaigns) > 2:
        parser.error("one or two campaigns")
    try:
        B, pairs = pairs_of(args.campaigns)
    except FormatError as err:
        print(f"compare.py: {err}", file=sys.stderr)
        return 2
    texts, bad = [], False
    if not pairs:
        texts.append(f"No campaign of main before {args.campaigns[-1]} in its folder: nothing to compare.")
    for device, A, B_part, path in pairs:
        table, regression = compare(A, B_part, args.threshold)
        texts.append((f"## {device}: against {path}\n\n" if device else f"## against {path}\n\n") + table)
        bad |= regression
    if args.objectives:
        texts.append(objectives(B))
    text = "\n\n".join(texts)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
