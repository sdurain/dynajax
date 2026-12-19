"""The state of ``tools/check.sh``: its receipts, its snapshots and the tests of a diff (standard library only).

    python tools/checks.py status [--full] [--gpu]     # does HEAD have a green receipt? (tools/check.sh --status)
    python tools/checks.py changed [--worktree]         # the test files of the diff with main (check.sh --changed)
    python tools/checks.py begin|end|prune ...          # called by tools/check.sh

**A receipt** is what a check of a snapshot leaves (decision ``docs/decisions/2026-12-03-check-receipts.md``):
``<git-common-dir>/dyna_jax-checks/<tree>.json``, ``<tree>`` the tree of the commit tested (``git rev-parse
HEAD^{tree}``), so the same tree has the same receipts in every worktree and after a rebase that changes nothing in
it. The file holds one entry per run of that tree (``runs``, oldest first): its commit, branch and checkout, its flags
(``full``, ``gpu``, ``jobs``, ``compile_cache``), its ``result`` (``running`` with the ``pid`` of check.sh while it
runs, then ``passed``, ``failed`` or ``interrupted``), when it started and ended, its duration, the gates that failed,
the counts of the tests (``passed``, ``failed``, ``errors``, ``skipped``, ``known``: the known failures of the GPU
mode, ``tests/known_failures.toml``, ``fixed``: known failures that passed, ``xfailed`` and ``xpassed``: the others),
the ids of the tests that failed and of the known failures fixed, and the reasons of the skips with their numbers. The
counts come from pytest's JUnit report.
A ``running`` entry whose process is gone reads ``died``. The file is rewritten whole under a lock (``.lock`` of the
folder): two checks of one tree (``--full`` and ``--gpu`` side by side) both keep their entry.

**A snapshot** is a detached worktree of HEAD, ``${TMPDIR:-/tmp}/dyna_jax-check.<pid of check.sh>.<random>/tree``,
that check.sh removes when it ends (also on SIGINT, SIGTERM, SIGHUP and after the watchdog stopped the tests);
``prune`` removes those of a check.sh that died without it (SIGKILL), once no process works in them any more.

**The tests of a diff** (``changed``): the files changed since the merge base with main (``git diff main...HEAD``; with
``--worktree``, the working tree against that base, untracked files too); for each, the test files under ``tests/``
that name it: a test file itself; a module of ``dyna_jax/`` by its dotted name (``dyna_jax.linalg.eigen``) or one of
its public names of three letters or more (``__all__``, else its top-level definitions without a leading
underscore); any other file by its name (``watchdog.py``, ``check.sh``), a Python file also by an import of it
(``import hex8_numpy``, ``from hex8_numpy import``). A heuristic to iterate fast, never a gate:
``tests/conftest.py`` changed selects nothing and says so.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import fcntl
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

SCHEMA = "dyna_jax-check/1"
#: The folder of the receipts, under the common folder of git (that of the main clone, shared by its worktrees).
FOLDER = "dyna_jax-checks"
#: The name of the folder of a snapshot: ``dyna_jax-check.<pid>.<random>`` (``mktemp`` in tools/check.sh).
SNAPSHOT = re.compile(r"dyna_jax-check\.(\d+)\.[A-Za-z0-9]+")
#: The message of pytest's JUnit report for a test marked xfail that passed (``append_pass``).
XPASS = "xfail-marked test passes unexpectedly"
#: The start of the reason of the xfail of a known failure of the GPU mode (``KNOWN`` of ``tests/conftest.py``).
KNOWN = "known failure of the GPU mode"


def git(*args: str, cwd: Path | str = ".") -> str:
    """The output of a git command, stripped; ``RuntimeError`` with its message when it fails."""
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout.strip()


def receipts_folder(cwd: Path | str = ".") -> Path:
    """``<git-common-dir>/dyna_jax-checks`` of the checkout at ``cwd`` (git 2.25 gives a relative path in the main
    clone: resolved from ``cwd``)."""
    return (Path(cwd) / git("rev-parse", "--git-common-dir", cwd=cwd)).resolve() / FOLDER


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def alive(pid: int | None) -> bool:
    """True when the process ``pid`` exists and is not a zombie."""
    if not pid:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state not in "ZX"


@contextlib.contextmanager
def _locked(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def read(folder: Path, tree: str) -> dict:
    """The receipt of ``tree`` (no run when there is none)."""
    try:
        data = json.loads((folder / f"{tree}.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"schema": SCHEMA, "tree": tree, "runs": []}
    for run in data["runs"]:
        if run["result"] == "running" and not alive(run.get("pid")):
            run["result"] = "died"                    # SIGKILL: check.sh could not say how it ended
    return data


def _update(folder: Path, tree: str, change) -> dict:
    """Read the receipt of ``tree``, apply ``change(receipt)``, write it back whole (atomically), under the lock."""
    with _locked(folder):
        path = folder / f"{tree}.json"
        try:
            data = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            data = {"schema": SCHEMA, "tree": tree, "runs": []}
        change(data)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        partial.write_text(json.dumps(data, indent=1) + "\n")
        os.replace(partial, path)
    return data


# --------------------------------------------------------------------------------------------- the JUnit report
def _id_of():
    """``id_of`` of ``tools/test_durations.py`` (the pytest id of a ``testcase``), imported by file."""
    spec = importlib.util.spec_from_file_location("test_durations", Path(__file__).resolve().parent /
                                                  "test_durations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.id_of


def known_ids(path: Path = Path("tests/known_failures.toml")) -> set[str]:
    """The ids of the known failures of the GPU mode (``tests/known_failures.toml`` of the folder tested)."""
    try:
        import tomllib
        return {entry["test"] for entry in tomllib.loads(path.read_text()).get("gpu", [])}
    except (OSError, ValueError, KeyError):
        return set()


def tally(report: Path | None, known: set[str] = frozenset()) -> dict:
    """The counts, the ids of the tests that failed (or errored) and of the known failures fixed, and the reasons of
    the skips with their numbers, from a JUnit report of pytest; no counts without the report (pytest did not end:
    the run was stopped). ``known``: an xfail whose reason starts with `KNOWN` (``tests/conftest.py``), ``fixed``: an
    xpass of one of the ids ``known``; any other xfail or xpass counts as ``xfailed`` or ``xpassed``."""
    counts = dict.fromkeys(("passed", "failed", "errors", "skipped", "known", "fixed", "xfailed", "xpassed"), 0)
    failures, fixed, reasons = [], [], Counter()
    try:
        root = ET.parse(report).getroot() if report else None
    except (OSError, ET.ParseError):
        root = None
    if root is None:
        return {"counts": None, "failures": failures, "fixed": fixed, "skips": {}}
    id_of = _id_of()
    for case in root.iter("testcase"):
        tags = {child.tag: child for child in case}
        skipped = tags.get("skipped")
        message = (skipped.get("message") or "").strip() if skipped is not None else ""
        if "failure" in tags or "error" in tags:
            counts["failed" if "failure" in tags else "errors"] += 1
            failures.append(id_of(case))
        elif skipped is not None and skipped.get("type") == "pytest.xfail":
            counts["known" if message.startswith(KNOWN) else "xfailed"] += 1
        elif skipped is not None and message == XPASS:
            if id_of(case) in known:
                counts["fixed"] += 1
                fixed.append(id_of(case))
            else:
                counts["xpassed"] += 1
        elif skipped is not None:
            counts["skipped"] += 1
            reasons[message] += 1
        else:
            counts["passed"] += 1
    return {"counts": counts, "failures": failures, "fixed": fixed, "skips": dict(reasons.most_common())}


# ------------------------------------------------------------------------------------------------- begin, end
def begin(args) -> int:
    """A ``running`` entry for this run; prints its id."""
    tree = git("rev-parse", f"{args.commit}^{{tree}}")
    started = now()
    run = {"id": None, "commit": git("rev-parse", args.commit), "branch": args.branch or None,
           "checkout": args.checkout, "host": socket.gethostname(),
           "flags": {"full": args.full, "gpu": args.gpu, "jobs": args.jobs, "compile_cache": not args.no_compile_cache},
           "result": "running", "pid": args.pid, "started": started, "ended": None, "duration_s": None,
           "gates_failed": [], "counts": None, "failures": [], "fixed": [], "skips": {}}

    def add(data):
        run["id"] = f"{started}/{args.pid}/{len(data['runs'])}"          # unique in its receipt
        data["runs"].append(run)

    _update(receipts_folder(), tree, add)
    print(run["id"])
    return 0


def end(args) -> int:
    """The result of the run ``args.id``: the gates that failed, the counts of the JUnit report; prints where."""
    tree = git("rev-parse", f"{args.commit}^{{tree}}")
    tallied = tally(Path(args.junit) if args.junit else None, known_ids())
    gates = [gate for gate in args.failed if gate]
    if args.signal:
        result = "interrupted"
    else:
        result = "passed" if args.status == 0 and not gates else "failed"

    def finish(data):
        for run in data["runs"]:
            if run["id"] == args.id:
                started = datetime.datetime.fromisoformat(run["started"])
                ended = datetime.datetime.now().astimezone()
                run.update(result=result, pid=None, ended=ended.isoformat(timespec="seconds"),
                           duration_s=round((ended - started).total_seconds()), gates_failed=gates, **tallied)
                if args.signal:
                    run["signal"] = args.signal
                return
        raise SystemExit(f"no run {args.id} in the receipt of tree {tree}")

    folder = receipts_folder()
    _update(folder, tree, finish)
    print(f"receipt: {folder / f'{tree}.json'} ({result})")
    return 0


# ------------------------------------------------------------------------------------------------------ status
def flags_text(flags: dict) -> str:
    words = [word for word, on in (("--full", flags.get("full")), ("--gpu", flags.get("gpu"))) if on]
    if not flags.get("compile_cache", True):
        words.append("--no-compile-cache")
    return " ".join(words) or "quick"


def _minutes(seconds) -> str:
    if seconds is None:
        return "?"
    return f"{seconds // 60} min {seconds % 60:02d} s"


def describe(run: dict) -> str:
    """One line for a run of a receipt."""
    head = f"{run['result']:<11} {flags_text(run['flags']):<9} {run['commit'][:7]} {run['branch'] or '(detached)'}"
    started = run["started"][:16].replace("T", " ")
    if run["result"] in ("running", "died"):
        return f"{head}, since {started} (pid {run['pid']})"
    counts = run.get("counts") or {}
    text = f"{head}, {started}, {_minutes(run['duration_s'])}"
    if counts:
        text += (f": {counts['passed']} passed, {counts['skipped']} skipped, {counts['failed'] + counts['errors']} "
                 f"failed")
        if counts["known"] or counts["fixed"]:
            text += f", {counts['known']} known failures, {counts['fixed']} fixed"
    if run.get("gates_failed"):
        text += f"; gates failed: {', '.join(run['gates_failed'])}"
    return text


def green(run: dict, full: bool, gpu: bool) -> bool:
    """A passed run with at least the flags asked."""
    return run["result"] == "passed" and (run["flags"]["full"] or not full) and (run["flags"]["gpu"] or not gpu)


def status(args) -> int:
    """The receipts of HEAD's tree; exit 0 when one is green with the flags asked, 1 otherwise."""
    commit, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    runs = read(receipts_folder(), tree)["runs"]
    wanted = flags_text({"full": args.full, "gpu": args.gpu}).replace("quick", "any flags")
    print(f"HEAD {commit[:7]} (tree {tree[:7]}): {len(runs)} receipt{'s' if len(runs) != 1 else ''}")
    for run in runs:
        print(f"  {describe(run)}")
    found = [run for run in runs if green(run, args.full, args.gpu)]
    if git("status", "--porcelain", "--untracked-files=no"):
        print("the working tree has uncommitted changes: the receipts are those of HEAD, not of them")
    if found:
        print(f"green with {wanted}: {describe(found[-1])}")
        return 0
    print(f"no green receipt with {wanted} for this tree: tools/check.sh {'--full ' if args.full else ''}"
          f"{'--gpu' if args.gpu else ''}".rstrip())
    return 1


def running_checks(folder: Path) -> list[tuple[str, dict]]:
    """(tree, run) of every run still ``running`` with its process alive, for ``tools/locks.py``."""
    found = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        data = read(folder, path.stem)
        found += [(data["tree"], run) for run in data["runs"] if run["result"] == "running"]
    return found


# ------------------------------------------------------------------------------------------------------- prune
def _cwds() -> list[Path]:
    """The working folders of the processes we can see."""
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            with contextlib.suppress(OSError):
                found.append(Path(os.readlink(f"/proc/{entry}/cwd")))
    return found


def prune(args) -> int:
    """Remove the snapshots of the checks that died (their check.sh gone, no process working in them)."""
    listing = git("worktree", "list", "--porcelain")
    paths = [Path(line.split(" ", 1)[1]) for line in listing.splitlines() if line.startswith("worktree ")]
    cwds = None
    for path in paths:
        match = SNAPSHOT.fullmatch(path.parent.name)
        if path.name != "tree" or match is None or alive(int(match[1])):
            continue
        cwds = _cwds() if cwds is None else cwds
        if any(cwd == path or path in cwd.parents for cwd in cwds):
            continue
        subprocess.run(["git", "worktree", "remove", "--force", str(path)], capture_output=True)
        shutil.rmtree(path.parent, ignore_errors=True)
        print(f"removed the snapshot of a check that died: {path}")
    if any(not path.exists() and SNAPSHOT.fullmatch(path.parent.name) for path in paths):
        git("worktree", "prune")                               # an entry whose folder is gone (/tmp cleaned)
    return 0


# ----------------------------------------------------------------------------------------------------- changed
def public_names(path: Path) -> list[str]:
    """``__all__`` of a module, else its top-level definitions without a leading underscore; none if unreadable."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError, ValueError):
        return []
    names = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id == "__all__" and node.value is not None:
                    with contextlib.suppress(ValueError):
                        return [str(name) for name in ast.literal_eval(node.value)]
                if isinstance(target, ast.Name):
                    names.append(target.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
    return [name for name in names if not name.startswith("_")]


def terms_of(path: str, root: Path) -> list[str]:
    """The words that name ``path`` (relative to ``root``) in a test file."""
    file = Path(path)
    if file.suffix != ".py":
        return [file.name]
    if file.parts[0] == "dyna_jax":
        module = file.with_suffix("").parts
        module = module[:-1] if module[-1] == "__init__" else module
        return [".".join(module), *(name for name in public_names(root / file) if len(name) > 2)]
    return [file.name, f"import {file.stem}", f"from {file.stem} import"]


def changed(args) -> int:
    """Print the test files of the diff with ``args.base`` (module docstring), one per line; the notes on stderr."""
    root = Path(git("rev-parse", "--show-toplevel"))
    base = git("merge-base", args.base, "HEAD", cwd=root)
    if args.worktree:
        names = git("diff", "--name-only", base, cwd=root).splitlines()
        names += git("ls-files", "--others", "--exclude-standard", cwd=root).splitlines()
    else:
        names = git("diff", "--name-only", f"{base}...HEAD", cwd=root).splitlines()
    tests = sorted(str(path.relative_to(root)) for path in (root / "tests").rglob("test_*.py"))
    selected, terms = set(), []
    for name in sorted(set(names)):
        if name in tests:
            selected.add(name)
        elif name == "tests/conftest.py":
            print("tests/conftest.py changed: it acts on every test, none selected for it (run the whole check)",
                  file=sys.stderr)
        else:
            terms += terms_of(name, root)
    if terms:
        words = sorted(set(terms), key=len, reverse=True)
        pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(word) for word in words) + r")(?!\w)")
        for test in tests:
            if test not in selected and pattern.search((root / test).read_text()):
                selected.add(test)
    print(f"{len(names)} files changed since {base[:7]} ({args.base}): {len(selected)} test files", file=sys.stderr)
    for test in sorted(selected):
        print(test)
    return 0


# -------------------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("status", help="the receipts of HEAD; exit 0 when one is green with the flags asked")
    one.add_argument("--full", action="store_true")
    one.add_argument("--gpu", action="store_true")
    one = commands.add_parser("begin", help="a running entry for a run (tools/check.sh)")
    one.add_argument("--commit", required=True)
    one.add_argument("--branch", default="")
    one.add_argument("--checkout", required=True)
    one.add_argument("--pid", type=int, required=True)
    one.add_argument("--jobs", type=int, required=True)
    one.add_argument("--full", action="store_true")
    one.add_argument("--gpu", action="store_true")
    one.add_argument("--no-compile-cache", action="store_true")
    one = commands.add_parser("end", help="the result of a run (tools/check.sh)")
    one.add_argument("--id", required=True)
    one.add_argument("--commit", required=True)
    one.add_argument("--status", type=int, required=True)
    one.add_argument("--junit", default="")
    one.add_argument("--signal", default="")
    one.add_argument("--failed", nargs="*", default=[], help="the gates that failed")
    commands.add_parser("prune", help="remove the snapshots of the checks that died")
    one = commands.add_parser("changed", help="the test files of the diff with main")
    one.add_argument("--base", default="main")
    one.add_argument("--worktree", action="store_true", help="the working tree, not HEAD")
    args = parser.parse_args(argv)
    try:
        return {"status": status, "begin": begin, "end": end, "prune": prune, "changed": changed}[args.command](args)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
