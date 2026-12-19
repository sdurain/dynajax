"""Who holds the locks of the machine, who waits for them and since when, and the checks running.

    python tools/locks.py                     # the locks of ~/.cache/dyna_jax and the checks of this repository
    python tools/locks.py --folder DIR        # the locks of another folder

For each lock (``*.lock`` of the folder: ``perf.lock``, the bench lock that ``bench/suite.py`` and the ``flock(1)`` of
the scripts take, one bench at a time on the machine; ``integrate.lock``, that of the integrations, task H5): the
process that holds it (``/proc/locks``), its command, since when (the ``since <date>`` of the text of the lock when
that text names the holder or its child, ``pid <n> ...``, as ``bench/suite.py`` and the scripts write it; else the
start of its process), the text of the lock (said to be an earlier holder's when it names another process); then
the processes blocked in its queue (the lines ``->`` of ``/proc/locks``), in the kernel's order, each with its
command and the start of its process (a waiting ``flock`` or ``bench/suite.py`` started its wait about then). Then
the checks running (``tools/check.sh``: the receipts
``running`` of ``<git-common-dir>/dyna_jax-checks``, tools/checks.py) with their pid, flags, branch and start.

Linux only (``/proc``), the standard library only; it only reads. The tests: ``tests/test_check_tools.py``.
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

FOLDER = Path.home() / ".cache" / "dyna_jax"
TICK = os.sysconf("SC_CLK_TCK")


def _boot() -> float:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    return 0.0


def started(pid: int) -> datetime.datetime | None:
    """When the process ``pid`` started (field 22 of ``/proc/<pid>/stat``), None if it is gone."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return datetime.datetime.fromtimestamp(_boot() + int(fields[19]) / TICK).astimezone()


def command(pid: int, width: int = 110) -> str:
    try:
        text = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return "?"
    return text if len(text) <= width else text[:width - 3] + "..."


def where(path: Path) -> str:
    """The ``major:minor:inode`` of a file as ``/proc/locks`` writes it."""
    stat = os.stat(path)
    return f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"


def queue(path: Path, table: str | None = None) -> tuple[list[int], list[int]]:
    """The pids that hold the lock on ``path`` and those blocked waiting for it, in the order of ``/proc/locks``
    (``table``, its text, for the tests)."""
    if table is None:
        table = Path("/proc/locks").read_text()
    target = where(path)
    holders, waiters = [], []
    for line in table.splitlines():
        fields = line.split()
        blocked = len(fields) > 1 and fields[1] == "->"
        if blocked:
            fields = fields[:1] + fields[2:]
        if len(fields) < 6 or fields[5] != target:
            continue
        (waiters if blocked else holders).append(int(fields[4]))
    return holders, waiters


def _ago(moment: datetime.datetime | None, now: datetime.datetime) -> str:
    if moment is None:
        return "?"
    minutes = int((now - moment).total_seconds() // 60)
    span = f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"
    return f"{moment.strftime('%d/%m %H:%M')} ({span} ago)"


def parent(pid: int) -> int | None:
    """The parent of the process ``pid`` (field 4 of ``/proc/<pid>/stat``), None if it is gone."""
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def describe_lock(path: Path, now: datetime.datetime) -> list[str]:
    holders, waiters = queue(path)
    try:
        note = path.read_text().strip().splitlines()[0]
    except (OSError, IndexError):
        note = ""
    named = re.match(r"pid (\d+)", note)
    writer = int(named[1]) if named else None
    lines = [f"{path}: {'free' if not holders else 'held'}"]
    for pid in holders:
        # the text is the holder's when it names it or its child (the script that ``flock(1)`` runs); else an earlier
        # holder wrote it: the start of the process instead
        own = writer is not None and (writer == pid or parent(writer) == pid)
        since = re.search(r"since (\S+)", note) if own else None
        try:
            moment = datetime.datetime.fromisoformat(since[1]).astimezone() if since else started(pid)
        except ValueError:
            moment = started(pid)
        lines.append(f"  held by pid {pid} since {_ago(moment, now)}: {command(pid)}")
        if own:
            lines.append(f"  its text: {note[:160]}")
        elif note:
            lines.append(f"  the text of the lock is an earlier holder's: {note[:120]}")
    for rank, pid in enumerate(waiters, 1):
        lines.append(f"  waiting {rank}: pid {pid}, started {_ago(started(pid), now)}: {command(pid)}")
    return lines


def checks_running(now: datetime.datetime) -> list[str]:
    """The checks running in the repository of the current folder (none outside a git checkout)."""
    done = subprocess.run(["git", "rev-parse", "--git-common-dir"], capture_output=True, text=True)
    if done.returncode != 0:
        return []
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import checks
    finally:
        sys.path.pop(0)
    folder = (Path.cwd() / done.stdout.strip()).resolve() / checks.FOLDER
    runs = checks.running_checks(folder)
    lines = [f"checks running ({folder}): {len(runs) or 'none'}"]
    for tree, run in runs:
        moment = datetime.datetime.fromisoformat(run["started"])
        lines.append(f"  pid {run['pid']}, {checks.flags_text(run['flags'])}, {run['branch'] or '(detached)'} "
                     f"{run['commit'][:7]} (tree {tree[:7]}), since {_ago(moment, now)}, in {run['checkout']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER, help="the folder of the locks (*.lock)")
    args = parser.parse_args(argv)
    now = datetime.datetime.now().astimezone()
    locks = sorted(args.folder.glob("*.lock")) if args.folder.is_dir() else []
    if not locks:
        print(f"no lock in {args.folder}")
    for path in locks:
        print("\n".join(describe_lock(path, now)))
    lines = checks_running(now)
    if lines:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
