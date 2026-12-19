"""Run a command (the tests of ``tools/check.sh``) and stop it when it stalls.

    python tools/watchdog.py [--idle SECONDS] [--max-silence SECONDS] [--grace SECONDS] [--kill-after SECONDS] \
        -- python -m pytest ...

The command's output (its stdout and stderr, merged in that order) is relayed byte by byte as it comes: pytest's
progress under ``-q`` has no end of line. The command **stalls** when it writes nothing for ``--idle`` seconds (900:
15 min) while its processes (the command and all its descendants: the workers of pytest-xdist) use less than one second
of CPU per minute over each sampling period (``--idle`` / 6, at most 60 s). A test that computes for longer than that
without a word is not cut; a run that waits on nothing is (pytest-xdist waiting for a worker that will never come:
decision ``docs/decisions/2026-11-30-check-watchdog.md``). It also stalls when it writes nothing for ``--max-silence``
seconds whatever its CPU (three times ``--idle`` by default: a process that spins while the run waits, such as a
synchronisation of CUDA). The watchdog then says so, sends SIGINT to the command (its PID only: pytest prints its
summary and exits), waits ``--grace`` seconds (120) for it to end while still relaying its output, then sends SIGTERM
to every process left in its tree and, ``--kill-after`` seconds later (`KILL_AFTER`), SIGKILL to those still alive;
if the command still lives ``--kill-after`` seconds after that (an uninterruptible sleep), the watchdog says which
processes are left and returns.

The exit status is the command's; `STALLED` (124, as ``timeout`` gives) when it stalled, whatever it returned after
SIGINT; 128 + n when a signal n killed it, and the watchdog says ``pytest died: signal 6 (SIGABRT)`` (a test that
aborted pytest running in one process: no summary comes).

A Ctrl-C of the user reaches the command itself (same process group): the watchdog only waits for its end and relays
its summary. SIGTERM or SIGHUP to the watchdog stops the whole tree (SIGTERM, then SIGKILL; a second signal changes
nothing) and exits with 128 + n. The watchdog is the subreaper of its tree (Linux ``PR_SET_CHILD_SUBREAPER``; it says so
if the kernel refuses): a process whose parent died stays in the tree, and what is left of it when the command ends is
stopped too, and said.

A process that a non-interactive shell starts in the background (``command &``) ignores SIGINT, and so would the
command it starts: SIGINT would do nothing. The watchdog handles SIGINT instead of ignoring it, and ``exec`` resets a
handled signal to its default in the command (an ignored one stays ignored).

Linux only (``/proc``: the tree by ``/proc/<pid>/task/<tid>/children``, its CPU time by fields 14 to 17 of
``/proc/<pid>/stat``); the standard library only. The tests: ``tests/test_check_tools.py``.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path

#: Seconds of CPU per second of the whole tree below which a sampling period counts as idle (one second per minute).
IDLE_CPU = 1.0 / 60.0
#: Exit status of a command that stalled (as ``timeout`` gives).
STALLED = 124
#: Seconds between SIGTERM and SIGKILL to what is left of the tree (``--kill-after``).
KILL_AFTER = 10.0
#: The longest sampling period of the CPU time, in seconds.
LONGEST_PERIOD = 60.0
#: ``prctl`` option that makes this process the subreaper of its descendants (``<linux/prctl.h>``).
PR_SET_CHILD_SUBREAPER = 36
TICK = os.sysconf("SC_CLK_TCK")


def _children(pid: int) -> list[int]:
    """The children of ``pid``, of all its threads; none if it is gone."""
    found = []
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return found
    for thread in threads:
        try:
            with open(f"/proc/{pid}/task/{thread}/children") as file:
                found += [int(child) for child in file.read().split()]
        except OSError:
            pass
    return found


def descendants(pid: int) -> list[int]:
    """The processes below ``pid`` (its children, theirs...), without ``pid`` itself."""
    found, todo = [], _children(pid)
    while todo:
        child = todo.pop()
        found.append(child)
        todo += _children(child)
    return found


def _stat(pid: int) -> list[str] | None:
    """The fields of ``/proc/<pid>/stat`` from the third one (the state) on, None if the process is gone. The name
    (second field) is skipped by its last parenthesis: it may hold spaces and parentheses."""
    try:
        with open(f"/proc/{pid}/stat") as file:
            text = file.read()
    except OSError:
        return None
    return text[text.rfind(")") + 2:].split()


def cpu_seconds(pids) -> float:
    """The CPU time of ``pids``: user and system time of each, and of its children that it reaped (fields 14 to 17).
    A child reaped by its parent moves into the parent's share, so the sum over a tree does not lose it."""
    ticks = 0
    for pid in pids:
        fields = _stat(pid)
        if fields is not None:
            ticks += sum(int(value) for value in fields[11:15])
    return ticks / TICK


def alive(pids) -> list[int]:
    """Those of ``pids`` still running: neither gone nor zombies (a dead worker stays a zombie until reaped)."""
    return [pid for pid in pids if (fields := _stat(pid)) is not None and fields[0] not in ("Z", "X")]


def _duration(seconds: float) -> str:
    return f"{seconds / 60:g} min" if seconds >= 60 else f"{seconds:g} s"


def _processes(count: int) -> str:
    return f"{count} process" + ("" if count == 1 else "es")


class _Stopped(Exception):
    """SIGTERM or SIGHUP to the watchdog."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


class Watchdog:
    """`run` the command, relay its output, watch its tree (see the module)."""

    def __init__(self, command: list[str], idle: float, grace: float, kill_after: float = KILL_AFTER,
                 max_silence: float | None = None):
        self.command, self.idle, self.grace, self.kill_after = command, idle, grace, kill_after
        self.max_silence = 3.0 * idle if max_silence is None else max_silence
        self.period = min(LONGEST_PERIOD, idle / 6.0)
        self.name = "pytest" if any("pytest" in part for part in command[:3]) else Path(command[0]).name
        self.relaying = True
        self.process: subprocess.Popen | None = None
        self.selector: selectors.BaseSelector | None = None
        self.stopping: int | None = None

    def _stop(self, signum, frame):
        """SIGTERM or SIGHUP: stop the tree, once (a second signal while it stops changes nothing)."""
        if self.stopping is None:
            self.stopping = signum
            raise _Stopped(signum)

    def write(self, data: bytes) -> None:
        """``data`` to the standard output, all of it; nothing more once the reader is gone (the watchdog keeps
        watching)."""
        view = memoryview(data)
        while view and self.relaying:
            try:
                view = view[os.write(1, view):]
            except BrokenPipeError:
                self.relaying = False
            except BlockingIOError:
                time.sleep(0.01)

    def say(self, message: str) -> None:
        self.write(f"\nwatchdog: {message}\n".encode())

    def tree(self) -> list[int]:
        """The processes of the tree: below the watchdog, which is their subreaper."""
        return descendants(os.getpid())

    def signal_tree(self, signum: int) -> list[int]:
        """``signum`` to every running process of the tree; the processes signalled."""
        signalled = []
        for pid in alive(self.tree()):
            try:
                os.kill(pid, signum)
                signalled.append(pid)
            except ProcessLookupError:
                pass
        return signalled

    def _subreaper(self) -> None:
        """Make the watchdog the subreaper of its descendants; say so if the kernel refuses."""
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            refused = libc.prctl(PR_SET_CHILD_SUBREAPER, ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0),
                                 ctypes.c_ulong(0)) != 0
        except (OSError, AttributeError):                         # not Linux
            refused = True
        if refused:
            self.say("not the subreaper of the tree (prctl refused): a process whose parent died leaves the tree, "
                     "and is not stopped at the end")

    def run(self) -> int:
        self._subreaper()
        signal.signal(signal.SIGINT, lambda signum, frame: None)  # Ctrl-C reaches the command: wait for its end
        try:
            signal.signal(signal.SIGTERM, self._stop)
            signal.signal(signal.SIGHUP, self._stop)
            environment = dict(os.environ)
            if os.isatty(1):                                      # the command writes to a pipe, not to the terminal
                environment.setdefault("PY_COLORS", "1")
                environment.setdefault("COLUMNS", str(os.get_terminal_size(1).columns))
            try:
                self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                env=environment)
            except OSError as error:
                print(f"watchdog: cannot run {self.command[0]}: {error}", file=sys.stderr)
                return 127
            self.selector = selectors.DefaultSelector()
            self.selector.register(self.process.stdout.fileno(), selectors.EVENT_READ)
            return self._watch()
        except _Stopped as stopped:                    # even within Popen: the tree is the watchdog's descendants
            self.say(f"{signal.Signals(stopped.signum).name} to the watchdog: SIGTERM to the "
                     f"{_processes(len(self.signal_tree(signal.SIGTERM)))} of {self.name}")
            self._end(report=False)
            return 128 + stopped.signum

    def _watch(self) -> int:
        process = self.process
        start = time.monotonic()
        written = active = sampled = start             # the last output; the last output or busy period; the last
        cpu = cpu_seconds(self.tree())                 # sample of the CPU
        interrupted = terminated = killed = None       # when SIGINT, SIGTERM, then SIGKILL were sent for a stall
        while process.poll() is None:
            if self._relay(max(0.0, min(1.0, sampled + self.period - time.monotonic()))):
                written = active = time.monotonic()
            now = time.monotonic()
            if now >= sampled + self.period:
                before, cpu = cpu, cpu_seconds(self.tree())
                if cpu - before >= IDLE_CPU * (now - sampled):
                    active = now
                sampled = now
            if interrupted is None and (now - active >= self.idle or now - written >= self.max_silence):
                why = (f"no output for {_duration(self.idle)} and less than 1 s of CPU per minute in the "
                       f"{_processes(len(alive(self.tree())))} of {self.name}" if now - active >= self.idle else
                       f"no output for {_duration(self.max_silence)}, whatever the CPU of its "
                       f"{_processes(len(alive(self.tree())))}")
                self.say(f"{why}: it stalled. SIGINT to {self.name} (pid {process.pid}) for its summary")
                os.kill(process.pid, signal.SIGINT)
                interrupted = now
            elif interrupted is not None and terminated is None and now - interrupted >= self.grace:
                self.say(f"{self.name} did not end within {_duration(self.grace)} of SIGINT: SIGTERM to the "
                         f"{_processes(len(self.signal_tree(signal.SIGTERM)))} left of its tree")
                terminated = now
            elif terminated is not None and killed is None and now - terminated >= self.kill_after:
                signalled = self.signal_tree(signal.SIGKILL)
                if signalled:
                    self.say(f"SIGKILL to {_processes(len(signalled))} still alive {_duration(self.kill_after)} "
                             f"after SIGTERM")
                killed = now
            elif killed is not None and now - killed >= self.kill_after:
                break                                  # alive after SIGKILL: an uninterruptible sleep
        status = process.poll()
        self._end(report=status is not None, stop=status is not None)
        if status is None:
            self.say(f"{self.name} (pid {process.pid}) is still alive after SIGKILL, with "
                     f"{' '.join(map(str, alive(self.tree())))} (an uninterruptible sleep?): the watchdog gives up "
                     f"(exit {STALLED})")
            return STALLED
        if interrupted is not None:
            self.say(f"{self.name} stalled and was stopped (exit {STALLED})")
            return STALLED
        if status < 0:
            try:
                name = f" ({signal.Signals(-status).name})"
            except ValueError:
                name = ""
            self.say(f"{self.name} died: signal {-status}{name}")
            return 128 - status
        return status

    def _relay(self, timeout: float) -> bool:
        """Relay what the command writes within ``timeout`` seconds; whether something came. Once its output is
        closed (the workers of pytest-xdist hold it too: it may stay open after the command ended), or before it is
        open, only wait."""
        selector = self.selector
        if selector is None or not selector.get_map():
            time.sleep(timeout)
            return False
        came = False
        for key, _ in selector.select(timeout):
            data = os.read(key.fd, 65536)
            if not data:
                selector.unregister(key.fd)
                return came
            self.write(data)
            came = True
        return came

    def _end(self, report: bool, stop: bool = True) -> None:
        """Once the command ended (or the watchdog was stopped): relay the rest of its output, stop what is left of
        its tree (SIGTERM, then SIGKILL after ``kill_after`` seconds; said if ``report``; not if ``stop`` is false:
        the stall already sent both), reap the processes left to the watchdog, and relay what they wrote."""
        def open_output() -> bool:
            return self.selector is not None and bool(self.selector.get_map())

        quiet = time.monotonic() + 1.0
        while time.monotonic() < quiet and open_output():
            if self._relay(0.1):
                quiet = time.monotonic() + 1.0
        if stop:
            self._stop_tree(report)
        while True:                                    # the zombies of the tree are the watchdog's children now
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
        while open_output() and self._relay(0.1):
            pass

    def _stop_tree(self, report: bool) -> None:
        """SIGTERM to what is left of the tree (said if ``report``), SIGKILL to what is alive ``kill_after`` seconds
        later, and the command waited for as long."""
        left = self.signal_tree(signal.SIGTERM)
        if left and report:
            self.say(f"{_processes(len(left))} left by {self.name} after its end: SIGTERM "
                     f"({' '.join(map(str, left))})")
        deadline = time.monotonic() + self.kill_after
        while alive(self.tree()) and time.monotonic() < deadline:
            self._relay(0.1)
        self.signal_tree(signal.SIGKILL)
        if self.process is not None:
            try:
                self.process.wait(timeout=self.kill_after)
            except subprocess.TimeoutExpired:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--idle", type=float, default=900.0,
                        help="seconds without output and with less than 1 s of CPU per minute (default 900)")
    parser.add_argument("--max-silence", type=float, default=None,
                        help="seconds without output whatever the CPU (default three times --idle)")
    parser.add_argument("--grace", type=float, default=120.0,
                        help="seconds between SIGINT and SIGTERM to a stalled command (default 120)")
    parser.add_argument("--kill-after", type=float, default=KILL_AFTER,
                        help=f"seconds between SIGTERM and SIGKILL to the tree left (default {KILL_AFTER:g})")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --")
    options = parser.parse_args(argv)
    command = options.command[1:] if options.command[:1] == ["--"] else options.command
    if not command:
        parser.error("no command: python tools/watchdog.py [options] -- command ...")
    if not options.idle > 0 or not options.grace >= 0 or not options.kill_after >= 0 or \
            not (options.max_silence is None or options.max_silence > 0):
        parser.error("--idle and --max-silence expect a number of seconds > 0, --grace and --kill-after >= 0")
    return Watchdog(command, options.idle, options.grace, options.kill_after, options.max_silence).run()


if __name__ == "__main__":
    sys.exit(main())
