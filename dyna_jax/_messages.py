"""`dyna_jax.log`: the one command that shows the messages of the computations, readable (task MD3, decision
``docs/decisions/2026-12-15-log-command.md``), as the journal of a computation (task MD7, decision
``docs/decisions/2026-12-15-run-log.md``).

The library writes to the standard ``logging`` (decision 2026-11-18-messages-by-standard-logging) and installs no
handler but a ``NullHandler``: without a call to `log`, nothing changes. `log` sets the one logger ``dyna_jax`` (never
the root logger, nor JAX's or XLA's), with a handler that writes a short block per step, a label then the text, with
no module prefix, 100 columns at most, the duration of an operation at the right::

    Read        frein.cdb (ansys): 119 186 nodes, 97 872 hex8, 11 node sets, 13 element sets              3.47 s
    Model       119 186 nodes, 97 872 cells (97 872 hex8, mean dilatation); 4 materials; ...
    Static      1 increment, damped Newton (friction), tol 1e-10, at most 50 iterations, PARDISO on cpu
                incr   iter  residual   correction  open/stuck/sliding     elapsed
                1/1       1  1.2e+04    1.0e+00     441/0/0                  31 s
    Static      converged in 289 s, 8 iterations; 'rub': 85 of 441 pairs closed (0 stuck, 85 sliding)
    Warning     static analysis: the residual grows over two iterations ...

at three levels: ``"quiet"`` (the warnings and the errors alone), ``"normal"`` (the steps of each operation, and the
rows of the analyses while they run: `analysis._monitor`) and ``"detailed"`` (also the details: the solvers and
their preconditioners, the sparse factorizations, the cuDSS library, the backward errors, the pairs of a contact,
the cards of a file, the setup of a file). The same messages reach a handler of the
application (``logging.basicConfig(level=logging.INFO)``, `the app`), its prefix in front.

``every=N`` writes instead one line every N increments or time steps while an analysis runs, its residual, its
contact, its Newton steps or its energy (``show=``; task MD4, decision
``docs/decisions/2026-12-15-solver-monitoring.md``): the analyses read `_MONITOR` when they are traced
(`analysis._monitor`)::

    Static      increment  1/40  Newton  3  residual 1.234e-09  penetration 2.100e-07  open  31  stuck 395  sliding  15
"""
from __future__ import annotations

import contextlib
import logging
import numbers
import re
import sys
import textwrap
import threading
from collections.abc import Sequence
from os import PathLike
from typing import NamedTuple, TextIO

__all__ = ["log"]

#: What the lines of ``log(every=)`` can show, in the order of their columns (task MD4): the Newton steps of the
#: increment or of the time step (and the updates of the multipliers of a contact of method ``"augmented"`` in
#: statics), the residual of its equilibrium, its contact (the largest penetration, the pairs open, stuck and
#: sliding), its energies.
SHOWN = ("iterations", "residual", "contact", "energy")
#: What they show when ``show`` is not given: all but the energies, which cost the strain energy at each line.
SHOWN_BY_DEFAULT = ("iterations", "residual", "contact")


class Monitor(NamedTuple):
    """The lines of the steps that `log` asked for (``every``, ``show``), or the rows of the journal (``journal``,
    `JOURNAL`): hashable, a static argument of the compiled analyses, so that a change of `log` compiles them again
    (`analysis._monitor`)."""

    every: int                      #: a line every ``every`` steps (the first, then every ``every``-th)
    show: tuple                     #: what the lines show, among `SHOWN`, in its order
    #: the rows of the journal (task MD7): a row per Newton iteration of a static analysis of a structure, per
    #: increment elsewhere, about a hundred rows over a transient analysis, in a table with the time elapsed
    journal: bool = False


#: The rows of the journal, written while the INFO of the analyses is on and ``every`` is not given (task MD7):
#: without ``every``, where ``dj.log()`` (``"normal"``, ``"detailed"``) or an application
#: (``logging.basicConfig(level=logging.INFO)``) shows the INFO of ``dyna_jax.analysis.steps``.
JOURNAL = Monitor(1, SHOWN_BY_DEFAULT, True)
#: The lines asked for by the last call of `log` with ``every`` (None: the journal while the INFO is shown, else none:
#: the programs of the analyses those of before MD4).
_MONITOR: list = [None]
#: The width of a line at ``"normal"``: a longer message goes on in lines indented under its text (task MD7).
WIDTH = 100

LEVELS = {"quiet": logging.WARNING, "normal": logging.INFO, "detailed": logging.DEBUG}
_LOGGER = "dyna_jax"
#: The loggers whose INFO messages are details (the library of a factorization, a fallback of a backend): shown from
#: ``"detailed"`` only.
DETAIL_LOGGERS = ("dyna_jax.linalg.backends", "dyna_jax.linalg._cudss")
#: The label of a message by the head of its text (what precedes the first ": ", dropped from it), then by the module
#: of its logger.
HEADS = {
    "structure": "Model", "Setup": "Model", "setup": "Setup", "relations": "Model", "cell matrices": "Model",
    "static analysis": "Static", "static_analysis": "Static",
    "modal analysis": "Modal", "lanczos": "Modal", "dense": "Modal", "lobpcg": "Modal", "arnoldi": "Modal",
    "harmonic analysis": "Harmonic", "harmonic analysis on the modes": "Harmonic",
    "transient analysis": "Transient", "transient analysis on the modes": "Transient",
    "superlu": "Solver", "pardiso": "Solver", "cudss": "Solver", "cuDSS": "Solver",
    "linearize": "Linearize", "reduce": "Reduce", "static basis": "Reduce", "concatenate_basis": "Reduce",
    "static analysis of a reduced model": "Static", "static analysis of a MatrixModel": "Static",
    "transient analysis of a reduced model": "Transient", "transient analysis of a MatrixModel": "Transient",
    "read": "Read",
}
MODULES = {"model": "Model", "analysis": "Analysis", "linalg": "Solver", "exchange": "Read", "reduction": "Reduce",
           "doe": "Doe", "view": "View", "integrators": "Transient", "assembly": "Model", "elements": "Model"}
_HEAD = re.compile(r"^([A-Za-z_][A-Za-z_ ]*?)(?P<case>, case \d+ of \d+)?: ")
_WIDTH = 12                                                                    # the column of the labels
#: The logger of the rows of the analyses while they run (`analysis._monitor`): a row under the label of the line
#: before it is indented under its text, with no label of its own.
STEPS = "dyna_jax.analysis.steps"
#: The duration at the end of a message (``"; 3.47 s"``), which the handler puts at the right of the line.
_DURATION = re.compile(r"; (\d[\d.]* (?:s|min(?: \d+ s)?|h(?: \d+ min)?))$")
#: Two groups of digits of a count (`count`): kept on one line when a message is folded.
_GROUPS = re.compile(r"(?<=\d) (?=\d{3}\b)")
_installed: list[logging.Handler] = []
_before: dict = {}


def count(n) -> str:
    """A count as the messages write it: ``119 186``, a space between the groups of three digits from 10 000 on (the
    SI rule: ``3003`` and ``8700`` keep their four digits together); task MD7."""
    n = int(n)
    return f"{n:,}".replace(",", " ") if abs(n) >= 10_000 else str(n)


def counted(n, noun: str) -> str:
    """``1 increment``, ``2 increments``, ``119 186 nodes``: a `count` and its noun, plural but for 1 (an ``s``)."""
    return f"{count(n)} {noun}{'' if int(n) == 1 else 's'}"


def took(seconds: float) -> str:
    """A duration as the messages write it: ``0.42 s``, ``3.5 s``, ``31 s``, ``4 min 49 s``, ``2 h 05 min``."""
    seconds = float(seconds)
    if seconds < 1.0:
        return f"{seconds:.2f} s"
    if seconds < 10.0:
        return f"{seconds:.1f} s"
    if seconds < 59.5:
        return f"{seconds:.0f} s"
    minutes = int(round(seconds) // 60)
    if minutes < 60:
        return f"{minutes} min {int(round(seconds)) % 60:02d} s"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def _folded(head: str, text: str, width: int) -> list[str]:
    """The first line of ``text`` after ``head`` (a column of `_WIDTH`), folded at ``width`` columns into lines
    indented under it, a duration at its end (`_DURATION`) put at the right of the last line when it fits; the groups
    of digits of a count kept together, and a clause between two ``"; "`` too when it fits on a line."""
    line, *rest = text.splitlines() or [""]
    found = _DURATION.search(line)
    duration = found.group(1) if found else None
    if found:
        line = line[:found.start()]
    room = width - _WIDTH
    joined = "; ".join(clause.replace(" ", "\0") if len(clause) + 1 < room else _GROUPS.sub("\0", clause)
                       for clause in line.split("; "))
    lines = textwrap.wrap(joined, room, subsequent_indent="", break_long_words=False, break_on_hyphens=False) or [""]
    lines = [piece.replace("\0", " ") for piece in lines]
    if duration is not None:
        if len(lines[-1]) + 2 + len(duration) <= room:
            lines[-1] = lines[-1] + " " * (room - len(lines[-1]) - len(duration)) + duration
        else:
            lines.append(" " * (room - len(duration)) + duration)
    out = [f"{head:<{_WIDTH}}{lines[0]}"] + [" " * _WIDTH + piece for piece in lines[1:]]
    return out + [" " * _WIDTH + piece for piece in rest]


#: The message of dyna_jax in the error of a compiled program whose host callback raised it (equinox's
#: ``_EquinoxRuntimeError`` of ``branched_error_if``, the ``EquinoxRuntimeError`` of ``eqx.filter_jit``, a
#: ``RuntimeError``): its text, up to the blank line after it (`failure`).
_FAILURE = re.compile(r"(?:^|\n)(?:[\w.]+\.)?(_?Equinox)?RuntimeError: (.+?)(?:\n\n|\Z)", re.DOTALL)


class _Quiet(logging.Filter):
    """Drops the record ``"jax.pure_callback failed"`` of JAX (its logger ``jax._src.callback``, with the traceback of
    the callback), which a failure of dyna_jax raised in a callback writes before its error (`raised`)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "jax._src.callback" and record.getMessage() == "jax.pure_callback failed")


_QUIET = _Quiet()
#: The analyses inside `raised` (a count under its lock: the filter stays until the last one ends, an analysis run
#: inside another or in another thread).
_quieted = [0]
_quiet_lock = threading.Lock()


def failure(error: BaseException) -> tuple[bool, str] | None:
    """``(equinox, message)``: the message of dyna_jax in the error of a compiled program (a ``JaxRuntimeError`` that
    begins ``INTERNAL: CpuCallback error calling callback: Traceback...``, or equinox's text), and whether equinox
    raised it; None for another error."""
    found = _FAILURE.search(str(error))
    return None if found is None else (found.group(1) is not None, found.group(2).strip())


@contextlib.contextmanager
def raised():
    """The failure of an analysis raised by its compiled program, raised again with the message of dyna_jax alone,
    first (task MD7, the review of RB2): ``EquinoxRuntimeError: static_analysis: no equilibrium within ...`` (a
    ``RuntimeError``), without the traceback of the host callback nor JAX's record ``"jax.pure_callback failed"``
    (filtered meanwhile, as ``eqx.filter_jit`` does); a ``RuntimeError`` of another callback (an ``observe`` of
    yours, a host solver) as a ``RuntimeError`` of its message whose cause is the error of JAX, with the traceback of
    the callback (the review of MD7). Another error goes on as it is. Under a ``jax.jit`` of the
    caller the error comes at the call of the caller, not here: ``eqx.filter_jit`` gives it clean there."""
    import equinox as eqx
    import jax

    logger = logging.getLogger("jax._src.callback")
    with _quiet_lock:
        _quieted[0] += 1
        logger.addFilter(_QUIET)
    try:
        yield
    except (jax.errors.JaxRuntimeError, eqx.EquinoxRuntimeError) as error:
        found = failure(error)
        if found is None:
            raise
        if found[0]:                    # the check of dyna_jax (eqx.branched_error_if): its message alone
            raise eqx.EquinoxRuntimeError(found[1]) from None
        raise RuntimeError(found[1]) from error       # another callback (yours, a solver): its traceback kept
    finally:
        with _quiet_lock:
            _quieted[0] -= 1
            if not _quieted[0]:
                logger.removeFilter(_QUIET)


def _label(record: logging.LogRecord, text: str) -> tuple[str, str]:
    """``(label, text)`` of a record: the head of the text names the step and is dropped when it is a known one, else
    the module of the logger does."""
    if text.startswith("contact '"):
        return "Contact", text[len("contact "):]
    found = _HEAD.match(text)
    if found and found.group(1) in HEADS:
        tail = text[found.end():]
        case = found.group("case")
        return HEADS[found.group(1)], (f"{case[2:]}: {tail}" if case else tail)
    parts = record.name.split(".")
    return MODULES.get(parts[1] if len(parts) > 1 else "", "Info"), text


class _Format(logging.Formatter):
    """One line per message (the lines of a longer text indented under the first): the label of the step in a column
    of `_WIDTH`, then its text, folded at `WIDTH` columns, a duration at its end put at the right (task MD7); a warning
    is ``Warning`` with its text as written (folded too), a detail (DEBUG) is indented. Below ``"detailed"``, an INFO
    message of several lines shows its first line alone (the others are its details). A row of an analysis that runs
    (the logger `STEPS`) under the label of the line before it has no label of its own: the rows of a table."""

    def __init__(self, detailed: bool = False):
        super().__init__()
        self.detailed = detailed
        self.last = None                    # the label of the last INFO line written

    def format(self, record: logging.LogRecord) -> str:
        text = record.getMessage()
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        if record.levelno >= logging.WARNING:
            self.last = None
            return "\n".join(_folded("Error" if record.levelno >= logging.ERROR else "Warning", text, WIDTH))
        if record.levelno >= logging.INFO:
            head, text = _label(record, text)
            if not self.detailed:
                text = text.splitlines()[0] if text else text
            shown = "" if record.name == STEPS and head == self.last else head
            self.last = head
            if record.name == STEPS:            # a row of a table: as written, never folded
                return f"{shown:<{_WIDTH}}{text}"
            return "\n".join(_folded(shown, text, WIDTH))
        else:
            head, text = _label(record, text)
            head = "  " + head.lower()
        lines = text.splitlines() or [""]
        return "\n".join([f"{head:<{_WIDTH}}{lines[0]}"] + [" " * _WIDTH + line for line in lines[1:]])


class _Details(logging.Filter):
    """Drops, below ``"detailed"``, the INFO messages of `DETAIL_LOGGERS`."""

    def __init__(self, detailed: bool):
        super().__init__()
        self.detailed = detailed

    def filter(self, record: logging.LogRecord) -> bool:
        return self.detailed or record.levelno != logging.INFO or record.name not in DETAIL_LOGGERS


def _monitor(level: str, every, show) -> Monitor | None:
    """The `Monitor` of ``every`` and ``show`` (None without ``every``), checked."""
    if every is None:
        if show is not None:
            raise ValueError("log: show= chooses what the lines of every= show; give every=N too (a line every N "
                             "increments or time steps)")
        return None
    if isinstance(every, bool) or not isinstance(every, numbers.Integral) or every < 1:
        raise ValueError(f"log: every must be an integer >= 1 (a line every N increments or time steps), got {every!r}")
    every = int(every)                                     # a NumPy integer too
    if level not in ("normal", "detailed"):
        raise ValueError(f"log: the lines of every= are steps of the analyses, which level {level!r} does not show; "
                         "give 'normal' or 'detailed'")
    if show is None:
        show = SHOWN_BY_DEFAULT
    elif isinstance(show, str):
        show = (show,)
    if not isinstance(show, Sequence) or not show or not all(isinstance(name, str) for name in show):
        raise ValueError(f"log: show is one or several of {SHOWN}, got {show!r}")
    unknown = [name for name in show if name not in SHOWN]
    if unknown:
        raise ValueError(f"log: show={unknown} unknown; choose among {SHOWN}")
    return Monitor(every, tuple(name for name in SHOWN if name in show))


def log(level: str = "normal", file: str | PathLike | None = None, *, console: bool = True,
        stream: TextIO | None = None, every: int | None = None, show=None) -> None:
    """Show the messages of dyna_jax, one short block per step of a computation.

    Sets the logger ``dyna_jax`` only: the messages of JAX, of XLA and of the other libraries stay as they are, and the
    root logger is left alone (so ``logging.basicConfig`` is not needed, and does not wake JAX up). Without a call, the
    library writes nothing. A second call replaces the first (its ``every`` too).

    Parameters
    ----------
    level : ``"quiet"`` (the warnings and the errors alone), ``"normal"`` (the default: the journal, a line per
        step of a computation: the file read, the model, the contact, the analysis, its table while it runs, its
        end; lines of at most `WIDTH` columns), ``"detailed"`` (also the details: the solvers in full, the sparse
        factorizations and their cost, the cuDSS library, the backward errors of the modes, the stiffnesses of the
        pairs, the cards of a file that are not read), or ``"off"``: the state before the first call (nothing
        written, the logger as it was).
    file : a path: the same lines are also written there (appended, UTF-8).
    console : ``False`` writes no line to ``stream``, for ``file`` alone (refused without ``file``: nothing would show).
    stream : where the lines go, ``sys.stderr`` by default (looked up at each call).
    every : an integer N >= 1: while a static analysis (its increments) or a transient
        analysis (its time steps: generalized-alpha, central differences) runs, one line every N of them, the first,
        then the (1 + N)-th, the (1 + 2N)-th..., numbered from 1 in each analysis (a static of one increment: one
        line). A step that fails is always written, with its last residuals, at WARNING. Under ``jax.vmap``, one
        line per case, ``case i of n``; under ``jax.grad`` the lines of the forward pass alone (none again in the
        reverse one). Needs ``"normal"`` or ``"detailed"``. None (the default): the journal of ``"normal"`` and
        ``"detailed"`` (task MD7), a table while an analysis runs: in statics a row per Newton iteration (the
        predictor the first; a row per increment for the multipliers of ``"lagrange"`` and ``"augmented"``, large
        strains and a reduced model), its residual, its correction max|du| / max|u|, the statuses of
        the pairs and the time elapsed; in a transient a row where the time crosses each hundredth of its span (about
        100 rows, the first step too), its t, its step, its Newton iterations, the time elapsed and left; under
        ``jax.vmap`` one row for the batch, the case of the largest residual (the latest in time). Its warnings, once
        per cause and per analysis: a residual that grows over two iterations after the whole steps of the damped
        Newton, an increment near ``max_steps``, an increment or a step that does not converge
        (its last residual). With ``"quiet"`` or without a call, nothing of it is compiled. The journal follows the
        rule of `logging`: it is on where the level of the logger ``dyna_jax.analysis.steps`` lets its INFO through
        (``isEnabledFor(logging.INFO)``, that of ``dyna_jax`` inherited), whatever the handlers that would write it:
        the level decides, not the handler (a logger at INFO with no handler of its own compiles the rows too).
    show : what the lines show, one or several of ``"iterations"`` (the Newton steps; in statics with a contact of
        method ``"augmented"``, also the updates of its multipliers), ``"residual"`` (the largest force out of balance
        on the free dofs, in force units: of the equilibrium of the increment, of the equation of the step of
        generalized-alpha; none in central differences, which solve nothing), ``"contact"`` (the largest
        penetration, ``max(0, -gap)``, and the pairs open, stuck and sliding of every contact, those of
        ``ContactState``), ``"energy"`` (statics: the strain energy, and the energy of the contact springs;
        transient: the kinetic, strain, contact and numerical energies of ``TransientResult.energy``). By default
        all but ``"energy"``; a column that an analysis has not (the contact of a structure without one) is left
        out. The columns are aligned, in the order of `SHOWN`.

    The lines of dyna_jax do not go on to the handlers of the root logger while this is on (they would be written
    twice). A handler put on ``dyna_jax`` itself (``the app``) is left as it is and receives the records of the
    level chosen here; each line of ``every`` is a record of the logger ``dyna_jax.analysis.steps``, its values in
    full precision in ``record.monitored`` (a dict).

    ``logging.basicConfig(level=logging.INFO)`` (or a handler of the application at INFO) shows the same records,
    the journal's rows included, in its own format; at DEBUG, the details.

    **When it is read.** ``every`` and ``show`` are read when an analysis is traced: a call of `static_analysis` or
    `transient_analysis` from Python compiles again after a change of them (they are static arguments of its
    compiled parts), but a function of yours under ``jax.jit`` keeps what it was traced with: call ``log`` before
    tracing it, or trace it again: a new function under ``jax.jit`` (a new ``lambda`` or ``def``), or
    ``jax.clear_caches()``; a new ``jax.jit`` of the same function takes its trace from the cache of JAX, and writes
    no line. Each line costs one round trip to the host (about 0.5 ms on a loaded CPU, 0.35 ms from the GPU, whatever
    it shows) and its columns (on a reduced model, products by its dense matrices); the steps not written cost nothing
    on the CPU (a ``lax.cond`` on the step), about 0.03 ms each in a transient on the GPU: take N so that N steps take
    much longer than a line (decision ``2026-12-15-solver-monitoring``, its figures).

        dj.log("normal", every=10, show=["residual", "contact"])   # a line every 10 increments or steps
        result = dj.analysis.static_analysis(structure, None, {"press.y": -1e6 * t})
    """
    if not isinstance(level, str) or level not in (*LEVELS, "off"):
        raise ValueError(f"log: level must be one of 'quiet', 'normal', 'detailed' or 'off', got {level!r}")
    if level != "off" and not console and file is None:
        raise ValueError("log: console=False without file= writes nowhere, the warnings included; give file=")
    monitor = None if level == "off" and every is None and show is None else _monitor(level, every, show)
    logger = logging.getLogger(_LOGGER)
    handlers = []
    if level != "off":                  # the file is opened first: a path that fails leaves the former state as it is
        if file is not None:
            handlers.append(logging.FileHandler(file, encoding="utf-8"))
        if console:
            handlers.insert(0, logging.StreamHandler(stream if stream is not None else sys.stderr))
    for handler in _installed:
        logger.removeHandler(handler)
        if isinstance(handler, logging.FileHandler):
            handler.close()
    _installed.clear()
    _MONITOR[0] = monitor
    if level == "off":
        if _before:
            logger.setLevel(_before.pop("level"))
            logger.propagate = _before.pop("propagate")
        return
    if not _before:
        _before.update(level=logger.level, propagate=logger.propagate)
    for handler in handlers:
        handler.setFormatter(_Format(level == "detailed"))
        handler.addFilter(_Details(level == "detailed"))
        logger.addHandler(handler)
        _installed.append(handler)
    logger.setLevel(LEVELS[level])
    logger.propagate = False
