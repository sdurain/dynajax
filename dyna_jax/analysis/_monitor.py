"""The lines of the steps of the analyses while they run, every N increments or time steps: ``dj.log(every=N,
show=...)`` (task MD4, decision ``docs/decisions/2026-12-15-solver-monitoring.md``).

    Static      increment  1/40  Newton   3  residual 1.234e-09  penetration 2.100e-07  open     31  stuck    395  ...
    Transient   step      10  t 1.000000e-03  Newton   2  residual 3.412e-08  kinetic  1.2345e+00  ...

The analyses read the settings of `dj.log` (`current`, a `_messages.Monitor` or None) where they are traced, and pass
them on as a static argument of their compiled parts: None, and nothing of this module is in their programs (those of
before the task, operation for operation). With them, each step asks `told` for its line: a ``lax.cond`` on its
number (and on its failure), its predicate one for the cases of a ``jax.vmap`` (``equinox.internal.unvmap_any``), so
that the steps not written never cross to the host and compute none of their columns; the steps written compute their
columns in the branch and send them in one host callback (`_devices.callback`, ``vmap_method="expand_dims"``: one
callback for the cases of a batch, never one per case, the trap ``rappel-debug-vmap``). The callback returns 0, a
token that the step folds into its result (``jnp.where(token == 0, x, nan)``, bit for bit x): a callback whose result
served nothing would be dropped by XLA.

**The reverse mode writes nothing again.** The increments of a static analysis are a rematerialized ``lax.scan``: its
policy saves the token (`policy`, ``jax.checkpoint_policies.save_only_these_names``), so that the reverse pass of
``jax.grad`` does not run the callback again. The time steps of Diffrax are run again by its adjoint
(``RecursiveCheckpointAdjoint``: from its checkpoints, in the reverse pass): each analysis opens a run on the host
(`opened`, one ``io_callback`` per execution, before the steps), its number carried by the steps, and the host writes a
step of a case only once in a run (`_written`), a failure once per case: the steps made again are silent (they still
cross to the host, every N steps only). The host keeps the last `_RUNS` runs (256): a program that opens more runs
between a step and the reverse pass that makes it again (``jax.lax.map`` of more than 256 transients under ``jax.grad``)
writes the lines of the oldest again.

**Under ``jax.lax.map``** the cases are steps of a loop, not a batch: their lines carry no number of case (each case
is a run of its own).

**The journal (task MD7, decision ``docs/decisions/2026-12-15-run-log.md``).** Without ``every``, wherever the INFO of
the logger ``dyna_jax.analysis.steps`` is shown when an analysis is traced (``dj.log()``, ``"normal"`` or
``"detailed"``; ``logging.basicConfig(level=logging.INFO)``; an application's handler at INFO), `current` gives
`_messages.JOURNAL`: rows of a table under a header written once per run, the time elapsed since the run opened
(`opened`, which every analysis of the journal calls) at the right:

    Static      1 increment, damped Newton (friction), tol 1e-10, at most 50 iterations, PARDISO on cpu
                incr    iter   residual  correction  open/stuck/sliding     elapsed
                1/1        1   4.39e+04    1.00e+00  441/0/0                   48 s
                1/1        2   1.88e+00    6.36e-02  212/0/229           1 min 15 s

a row per Newton iteration of the equilibrium of an increment of a structure (`analysis.static._Watched`), per increment
elsewhere (Lagrange multipliers, the augmented Lagrangian, a reduced model),
about a hundred rows over a transient (a row where the time crosses a hundredth of the analysis, with its step, its
Newton iterations and the time left, estimated from the pace since the first row). Under ``jax.vmap`` one row per step
for the batch, that of its case with the largest residual (statics) or the latest in time (transients). The host reads
the rows as they come (`_alarms`) and writes a WARNING once per cause and per run: a residual that grows over two
iterations, an increment or a step whose Newton nears its ``max_steps``. A level that
hides the INFO (``"quiet"``, none) keeps the programs of before.
"""
from __future__ import annotations

import itertools
import logging
import math
import threading
import time
from collections import OrderedDict
from functools import partial

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np
from jax.ad_checkpoint import checkpoint_name

from dyna_jax import _messages
from dyna_jax.linalg import _devices
from dyna_jax.model import contact as _contact

#: The logger of the lines (its own: those of the analyses keep their counts, `tests/test_messages.py`).
_log = logging.getLogger("dyna_jax.analysis.steps")
#: The name of the token in a rematerialized ``scan`` (`policy`).
NAME = "dyna_jax.monitor"
#: What a callback says it does (`_devices.host`).
_WHAT = "the lines of the steps of dj.log(every=)"
#: The label and the format of each column (``{}`` its value), and whether it is an integer.
_COLUMNS = {
    "t": ("t", "{:<12.6e}", False),
    "newton": ("Newton", "{:>3d}", True),
    "updates": ("updates", "{:>3d}", True),
    "residual": ("residual", "{:>9.3e}", False),
    "penetration": ("penetration", "{:>9.3e}", False),
    "open": ("open", "{:>6d}", True),
    "stuck": ("stuck", "{:>6d}", True),
    "sliding": ("sliding", "{:>6d}", True),
    "kinetic": ("kinetic", "{:>11.4e}", False),
    "strain": ("strain", "{:>11.4e}", False),
    "springs": ("springs", "{:>11.4e}", False),
    "numerical": ("numerical", "{:>11.4e}", False),
    "dt": ("dt", "{:>11.4e}", False),
    "correction": ("correction", "{:>9.3e}", False),
}
#: The columns that a line carries for the host and does not show: the instants of the start and of the end of a
#: transient (the time left of the journal, `_left`).
_HIDDEN = ("start", "end")
#: The runs of the host (`opened`): their numbers, and per run the last step written of each case, the
#: last `_RUNS` runs kept.
_RUNS = 256
_runs = itertools.count(1)
_written: OrderedDict = OrderedDict()
_lock = threading.Lock()


def current():
    """The settings of `dj.log` (``every``, ``show``: a `_messages.Monitor`); without ``every``, `_messages.JOURNAL`
    where the INFO of the rows is shown (task MD7), else None: read where an analysis is traced, passed to its compiled
    parts as a static argument. Without the CPU platform of JAX (``JAX_PLATFORMS=cuda``) there is no journal (its
    rows are host callbacks): an INFO says so once in the process (`_NO_CPU`); the lines of ``every`` say what to
    set."""
    given = _messages._MONITOR[0]
    if given is not None:
        return given
    if not _log.isEnabledFor(logging.INFO):
        return None
    if _devices._cpu():
        return _messages.JOURNAL
    with _lock:
        said, _said_no_cpu[0] = _said_no_cpu[0], True
    if not said:
        logging.getLogger("dyna_jax.analysis").info(_NO_CPU)
    return None


#: The INFO of an analysis traced at "normal" without the CPU platform of JAX (`current`), once in the process.
_NO_CPU = ("no journal of the steps without the CPU platform of JAX (JAX_PLATFORMS=cuda): its rows are host "
           "callbacks; JAX_PLATFORMS=cuda,cpu writes them")
_said_no_cpu = [False]


def journal(monitor) -> bool:
    """Whether ``monitor`` is the journal (`_messages.JOURNAL`), not the lines of ``every``."""
    return monitor is not None and monitor.journal


def policy(monitor):
    """The policy of the ``jax.checkpoint`` of a ``scan`` of increments: None without ``monitor`` (that of before),
    else one that saves the tokens of `told` (`NAME`), so that the reverse pass does not write their lines again."""
    return None if monitor is None else jax.checkpoint_policies.save_only_these_names(NAME)


def numbered(n: int):
    """The numbers 1 to ``n`` of the increments of a ``scan`` (int32), its second input beside the path."""
    return jnp.arange(1, n + 1, dtype=jnp.int32)


def contact_columns(contact) -> list:
    """The columns of a `model.ContactState` (every contact): the largest penetration max(0, -gap), and the pairs
    open, stuck and sliding (`model.contact.STATUSES`)."""
    status = contact.status
    return [("penetration", jnp.max(jnp.maximum(-contact.gap, 0.0), initial=0.0)),
            ("open", jnp.sum(status == _contact.OPEN)), ("stuck", jnp.sum(status == _contact.STUCK)),
            ("sliding", jnp.sum(status == _contact.SLIDING))]


def residual(r):
    """The column ``"residual"`` of the residual ``r`` on the free unknowns: its largest entry in absolute value."""
    return jnp.max(jnp.abs(r), initial=0.0)


def opened():
    """The number of a new run (int32, one ``io_callback`` per execution, before the steps; never batched): the steps
    of a run are written once per case (`_written`), so that those that the adjoint of Diffrax makes again are
    silent. An ``io_callback`` after `_devices.host`, not `_devices.callback`: a pure callback without argument may
    be merged by XLA with another, and two analyses of one program would share a run."""
    from jax.experimental import io_callback
    _devices.host(_WHAT)
    return io_callback(_open, jax.ShapeDtypeStruct((), jnp.int32), ordered=False)


def _open():
    with _lock:
        run = next(_runs)
        _written[run] = {"began": time.perf_counter()}
        while len(_written) > _RUNS:
            _written.popitem(last=False)
    return np.asarray(run, np.int32)


#: The places of the head of a packed line (`told`): the number of the step, its iteration (the rows of the Newton
#: iterations of the journal; 0: none), due, failed, the run (0: none); its columns after them.
_HEAD = 5


def told(monitor, what: str, number, columns, *, total: int | None = None, failed=None, live=None, run=None,
         due=None, iteration=None, limit: int | None = None):
    """The token (int32, 0) of the line of a step: written where the step ``number`` (int, from 1; None: no number,
    the line of a failure alone) is due, the first and every ``monitor.every``-th after it, or where ``due`` when it
    is given (a boolean: the rows of the journal; False, the failures alone), and ``live`` (under ``jax.vmap``, False
    for a case whose time is done); or where ``failed`` (at WARNING, always). ``what`` the head of the line (``"static
    analysis"``, ``"transient analysis"``); ``columns()`` the list of its ``(name, value)`` (names of `_COLUMNS`,
    scalars), computed in the branch of the steps written only; ``total`` the number of steps when it is known
    (``increment 3/40``); ``run`` the number of `opened` where the steps may be made again (Diffrax, the
    rematerialized increments under ``jax.grad``, and a case stopped under ``jax.vmap``): a step written once per case,
    a failure once per case (numbered or not). With the journal (``monitor.journal``) the line is a row of its table
    (`_row`), ``iteration`` the Newton iteration of the row in its increment (None: a row per increment or step) and
    ``limit`` the most iterations of an increment or a step (`_alarms`)."""
    ask = jnp.zeros((), bool)
    if number is not None:
        number = jnp.asarray(number, jnp.int32)
        due = (number - 1) % monitor.every == 0 if due is None else jnp.asarray(due, bool)
        if live is not None:
            due = due & live
        ask = due
    else:
        due = jnp.zeros((), bool)
    if failed is not None:
        ask = ask | failed

    def write():
        named = columns()
        names = tuple(name for name, _ in named)
        zero = jnp.zeros((), jnp.float64)
        head = [zero if number is None else number.astype(jnp.float64),
                zero if iteration is None else jnp.asarray(iteration).astype(jnp.float64), due.astype(jnp.float64),
                zero if failed is None else failed.astype(jnp.float64),
                zero if run is None else run.astype(jnp.float64)]
        packed = jax.lax.stop_gradient(jnp.stack(head + [jnp.asarray(value, jnp.float64) for _, value in named]))
        host = partial(_write, what, names, total, number is not None, monitor.journal, limit)    # one transfer
        return _devices.callback(_WHAT, host, jax.ShapeDtypeStruct((), jnp.int32), packed, vmap_method="expand_dims")

    return checkpoint_name(jax.lax.cond(eqxi.unvmap_any(ask), write, lambda: jnp.zeros((), jnp.int32)), NAME)


def _write(what: str, names: tuple, total, numbered: bool, journal: bool, limit, packed):
    """The host side of `told`: one line per case due or failed (``packed`` [..., `_HEAD` + columns], its leading axes
    those of the batch: the number of the step, its iteration, due, failed, the run (0: none), then the columns), at
    INFO, a failure at WARNING; in a run, a step (an iteration of a step) written once per case and a failure once per
    case. The journal writes one row for a batch (`_row`). Returns zeros of the shape of the batch."""
    packed = np.asarray(packed, np.float64)
    batch = packed.shape[:-1]
    rows = packed.reshape(-1, packed.shape[-1]).tolist()        # Python floats: a line formats 3 times faster
    cases = len(rows) if batch else 0
    seen = None
    if rows and rows[0][4]:
        with _lock:
            seen = _written.setdefault(int(rows[0][4]), {})
    kept = []
    for case, row in enumerate(rows):
        number, due, failed = row[0], bool(row[2]), bool(row[3])
        if not (due or failed):
            continue
        key = (number, row[1])                  # (the step, its iteration): the order in which they come
        if seen is not None:
            with _lock:
                if failed:                  # once per case, numbered or not: a case stopped under vmap makes its
                    if ("failed", case) in seen:    # steps again from its state (the next number too), as the
                        continue                    # adjoint does
                    seen["failed", case] = True
                elif numbered and seen.get(case, (0, 0)) >= key:     # made again by the adjoint: written already
                    continue
                if numbered:
                    seen[case] = max(seen.get(case, (0, 0)), key)
        if failed and journal:
            _failure(what, names, total, row, case if cases else None, cases)
        elif failed or not journal:
            text, values = _line(what, names, total, numbered, row, case if cases else None, cases)
            if failed:
                _log.warning("%s (failed)", text, extra={"monitored": {**values, "failed": True}})
            else:
                _log.info("%s", text, extra={"monitored": values})
        else:
            kept.append((case, row))
    if kept:
        _row(what, names, total, limit, kept, cases, seen)
    return np.zeros(batch, np.int32)


#: The columns of the rows of the journal (`_row`): their header, their width (right-aligned but the first ones)
#: and their format; the time elapsed and the time left are the host's.
_TABLE = {
    "number": ("incr", 7), "step": ("step", 13), "case": ("case", 8), "iteration": ("iter", 5),
    "newton": ("iter", 5), "t": ("t", 12), "dt": ("dt", 11), "residual": ("residual", 11),
    "correction": ("correction", 12),
    "contact": ("open/stuck/sliding", 20), "elapsed": ("elapsed", 12), "left": ("left", 14),
}


def _row(what: str, names: tuple, total, limit, kept: list, cases: int, seen) -> None:
    """The row of the journal of the cases ``kept`` (``(case, packed row)``, those due and not written yet): one row,
    under a batch that of the case with the largest residual (the statics) or the latest in time (a transient), the
    case named; the header of the table first, once per run (``seen``, the host's record of the run; none: at the
    first step); then the alarms it raises (`_alarms`)."""
    values = [dict(zip(names, row[_HEAD:]), step=int(row[0]), case=case, iteration=int(row[1]) or None)
              for case, row in kept]
    static = what.startswith("static")
    if static and "residual" in names:
        chosen = max(values, key=lambda v: v["residual"] if math.isfinite(v["residual"]) else math.inf)
    elif "t" in names:
        chosen = max(values, key=lambda v: v["t"])
    else:
        chosen = values[0]
    began = None if seen is None else seen.get("began")
    now = time.perf_counter()
    elapsed = None if began is None else now - began
    shown = ["number" if static else "step"] + (["case"] if cases else [])
    shown += ["iteration"] if chosen["iteration"] is not None else []
    # the column of the Newton iterations where the model gives them ("newton", a static choice of its analysis: one
    # header over the run), not beside those of the rows of the iterations; a transient shows neither residual nor
    # contact in its rows (its WARNING of a failure reads them: `_failure`)
    shown += [name for name in ("t", "dt", "newton", "residual", "correction")
              if name in names and not (name == "newton" and chosen["iteration"] is not None) and
              (static or name not in ("residual", "correction"))]
    shown += ["contact"] if "open" in names and static else []
    shown += ["elapsed"] + (["left"] if "start" in names else [])
    widths = _widths(total, cases, chosen if "contact" in shown else None)
    if seen is not None:                    # those of the first row of the run: one header
        with _lock:
            widths = seen.setdefault(("widths", tuple(shown)), widths)
    texts = []
    for name in shown:
        width = widths.get(name, _TABLE[name][1])
        if name in ("number", "step"):
            cell = f"{chosen['step']}" + (f"/{total}" if total is not None else "")
            texts.append(f"{cell:<{width}}")
            continue
        if name == "case":
            cell = f"{chosen['case'] + 1}/{cases}"
        elif name == "iteration":
            cell = f"{chosen['iteration']}"
        elif name == "contact":
            cell = "/".join(_integer(chosen[key]) for key in ("open", "stuck", "sliding"))
            texts.append(f"  {cell:<{width - 2}}")
            continue
        elif name == "elapsed":
            cell = "-" if elapsed is None else _messages.took(elapsed)
        elif name == "left":
            cell = _left(elapsed, chosen, seen)
        elif name == "newton":
            cell = _integer(chosen[name])
        elif name in ("t", "dt"):
            cell = f"{chosen[name]:.4e}"
        else:
            cell = f"{chosen[name]:.2e}"
        texts.append(f"{cell:>{width}}")
    key = (what, tuple(shown))
    first = seen is None and chosen["step"] == 1 and (chosen["iteration"] or 1) == 1
    if seen is not None:
        with _lock:
            first = seen.get("header") != key
            seen["header"] = key
    if first:
        header = [f"{_TABLE[name][0]:<{widths.get(name, _TABLE[name][1])}}" if name in ("number", "step") else
                  (f"  {_TABLE[name][0]:<{widths.get(name, _TABLE[name][1]) - 2}}" if name == "contact" else
                   f"{_TABLE[name][0]:>{widths.get(name, _TABLE[name][1])}}") for name in shown]
        _log.info("%s: %s", what, "".join(header).rstrip(), extra={"monitored": None})
    monitored = {**{k: v for k, v in chosen.items()}, "elapsed": elapsed}
    _log.info("%s: %s", what, "".join(texts).rstrip(), extra={"monitored": monitored})
    _alarms(what, total, limit, values, seen)


def _widths(total, cases: int, chosen) -> dict:
    """The widths of the columns that grow with the size of the analysis, known before its loop and the same at every
    row of a run (the independent review of MD7: "incr" overflowed past 1000 increments, the statuses past 99 999
    pairs): the increment or the step (``total``), the case (``cases``) and the statuses of the pairs (their number,
    open + stuck + sliding of the row ``chosen``; None: no contact column); at least those of `_TABLE`."""
    out = {}
    if total is not None:
        out["number"] = max(_TABLE["number"][1], len(f"{total}/{total}") + 2)
        out["step"] = max(_TABLE["step"][1], len(f"{total}/{total}") + 2)
    if cases:
        out["case"] = max(_TABLE["case"][1], len(f"{cases}/{cases}") + 2)
    if chosen is not None:
        pairs = sum(chosen[key] for key in ("open", "stuck", "sliding"))
        if math.isfinite(pairs):
            out["contact"] = max(_TABLE["contact"][1], 3 * len(str(int(round(pairs)))) + 2 + 4)
    return out


def _failure(what: str, names: tuple, total, row, case, cases: int) -> None:
    """The WARNING of the journal for the step ``row`` that failed (a packed row, ``case`` of ``cases`` or None): the
    increment or the time, its iteration, its last residual and the statuses of its pairs; the error of the analysis
    follows it."""
    values = dict(zip(names, row[_HEAD:]), step=int(row[0]), case=case, iteration=int(row[1]) or None, failed=True)
    if what.startswith("static"):
        place = f"increment {values['step']}" + (f"/{total}" if total is not None else "")
    else:
        place = f"the step to t = {values['t']:.4e}" if "t" in values else f"step {values['step']}"
    facts = []
    steps = values["iteration"] if values["iteration"] is not None else values.get("newton")
    if steps is not None and math.isfinite(steps):
        facts.append(f"iteration {int(steps)}")
    if values.get("residual") is not None:
        facts.append(f"residual {values['residual']:.2e}")
    if "open" in values:
        facts.append("open/stuck/sliding " + "/".join(_integer(values[key]) for key in ("open", "stuck", "sliding")))
    head = what if case is None else f"{what}, case {case + 1} of {cases}"
    _log.warning("%s: %s does not converge (%s)", head, place, ", ".join(facts) or "no residual",
                 extra={"monitored": values})


def _integer(value) -> str:
    return str(int(round(value))) if math.isfinite(value) else "-"


def _left(elapsed, values, seen) -> str:
    """The time left of a transient, estimated from the pace since its first row (the time elapsed and the time of the
    analysis done since then: the first step, which holds the start of the run, aside); ``"-"`` at the first row."""
    start, end, t = values.get("start"), values.get("end"), values.get("t")
    if elapsed is None or seen is None or None in (start, end, t) or not t > start or not end > start:
        return "-"
    with _lock:
        before, then = seen.setdefault(("first row", values["case"]), (elapsed, t))
    if not t > then:
        return "-"
    return "~" + _messages.took((elapsed - before) * max(end - t, 0.0) / (t - then))


def _alarms(what: str, total, limit, values: list, seen) -> None:
    """The WARNINGs of the rows ``values`` (task MD7), each once per cause and per run (``seen``): a residual that grows
    over two iterations of an increment after its whole steps (from the row ``WHOLE_STEPS`` + 1, that after the last
    whole step: the independent review of MD7), an increment (its iteration) or a time step (its Newton) that nears
    ``limit``. No alarm of the time step: the steps of the rows are those of the path (the
    structural schemes, `analysis._transient_system._Balanced`), never cut; a solver of Diffrax, which chooses its own,
    has no rows."""
    if seen is None:
        return
    from dyna_jax.analysis.static import WHOLE_STEPS        # loaded already: the analyses call this module
    for value in values:
        number, iteration = value["step"], value["iteration"]
        place = f"increment {number}" + (f"/{total}" if total is not None else "") if what.startswith("static") \
            else f"the step to t = {value.get('t', math.nan):.4e}"
        residual = value.get("residual")
        said = []
        with _lock:
            # the residuals of the iterations after the whole steps of the damped Newton alone: the row 1 is the
            # predictor's point, and the first WHOLE_STEPS steps are taken whole (`static._DampedNewton`), free to
            # raise the residual on the way to a root (a sliding friction: 3.4e-01, 1.9, 23, 12, 6e-03, ... 5.4e-15)
            if iteration is not None and iteration > WHOLE_STEPS and residual is not None and math.isfinite(residual):
                trail = seen.setdefault(("residuals", value["case"], number), [])
                trail.append(residual)
                del trail[:-3]
                if len(trail) == 3 and trail[0] < trail[1] < trail[2] and "grows" not in seen:
                    seen["grows"] = True
                    said.append(f"the residual grows over two iterations of {place} (iterations {iteration - 2} to "
                                f"{iteration}: {trail[0]:.2e} to {trail[2]:.2e}): check the supports (a body free to "
                                "move), the loads and the contact (its penalty, its gap), or take smaller increments "
                                "(a load path)")
            steps = iteration if iteration is not None else value.get("newton")
            if limit is not None and steps is not None and math.isfinite(steps) and limit >= 5 and \
                    steps >= max(3, math.ceil(0.8 * limit)) and "limit" not in seen:
                seen["limit"] = True
                said.append(f"{place} takes {int(steps)} Newton iterations, near its limit {limit} (max_steps): "
                            "raise max_steps, or take smaller " + ("increments (a load path)" if what.startswith(
                                "static") else "time steps (substeps)"))
        for text in said:
            _log.warning("%s: %s", what, text)


def _line(what: str, names: tuple, total, numbered: bool, row, case, cases: int) -> tuple:
    """The text of a line and its values (a dict, ``"step"`` and ``"case"`` among them, None when there is none)."""
    head = what if case is None else f"{what}, case {case + 1} of {cases}"
    values = {"step": int(row[0]) if numbered else None, "case": case}
    parts = []
    if numbered:
        number = int(row[0])
        if total is not None:
            width = len(str(total))
            parts.append(f"increment {number:>{width}d}/{total}" if what == "static analysis" else
                         f"step {number:>{width}d}/{total}")
        else:
            parts.append(f"step {number:>7d}")
    for name, value in zip(names, row[_HEAD:]):
        if name in _HIDDEN:
            continue
        label, form, integer = _COLUMNS[name]
        if integer and math.isfinite(value):
            value = int(round(value))
            values[name] = value
            parts.append(f"{label} {form.format(value)}")
        else:
            values[name] = float(value)
            parts.append(f"{label} {form.replace('d}', '}').format(float(value))}")
    if not numbered:
        parts[0] = f"the step to {parts[0]}"
    return f"{head}: " + "  ".join(parts), values
