"""``python -m verification [--tier fast|slow|report|all] [--case NAME ...] [--kind KIND] [--out DIR]``: run
the cases of the registry and write ``verification-<device>.md`` and ``.json`` in DIR (default
``verification/results/``). ``--kind cross-code`` keeps the comparisons to other codes, writes
``verification-cross-code-<device>.md`` and adds the sections of the cases covered by a test and of those not
comparable yet. Exit 1 when a verified quantity fails. As ``bench/``, it sets ``JAX_PLATFORMS=cpu`` (unless given)
before importing JAX; on a GPU: ``JAX_PLATFORMS=cuda,cpu python -m verification``."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse                                                        # noqa: E402
import dataclasses                                                     # noqa: E402
import json                                                            # noqa: E402
import logging                                                         # noqa: E402
import sys                                                             # noqa: E402
from pathlib import Path                                               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_log = logging.getLogger("verification")


def _format(row) -> str:
    tolerance = "-" if row.tolerance is None else f"{row.tolerance:.2g}"
    verdict = {None: "reported", True: "pass", False: "FAIL"}[row.passed]
    return (f"| {row.case} | {row.quantity} | {row.reference:.6g} {row.unit} ({row.source}) | {row.value:.6g} | "
            f"{row.error:+.3e} | {tolerance} | {verdict} | {row.level} ({row.tier}) | {row.seconds:.1f} s |")


def report(rows, device: str, others=()) -> str:
    """The report as Markdown: one table, then the notes of the known gaps; ``others``: the cases without a run, in
    two sections (covered by a test, not comparable yet)."""
    from verification.registry import SOURCES

    head = "| case | quantity | reference (source) | dyna_jax | gap | tolerance | verdict | level | time |"
    lines = [f"# Verification report ({device})", "", head, "|---|---|---|---|---|---|---|---|---|"]
    lines += [_format(row) for row in rows]
    grouped = {}
    for row in rows:
        if row.note:
            grouped.setdefault((row.case, row.note), []).append(row.quantity)
    if grouped:
        lines += ["", "## Notes on the gaps", ""]
        for (case, note), quantities in grouped.items():
            lines.append(f"- {case} ({', '.join(dict.fromkeys(quantities))}): {note}")
    covered = [case for case in others if case.covered_by]
    if covered:
        lines += ["", "## Covered by the tests", "", "| case | compared | test | figure of its test |",
                  "|---|---|---|---|"]
        for case in covered:
            notes = " ".join(ref.note for ref in case.references.values())
            lines.append(f"| {case.name} | {case.title} | `{case.covered_by}` | {notes} |")
    pending = [case for case in others if case.pending]
    if pending:
        lines += ["", "## Not comparable yet", ""]
        lines += [f"- {case.name} ({case.title}): {case.pending}" for case in pending]
    used = sorted({row.source for row in rows} | {ref.source for case in others for ref in case.references.values()})
    lines += ["", "## Sources", ""] + [f"- {key}: {SOURCES[key]}" for key in used]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m verification", description=__doc__)
    parser.add_argument("--tier", choices=("fast", "slow", "report", "all"), default="all")
    parser.add_argument("--case", action="append", default=None, metavar="NAME")
    parser.add_argument("--kind", default=None, help="only the cases of this kind (cross-code: the comparisons to "
                                                     "ANSYS, Abaqus and hytwin_solver)")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args(argv)
    import jax

    jax.config.update("jax_enable_x64", True)
    from verification.registry import cases, evaluate, missing_needs, validate

    chosen = cases()
    unknown = sorted(set(args.case or ()) - {case.name for case in chosen})
    if unknown:
        parser.error(f"unknown case(s) {unknown}; the cases are {sorted(case.name for case in chosen)}")
    rows, others = [], []
    for case in chosen:
        if args.case and case.name not in args.case or args.kind and case.kind != args.kind:
            continue
        validate(case)
        if case.run is None:
            others.append(case)
            continue
        if missing_needs(case):
            _log.warning("%s skipped: set %s", case.name, ", ".join(missing_needs(case)))
            continue
        for level in case.levels:
            if args.tier in ("all", level.tier):
                _log.info("%s / %s", case.name, level.name)
                rows += evaluate(case, level)
    device = jax.default_backend()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"verification-{args.kind}-{device}" if args.kind else f"verification-{device}"
    (out / f"{stem}.md").write_text(report(rows, device, others))
    (out / f"{stem}.json").write_text(json.dumps([dataclasses.asdict(row) for row in rows], indent=1))
    failed = [row for row in rows if row.passed is False]
    for row in failed:
        _log.error("FAIL %s/%s %s: gap %+.3e > %g", row.case, row.level, row.quantity, row.error, row.tolerance)
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
