"""The time of each test file (or of each test), read from a JUnit report of pytest (``--junitxml``).

    python -m pytest -q --slow -p no:cacheprovider --junitxml=report.xml        # a serial --full run
    python tools/test_durations.py report.xml > tools/test_durations.json
    python tools/test_durations.py --tests report.xml                           # per test

A test's time is the ``time`` of its ``testcase``: setup, call and teardown (pytest's default
``junit_duration_report = total``), so a module fixture counts in the first test that uses it. A file's time is
the sum over its tests. The output is a JSON object, longest first, in seconds to 0.1 s: ``{"tests/test_hertz.py":
1234.5, ...}``, or with ``--tests`` ``{"tests/test_hertz.py::test_a[1]": 12.3, ...}``.

The file of a test is the ``file`` attribute of its ``testcase`` when the report has one (``junit_family =
xunit1``), else its ``classname`` (``tests.exchange.test_deck.TestCards``) up to the last part named as a test
module (``test_*``, ``*_test``). A group that pytest-xdist appended to the name (``test_a@render``) is dropped.

``tests/conftest.py`` reads ``tools/test_durations.json`` to start the longest test modules first in several
processes (decision docs/decisions/2026-11-28-parallel-check.md).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

MODULE = re.compile(r"test_\w*|\w+_test")


def file_of(testcase: ET.Element) -> str:
    """The path of the file of a ``testcase``, from the root of the run."""
    if testcase.get("file"):
        return testcase.get("file")
    parts = (testcase.get("classname") or testcase.get("name", "")).split(".")
    for end in range(len(parts), 0, -1):
        if MODULE.fullmatch(parts[end - 1]):
            return "/".join(parts[:end]) + ".py"
    return "/".join(parts)


def id_of(testcase: ET.Element) -> str:
    """The pytest id of a ``testcase``: its file, its classes, its name without an xdist group."""
    path = file_of(testcase)
    classes = (testcase.get("classname") or "").split(".")[len(Path(path).with_suffix("").parts):]
    name = testcase.get("name", "")
    if name.rfind("@") > name.rfind("]"):                      # xdist's "@<group>", not an "@" in a parameter
        name = name[:name.rfind("@")]
    return "::".join([path, *classes, name])


def durations(report: Path, per_test: bool = False) -> dict[str, float]:
    """Seconds per file (or per test with `per_test`), longest first, rounded to 0.1 s."""
    total: dict[str, float] = defaultdict(float)
    for testcase in ET.parse(report).getroot().iter("testcase"):
        key = id_of(testcase) if per_test else file_of(testcase)
        total[key] += float(testcase.get("time") or 0.0)
    return {key: round(seconds, 1) for key, seconds in sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("report", type=Path, help="JUnit XML report of pytest (--junitxml)")
    parser.add_argument("--tests", action="store_true", help="the time of each test, not of each file")
    args = parser.parse_args(argv)
    json.dump(durations(args.report, args.tests), sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
