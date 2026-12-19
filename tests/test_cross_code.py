"""The comparisons to other codes (`verification/cases_cross_code.py`, task T13.2): the deck of the bracket against the
export of hytwin_solver, the registry of the cross-code cases, its report, and the bracket on the GPU.

The cases themselves run through ``tests/test_verification.py`` (``fast`` and ``slow`` levels); their gaps are in their
`Level.measured`.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from verification.registry import cases, evaluate, validate

ROOT = Path(__file__).resolve().parents[1]
CROSS = {case.name: case for case in cases() if case.kind == "cross-code"}
pytestmark = pytest.mark.usefixtures("on_the_cpu")


def test_the_deck_of_the_bracket_is_the_one_hytwin_solver_read():
    """The deck that `write_bracket` writes today has the sha256 stored in ``tests/data/hytwin_bracket_reference.npz``;
    if not, the mesher changed: rerun ``oracle/export_hytwin_reference.py bracket`` (its header says how)."""
    from bracket import write_bracket

    with tempfile.TemporaryDirectory() as folder:
        digest = hashlib.sha256(write_bracket(Path(folder) / "bracket.inp").read_bytes()).hexdigest()
    stored = str(np.load(ROOT / "tests" / "data" / "hytwin_bracket_reference.npz")["sha256"])
    assert digest == stored, "the deck of write_bracket changed: rerun oracle/export_hytwin_reference.py bracket"


def test_every_case_covered_by_a_test_names_a_test_that_exists():
    """Each ``path::function`` of ``covered_by`` (several, separated by a comma) is a ``def`` of that file; a covered
    case or a pending one has neither run nor level, and carries a figure or a reason."""
    covered = [case for case in CROSS.values() if case.covered_by]
    assert len(covered) == 4 and any(case.pending for case in CROSS.values())
    for case in covered:
        for target in case.covered_by.split(","):
            path, function = (part.strip() for part in target.split("::"))
            assert re.search(rf"^def {function}\(", (ROOT / path).read_text(), re.M), f"{case.name}: {target}"
        assert all(ref.note for ref in case.references.values()), case.name


def test_a_case_without_a_run_is_not_evaluated_and_must_be_one_or_the_other():
    """`evaluate` refuses a case covered by a test or pending; `validate` refuses one that is both, one with a run
    and a pending reason, and a case with neither a run nor a reason."""
    import dataclasses

    covered = CROSS["hytwin-ex3-free"]
    with pytest.raises(ValueError, match="nothing to evaluate"):
        evaluate(covered, None)
    for bad, message in [(dataclasses.replace(covered, pending="why"), "exclusive"),
                         (dataclasses.replace(CROSS["hytwin-bracket"], pending="why"), "neither run nor levels"),
                         (dataclasses.replace(covered, covered_by=""), "needs a run")]:
        with pytest.raises(ValueError, match=message):
            validate(bad)


def test_the_report_of_the_cross_code_cases(tmp_path):
    """``python -m verification --kind cross-code --tier fast --out DIR`` in a subprocess: code 0, the table of the
    bracket (the ten frequencies and five more lines, all pass), then the sections "Covered by the tests" (the four
    cases) and "Not comparable yet" (the EX3 curves of Abaqus); the .json holds the rows."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    done = subprocess.run([sys.executable, "-m", "verification", "--kind", "cross-code", "--tier", "fast", "--out",
                           str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    text = (tmp_path / "verification-cross-code-cpu.md").read_text()
    assert sum(line.startswith("| hytwin-bracket |") for line in text.splitlines()) == 14
    assert "## Covered by the tests" in text and "## Not comparable yet" in text
    for name in ("hytwin-box", "hytwin-ex3-free", "ansys-pindisc-disc", "ansys-pindisc-bodies"):
        assert f"| {name} |" in text
    assert "abaqus-ex3-force-displacement" in text.split("## Not comparable yet")[1]
    rows = json.loads((tmp_path / "verification-cross-code-cpu.json").read_text())
    assert {row["case"] for row in rows} == {"hytwin-bracket"} and all(row["passed"] for row in rows)


@pytest.mark.gpu
def test_the_bracket_on_the_gpu_equals_the_cpu():
    """K and M assembled on the GPU against the CPU (1e-13), the ten clamped frequencies (the dense method on the GPU,
    3399 - BASE free dofs, under `DENSE_LIMIT`, against Lanczos on the CPU: 1e-9), the static displacement (Jacobi on
    the GPU against the factorization: 1e-7). Measured on 2026-12-11 (V100S idle, host load average 21): all
    three pass at these tolerances; first / warm call in seconds, CPU then GPU: matrices 1.1 / 0.2 and 1.1 / 0.3,
    modes 0.8 / 0.5 and 1.1 / 0.4, static 1.3 / 0.8 and 1.7 / 1.2 (the deck is small: no use for the GPU, and Jacobi
    on the GPU needs no more than the factorization here)."""
    import jax.numpy as jnp

    import dyna_jax as dj
    from devices import gpu_equals_cpu

    from verification.cases_cross_code import bracket_mesh, bracket_structure
    from verification.cases_nafems import _modes

    mesh = bracket_mesh()

    def matrices():
        free = bracket_structure(mesh, False)
        K, M = free.stiffness().values, free.mass().values
        return {"K": K / jnp.abs(K).max(), "M": M / jnp.abs(M).max()}          # the entries near 0 differ by round-off

    def modes():
        return jnp.asarray(_modes(bracket_structure(mesh, True), 10))

    def static():
        u = dj.analysis.static_analysis(bracket_structure(mesh, True)).displacement
        return u / jnp.abs(u).max()                       # its zeros differ by round-off (an absolute tolerance)

    times = {"matrices": gpu_equals_cpu(matrices, rtol=1e-13, atol=1e-15),
             "modes": gpu_equals_cpu(modes, rtol=1e-9), "static": gpu_equals_cpu(static, rtol=1e-7, atol=1e-9)}
    print("\nbracket, GPU against CPU, first / warm call [s]: " + "; ".join(
        f"{name} CPU {t['cpu'].first_s:.1f} / {t['cpu'].warm_s:.1f}, GPU {t['gpu'].first_s:.1f} / {t['gpu'].warm_s:.1f}"
        for name, t in times.items()))
