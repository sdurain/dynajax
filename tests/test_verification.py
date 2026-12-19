"""The verification suite (`verification/`): its registry and its cases as tests, and the report.

The registry is well formed (unique names, every source in ``SOURCES``, every tolerance on a referenced quantity
with its
measured gap, the three tiers). Every level of a case is one test: the tier ``fast`` runs by default, ``slow`` with
``--slow`` (``tools/check.sh --full``), ``report`` never (``python -m verification``). A test runs `evaluate` and
checks every quantity that has a tolerance. The measured gap and the tolerance of each case are in its `Level.measured`
and `Level.tolerance` (REGLES 6: one docstring serves a parametrized test), the times in the report of the task.

The three tests marked ``gpu`` compare the GPU with the CPU on the coarse levels: LE1 (Jacobi on the GPU against the
factorization), FV32 (the dense modes on the GPU against Lanczos), 21T (the coarse plate, the steps by Jacobi).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from verification.registry import SOURCES, TIERS, cases, evaluate, missing_needs, validate

ROOT = Path(__file__).resolve().parents[1]
CASES = {case.name: case for case in cases()}
#: the exact repeated frequencies of the plate make ARPACK or the derivative rule warn; not differentiated here
REPEATED = pytest.mark.filterwarnings("ignore:repeated eigenvalues")
#: on the CPU under DYNA_JAX_GPU=1 too (the tolerances are those of the CPU, the contact by Lagrange multipliers is
#: refused on the GPU), but for the tests marked gpu (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")


def _params():
    found = []
    for case in CASES.values():
        for level in case.levels:                       # a case without run has no level (covered or pending)
            if level.tier == "report":
                continue
            marks = [pytest.mark.slow] if level.tier == "slow" else []
            found.append(pytest.param(case.name, level.name, marks=marks, id=f"{case.name}-{level.name}"))
    return found


def test_the_registry_is_well_formed():
    """Every case validates (kind, sources, tolerances with their measured gap, tiers); the names are unique; every
    case has a verified quantity at some level, a title and a run; the sources are complete citations."""
    assert len(CASES) == len(cases()) >= 8
    for case in CASES.values():
        validate(case)
        if case.run is None:                            # covered by a test, or pending (T13.2)
            assert case.covered_by or case.pending, case.name
            continue
        assert case.title and callable(case.run) and case.levels
        assert any(level.tolerance for level in case.levels), case.name
        assert {level.tier for level in case.levels} <= set(TIERS)
    assert all(len(text) > 20 for text in SOURCES.values())


def test_a_badly_formed_case_is_refused():
    """The checks of `validate`: a source that is not in SOURCES, a tolerance without reference, without measured gap,
    an unknown tier."""
    import dataclasses

    case = CASES["nafems-le1"]
    level = case.levels[0]
    bad_source = dataclasses.replace(case, references={"sigma_yy_D": dataclasses.replace(
        case.references["sigma_yy_D"], source="nowhere")})
    with pytest.raises(ValueError, match="not a key of SOURCES"):
        validate(bad_source)
    for bad, message in [(dataclasses.replace(level, tolerance={"x": 1.0}), "has no reference"),
                         (dataclasses.replace(level, measured={}), "no measured gap"),
                         (dataclasses.replace(level, tier="huge"), "tier")]:
        with pytest.raises(ValueError, match=message):
            validate(dataclasses.replace(case, levels=(bad,)))


def test_two_cases_with_the_same_name_are_refused(monkeypatch):
    """`cases` refuses a duplicated name and names it."""
    import importlib

    import verification.cases_nafems as module

    monkeypatch.setattr(module, "CASES", list(module.CASES) + [module.CASES[0]])
    monkeypatch.setattr(importlib, "import_module", lambda name: module)
    with pytest.raises(ValueError, match="nafems-le1"):
        cases()


@REPEATED
@pytest.mark.parametrize("name, level_name", _params())
def test_the_case_against_its_reference(name, level_name):
    """The case at that level against its published or exact value, every quantity that has a tolerance (the
    tolerance and the measured gap of each: `Level.tolerance`, `Level.measured`)."""
    case = CASES[name]
    if missing_needs(case):
        pytest.skip(f"{name} needs {missing_needs(case)}")
    level = next(level for level in case.levels if level.name == level_name)
    rows = evaluate(case, level)
    failed = [f"{row.quantity}: {row.value:.6g} against {row.reference:.6g}, gap {row.error:+.3e}, tolerance "
              f"{row.tolerance:g}" for row in rows if row.passed is False]
    assert not failed, "; ".join(failed)
    assert sum(row.passed is True for row in rows) == len(level.tolerance)
    for row in rows:                                    # the recorded gap still describes the case (a drift detector)
        if row.quantity in level.measured:
            recorded = float(level.measured[row.quantity].split(",")[0])
            assert abs(row.error) <= 3.0 * abs(recorded) + 0.05 * row.tolerance, (row.quantity, row.error, recorded)


def test_the_report_of_a_case(tmp_path):
    """``python -m verification --case nafems-fv32 --out DIR``, in a subprocess from the root: code 0, one line per
    frequency in the .md (6 of FV32) and the .json read back equal to the rows (the fast level only)."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}                    # the report of the CPU, also under DYNA_JAX_GPU=1
    done = subprocess.run([sys.executable, "-m", "verification", "--case", "nafems-fv32", "--tier", "fast", "--out",
                           str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=600, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    text = (tmp_path / "verification-cpu.md").read_text()
    assert sum(line.startswith("| nafems-fv32 |") for line in text.splitlines()) == 6
    assert "NAFEMS R0015" in text
    rows = json.loads((tmp_path / "verification-cpu.json").read_text())
    assert [row["quantity"] for row in rows] == [f"f{i}" for i in range(1, 7)]
    assert all(row["passed"] is True and row["device"] == "cpu" for row in rows)


def _on(platform, name, level_name):
    from devices import run_on

    case = CASES[name]
    level = next(level for level in case.levels if level.name == level_name)
    return run_on(platform, lambda: {k: v for k, v in case.run(level).items()})


@pytest.mark.gpu
@pytest.mark.parametrize("name, level_name, rtol", [("nafems-le1", "12x8", 1e-7), ("nafems-fv32", "16x8", 1e-9),
                                                    ("nafems-21t", "coarse", 1e-7)])
def test_the_gpu_equals_the_cpu(name, level_name, rtol):
    """LE1 (rtol 1e-7: Jacobi against the factorization), FV32 (1e-9: dense on the GPU against Lanczos) and the coarse
    21T (1e-7: the steps by Jacobi): every quantity of the GPU against the CPU. Measured on 2026-12-11 (V100S idle:
    27 MiB, 0 % by nvidia-smi; host load average 33): the gaps GPU / CPU 1.3e-12 (LE1), 4.7e-12 (FV32), 3.0e-9 (21T
    coarse, its history gap 1.7e-3 the same to 3e-9); times first / warm call, CPU then GPU: LE1 3.7 / 1.6 s and
    4.7 / 2.3 s, FV32 2.7 / 0.4 s and 7.4 / 0.5 s, 21T coarse 17.6 / 13.8 s and 24.3 / 19.7 s (a model this small has
    no use for the GPU)."""
    cpu = _on("cpu", name, level_name)
    gpu = _on("gpu", name, level_name)
    for quantity, value in cpu.result.items():
        assert gpu.result[quantity] == pytest.approx(value, rel=rtol, abs=1e-9), quantity
