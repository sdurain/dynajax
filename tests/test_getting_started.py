"""The getting-started guide, ``docs/getting-started.md``: its python blocks run, in order, in one namespace, and their
``assert`` lines hold (the figures the guide claims).

Each block runs in a subprocess (its compiled programs are released at its end; the mappings of one process are
limited, see ``conftest.py``), with the device of the environment: the CPU here, the GPU under ``DYNA_JAX_GPU=1``
(``tools/check.sh --gpu``, the test ``test_the_guide_runs_on_the_gpu``). A failing block is named by its number and
its first line.

Figures measured on the CPU of this server (11 December 2026), against the tolerances of the guide:

* the tip deflection against the Timoshenko beam (`P L^3/(3EI) + P L/(kappa G A)`): -1.5 %, tolerance 3 %;
* the first frequency against the Euler-Bernoulli cantilever: +0.2 %, tolerance 3 %;
* the reactions sum to the load: error 2e-8 N on 1e3 N, tolerance 1e-3 N;
* ``jax.grad`` of the tip deflection against ``-deflection / E``: relative error 4e-12, tolerance 1e-8;
* ``jax.vmap`` against the three single cases: relative error 8e-12, tolerance 1e-6;
* the transient peak of a suddenly applied load (zeta 2 %, first mode): -2.6 % against 1 + exp(-zeta pi /
  sqrt(1 - zeta^2)) = 1.939, tolerance 3 %;
* the von Mises stress at the root against `P L c / I`: -5 %, tolerance 10 %;
* the contact: no node sinks into the plane (gap -5e-10 m, tolerance 1e-8 m), the normal forces balance the reaction
  of the pressed face (relative error 1e-13, tolerance 1e-9).

The time of the guide on the CPU: about 30 s, its blocks run one after the other (the runs of the GPU take the time
of the GPU, measured in the summary of the task).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from devices import on_the_gpu

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "getting-started.md"
#: The columns of a line of code in the guide (the rule of the examples, ``test_examples.py``).
COLUMNS = 88

RUNNER = """
import json, re, sys, time, traceback
sys.path.insert(0, sys.argv[1])
text = open(sys.argv[2], encoding="utf-8").read()
blocks = re.findall(r"```python\\n(.*?)```", text, flags=re.S)
namespace = {"__name__": "getting_started"}
times = []
for number, block in enumerate(blocks, 1):
    began = time.perf_counter()
    try:
        exec(compile(block, f"getting-started block {number}", "exec"), namespace)
    except Exception:
        print(json.dumps({"block": number, "first": block.strip().splitlines()[0],
                          "error": traceback.format_exc(limit=3)}))
        sys.exit(1)
    times.append(round(time.perf_counter() - began, 2))
print(json.dumps({"blocks": len(blocks), "seconds": times}))
"""


def _blocks():
    return re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), flags=re.S)


def _run_guide():
    result = subprocess.run([sys.executable, "-c", RUNNER, str(ROOT), str(GUIDE)], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    report = json.loads(lines[-1]) if lines else {"error": result.stderr[-3000:]}
    assert result.returncode == 0, f"the guide fails: {report}"
    return report


def test_the_guide_has_eleven_python_blocks_and_they_run_on_the_cpu():
    report = _run_guide()
    assert report["blocks"] == 11
    assert len(report["seconds"]) == 11


def test_the_code_of_the_guide_is_at_most_88_columns():
    too_long = [(number, len(line)) for number, block in enumerate(_blocks(), 1)
                for line in block.splitlines() if len(line) > COLUMNS]
    assert too_long == []


@pytest.mark.gpu
def test_the_guide_runs_on_the_gpu():
    """The same blocks, the same asserts, on the GPU (``DYNA_JAX_GPU=1``): the tolerances above hold on both
    devices. The times of both runs are in the summary of the task (T13.5)."""
    assert on_the_gpu(), "the guide's GPU test needs DYNA_JAX_GPU=1 (tools/check.sh --gpu)"
    _run_guide()
