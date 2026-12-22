"""The page Performance of the site (``docs/site/performance.md``): its figures are those of the campaign of the cases
``scaling_*`` (``bench/results/scaling/``) and of the earlier files it names, none written by hand.

* The tables of the page are what ``tools/site/performance_figures.py`` writes from the JSON.
* The curves come from the same campaign: each SVG holds its name.
* The campaign is sound: a measure that stops is the last of its curve, with its reason; each gradient met its oracle
  (1e-5); the values of the CPU and the GPU agree to the tolerance of the bench (``check_rtol``, 1e-6).
* Each figure of the sentences under the tables is computed again here from the campaign (`claims`).
"""
import importlib.util
import json
import re
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load("performance_figures", ROOT / "tools" / "site" / "performance_figures.py")
suite = _load("bench_suite_of_the_page", ROOT / "bench" / "suite.py")
CAMPAIGN = json.loads(tool.latest().read_text())
PAGE = tool.PAGE.read_text(encoding="utf-8")


def test_the_tables_of_the_page_are_those_of_the_campaign():
    assert tool.written(PAGE, CAMPAIGN) == PAGE, "run: python tools/site/performance_figures.py"


def test_a_figure_changed_by_hand_in_a_table_is_seen():
    number = re.search(r"<!-- table static -->.*?\| CPU \| ([\d ]+) \|", PAGE, re.S).group(1)
    changed = PAGE.replace(f"| CPU | {number} |", f"| CPU | {number}1 |", 1)
    assert changed != PAGE and tool.written(changed, CAMPAIGN) == PAGE


def test_no_number_of_the_page_breaks_on_a_narrow_screen():
    """The spaces inside a number and before its unit are non-breaking ("806 880", "8.3 ms"), but in code blocks."""
    prose = re.sub(r"```.*?```", "", PAGE, flags=re.S)
    assert [m.group(0) for m in re.finditer(rf".{{0,12}}{tool.BREAKABLE.pattern}.{{0,6}}", prose)] == []


def test_the_curves_are_those_of_the_campaign():
    """Each figure the page shows exists in both themes, and each curve names the campaign it was drawn from."""
    shown = set(re.findall(r"_static/performance/([\w-]+\.\w+)", PAGE))
    assert shown == {f"{p}-{what}-{theme}.{suffix}" for p in tool.PROBLEMS for theme in tool.THEMES
                     for what, suffix in (("model", "png"), ("time", "svg"), ("memory", "svg"))}
    for name in shown:
        path = tool.STATIC / name
        assert path.is_file(), name
        if path.suffix == ".svg":
            assert tool.latest().name in path.read_text(encoding="utf-8"), f"{name}: drawn from another campaign"


@pytest.mark.parametrize("problem", tool.PROBLEMS)
def test_the_campaign_is_sound(problem):
    """Both devices from about 1 000 free dofs to the size that stopped, at least three calls a phase, each measure on
    a calm socket (`CALM_BUSY` of ``bench/suite.py``, 1; measured: 0.41 at most); the gradients within 1e-5 of their
    oracle (measured: 8.3e-7 at most, the finite differences of the transient; 3.5e-11 by Euler's theorem); the values
    of the two devices within ``check_rtol`` (1e-6) at every common size (measured: 8.1e-10 at most, the transient)."""
    values = {}
    for device in ("cpu", "gpu"):
        runs = tool.runs(CAMPAIGN, problem, device)
        status = [r["status"] for r in runs]
        done = status.count("ok")
        assert done >= 5 and status[:done] == ["ok"] * done and "ok" not in status[done:], status
        assert runs[0]["free_dofs"] <= 1200
        for run in runs[:done]:
            assert run["free_dofs"] == tool.free_dofs(problem, run["n"])
            assert run["oracle"]["gap"] <= run["oracle"]["tol"] == 1e-5
            assert all(len(p["warm_s"]) >= 3 for p in run["extra"]["phases"].values())
            assert run["load"]["busy_cpus"] <= suite.CALM_BUSY, f"n = {run['n']} measured on a busy socket"
            values.setdefault(run["n"], []).append((run["check"], run["check_rtol"]))
        assert all(run["reason"] for run in runs[done:])
    pairs = [v for v in values.values() if len(v) == 2]
    assert len(pairs) >= 5
    for (cpu, rtol), (gpu, _) in pairs:
        assert gpu == pytest.approx(cpu, rel=rtol)


def test_a_second_campaign_measures_the_same():
    """The sizes of ``bench/results/scaling/repeat/`` measured again on the same commit: the totals of the curves within
    10 % (measured: 4 % at most, 22/12/2026), the values within ``check_rtol`` (1e-6; measured: 1.2e-10 at most)."""
    again = json.loads(tool.latest(tool.REPEATS).read_text())
    assert again["library"] == CAMPAIGN["library"], "the second campaign measured another library"
    pairs = 0
    for problem in tool.PROBLEMS:
        for device in ("cpu", "gpu"):
            first = {r["n"]: r for r in tool.measured(CAMPAIGN, problem, device)}
            for run in tool.measured(again, problem, device):
                assert run["load"]["busy_cpus"] <= suite.CALM_BUSY
                assert tool.total(run) == pytest.approx(tool.total(first[run["n"]]), rel=0.10)
                assert run["check"] == pytest.approx(first[run["n"]]["check"], rel=run["check_rtol"])
                pairs += 1
    assert pairs >= 3 * 2 * len(tool.PROBLEMS)


def _run(problem: str, device: str, n: int, preconditioner: str = "auto") -> dict:
    return next(r for r in tool.measured(CAMPAIGN, problem, device, preconditioner) if r["n"] == n)


def _times(a: float, b: float) -> str:
    return f"{a / b:.2g}" if a / b >= 10 else f"{a / b:.1f}"


def _both(problem: str, n: int, preconditioner: str = "auto") -> float:
    run = _run(problem, "gpu", n, preconditioner)
    return tool.phase(run, "forward") + tool.phase(run, "backward")


def claims() -> list[str]:
    """The figures of the sentences of the page, each with the words around it, computed from the campaign."""
    from dyna_jax.analysis.static import WOODBURY_DOFS
    from dyna_jax.linalg.factor_cache import STORE

    total, phase, memory = tool.total, tool.phase, tool.memory
    found = []
    # what the phases and the memory hold
    for device, words in (("cpu", "about {} GB of it"), ("gpu", "{} GB with a GPU")):
        start = [r["extra"]["peaks"]["start"]["host_peak_bytes"] for r in CAMPAIGN["runs"]
                 if r["status"] == "ok" and r["device"] == device]
        found.append(words.format(f"{statistics.median(start) / tool.GB:.1f}"))
    # static
    cpu, gpu = _run("static", "cpu", 40), _run("static", "gpu", 40)
    found += [f"{_times(total(cpu), total(gpu))} times at 806 880 free dofs",
              f"{_times(phase(cpu, 'forward'), phase(gpu, 'forward'))} times faster there",
              f"{100 * phase(gpu, 'setup') / total(gpu):.0f} % of the total of the GPU",
              f"{100 * phase(cpu, 'backward') / phase(cpu, 'forward'):.0f} % of the forward one at 806 880",
              f"holds {memory(cpu, 'host') / tool.GB:.0f} GB of RAM",
              f"{memory(gpu, 'device') / tool.GB:.0f} GB of the card"]
    # modal
    cpu = {r["n"]: r for r in tool.measured(CAMPAIGN, "modal", "cpu")}
    gpu = {r["n"]: r for r in tool.measured(CAMPAIGN, "modal", "gpu")}
    faster = sorted(n for n in cpu if total(cpu[n]) < total(gpu[n]))
    assert faster == sorted(n for n in cpu if n <= faster[-1]), "the CPU is faster up to one size"
    found += [f"Up to {tool.dofs(tool.free_dofs('modal', faster[-1]))} free dofs the CPU is faster",
              f"the GPU takes {_times(total(gpu[4]), total(cpu[4]))} times as long",
              f"From {tool.dofs(tool.free_dofs('modal', min(n for n in cpu if n > faster[-1])))} free dofs on",
              f"{_times(total(cpu[32]), total(gpu[32]))} times at 418 176",
              f"806 880 free dofs in {total(gpu[40]):.0f} s",
              f"{100 * phase(cpu[32], 'backward') / phase(cpu[32], 'forward'):.0f} % of the forward pass on the CPU",
              f"{1e3 * phase(gpu[40], 'backward'):.0f} ms on the GPU at 806 880"]
    assert max(cpu) == 32 and max(gpu) == 40
    # transient
    cpu = {r["n"]: r for r in tool.measured(CAMPAIGN, "transient", "cpu")}
    gpu = {r["n"]: r for r in tool.measured(CAMPAIGN, "transient", "gpu")}
    assert [n for n in cpu if total(cpu[n]) < total(gpu[n])] == [4]
    found += [f"{_times(phase(cpu[20], 'backward'), phase(cpu[20], 'forward'))} times the forward pass on the CPU",
              f"{_times(phase(gpu[20], 'backward'), phase(gpu[20], 'forward'))} times on the GPU",
              f"{tool.seconds(total(cpu[4]))} against {tool.seconds(total(gpu[4]))}",
              f"{_times(total(cpu[20]), total(gpu[20]))} times at 105 840",
              f"it goes to {tool.dofs(gpu[max(gpu)]['free_dofs'])} free dofs, the CPU to "
              f"{tool.dofs(cpu[max(cpu)]['free_dofs'])}"]
    # contact
    cpu = {r["n"]: r for r in tool.measured(CAMPAIGN, "contact", "cpu")}
    gpu = {r["n"]: r for r in tool.measured(CAMPAIGN, "contact", "gpu")}
    contact_dofs = {n: 3 * (2 * n + 1) ** 2 for n in (8, 12)}
    assert contact_dofs[8] <= WOODBURY_DOFS < contact_dofs[12]
    compile_gpu = [tool.compilation(r) for r in gpu.values()]
    compile_cpu = [tool.compilation(r) for r in cpu.values()]
    assert 1.5 < statistics.median(compile_gpu) / statistics.median(compile_cpu) < 2.5, "about twice"
    found += [f"grows {_times(phase(cpu[12], 'forward'), phase(cpu[8], 'forward'))} times between 6 936 and 22 500",
              f"with {cpu[8]['extra']['counts']['newton']} then {cpu[12]['extra']['counts']['newton']} Newton",
              f"Beyond {tool.dofs(WOODBURY_DOFS)} contact dofs (here {contact_dofs[8]}, then "
              f"{tool.dofs(contact_dofs[12])})",
              f"{_times(total(cpu[16]), total(gpu[16]))} times faster than the CPU at 52 272",
              f"reaches {tool.dofs(gpu[max(gpu)]['free_dofs'])} free dofs in {total(gpu[max(gpu)]):.1f} s",
              f"takes {min(compile_gpu):.0f} to {max(compile_gpu):.0f} s on the GPU"]
    # cuDSS against the conjugate gradient
    found += [f"{_times(_both('transient', 16), _both('transient', 16, 'factorization'))} times faster than the "
              "conjugate gradient at 55 488",
              f"{_times(_both('static', 24, 'factorization'), _both('static', 24))} times faster at 180 000",
              f"({STORE.max_device_bytes / 2**30:.0f} GiB by default) at 418 176",
              f"{_times(_both('contact', 16, 'factorization'), _both('contact', 16))} times slower than the conjugate "
              "gradient at 52 272"]
    assert _both("static", 4) <= _both("static", 4, "factorization"), "as fast at the small sizes"
    return found


@pytest.mark.parametrize("claim", claims())
def test_the_sentences_of_the_page_say_what_the_campaign_measured(claim):
    """Each figure of the sentences, formatted as the page writes it (two significant digits for a ratio, a percentage
    to the unit), equals the one computed from the campaign: no tolerance beyond that rounding."""
    assert claim in " ".join(PAGE.split())
