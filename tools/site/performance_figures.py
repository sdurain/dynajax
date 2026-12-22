"""Draw the figures and write the tables of the page Performance of the site (``docs/site/performance.md``), from the
campaign of the cases ``scaling_*`` of the benches (the latest file of ``bench/results/scaling/``).

    python tools/site/performance_figures.py                    # the curves and the tables
    JAX_PLATFORMS=cpu python tools/site/performance_figures.py --models    # the pictures of the four models too

The curves and the pictures go to ``docs/site/_static/performance/``, one file for each theme of the site. The tables
are written in the page, between ``<!-- table <name> -->`` and ``<!-- end -->``: no figure of theirs is written by
hand, and ``tests/test_site_performance.py`` checks that the page holds what this script writes.
"""
import argparse
import json
import logging
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "bench" / "results" / "scaling"
REPEATS = CAMPAIGNS / "repeat"
#: The earlier measures that the page keeps: the direct solvers, the campaign of the main paths of 2026-12-01.
FACTORIZATIONS = ROOT / "bench" / "results" / "sparse_solvers.json"
SUITE = ROOT / "bench" / "results" / "suite" / "2026-12-01_5199c90.json"
PAGE = ROOT / "docs" / "site" / "performance.md"
STATIC = ROOT / "docs" / "site" / "_static" / "performance"
_log = logging.getLogger("performance_figures")

PROBLEMS = ("static", "modal", "transient", "contact")
#: The sizes of the tables (every size is on the curves): those of this list, and the largest one measured.
TABLE_SIZES = (4, 8, 16, 24, 32)
#: The inks of the page in each theme (``docs/site/_static/dynajax.css``), and the colours of the two devices: both
#: pairs separated for colour-blind readers, the line style and the marker telling the devices apart as well.
THEMES = {"light": {"surface": "#ffffff", "ink": "#16232b", "muted": "#52626d", "rule": "#d5dee4",
                    "cpu": "#b5447f", "gpu": "#1f86ad", "edge": "#33424b"},
          "dark": {"surface": "#0f151a", "ink": "#dbe4e9", "muted": "#93a4af", "rule": "#26333c",
                   "cpu": "#d4669a", "gpu": "#3f9dc4", "edge": "#0f151a"}}
MARKS = {"cpu": {"ls": "--", "marker": "s"}, "gpu": {"ls": "-", "marker": "o"}}
NAMES = {"cpu": "CPU", "gpu": "GPU"}
GB = 1e9


# ------------------------------------------------------------------------------------------------- the campaign
def latest(folder: Path = CAMPAIGNS) -> Path:
    """The campaign of the page: the last file by its date (in ``repeat/``, the campaign that measures again)."""
    return max(folder.glob("*.json"), key=lambda p: json.loads(p.read_text())["date"])


def runs(campaign: dict, problem: str, device: str, preconditioner: str = "auto") -> list[dict]:
    """The runs of a problem on a device, by size, whatever their status; the modal case has one variant."""
    return sorted((r for r in campaign["runs"] if r["case"] == f"scaling_{problem}" and r["device"] == device
                   and r["variant"].get("preconditioner", "auto") == preconditioner), key=lambda r: r["n"])


def measured(*args) -> list[dict]:
    return [r for r in runs(*args) if r["status"] == "ok"]


def phase(run: dict, name: str) -> float:
    """The median of the warm calls of a phase (s)."""
    return statistics.median(run["extra"]["phases"][name]["warm_s"])


def difference(run: dict) -> bool:
    """Whether the backward pass of a run is `jax.value_and_grad` minus the forward phase (`bench/cases.py`)."""
    return "by_difference" in run["extra"]["phases"]["backward"]


def total(run: dict) -> float:
    """What the curves show: the setup, the forward analysis and the backward pass, compilation left out."""
    return sum(phase(run, name) for name in ("setup", "forward", "backward"))


def spread(run: dict) -> float:
    """The range of the calls of the forward and backward phases together, over their median (of the forward phase
    alone where the backward pass is a difference, `difference`)."""
    calls = [run["extra"]["phases"][name]["warm_s"] for name in ("forward", "backward")[:1 + (not difference(run))]]
    return sum(max(c) - min(c) for c in calls) / sum(statistics.median(c) for c in calls)


def compilation(run: dict) -> float:
    """The compilation of the setup, of the forward analysis and of its gradient (recorded forward and backward)."""
    return sum(p["compile_s"] for p in run["extra"]["phases"].values())


def memory(run: dict, kind: str) -> float | None:
    """The peak of the process at the end of the backward pass (bytes): ``"host"`` or ``"device"`` (None where the
    device does not report it)."""
    return run["extra"]["peaks"]["backward"][f"{kind}_peak_bytes"]


# ------------------------------------------------------------------------------------------------- the tables
def seconds(value: float) -> str:
    """A time with three significant digits: ``"9.47 s"``, ``"28.9 s"``, ``"315 s"``, ``"25.3 ms"``."""
    value, unit = (value, "s") if value >= 0.9995 else (1e3 * value, "ms")
    value = float(f"{value:.3g}")
    return f"{value:.{max(0, 3 - len(str(int(value))))}f} {unit}"


def dofs(number: int) -> str:
    return f"{number:,}".replace(",", " ")


def ended(campaign: dict, problem: str, device: str, preconditioner: str = "auto") -> str:
    """Why the curve of a device stops, in a sentence."""
    stop = next((r for r in runs(campaign, problem, device, preconditioner) if r["status"] in ("failed", "timeout")),
                None)
    if stop is None:
        return f"{NAMES[device]}: every size was measured."
    size = dofs(free_dofs(problem, stop["n"]))
    if stop["status"] == "timeout":
        return f"{NAMES[device]}: the measure of {size} free dofs, each phase called four times at least, exceeded " \
               f"its budget of {campaign['environment']['budget_s']:g} s."
    budget = re.search(r"factors need ([\d.]+ GiB) on the GPU, beyond the budget STORE.max_device_bytes = ([\d.]+ GiB)",
                       stop["reason"])
    if budget:
        return f"{NAMES[device]}: at {size} free dofs its factors need {budget.group(1)}, beyond the " \
               f"{budget.group(2)} of `dj.linalg.STORE`."
    if "RESOURCE_EXHAUSTED" in stop["reason"]:
        where = re.search(r"in the ([\w ]+) phase", stop["reason"])
        return f"{NAMES[device]}: {size} free dofs ran out of GPU memory" \
               f"{f' in the {where.group(1)} phase' if where else ''}."
    return f"{NAMES[device]}: {size} free dofs failed ({stop['reason']})."


def free_dofs(problem: str, n: int) -> int:
    """The free dofs of a model of size n, measured or not: ``beam_free_dofs`` or ``block_free_dofs`` of
    ``bench/cases.py``."""
    if str(ROOT / "bench") not in sys.path:
        sys.path.insert(0, str(ROOT / "bench"))
    import cases
    return cases.block_free_dofs(n) if problem == "contact" else cases.beam_free_dofs(n)


def table(campaign: dict, problem: str) -> str:
    """The phases of a problem on both devices at `TABLE_SIZES` and at the largest size measured."""
    lines = ["| | Free dofs | Setup | Forward | Backward | Range | Compilation | RAM | GPU memory |",
             "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for device in ("cpu", "gpu"):
        rows = measured(campaign, problem, device)
        for run in rows:
            if run["n"] in TABLE_SIZES or run is rows[-1]:
                card = "—" if device == "cpu" or memory(run, "device") is None else \
                    f"{memory(run, 'device') / GB:.2f} GB"
                lines.append(f"| {NAMES[device]} | {dofs(run['free_dofs'])} | {seconds(phase(run, 'setup'))} | "
                             f"{seconds(phase(run, 'forward'))} | {seconds(phase(run, 'backward'))} | "
                             f"{100 * spread(run):.0f} % | {seconds(compilation(run))} | "
                             f"{memory(run, 'host') / GB:.2f} GB | {card} |")
    return "\n".join([*lines, "", ended(campaign, problem, "cpu"), ended(campaign, problem, "gpu")])


def direct_table(campaign: dict) -> str:
    """On the GPU, the default (conjugate gradient with Jacobi) against the factorization by cuDSS: forward and
    backward together, at the sizes of the tables that both measured, or that one of them did not reach."""
    lines = ["| Problem | Free dofs | Conjugate gradient (default) | Factorization (cuDSS) |", "|---|--:|--:|--:|"]
    names = {"static": "Static", "transient": "Transient", "contact": "Contact"}
    for problem, name in names.items():
        both = [{r["n"]: r for r in measured(campaign, problem, "gpu", p)} for p in ("auto", "factorization")]
        for n in TABLE_SIZES:
            cells = [seconds(phase(r[n], "forward") + phase(r[n], "backward")) + " ¹" * difference(r[n])
                     if n in r else "not reached" for r in both]
            if any(n in r for r in both):
                lines.append(f"| {name} | {dofs(free_dofs(problem, n))} | {cells[0]} | {cells[1]} |")
    stops = "\n".join(ended(campaign, problem, "gpu", "factorization").replace("GPU:", f"{names[problem]} by cuDSS:")
                     for problem in names)
    note = ["", "¹ `jax.value_and_grad` in one call, minus the forward analysis: there the backward pass alone",
            "loses the factors of its forward pass (the factors of both exceed the store of the card)."] \
        if any(difference(r) for p in names for r in measured(campaign, p, "gpu", "factorization")) else []
    return "\n".join([*lines, *note, "", stops])


def machine(campaign: dict) -> str:
    """The machine, the date and the versions."""
    m, v, env = campaign["machine"], campaign["versions"], campaign["environment"]
    cpus = len(env["cpus"].split(","))
    cpu = re.sub(r"\((?:R|TM)\)|CPU ", "", m["cpu"]).replace("  ", " ")
    return "\n".join([
        "| | |", "|---|---|",
        f"| Date | {campaign['date'][:10]} |",
        f"| CPU | one socket of a workstation: {cpu}, {cpus // 2} cores, {cpus} threads |",
        f"| GPU | {m['gpu']}, driver {m['driver']} |",
        f"| Memory | {m['ram_bytes'] / 2**30:.0f} GiB |",
        f"| Versions | JAX and jaxlib {v['jax']}, NumPy {v['numpy']}, SciPy {v['scipy']}, Diffrax {v['diffrax']} |",
        "| Precision | float64 |"])


def factorization_table() -> str:
    """The factorization of one stiffness matrix by each direct solver (``bench/bench_sparse_solvers.py``)."""
    rows = {(r["model"], r["n"], r["solver"]): r for r in json.loads(FACTORIZATIONS.read_text())}
    solvers = ("superlu-spd", "pardiso-1", "pardiso-8", "cudss-spd")
    models = {("block", 10): "hex8 block", ("block", 15): "hex8 block", ("block", 20): "hex8 block",
              ("hollow0.05", 0.05): "tet4 hollow cube", ("hollow0.04", 0.04): "tet4 hollow cube"}
    lines = ["| Matrix | Free dofs | SuperLU | PARDISO, 1 thread | PARDISO, 8 threads | cuDSS, on the GPU |",
             "|---|--:|--:|--:|--:|--:|"]
    for (model, n), name in models.items():
        found = [rows[model, n, solver] for solver in solvers]
        lines.append(f"| {name} | {dofs(found[0]['dofs'])} | " + " | ".join(seconds(r["factor_s"]) for r in found)
                     + " |")
    return "\n".join(lines)


def _suite(case: str) -> dict[tuple, dict]:
    """The runs of a case in the campaign `SUITE`, by device, size and variant."""
    found = (r for r in json.loads(SUITE.read_text())["runs"] if r["case"] == case and r["status"] == "ok")
    return {(r["device"], r["n"], *r["variant"].values()): r for r in found}


def cache_table() -> str:
    """The first call of an analysis in a new process, without then with the persistent cache of JAX."""
    found = _suite("compile_cache")
    names = {"static": "Static, value and gradient", "transient_implicit": "Transient, implicit, 50 steps",
             "transient_explicit": "Transient, explicit (200 steps on the CPU, 1 000 on the GPU)",
             "batch": "Design of experiments, 64 points by 16",
             "explicit_grad": "Gradient through 1 000 explicit steps"}
    lines = ["| First call | CPU | CPU, cached | GPU | GPU, cached |", "|---|--:|--:|--:|--:|"]
    for case, name in names.items():
        cells = [seconds(v) for device in ("cpu", "gpu")
                 for v in (found[device, 4, case]["first_s"], min(found[device, 4, case]["warm_s"]))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def explicit_table() -> str:
    """One explicit step of the beam, by the library and by the same loop written by hand in JAX."""
    found = _suite("explicit_hand")
    lines = ["| Free dofs | CPU | CPU, by hand | GPU | GPU, by hand |", "|--:|--:|--:|--:|--:|"]
    for n in sorted({key[1] for key in found}):
        cells = []
        for device in ("cpu", "gpu"):
            for loop in ("dyna_jax", "hand"):
                run = found.get((device, n, loop))
                cells.append("—" if run is None else
                             f"{1e3 * statistics.median(run['warm_s']) / run['extra']['steps_per_call']:.3g} ms")
        lines.append(f"| {dofs(free_dofs('static', n))} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def repeat_table(campaign: dict, again: dict) -> str:
    """The campaign of the page against a second one of some sizes (``bench/results/scaling/repeat/``): the gaps of
    the totals of the curves and of the values of control, at the sizes both measured."""
    lines = ["| Problem | Device | Free dofs | Largest gap of the total | Largest gap of the value |",
             "|---|---|---|--:|--:|"]
    for problem in PROBLEMS:
        for device in ("cpu", "gpu"):
            first = {r["n"]: r for r in measured(campaign, problem, device)}
            pairs = [(first[r["n"]], r) for r in measured(again, problem, device) if r["n"] in first]
            if not pairs:
                continue
            time_gap = max(abs(total(b) / total(a) - 1) for a, b in pairs)
            value_gap = max(abs(b["check"] - a["check"]) / abs(a["check"]) for a, b in pairs)
            sizes = ", ".join(dofs(a["free_dofs"]) for a, _ in pairs)
            lines.append(f"| {problem.capitalize()} | {NAMES[device]} | {sizes} | {100 * time_gap:.0f} % | "
                         f"{f'{value_gap:.1e}' if value_gap else '0'} |")
    return "\n".join([f"The same sizes measured again, {again['date'][:10]}:", "", *lines])


def tables(campaign: dict) -> dict[str, str]:
    return {"machine": machine(campaign), **{p: table(campaign, p) for p in PROBLEMS},
            "direct": direct_table(campaign), "factorization": factorization_table(), "cache": cache_table(),
            "explicit": explicit_table(), "repeat": repeat_table(campaign, json.loads(latest(REPEATS).read_text()))}


#: A space inside a number or before its unit, which a narrow screen must not break: "806 880", "8.3 ms", "12 %".
BREAKABLE = re.compile(r"(?<=\d)[ \n]+(?=\d{3}\b|(?:ms|s|GB|GiB|M)\b|%)")


def unbroken(text: str) -> str:
    """``text`` with the spaces of `BREAKABLE` made non-breaking."""
    return BREAKABLE.sub("\u00a0", text)


def written(page: str, campaign: dict) -> str:
    """The page with the tables of the campaign, their numbers unbroken (`unbroken`)."""
    for name, text in tables(campaign).items():
        text = unbroken(text)
        page, found = re.subn(rf"(<!-- table {name} -->\n)(?:(?!<!-- table ).)*?(<!-- end -->)",
                              lambda m: f"{m.group(1)}\n{text}\n\n{m.group(2)}", page, flags=re.S)
        if found != 1:
            raise ValueError(f"{PAGE.name}: {found} places for the table {name!r}, expected 1")
    return page


# ------------------------------------------------------------------------------------------------- the curves
def curve(campaign: dict, source: str, problem: str, quantity: str, theme: str, path: Path) -> None:
    """One figure, log-log, against the free dofs: ``"time"`` (`total`) or ``"memory"`` (the RAM of the process on the
    CPU, the GPU memory on the GPU). ``source``, the name of the campaign, is kept in the file."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    look = THEMES[theme]
    inks = {"font.size": 11, "text.color": look["ink"], "axes.labelcolor": look["muted"], "xtick.color": look["muted"],
            "ytick.color": look["muted"], "axes.edgecolor": look["rule"], "svg.hashsalt": "performance"}
    with plt.rc_context(inks):
        fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained", facecolor=look["surface"])
        ax.set_facecolor(look["surface"])
        ax.set(xscale="log", yscale="log")
        for device in ("cpu", "gpu"):
            rows = [r for r in measured(campaign, problem, device)
                    if quantity == "time" or memory(r, "host" if device == "cpu" else "device") is not None]
            y = [total(r) if quantity == "time" else memory(r, "host" if device == "cpu" else "device") / GB
                 for r in rows]
            label = NAMES[device] if quantity == "time" else {"cpu": "CPU: RAM", "gpu": "GPU: GPU memory"}[device]
            ax.plot([r["free_dofs"] for r in rows], y, color=look[device], lw=2, ms=7, mec=look["surface"], mew=1.2,
                    solid_capstyle="round", dash_capstyle="round", label=label, **MARKS[device])
        ax.grid(True, which="major", color=look["rule"], lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(which="both", length=0)
        plain = FuncFormatter(lambda v, _: f"{v / 1e6:g} M" if v >= 1e6 else f"{v:,.0f}".replace(",", " ")
                              if v >= 1 else f"{v:g}")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(numticks=12))
            axis.set_major_formatter(plain)
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("free degrees of freedom")
        ax.set_ylabel("setup + forward + backward (s)" if quantity == "time" else "peak memory (GB)")
        ax.legend(frameon=False, loc="upper left", handlelength=3.2)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, facecolor=look["surface"], metadata={"Date": None, "Description": source})
        plt.close(fig)


def curves(campaign: dict, source: str) -> None:
    for problem in PROBLEMS:
        for quantity in ("time", "memory"):
            for theme in THEMES:
                curve(campaign, source, problem, quantity, theme, STATIC / f"{problem}-{quantity}-{theme}.svg")


# ------------------------------------------------------------------------------------------------- the models
def models() -> None:
    """The picture of each problem, on a mesh of the campaign: the results are those of the analysis it times."""
    sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
    import cases
    import jax.numpy as jnp
    import numpy as np

    import dyna_jax as dj

    beam, block = cases.beam(8), cases.block(12, friction=0.3)
    s = beam.structure
    side = {"view": "iso", "azimuth": -112, "elevation": -15}
    static = dj.analysis.static_analysis(s)
    draw("static", dj.view.scene(s, static), field="displacement", component=None, cmap="viridis", camera=side)
    modes = dj.analysis.modal_analysis(s.stiffness(), s.mass(), 10)
    draw("modal", dj.view.scene(s, modes), step=3, field="displacement", component=None, cmap="viridis", camera=side)
    path = {"time": jnp.linspace(0.0, 0.02, 51)}
    motion = dj.analysis.transient_analysis(s, None, path)
    speed = np.linalg.norm(np.asarray(motion.velocity), axis=-1)
    draw("transient", dj.view.scene(s, motion, point_data={"speed": speed}), step=12, field="speed", cmap="viridis",
         clim=(0.0, float(speed[12].max())), camera=side)
    b = block.structure
    pressed = dj.analysis.static_analysis(b)
    slip = np.zeros(block.mesh.n_nodes)
    slip[np.asarray(b.contact_nodes)] = np.linalg.norm(np.asarray(pressed.contact.slip), axis=1)
    _log.info("contact: %s pairs open, stuck, sliding", np.bincount(np.asarray(pressed.contact.status), minlength=3))
    draw("contact", dj.view.scene(b, pressed, point_data={"slip": slip}), field="slip", cmap="YlGnBu",
         camera={"position": (2.0, -1.6, -1.9), "focal_point": (0.5, 0.5, 0.2), "up": (0.0, 0.0, -1.0)})


def draw(name: str, scene, **options) -> None:
    """The picture of a scene in each theme, on the background of the page, its margins cut."""
    from PIL import Image

    import dyna_jax as dj

    for theme, look in THEMES.items():
        path = STATIC / f"{name}-model-{theme}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        dj.view.shot(scene, path, size=(1400, 900), title=False, triad=False, edges=True, annotate=False,
                     style=dj.view.Style(bar=None, edge_color=look["edge"], background=None), **options)
        image = Image.open(path).convert("RGBA")
        image = image.crop(image.getbbox())
        page = Image.new("RGBA", image.size, look["surface"])
        page.alpha_composite(image)
        small = page.convert("RGB").resize((840, round(840 * image.height / image.width)), Image.LANCZOS)
        small.quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
        _log.info("%s", path.relative_to(ROOT))


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign", type=Path, help="the JSON of the campaign (default: the latest)")
    parser.add_argument("--models", action="store_true", help="render the pictures of the four models too")
    args = parser.parse_args(argv)
    path = args.campaign or latest()
    campaign = json.loads(path.read_text())
    _log.info("campaign %s", path.name)
    curves(campaign, path.name)
    PAGE.write_text(written(PAGE.read_text(encoding="utf-8"), campaign), encoding="utf-8")
    if args.models:
        models()


if __name__ == "__main__":
    main()
