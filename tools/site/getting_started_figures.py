"""The figures of the page Getting Started, ``docs/site/_static/reference/getting_started_*.png``: the blocks of the
page run here, in their order, and the figures show the variables that they leave. A figure is thus always that of the
page.

    JAX_PLATFORMS=cpu python tools/site/getting_started_figures.py      # about a minute on the CPU
"""
import re
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

import dyna_jax as dj

SITE = Path(__file__).resolve().parents[2] / "docs" / "site"
OUT = SITE / "_static" / "reference"
BLUE, ORANGE, INK, RULE = "#1f6f9f", "#d9730d", "#33424b", "#d5dce1"
#: Seen from the side of the bar, a little from above and from its free end.
CAMERA = {"position": (0.95, -1.75, 0.75), "focal_point": (0.5, 0.05, 0.0), "up": (0.0, 0.0, 1.0)}


def page_variables() -> dict:
    """The names that the Python blocks of the page define."""
    names = {"__name__": "getting_started"}
    for block in re.findall(r"^```python\n(.*?)^```", (SITE / "getting_started.md").read_text("utf-8"), re.S | re.M):
        exec(compile(block, "getting_started.md", "exec"), names)
    return names


def trimmed(path: Path, margin: int = 20) -> None:
    """Cut the white margins of an image."""
    from PIL import Image, ImageChops

    image = Image.open(path).convert("RGB")
    box = ImageChops.difference(image, Image.new("RGB", image.size, "#ffffff")).getbbox()
    low, high = (max(0, v - margin) for v in box[:2]), (v + margin for v in box[2:])
    left, top = low
    right, bottom = (min(v, limit) for v, limit in zip(high, image.size))
    image.crop((left, top, right, bottom)).save(path, optimize=True)


def curve(path: Path, draw, xlabel: str, ylabel: str) -> None:
    """A plot of ``draw(ax)`` in the style of the page."""
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": RULE,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, ax = plt.subplots(figsize=(6.2, 3.1), layout="constrained")
        draw(ax)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", color=RULE, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, dpi=200, facecolor="#ffffff")
        plt.close(fig)


def deflection(ax, page: dict) -> None:
    """The mean deflection of each section of the model, on the curve of Timoshenko's beam."""
    x, w = np.asarray(page["mesh"].nodes)[:, 0], -np.asarray(page["static"].displacement)[:, 2]
    stations = np.unique(np.round(x, 9))
    line = np.linspace(0.0, page["L"], 200)
    beam = 1e3 * (line**2 * (3 * page["L"] - line) / (6 * page["E"] * page["inertia"])
                  + line / (5 / 6 * page["G"] * page["A"]))
    ax.plot(line, beam * 1e3, color=BLUE, lw=2, label="beam theory (Timoshenko)")
    ax.plot(stations, [w[np.isclose(x, s)].mean() * 1e3 for s in stations], "o", color=ORANGE, ms=5, ls="",
            label="finite elements")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower left")


def identification(ax, page: dict) -> None:
    """The modulus at each step of the identification, and the one to find."""
    steps = np.arange(len(page["history"]))
    ax.axhline(70.0, color=BLUE, lw=2, label="the modulus of the measured bar, 70 GPa")
    ax.plot(steps, np.array(page["history"]) / 1e9, "o-", color=ORANGE, lw=2, ms=6, label="the modulus identified")
    ax.set_ylim(0.0, 225.0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper right")


def main() -> None:
    page = page_variables()
    OUT.mkdir(parents=True, exist_ok=True)
    shared = dict(size=(1500, 900), title=False, triad=False, camera=CAMERA)
    dj.view.shot(dj.view.scene(page["structure"]), OUT / "getting_started_mesh.png", field=None, edges=True,
                 arrows={"field": "loads", "color": ORANGE, "scale": 6e-4},
                 style=dj.view.Style(legend=None, mesh_color="#b9d3e2"),
                 **shared)
    dj.view.shot(dj.view.scene(page["structure"], page["modes"]), OUT / "getting_started_mode.png", step=2, edges=True,
                 style=dj.view.Style(bar=None), **shared)
    for name in ("mesh", "mode"):
        trimmed(OUT / f"getting_started_{name}.png")
    curve(OUT / "getting_started_deflection.png", lambda ax: deflection(ax, page), "position along the bar (m)",
          "deflection (mm)")
    curve(OUT / "getting_started_identification.png", lambda ax: identification(ax, page), "step",
          "Young's modulus (GPa)")


if __name__ == "__main__":
    main()
