"""Draw the figures of the pages Theory and Differentiability, ``docs/site/_static/theory/*-{light,dark}.png``, each
for the light and for the dark theme of the site.

    JAX_PLATFORMS=cpu python tools/site/theory_figures.py           # every figure, about 20 s on the CPU
    JAX_PLATFORMS=cpu python tools/site/theory_figures.py contact   # one of them

* ``continuum``: a body, its supports, its loads, and the same body cut into cells (a drawing, no computation);
* ``shape-functions``: shape functions of the quad4 and of the quad8, from ``dj.elements.reference_element``;
* ``contact``: the normal force and the friction force of a pair against its motion, from ``dj.elements.contact``;
* ``spectral-radius``: the spectral radius of generalized-alpha on an undamped oscillator, from the coefficients of the
  scheme of the library;
* ``identified-field``: the example of ``docs/site/differentiability.md``, whose own code is run.
"""
import logging
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

SITE = Path(__file__).resolve().parents[2] / "docs" / "site"
OUT = SITE / "_static" / "theory"
sys.path.insert(0, str(SITE.parents[1]))          # the dyna_jax of this tree, not the installed one
_log = logging.getLogger("theory_figures")
#: The colours of the two themes (docs/site/_static/dynajax.css): the page, the text, the rules, and three series.
THEMES = {
    "light": {"page": "#ffffff", "ink": "#16232b", "muted": "#52626d", "rule": "#d5dee4", "fill": "#dceaf0",
              "series": ("#0f7ba3", "#d9622b", "#7a5bb5")},
    "dark": {"page": "#0f151a", "ink": "#dbe4e9", "muted": "#93a4af", "rule": "#33434e", "fill": "#1d3442",
             "series": ("#3a9cc4", "#d9733f", "#9a7fd1")},
}


def style(c: dict) -> dict:
    return {"font.size": 10, "font.family": "sans-serif", "figure.facecolor": c["page"], "axes.facecolor": c["page"],
            "savefig.facecolor": c["page"], "text.color": c["ink"], "axes.labelcolor": c["ink"],
            "axes.edgecolor": c["muted"], "xtick.color": c["muted"], "ytick.color": c["muted"],
            "axes.spines.top": False, "axes.spines.right": False, "grid.color": c["rule"], "grid.linewidth": 0.8,
            "mathtext.fontset": "cm", "lines.linewidth": 2.0, "legend.frameon": False, "axes.titlesize": 10.5}


def body(n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """The outline of the body: an ellipse with three harmonics, [n] angles and [n, 2] points."""
    angle = np.linspace(0.0, 2.0 * np.pi, n)
    radius = 1.0 + 0.10 * np.cos(2 * angle + 0.4) + 0.06 * np.sin(3 * angle)
    return angle, np.stack([1.7 * radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def continuum(c: dict):
    """Left, the continuous problem; right, its mesh: a polar grid of quads on the same outline."""
    blue, orange, _ = c["series"]
    angle, outline = body()
    arrow = {"arrowstyle": "-|>", "lw": 1.6, "shrinkA": 0, "shrinkB": 0}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.75), layout="constrained")
    held = (angle > np.radians(140)) & (angle < np.radians(215))
    pulled = (angle > np.radians(-30) + 2 * np.pi) | (angle < np.radians(32))
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_xlim(-2.7, 3.1)
        ax.set_ylim(-1.5, 1.5)
    ax = axes[0]
    ax.fill(*outline.T, color=c["fill"], lw=0)
    ax.plot(*outline.T, color=c["muted"], lw=1.4)
    ax.plot(*outline[held].T, color=blue, lw=4, solid_capstyle="butt")
    for x, y in outline[held][6::11]:                                        # the hatches of the support
        ax.plot([x - 0.03, x - 0.22], [y, y - 0.14], color=blue, lw=1.2)
    right = np.roll(outline, 200, axis=0)[np.roll(pulled, 200)]
    ax.plot(*right.T, color=orange, lw=4, solid_capstyle="butt")
    for x, y in right[4::13]:
        ax.annotate("", (x + 0.52, y + 0.10), (x + 0.04, y), arrowprops={**arrow, "color": orange})
    ax.annotate("", (0.15, -0.80), (0.15, -0.34), arrowprops={**arrow, "color": c["muted"]})
    ax.text(0.28, -0.66, r"$\boldsymbol{b}$", fontsize=13)
    ax.text(-0.75, 0.30, r"$\Omega$", fontsize=17)
    ax.text(-0.95, -0.14, r"div$\,\boldsymbol{\sigma}+\boldsymbol{b}=\rho\,\ddot{\boldsymbol{u}}$", fontsize=11)
    ax.text(-2.68, 0.98, r"$\Gamma_u:\ \boldsymbol{u}=\bar{\boldsymbol{u}}$", fontsize=12)
    ax.text(1.55, 1.12, r"$\Gamma_t:\ \boldsymbol{\sigma n}=\bar{\boldsymbol{t}}$", fontsize=12)
    ax.set_title("the body")

    ax = axes[1]
    n_turn, rings = 24, np.array([0.30, 0.55, 0.78, 1.0])
    turn = np.linspace(0.0, 2.0 * np.pi, n_turn + 1)
    rim = np.stack([np.interp(turn, angle, outline[:, i]) for i in (0, 1)], axis=1)
    grid = rings[:, None, None] * rim
    ax.fill(*rim.T, color=c["fill"], lw=0)
    for ring in grid:
        ax.plot(*ring.T, color=c["muted"], lw=1.0)
    for j in range(n_turn):
        ax.plot(*grid[:, j].T, color=c["muted"], lw=1.0)
    core = grid[0, :-1]                                                      # the inside: a fan of quads
    for j in range(0, n_turn, 2):
        ax.plot([0, core[j, 0]], [0, core[j, 1]], color=c["muted"], lw=1.0)
    cell = np.array([grid[1, 2], grid[2, 2], grid[2, 3], grid[1, 3]])
    ax.fill(*cell.T, color=orange, alpha=0.55, lw=0)
    points = np.concatenate([grid[:, :-1].reshape(-1, 2), [[0, 0]]])
    ax.plot(*points.T, "o", ms=3.4, color=c["ink"])
    on_support = (turn[:-1] > np.radians(140)) & (turn[:-1] < np.radians(215))
    ax.plot(*grid[-1, :-1][on_support].T, "o", ms=7, color=blue)
    ax.annotate(r"cell $\Omega_e$", cell.mean(axis=0), (1.75, 1.18), fontsize=11,
                arrowprops={"arrowstyle": "-", "color": c["muted"], "lw": 1.0})
    ax.annotate(r"node $a$: $\mathbf{u}_a$", grid[-1, 22], (1.85, -1.2), fontsize=11,
                arrowprops={"arrowstyle": "-", "color": c["muted"], "lw": 1.0})
    ax.text(-2.68, 0.98, "prescribed nodes", fontsize=10)
    ax.set_title("its mesh")
    return fig


def shape_functions(c: dict):
    """Three shape functions on the parent square, with the nodes and the points of the default rule."""
    import dyna_jax as dj

    blue, orange, _ = c["series"]
    middle = "#f2f5f7" if c["page"] == "#ffffff" else "#26333c"
    colours = matplotlib.colors.LinearSegmentedColormap.from_list("dj", [orange, middle, blue])
    line = np.linspace(-1.0, 1.0, 101)
    xi = np.stack(np.meshgrid(line, line), axis=-1).reshape(-1, 2)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.1), layout="constrained", sharey=True)
    for ax, (name, a, title) in zip(axes, (("quad4", 0, "quad4, corner"), ("quad8", 0, "quad8, corner"),
                                           ("quad8", 4, "quad8, middle of an edge"))):
        element = dj.elements.reference_element(name)
        values = np.asarray(element.shape_functions(xi))[:, a].reshape(101, 101)
        image = ax.contourf(line, line, values, levels=np.linspace(-1.0, 1.0, 21), cmap=colours)
        nodes, points = np.asarray(element.nodes), np.asarray(element.points)
        ax.plot(*nodes.T, "o", ms=6, color=c["ink"], clip_on=False, label="nodes")
        ax.plot(*nodes[a], "o", ms=13, mfc="none", mec=c["ink"], mew=1.6, clip_on=False)
        ax.plot(*points.T, "x", ms=6, color=c["ink"], mew=1.3, label="quadrature points")
        ax.set(title=title, xlabel=r"$\xi$", aspect="equal", xticks=(-1, 0, 1), yticks=(-1, 0, 1))
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel(r"$\eta$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    bar = fig.colorbar(image, ax=axes, shrink=0.85, ticks=(-1, -0.5, 0, 0.5, 1))
    bar.set_label(r"$N_a(\xi,\eta)$")
    bar.outline.set_visible(False)
    return fig


def contact(c: dict):
    """The normal force of the penalty law, and the friction force along a motion forward, back, then forward."""
    import jax

    from dyna_jax.elements import contact as law

    blue, orange, _ = c["series"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), layout="constrained")
    ax = axes[0]
    gap = np.linspace(-1.0, 1.0, 201)
    ax.plot(gap, -np.asarray(jax.grad(lambda g: law.energy(g, 1.0))(gap)), color=blue, label="penalty")
    ax.plot([0, 0, 1], [1.08, 0, 0], color=orange, ls=(0, (4, 2)), label="exact condition")
    ax.set(xlabel=r"gap $g$", ylabel=r"normal force $N$", xticks=(0,), yticks=(0,), title="normal force")
    ax.text(-0.93, 0.34, r"slope $-k$", color=c["ink"])
    ax.legend(loc="upper right")
    ax = axes[1]
    path = np.concatenate([np.linspace(0, 2, 81), np.linspace(2, -0.8, 113), np.linspace(-0.8, 1.2, 81)])
    k, limit, slip, force = 2.0, np.array([0.8]), 0.0, []
    for motion in path:                                   # the radial return of each increment, from the slip left
        traction = float(law.coulomb(np.array([[-k * (motion - slip)]]), limit)[0][0, 0])
        slip = motion + traction / k
        force.append(-traction)                           # the force that drags the slave
    ax.plot(path, force, color=blue)
    for level, name in ((0.8, r"$\mu N$"), (-0.8, r"$-\mu N$")):
        ax.axhline(level, color=c["muted"], lw=0.9, ls=(0, (4, 3)))
        ax.text(2.32, level, name, va="center")
    ax.text(0.28, 0.12, r"stuck: slope $k$", color=c["ink"])
    ax.text(0.62, 0.90, "sliding", color=c["ink"])
    ax.set(xlabel="tangential motion", ylabel="friction force (opposite)", xticks=(0,), yticks=(0,),
           ylim=(-1.05, 1.12), xlim=(-1, 2.3), title="friction force, along a forward and back motion")
    return fig


def spectral_radius(c: dict):
    """The largest |eigenvalue| of one step of the scheme on u'' + omega^2 u = 0, against h / T."""
    from dyna_jax.integrators._schemes import _coefficients

    ratio = np.logspace(-2, 2, 161)                       # h / T
    fig, ax = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    for rho, colour in zip((1.0, 0.8, 0.5), c["series"]):
        radius = [amplification(_coefficients(rho), 2 * np.pi * r) for r in ratio]
        ax.semilogx(ratio, radius, color=colour)
        ax.text(ratio[-1] * 1.12, radius[-1], rf"$\rho_\infty={rho:g}$", va="center")
    ax.axvline(1 / 20, color=c["muted"], lw=0.9, ls=(0, (4, 3)))
    ax.text(1 / 18.5, 0.46, "20 steps per period", color=c["muted"])
    ax.grid(axis="y")
    ax.set(xlabel="time step / period of the mode", ylabel="amplitude kept per step", ylim=(0.4, 1.04),
           xlim=(ratio[0], ratio[-1]))
    return fig


def amplification(coefficients, omega_h: float) -> float:
    """The spectral radius of the amplification matrix of one step (m = 1, h = 1), from the images of the states
    (u, v, a) = (1, 0, 0), (0, 1, 0), (0, 0, 1) by the step of the page ``theory/time_integration``."""
    alpha_m, alpha_f, gamma, beta = coefficients
    k = omega_h ** 2
    columns = []
    for u, v, a in np.eye(3):
        ca, cu = (1 - alpha_m) / beta, 1 - alpha_f
        start = u + v + a / 2
        du = -(cu * k * start + a + alpha_f * k * u) / (ca + cu * k)
        columns.append([start + du, v + a + gamma / beta * du, a + du / beta])
    return float(np.abs(np.linalg.eigvals(np.array(columns).T)).max())


def identified_field(c: dict, cache={}):
    """The true and the identified moduli, and the gradient at the start, by the code of the page."""
    if not cache:
        text = (SITE / "differentiability.md").read_text(encoding="utf-8")
        for block in re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)[:2]:
            exec(compile(block, "differentiability.md", "exec"), cache)
        cache["start"] = np.asarray(cache["objective"](np.zeros(cache["nx"] * cache["ny"]))[1])
    blue, orange, _ = c["series"]
    middle = "#f2f5f7" if c["page"] == "#ffffff" else "#26333c"
    moduli = matplotlib.colors.LinearSegmentedColormap.from_list("E", [c["fill"], blue])
    slopes = matplotlib.colors.LinearSegmentedColormap.from_list("dJ", [blue, middle, orange])
    ny, nx = cache["ny"], cache["nx"]
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.3), layout="constrained")
    x, y = np.linspace(0, 2, nx + 1), np.linspace(0, 1, ny + 1)
    for ax, (field, title) in zip(axes, ((cache["E_true"], "true moduli"), (cache["E_found"], "identified moduli"))):
        image = ax.pcolormesh(x, y, field.reshape(ny, nx) / 1e9, cmap=moduli, vmin=25, vmax=75)
        ax.set_title(title)
    fig.colorbar(image, ax=axes[:2], location="bottom", shrink=0.5, aspect=30, label="E (GPa)").outline.set_visible(
        False)
    top = np.abs(cache["start"]).max()
    image = axes[2].pcolormesh(x, y, cache["start"].reshape(ny, nx) / top, cmap=slopes, vmin=-1, vmax=1)
    axes[2].set_title("gradient at the start")
    fig.colorbar(image, ax=axes[2], location="bottom", shrink=0.9, aspect=27, ticks=(-1, 0, 1),
                 label=r"$\partial J/\partial p_c$, over its largest value").outline.set_visible(False)
    for ax in axes:
        ax.set(aspect="equal", xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    return fig


FIGURES = {"continuum": continuum, "shape-functions": shape_functions, "contact": contact,
           "spectral-radius": spectral_radius, "identified-field": identified_field}


def main(names: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names or FIGURES:
        for theme, colours in THEMES.items():
            with plt.rc_context(style(colours)):
                fig = FIGURES[name](colours)
                path = OUT / f"{name}-{theme}.png"
                fig.savefig(path, dpi=200)
                plt.close(fig)
            _log.info("%s", path.relative_to(SITE))


if __name__ == "__main__":
    main(sys.argv[1:])
