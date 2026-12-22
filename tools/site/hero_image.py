"""Render the three figures of the landing page of the site, ``docs/site/_static/hero-{mode,response,gradient}.png``,
on one structure, a swept wing in aluminium clamped at its root: a mode shape, the response of its tip to a harmonic
force, and the gradient of the frequency of that mode with respect to the thickness of every element.

    JAX_PLATFORMS=cpu python tools/site/hero_image.py      # about a minute on the CPU
"""
import logging
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))                      # the dyna_jax of this tree, not the installed one
import dyna_jax as dj  # noqa: E402

STATIC = ROOT / "docs" / "site" / "_static"
_log = logging.getLogger("hero_image")
THICKNESS = 0.012                  # m
MODE = 4                           # the mode shown, counted from 0: bending and torsion together
#: The mode is seen from low, where its twist shows; the gradient, a colour on the flat wing, from higher.
CAMERAS = {"mode": {"view": "iso", "azimuth": -62, "elevation": -4},
           "gradient": {"view": "iso", "azimuth": -62, "elevation": 35}}
INK = "#7b8d98"                    # read on the light and on the dark background of the page


def wing(n_span: int = 48, n_chord: int = 14) -> dj.model.Structure:
    """A flat wing of shells: 3 m of half span, a chord of 1.0 m at the root and 0.4 m at the tip, swept back 0.9 m."""
    s, c = np.meshgrid(np.linspace(0.0, 1.0, n_span + 1), np.linspace(0.0, 1.0, n_chord + 1))
    nodes = np.stack([0.9 * s + c * (1.0 - 0.6 * s), 3.0 * s], axis=-1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(n_span), np.arange(n_chord))
    first = (j * (n_span + 1) + i).ravel()
    quads = np.stack([first, first + n_span + 1, first + n_span + 2, first + 1], axis=1)
    tip = int(np.flatnonzero((s.ravel() == 1.0) & (c.ravel() == 1.0))[0])
    mesh = dj.model.Mesh(nodes, {"quad4": quads}).with_sets(
        node_sets={"root": np.flatnonzero(s.ravel() == 0.0), "tip": [tip]})
    model = dj.model.Setup(mesh)
    model.elements("skin", formulation="shell", thickness=THICKNESS)
    model.material("aluminium", E=70e9, nu=0.33, rho=2700.0, damping_mass=2.0, damping_stiffness=2e-5)
    model.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)
    model.force("shaker", nodes="tip", z=1.0)
    return model.build()


def frequencies(structure, thickness):
    values = {"skin.thickness": thickness}
    modes = dj.analysis.modal_analysis(structure.stiffness(values), structure.mass(values), MODE + 4)
    return modes.frequencies, modes


def trimmed(path: Path) -> None:
    """Cut the transparent margins of an image."""
    from PIL import Image

    image = Image.open(path)
    image.crop(image.getbbox()).save(path, optimize=True)


def response_figure(path: Path, frequency, amplitude, f_mode: float) -> None:
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, ax = plt.subplots(figsize=(5.0, 2.9), layout="constrained")
        ax.semilogy(frequency, amplitude, color="#1f86ad", lw=1.8)
        near = np.argmin(np.abs(frequency - f_mode))
        ax.plot(frequency[near], amplitude[near], "o", color="#e8743b", ms=8)
        ax.set(xlabel="frequency (Hz)", ylabel="tip amplitude (m/N)", xlim=(frequency[0], frequency[-1]))
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, dpi=220, transparent=True)
        plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structure = wing()
    thickness = jnp.full(structure.mesh.n_cells, THICKNESS)
    f, modes = frequencies(structure, thickness)
    _log.info("%d free dofs; frequencies (Hz): %s", structure.dofmap.n_free, np.round(np.asarray(f), 2))
    gradient = np.asarray(jax.grad(lambda t: frequencies(structure, t)[0][MODE])(thickness))
    # the frequencies of a plate are proportional to its thickness: the gradient times t sums to f
    _log.info("mode %d: %.2f Hz; sum of t df/dt over the elements: %.2f Hz", MODE + 1, f[MODE],
              gradient.sum() * THICKNESS)

    look = dj.view.Style(bar=None, edge_color="#33424b", background=None)
    shared = dict(size=(1500, 1000), title=False, triad=False, style=look, edges=True)
    scene = dj.view.scene(structure, modes)
    dj.view.shot(scene, STATIC / "hero-mode.png", step=MODE, component="z", cmap="RdBu_r",
                 camera=CAMERAS["mode"], **shared)
    # per unit area of skin, so that the picture does not show the size of the elements
    corners = np.asarray(structure.mesh.nodes)[np.asarray(structure.mesh.cells["quad4"])][..., :2]
    d1, d2 = corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]
    density = gradient / (0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])) * 1e-3   # Hz/mm per m2
    top = float(np.percentile(np.abs(density), 98))
    scene = dj.view.scene(structure, cell_data={"df_dt": density})
    dj.view.shot(scene, STATIC / "hero-gradient.png", field="df_dt", cmap="PuOr_r", clim=(-top, top), warp=None,
                 annotate=False, camera=CAMERAS["gradient"], **shared)
    for name in ("mode", "gradient"):
        trimmed(STATIC / f"hero-{name}.png")

    grid = jnp.linspace(1.0, 1.15 * float(f[MODE]), 600)
    tip = int(structure.mesh.node_sets["tip"][0])
    motion = dj.analysis.harmonic_analysis(
        structure, None, {"frequency": grid}, observe={"tip": lambda r: r.displacement[tip, 2]},
        settings=dj.analysis.harmonic_settings(method="modal", modes=30))
    response_figure(STATIC / "hero-response.png", np.asarray(grid), np.abs(np.asarray(motion.observed["tip"])),
                    float(f[MODE]))


if __name__ == "__main__":
    main()
