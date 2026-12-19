"""Render the figure of the how-to guide on brake squeal, ``docs/site/_static/brake-squeal.png``: the unstable complex
mode of the coarse disc brake of Sadet et al. (``examples/geom_usecase/sadet_brake_coarse.msh``, friction 0.6), the
mode that squeals, computed by DynaJAX (the model of ``examples/usecase/CEA_homotopique.ipynb``).

    JAX_PLATFORMS=cpu python tools/site/brake_image.py      # about a minute on the CPU
"""
import logging
from pathlib import Path

import jax.numpy as jnp

import dyna_jax as dj

ROOT = Path(__file__).resolve().parents[2]
_log = logging.getLogger("brake_image")
#: The amplification of the mode shape (mass-normalized) in the figure.
WARP = 0.003


def brake(friction: float = 0.6) -> dj.model.Structure:
    """The coarse brake pressed at 25 bar, its disc turning at 8.17 rad/s (the notebook's model)."""
    deck = dj.exchange.read_deck(ROOT / "examples" / "geom_usecase" / "sadet_brake_coarse.msh", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    ground = mesh.node_sets["GROUND"]
    mesh = mesh.with_cells("spring1", ground[:, None], element_set="GROUND")
    model = dj.model.Setup(mesh)
    damping = {"damping_mass": 25.0, "damping_stiffness": 5e-8}
    model.material("disc", E=130e9, nu=0.3, rho=7200.0, **damping)
    model.material("plate", E=170e9, nu=0.3, rho=7300.0, **damping)
    model.material("lining", law="orthotropic_elastic", rho=2600.0, Ex=6.5e9, Ey=6.5e9, Ez=3.5e9, nu_xy=0.15,
                   nu_yz=0.2, nu_xz=0.2, G_xy=6.5e9 / 2.3, G_yz=1e9, G_xz=1e9, **damping)
    model.assign("disc", cells="DISC")
    model.assign("plate", cells="PLATE")
    model.assign("lining", cells="LINING")
    model.elements("ground", cells="GROUND", formulation="spring", z=0.25879)
    model.displacement("hub", nodes="HUB", x=0.0, y=0.0, z=0.0)
    model.displacement("guide", nodes="GUIDE", x=0.0, y=0.0)
    model.pressure("press", facets="BACK", p=25e5)
    for side in ("IN", "OUT"):
        model.contact(f"rub_{side.lower()}", slave=f"CONTACT_{side}", master=f"TARGET_{side}", friction=friction,
                      method="lagrange", drive="rotation", omega=8.17, axis="z")
    return model.build()


def main() -> Path:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structure = brake()
    pressed = dj.analysis.static_analysis(structure)
    lin = dj.analysis.linearize(structure, pressed, slip_damping=True)
    modes = dj.analysis.modal_analysis(lin.stiffness, lin.mass, 80, C=lin.damping,
                                       settings=dj.analysis.modal_settings(symmetric=False))
    k = int(jnp.argmax(modes.eigenvalues.real))
    _log.info("most unstable mode %d: %.1f Hz, real part %.1f 1/s", k, float(modes.eigenvalues[k].imag) / 6.283185,
              float(modes.eigenvalues[k].real))
    scene = dj.view.scene(structure, modes)
    path = ROOT / "docs" / "site" / "_static" / "brake-squeal.png"
    look = dj.view.Style(bar=None, edge_color="#33424b", background=None)
    dj.view.shot(scene, path, step=k, size=(1400, 1000), component="z", cmap="RdBu_r", title=False, triad=False,
                 edges=True, warp=WARP, style=look, camera="iso")
    from PIL import Image                                   # matplotlib's dependency: trim the empty margins

    image = Image.open(path)
    image.crop(image.getbbox()).save(path, optimize=True)
    return path


if __name__ == "__main__":
    print(main())
