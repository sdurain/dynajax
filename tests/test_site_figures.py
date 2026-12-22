"""The figures of the elements are those of the tables of the library (``tools/site/element_figures.py``)."""
import importlib.util
from pathlib import Path

import numpy as np

import dyna_jax as dj

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("element_figures", ROOT / "tools" / "site" / "element_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_figures_are_those_of_the_tables():
    """The text of every SVG, exactly: its coordinates are rounded to 0.1 pixel. A table that changes, or a new cell,
    needs ``python tools/site/element_figures.py``."""
    script = _script()
    for name, text in script.figures().items():
        assert (script.OUT / name).read_text(encoding="utf-8") == text, name


def test_each_figure_shows_every_node_and_every_point():
    """One disc per node, numbered from 0, and one cross per point of the full rule, or of the rule of the shells."""
    script = _script()
    drawn = script.figures()
    for name in (*script.SOLIDS, *script.PLANAR):
        ref = dj.elements.reference_element(name)
        svg = drawn[f"{name}.svg"]
        assert svg.count("<circle") == ref.n_nodes and svg.count(script.POINT) == ref.n_points, name
        assert all(f">{number}</text>" in svg for number in range(ref.n_nodes)), name
    for name, ref in dj.elements.shell.REFERENCES.items():
        svg = drawn[f"shell_{name}.svg"]
        assert svg.count("<circle") == len(np.asarray(ref.nodes))
        assert svg.count(script.POINT) == len(np.asarray(ref.points))
