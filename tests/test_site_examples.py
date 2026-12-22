"""The Examples section of the site (``docs/site/examples``, decision ``docs/decisions/2026-12-19-site-examples.md``):
the notebooks of ``examples/`` and nothing else, each page the text and the code of its notebook today.

The pages are written by ``tools/site/examples.py``, which runs the notebooks; nothing runs here (about 0.1 s). No
tolerance: a page equals its notebook, or the tool is to be run again.
"""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("dyna_jax_site_examples", ROOT / "tools" / "site" / "examples.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)
INDEX = (tool.PAGES / "index.md").read_text(encoding="utf-8")


def test_the_section_holds_the_notebooks_and_nothing_else():
    stems = {path.stem for path in tool.notebooks()}
    assert {page.stem for page in tool.PAGES.glob("*.md")} == stems | {"index"}
    toctree = re.search(r"```\{toctree\}\n(.*?)```", INDEX, re.S).group(1)
    assert set(re.findall(r"^.+ <(\S+)>$", toctree, re.M)) == stems
    assert set(re.findall(r"^:link: (\S+)$", INDEX, re.M)) == stems, "a card for each notebook"
    assert set(tool.EXAMPLES) == stems, "EXAMPLES of tools/site/examples.py: the card of each notebook"


def test_the_gallery_is_the_one_the_tool_writes():
    """The cards and the menu of the index, in their two groups, and a thumbnail each at the common size."""
    written = tool.CARDS.search(INDEX).group(0).split("\n", 1)[1].rsplit("<!--", 1)[0]
    assert written == tool.cards(tool.notebooks()), "run: python tools/site/examples.py"
    for stem in tool.EXAMPLES:
        header = (tool.PAGES / "images" / f"{stem}_thumb.png").read_bytes()[16:24]      # the IHDR of a PNG
        assert (int.from_bytes(header[:4]), int.from_bytes(header[4:])) == tool.THUMBNAIL


@pytest.mark.parametrize("path", tool.notebooks(), ids=lambda p: p.name)
def test_a_page_is_that_of_its_notebook(path):
    page = (tool.PAGES / f"{path.stem}.md").read_text(encoding="utf-8")
    redo = f"run: python tools/site/examples.py {path.relative_to(ROOT)}"
    assert f"(run {tool.run_key(path)})" in page.split("\n", 1)[0], redo
    assert tool.head(path) in page.split("\n")[:4], f"the links under the title; {redo}"
    start = 0
    for kind, source in tool.cells(path):
        text = source.strip() if kind == "markdown" else source.strip("\n")
        if start == 0:                                          # the links stand between the title and the text
            title, _, text = text.partition("\n")
            assert title in page.split("\n")[:3], f"the title; {redo}"
            text = text.strip()
        start = page.find(text, start)
        assert start >= 0, f"a {kind} cell is not in the page, or not at its place; {redo}:\n{text[:200]}"
        start += len(text)


def test_the_figures_are_those_of_the_pages():
    shown = {name for page in tool.PAGES.glob("*.md")
             for name in re.findall(r"images/([\w.-]+\.png)", page.read_text(encoding="utf-8"))}
    assert shown == {path.name for path in (tool.PAGES / "images").glob("*.png")}
