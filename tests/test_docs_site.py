"""The documentation site, ``docs/site`` (decision ``docs/decisions/2026-12-15-documentation-site.md``): what its
readers run and copy, checked without Sphinx (the build itself is ``tools/docs.sh``, in its own environment).

* Every script of its galleries (``docs/site/sources/*/plot_*.py``: the first steps, the learning path, the checks
  of the verification) runs on its own, in a subprocess, from an empty folder, with the ``dyna_jax`` of this tree:
  exit status 0. The first steps run in every check; the chapters of the learning path and the checks are marked
  ``slow`` (``--slow``, ``tools/check.sh --full``): 16 scripts of 10 to 70 s each, and the build of the site runs
  them all anyway; one that imports pyvista or draws with the viewer (``dj.view.figure``, ``show``, ``shot``,
  ``film``: VTK off screen) is marked ``render``.
* Every script has a title and an ``example-meta`` block with a known level, and its lines of code are at most
  `COLUMNS` characters (the rule of the examples, ``tests/test_examples.py``).
* Every ```` ```python ```` block of a Markdown page of the site runs, in order, in one namespace per page (marked
  ``render`` when a block renders, as the scripts).

The figures the scripts claim are printed by them and checked by their own ``assert`` lines, with the tolerances
written next to them; the times are those of their ``:runtime:`` line, measured on the CPU of the reference workstation.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "site"
SCRIPTS = sorted((SITE / "sources").rglob("plot_*.py"))
PAGES = sorted(p for p in SITE.rglob("*.md") if "_build" not in p.parts)
#: The longest line of code of a script or a block of a page (the rule of the examples).
COLUMNS = 88
#: The galleries whose scripts run in every check (the others only with ``--slow``).
FAST_GALLERIES = {"first_steps"}
#: The time a script may take here before the test stops it (a hang, never a slow but possible run).
TIMEOUT = 900
LEVELS = {"beginner", "intermediate", "advanced", "research"}
_META = re.compile(r"^\.\. example-meta::\s*\n((?:[ \t]+:[\w-]+:.*\n?)+)", re.M)
_BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def _environment():
    env = dict(os.environ, JAX_PLATFORMS="cpu", MPLBACKEND="Agg", PYVISTA_OFF_SCREEN="true", PYTHONHASHSEED="0")
    if not env.get("DISPLAY"):                      # no X server: EGL, as the build of the site (conf.py)
        env.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    return env


def _meta(path):
    match = _META.search(path.read_text(encoding="utf-8"))
    return dict(re.findall(r":([\w-]+):[ \t]*(.*)", match.group(1))) if match else {}


#: Code that renders with VTK off screen: pyvista, or the viewer (its 3D figures go through pyvista).
_RENDERS = re.compile(r"^\s*import pyvista|^\s*from pyvista|dj\.view\.(figure|show|shot|film)", re.M)


def _script_params():
    params = []
    for path in SCRIPTS:
        text = path.read_text(encoding="utf-8")
        marks = []
        if path.relative_to(SITE / "sources").parts[0] not in FAST_GALLERIES:
            marks.append(pytest.mark.slow)
        if _RENDERS.search(text):
            marks.append(pytest.mark.render)
        params.append(pytest.param(path, marks=marks, id=str(path.relative_to(SITE / "sources"))))
    return params


def test_the_galleries_have_scripts():
    folders = {p.parent.relative_to(SITE / "sources").parts[0] for p in SCRIPTS}
    assert {"first_steps", "learn", "checks"} == folders, folders


@pytest.mark.parametrize("path", _script_params())
def test_every_script_runs_on_its_own(path, tmp_path):
    done = subprocess.run([sys.executable, str(path)], cwd=tmp_path, env=_environment(), capture_output=True,
                          text=True, timeout=TIMEOUT)
    assert done.returncode == 0, f"{path.name} failed:\n{done.stdout[-3000:]}\n{done.stderr[-6000:]}"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: str(p.relative_to(SITE / "sources")))
def test_every_script_has_a_title_a_level_and_short_lines(path):
    text = path.read_text(encoding="utf-8")
    title = re.match(r'r?"""\s*\n.+\n={3,}\n', text)
    assert title, f"{path.name}: no title (a docstring whose first line is underlined)"
    meta = _meta(path)
    assert meta.get("level", "").strip() in LEVELS, f"{path.name}: example-meta level {meta.get('level')!r}"
    assert meta.get("domain", "").strip(), f"{path.name}: example-meta without a domain"
    start = text.count("\n", 0, text.index('"""', 3)) + 1        # the last line of the docstring
    long = [n for n, line in enumerate(text.splitlines(), 1)
            if n > start and len(line) > COLUMNS and not line.lstrip().startswith("#")]
    assert not long, f"{path.name}: lines of code longer than {COLUMNS} characters (text cells aside): {long}"


def _page_params():
    params = []
    for page in PAGES:
        blocks = _BLOCK.findall(page.read_text("utf-8"))
        if blocks:
            marks = [pytest.mark.render] if any(_RENDERS.search(block) for block in blocks) else []
            params.append(pytest.param(page, marks=marks, id=str(page.relative_to(SITE))))
    return params


RUNNER = """
import re, sys, traceback
text = open(sys.argv[1], encoding="utf-8").read()
namespace = {"__name__": "docs_page"}
for number, block in enumerate(re.findall(r"^```python\\n(.*?)^```", text, flags=re.S | re.M), 1):
    try:
        exec(compile(block, f"{sys.argv[1]} block {number}", "exec"), namespace)
    except Exception:
        print(f"block {number} ({block.strip().splitlines()[0]}) failed:")
        traceback.print_exc(limit=4)
        sys.exit(1)
"""


@pytest.mark.parametrize("page", _page_params())
def test_every_python_block_of_a_page_runs(page, tmp_path):
    text = page.read_text(encoding="utf-8")
    long = [line for block in _BLOCK.findall(text) for line in block.splitlines() if len(line) > COLUMNS]
    assert not long, f"{page.name}: lines of code longer than {COLUMNS} characters: {long}"
    done = subprocess.run([sys.executable, "-c", RUNNER, str(page)], cwd=tmp_path, env=_environment(),
                          capture_output=True, text=True, timeout=TIMEOUT)
    assert done.returncode == 0, f"{page.name}:\n{done.stdout[-4000:]}\n{done.stderr[-4000:]}"
