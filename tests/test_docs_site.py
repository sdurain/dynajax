"""The documentation site, ``docs/site`` (decision ``docs/decisions/2026-12-19-site-like-torch-fem.md``): its menu, and
what its readers run and copy, checked without Sphinx (the build itself is ``tools/docs.sh``, in its own environment).

* The first level of the menu is the one decided, in its order, and every page is in it once; no file of the site names
  a section that was removed.
* Every ```` ```python ```` block of a Markdown page of the site runs, in order, in one namespace per page, in a
  subprocess, from an empty folder, with the ``dyna_jax`` of this tree; marked ``render`` when a block renders (pyvista,
  or the viewer: ``dj.view.figure``, ``show``, ``shot``, ``film``, VTK off screen).
* Every script of the checks of the verification (``docs/site/sources/checks/plot_*.py``) runs the same way: exit
  status 0. They are marked ``slow`` (``--slow``, ``tools/check.sh --full``), and the build of the site runs them
  anyway.
* Every script has a title and an ``example-meta`` block with a known level; the lines of code of the scripts and of
  the pages are at most `COLUMNS` characters (the rule of the examples, ``tests/test_examples.py``).

The figures the scripts and the pages claim are checked by their own ``assert`` lines, with the tolerances written next
to them; the times are those of the ``:runtime:`` lines, measured on the CPU of the reference workstation.
"""
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import dyna_jax as dj

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "site"
SCRIPTS = sorted((SITE / "sources").rglob("plot_*.py"))
PAGES = sorted(p for p in SITE.rglob("*.md") if "_build" not in p.parts)
#: The longest line of code of a script or a block of a page (the rule of the examples).
COLUMNS = 88
#: The first level of the menu, in its order: the title and the page of each entry of the ``toctree`` of ``index.md``.
MENU = [("About", "self"), ("Installation", "installation"), ("Getting Started", "getting_started"),
        ("Differentiability", "differentiability"), ("Examples", "examples/index"), ("Theory", "theory/index"),
        ("Performance", "performance"), ("Verification", "verification/index"), ("Models", "models/index"),
        ("Analyses", "analyses/index"), ("Materials", "materials/index"), ("Elements", "elements/index"),
        ("Mesh", "mesh/index"), ("Solvers", "solvers/index"), ("API", "api/index"),
        ("Development", "developer/index")]
#: The sections removed with the menu at the top: no link, path or title of theirs.
REMOVED = re.compile(
    r"user_guide|\bhowto/|/howto\b|\b[Hh]ow-to\b|\btutorials/|\bTutorials\b|DynaJAX 101|first_steps"
    r"|\bplot_\d\d_(?:quickstart|first_|fem_|meshes_|shape_|materials_|boundary_|assembly|static_|modal_"
    r"|structural_|automatic_|sensitivity_|compile_)|/learn/|\bbackground/|/reference/(?:index|glossary)"
    r"|getting_started/|docs/getting-started|brake_image|\{term\}|verification/performance")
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
        marks = [pytest.mark.slow]
        if _RENDERS.search(text):
            marks.append(pytest.mark.render)
        params.append(pytest.param(path, marks=marks, id=str(path.relative_to(SITE / "sources"))))
    return params


def _entries(page):
    """``[(title or None, target)]`` of the toctrees of a page of the site, its options left out."""
    text = page.read_text(encoding="utf-8")
    if page.suffix == ".rst":
        bodies = re.findall(r"^\.\. toctree::\n((?:[ \t]+.*\n|\n)*)", text, re.M)
    else:
        bodies = re.findall(r"^```\{toctree\}\n(.*?)^```", text, re.S | re.M)
    lines = [line.strip() for body in bodies for line in body.splitlines()]
    found = [re.fullmatch(r"(?:(.+?) <(.+)>|(.+))", line) for line in lines if line and not line.startswith(":")]
    return [(m.group(1), m.group(2) or m.group(3)) for m in found]


def test_the_first_level_of_the_menu_is_the_one_decided():
    assert _entries(SITE / "index.md") == MENU


def test_every_page_is_in_the_menu_once():
    """The pages written by hand (the checks and the API pages of the packages are generated at the build)."""
    listed = []
    for page in [*PAGES, SITE / "api" / "index.rst"]:
        for _, target in _entries(page):
            if target != "self":
                base = SITE if target.startswith("/") else page.parent
                listed.append((base / target.lstrip("/")).relative_to(SITE).as_posix())
    written = {p.relative_to(SITE).with_suffix("").as_posix() for p in PAGES if "checks" not in p.parts}
    assert len(listed) == len(set(listed)), sorted(name for name in set(listed) if listed.count(name) > 1)
    assert written - {"index"} <= set(listed), sorted(written - {"index"} - set(listed))


def test_no_file_of_the_site_names_a_removed_section():
    """The files of the site that git tracks, the tools that write them and the public README."""
    listed = subprocess.run(["git", "ls-files", "docs/site", "tools/site", "tools/docs.sh", "tools/release",
                             "CONTRIBUTING.md", ".github"], cwd=ROOT, capture_output=True, text=True, check=True)
    paths = [ROOT / name for name in listed.stdout.splitlines()
             if name.endswith((".md", ".rst", ".py", ".html", ".css", ".sh", ".yml"))]
    assert len(paths) > 50, len(paths)
    found = [f"{path.relative_to(ROOT)}:{number}: {match.group(0)!r}" for path in paths if path.is_file()
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             for match in [REMOVED.search(line)] if match]
    assert not found, "\n".join(found)


def test_the_scripts_are_those_of_the_checks():
    assert {p.parent.relative_to(SITE / "sources").as_posix() for p in SCRIPTS} == {"checks"}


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


def _topics():
    """``docs/site/_ext/topics.py``, the page and the theory of each public name."""
    spec = importlib.util.spec_from_file_location("topics", SITE / "_ext" / "topics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _theory_labels():
    """``{label: page}`` of the sections of the theory, the page as ``theory/<name>``."""
    return {label: f"theory/{page.stem}" for page in (SITE / "theory").glob("*.md")
            for label in re.findall(r"^\(([\w-]+)\)=$", page.read_text("utf-8"), re.M)}


def test_the_reference_and_the_theory_link_each_other():
    """The reference page of a public name cites the section of its theory, and the page of this section links back."""
    labels, missing = _theory_labels(), []
    for name, (page, theory) in _topics().TOPICS.items():
        if theory is None:
            continue
        reference = (SITE / f"{page}.md").read_text("utf-8")
        back = (SITE / f"{labels[theory]}.md").read_text("utf-8")
        if not re.search(rf"\(#{theory}\)|\{{ref\}}`(?:[^`<]*<)?{theory}>?`", reference):
            missing.append(f"{name}: {page} does not cite {theory}")
        if not re.search(rf"\{{doc\}}`(?:[^`<]*<)?/{page}>?`", back):
            missing.append(f"{name}: {labels[theory]} does not link {page}")
    assert not missing, "\n".join(missing)


def test_every_public_name_has_its_reference_page_and_its_theory():
    """One entry of ``topics.TOPICS`` per public function, class and module, per declaration of ``Setup`` and for
    ``dj.log``; its page exists and gives its signature or names it; its theory is a label of a page of the theory."""
    import dyna_jax as dj
    topics = _topics().TOPICS
    packages = [name for name in dir(dj) if isinstance(getattr(dj, name), types.ModuleType) and hasattr(
        getattr(dj, name), "__all__") and not name.startswith("_")]
    public = {f"{package}.{name}" for package in packages for name in getattr(dj, package).__all__
              if callable(getattr(getattr(dj, package), name)) or isinstance(getattr(getattr(dj, package), name),
                                                                           types.ModuleType)}
    setup = {f"model.Setup.{name}" for name, value in vars(dj.model.Setup).items()
             if not name.startswith("_") and not isinstance(value, property)}
    assert len(public) > 80 and len(setup) > 15, (len(public), len(setup))
    assert set(topics) == public | setup | {"log"}, sorted(set(topics) ^ (public | setup | {"log"}))

    labels = _theory_labels()
    wrong = [f"{name}: no label {theory} in theory/" for name, (_, theory) in topics.items()
             if theory is not None and theory not in labels]
    for name, (page, _) in topics.items():
        path = SITE / f"{page}.md"
        if not path.is_file():
            wrong.append(f"{name}: no page {page}")
        elif not re.search(rf"\b{re.escape(name.rsplit('.', 1)[-1])}\b", path.read_text("utf-8")):
            wrong.append(f"{name}: {page} does not name it")
    assert not wrong, "\n".join(wrong)


@pytest.mark.slow
def test_the_bending_tables_of_the_elements_are_those_of_the_library():
    """The deflection of a cantilever 1 x 0.1 x 0.1 of 10 x 2 x 2 cells over that of the beam theory, against the table
    of ``elements/solids.md`` (nu = 0.3 and 0.499) and the sentence of ``elements/planar.md`` (plane stress), rounded as
    they write it: within 0.006 (0.005 at most measured)."""
    grid = np.linspace(0, 0.1, 3)
    nodes = np.array([[x, y, z] for x in np.linspace(0, 1, 11) for y in grid for z in grid])
    first = np.array([9 * i + 3 * j + k for i in range(10) for j in (0, 1) for k in (0, 1)])
    cells = first[:, None] + np.array([0, 9, 12, 3, 1, 10, 13, 4])
    hexa = dj.model.Mesh(nodes, {"hex8": cells})
    six = ([0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6])
    tetra = dj.model.Mesh(nodes, {"tet4": np.concatenate([cells[:, corners] for corners in six])})
    x, y = np.meshgrid(np.linspace(0, 1, 11), grid)
    first = np.array([11 * j + i for j in (0, 1) for i in range(10)])[:, None]
    quad_cells = first + np.array([0, 1, 12, 11])
    plane = np.c_[x.ravel(), y.ravel()]
    quad = dj.model.Mesh(plane, {"quad4": quad_cells})
    tri = dj.model.Mesh(plane, {"tri3": np.r_[quad_cells[:, [0, 1, 2]], quad_cells[:, [0, 2, 3]]]})

    def ratio(mesh, nu=0.3, **declared):
        mesh = mesh.with_sets(node_sets={"root": mesh.nodes_where(lambda x, y, z: np.isclose(x, 0)),
                                         "tip": mesh.nodes_where(lambda x, y, z: np.isclose(x, 1))})
        planar = "formulation" in declared
        setup = dj.model.Setup(mesh)
        setup.elements("bar", **declared)
        setup.material("steel", E=210e9, nu=nu)
        setup.displacement("clamp", nodes="root", **dict.fromkeys("xy" if planar else "xyz", 0.0))
        setup.force("end", nodes="tip", total=True, **{"y" if planar else "z": -1e3})
        u = dj.analysis.static_analysis(setup.build(), tol=1e-8).displacement
        return float(-u[mesh.node_sets["tip"], 1 if planar else 2].mean() / (1e3 / (3 * 210e9 * 0.1**4 / 12)))

    page = (SITE / "elements/solids.md").read_text(encoding="utf-8")
    rows = {"tet4": (tetra, "full"), "hex8": (hexa, "full"), 'hex8, `integration="bbar"`': (hexa, "bbar"),
            "tet10": (tetra.with_degree(2), "full"), "hex20": (hexa.with_degree(2), "full"),
            'hex20, [`integration="reduced"`](#th-fe-reduced)': (hexa.with_degree(2), "reduced")}
    for name, (mesh, integration) in rows.items():
        written = re.search(rf"^\| {re.escape(name)} \| (\d+) \| ([\d.]+) \| ([\d.]+) \|$", page, re.MULTILINE)
        assert written, name
        assert int(written[1]) == mesh.n_nodes, name
        found = [ratio(mesh, nu, integration=integration) for nu in (0.3, 0.499)]
        assert np.allclose(found, [float(written[2]), float(written[3])], rtol=0, atol=0.006), (name, found)
    planar = (SITE / "elements/planar.md").read_text(encoding="utf-8")
    assert re.search(r"0\.71 of the theory with quad4, 0\.37 with tri3, and 1\.00 with quad8 and tri6", planar)
    found = [ratio(mesh, formulation="plane_stress", thickness=0.1)
             for mesh in (quad, tri, quad.with_degree(2), tri.with_degree(2))]
    assert np.allclose(found, [0.71, 0.37, 1.0, 1.0], rtol=0, atol=0.006), found
