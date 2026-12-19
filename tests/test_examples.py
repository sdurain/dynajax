"""The examples (``examples/``), what a reader runs and copies.

* The notebooks live in two folders: ``basic_examples/`` (numbered without a gap) and ``usecase/`` (the advanced
  cases); nothing else at the root of ``examples/`` but these and the folders of their meshes ``geom_*/``.
* Every notebook reads its mesh from a gmsh file (``.msh``) of a ``geom_*/`` folder, by a path relative to its own
  folder, and no other mesh: no other format, no mesh made in code. Every ``.msh`` is read by a notebook (a ``.geo``
  is the source of the ``.msh`` of the same name).
* Every line of code of the notebooks (their code cells) is at most 88 characters long, the rule of the plan of the
  setup (the app ``docs/plans/2026-11-21-mise-en-donnees.md``): it reads in a narrow window and pastes without
  wrapping.
* The notebooks are saved without outputs (no output, no execution count): the outputs of a run are not versioned,
  so that a stale output never contradicts the code above it.

The notebooks themselves are executed by nbclient at each step that changes them, their outputs read then; not
here: they take minutes and render with VTK.
"""
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
#: The rules of the examples are defined once, in tools/notebook_rules.py (the hook of the agents checks them too).
_spec = importlib.util.spec_from_file_location("dyna_jax_notebook_rules", ROOT / "tools" / "notebook_rules.py")
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)
WIDTH = rules.EXAMPLE_WIDTH
FOLDERS = rules.EXAMPLE_FOLDERS
NOTEBOOKS = sorted(p for folder in FOLDERS for p in (EXAMPLES / folder).glob("*.ipynb"))
#: A string of a notebook that names a mesh file, gmsh or another format.
MESH_FILE = re.compile(r"""["']([^"']+\.(?:msh|inp|cdb|bdf|nas|dat|unv|med|vtk|vtu|xdmf|exo|e))["']""")


def code(path: Path) -> str:
    return "\n".join("".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code")


def tracked_root() -> list:
    """The entries of the root of ``examples/`` that git tracks (in a checkout), else all but the hidden ones and
    those git ignores (``results/``, ``__pycache__``: the snapshot of ``tools/check.sh`` has no ``.git``)."""
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "examples"], capture_output=True, text=True)
    if listed.returncode == 0 and listed.stdout:
        return sorted({line.split("/")[1] for line in listed.stdout.splitlines()})
    return sorted(p.name for p in EXAMPLES.iterdir() if p.name not in ("__pycache__", "results")
                  and not p.name.startswith("."))


def test_the_examples_hold_two_folders_of_notebooks_and_their_meshes():
    root = tracked_root()
    assert root == sorted(FOLDERS + ("geom_basic", "geom_usecase")), root
    assert all(any((EXAMPLES / folder).glob("*.ipynb")) for folder in FOLDERS)
    numbers = [p.name[:2] for p in sorted((EXAMPLES / "basic_examples").glob("*.ipynb"))]
    assert numbers == [f"{k:02d}" for k in range(1, len(numbers) + 1)]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_notebook_reads_a_gmsh_mesh_of_a_geom_folder(path):
    text = code(path)
    names = MESH_FILE.findall(text)
    assert names, f"{path.name} names no mesh file"
    for name in names:
        mesh = (path.parent / name).resolve()
        assert name.startswith("../geom_") and mesh.suffix == ".msh" and mesh.is_file(), \
            f"{path.name}: {name} is not a .msh of a geom_* folder, relative to the notebook"
    assert "two_pad_brake" not in text and "sys.path" not in text, f"{path.name} makes a mesh in code"


def test_every_mesh_is_read_by_a_notebook():
    read = {(p.parent / name).resolve() for p in NOTEBOOKS for name in MESH_FILE.findall(code(p))}
    for folder in EXAMPLES.glob("geom_*"):
        for mesh in folder.iterdir():
            assert mesh.suffix in (".msh", ".geo", ".md"), f"{mesh.name}: not a mesh of gmsh"
            msh = mesh.with_suffix(".msh")
            assert mesh.suffix == ".md" or msh.resolve() in read, f"{mesh.relative_to(EXAMPLES)}: read by no notebook"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_line_of_code_holds_in_88_characters(path):
    long = [f"{where} ({len(line)})" for where, line in rules.code_lines(path) if len(line) > WIDTH]
    assert not long, f"lines of code longer than {WIDTH} characters: {long}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_the_notebooks_are_saved_without_outputs(path):
    kept = rules.saved_outputs(path)
    assert not kept, f"{path.name}: code cells saved with outputs or an execution count: {kept}"
