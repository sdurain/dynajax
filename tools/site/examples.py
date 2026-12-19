"""Write the pages of the examples of the site, ``docs/site/examples/<notebook>.md`` and their figures, from the
notebooks of ``examples/``: their text, their code, and what each cell prints and draws when it runs.

    python tools/site/examples.py                          # every notebook
    python tools/site/examples.py examples/usecase/X.ipynb # some of them

A notebook is executed from its own folder with the ``dyna_jax`` of this tree (``pip install nbclient``), the first
time and each time its code or its mesh changes: the executed copy is kept in ``~/.cache/dyna_jax/site_examples``,
named by both, so that a change of its text alone writes its page without a run (``--run`` executes it anyway, after
a change of the library). The pages are committed: the build of the site runs no notebook (the pin-disc takes 20
minutes and a GPU), and ``tests/test_site_examples.py`` refuses a page that is not that of its notebook. The messages
of ``logging`` (stderr) are left out; an interactive view (``backend="html"``) is drawn as a picture.
"""
import argparse
import base64
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs" / "site" / "examples"
CACHE = Path.home() / ".cache" / "dyna_jax" / "site_examples"
FOLDERS = ("basic_examples", "usecase")
#: A cell of more lines than this is folded under its first line, so that the page reads as a text.
FOLDED = 45
#: Where to go from each example: the pages of the site on what it uses.
RELATED = {
    "01_modal_plate": ["howto/modes_and_frf", "learn/plot_08_modal_analysis", "theory/structural_elements",
                       "theory/eigenproblems"],
    "02_static_beam_3d": ["howto/read_a_model", "learn/plot_07_static_analysis", "user_guide/static",
                          "theory/finite_elements"],
    "03_harmonic_beam_1d": ["howto/modes_and_frf", "user_guide/dynamics", "theory/frequency_response"],
    "04_contact_hertz": ["howto/contact_with_friction", "user_guide/contact", "theory/contact"],
    "CEA_homotopique": ["howto/brake_squeal", "howto/reduced_model", "theory/eigenproblems", "theory/reduction"],
    "CEA_temporal_comparaison": ["howto/brake_squeal", "howto/run_on_a_gpu", "theory/contact",
                                 "theory/time_integration"],
}
_log = logging.getLogger("site_examples")


def notebooks() -> list[Path]:
    """The notebooks of ``examples/`` that git tracks (one still being written is left out); all of them outside a
    checkout."""
    found = sorted(path for folder in FOLDERS for path in (ROOT / "examples" / folder).glob("*.ipynb"))
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "examples"], capture_output=True, text=True)
    tracked = set(listed.stdout.splitlines()) if listed.returncode == 0 else set()
    return [path for path in found if not tracked or path.relative_to(ROOT).as_posix() in tracked]


def cells(path: Path) -> list[tuple[str, str]]:
    """The cells of a notebook: ``("markdown" | "code", source)``."""
    return [(cell["cell_type"], "".join(cell["source"])) for cell in json.loads(path.read_text("utf-8"))["cells"]]


def run_key(path: Path) -> str:
    """The name of a run of a notebook, from its code and the meshes it reads: a change of its text keeps it."""
    code = "\0".join(source for kind, source in cells(path) if kind == "code")
    key = hashlib.sha256(code.encode())
    for mesh in re.findall(r"[\"']([^\"']+\.msh)[\"']", code):
        key.update((path.parent / mesh).read_bytes())
    return key.hexdigest()[:16]


def executed(path: Path, run: bool) -> list[list[dict]]:
    """The outputs of each code cell of ``path``, from the cache or by a run."""
    kept = CACHE / f"{path.stem}-{run_key(path)}.ipynb"
    if run or not kept.is_file():
        import nbformat
        from nbclient import NotebookClient

        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
        os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
        if not os.environ.get("DISPLAY"):                       # no X server: EGL, as the build of the site
            os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
        notebook = nbformat.read(path, as_version=4)
        for cell in notebook.cells:                             # a page shows a picture where the notebook turns a view
            cell.source = cell.source.replace('backend="html"', 'backend="static"')
        (path.parent / "results").mkdir(exist_ok=True)          # ignored by git
        began = time.perf_counter()
        NotebookClient(notebook, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        _log.info("%s executed in %.0f s", path.name, time.perf_counter() - began)
        CACHE.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, kept)
    done = json.loads(kept.read_text("utf-8"))["cells"]
    return [cell["outputs"] for cell in done if cell["cell_type"] == "code"]


def _figures(path: Path, pictures: list[str], title: str, files: dict[str, bytes]) -> list[str]:
    """The lines that show ``pictures`` (PNG in base64), added to ``files`` under their names."""
    from PIL import Image

    lines = ["::::{div} dj-figures"] if len(pictures) > 1 else []
    for picture in pictures:
        name, small = f"{path.stem}_{len(files) + 1:02d}.png", io.BytesIO()
        Image.open(io.BytesIO(base64.b64decode(picture))).save(small, format="PNG", optimize=True)
        files[name] = small.getvalue()
        lines += [f"```{{image}} images/{name}", f":alt: {title}, figure {len(files)}", "```"]
    return lines + (["::::"] if len(pictures) > 1 else []) + [""]


def page(path: Path, outputs: list[list[dict]]) -> tuple[str, dict[str, bytes]]:
    """The page of a notebook and its figures ``{name: PNG}``, from its cells and the outputs of each code cell."""
    where = path.relative_to(ROOT).as_posix()
    source = cells(path)
    title = re.match(r"# (.+)", source[0][1]).group(1)
    lines = [f"<!-- Written by tools/site/examples.py from {where} (run {run_key(path)}): edit the notebook. -->"]
    files, done = {}, iter(outputs)
    for number, (kind, text) in enumerate(source):
        if kind == "markdown":
            lines += [text.strip(), ""]
            if number == 0:
                lines += [f"Download the notebook: {{download}}`{where} <../../../{where}>`.", ""]
            continue
        size = text.count("\n") + 1
        block = ["```{code-block} python", "", text.strip("\n"), "```"]
        if size > FOLDED:
            block = [f"::::{{dropdown}} The code of this step ({size} lines)", *block, "::::"]
        lines += block + [""]
        printed, pictures = "", []
        for output in next(done):
            if output["output_type"] == "stream":
                printed += "".join(output["text"]) if output["name"] == "stdout" else ""
            elif "image/png" in output.get("data", {}):
                pictures.append("".join(output["data"]["image/png"]))
            elif "text/html" in output.get("data", {}):
                raise SystemExit(f"{where}: a cell shows html only: a page needs a picture")
            else:
                printed += "".join(output.get("data", {}).get("text/plain", "")) + "\n"
        if printed.strip():
            lines += ["```{code-block} text", ":class: dj-output", "", printed.strip("\n"), "```", ""]
        if pictures:
            lines += _figures(path, pictures, title, files)
    lines += ["## See also", ""] + [f"* {{doc}}`/{target}`" for target in RELATED[path.stem]]
    return "\n".join(lines) + "\n", files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("notebooks", nargs="*", type=Path, help="the notebooks (all of examples/ by default)")
    parser.add_argument("--run", action="store_true", help="execute them even if their code did not change")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    (PAGES / "images").mkdir(parents=True, exist_ok=True)
    chosen = [p.resolve() for p in args.notebooks] or notebooks()
    for path in chosen:                                         # before any run: they take up to 20 minutes
        if path.stem not in RELATED or not cells(path)[0][1].startswith("# "):
            raise SystemExit(f"{path.name}: its line in RELATED of this script, or its title '# ...', is missing")
    for path in chosen:
        text, files = page(path, executed(path, args.run))      # whole before the old figures go
        for old in (PAGES / "images").glob(f"{path.stem}_[0-9][0-9].png"):
            old.unlink()
        for name, picture in files.items():
            (PAGES / "images" / name).write_bytes(picture)
        (PAGES / f"{path.stem}.md").write_text(text, encoding="utf-8")
        _log.info("%s: page written", path.stem)


if __name__ == "__main__":
    main()
