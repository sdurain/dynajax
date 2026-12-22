"""Write the pages of the examples of the site, ``docs/site/examples/<notebook>.md`` and their figures, from the
notebooks of ``examples/``: their text, their code, and what each cell prints and draws when it runs; and the cards of
their gallery in ``docs/site/examples/index.md`` (`EXAMPLES`: title, keywords, thumbnail).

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
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs" / "site" / "examples"
CACHE = Path.home() / ".cache" / "dyna_jax" / "site_examples"
#: A cell of more lines than this is folded under its first line, so that the page reads as a text.
FOLDED = 45


class Example(NamedTuple):
    """The card of a notebook in the gallery (``docs/site/examples/index.md``), and where to go from its page."""
    title: str                                  #: the title of the card and of the menu, shorter than the page's
    keywords: str                               #: the line under it: what the notebook uses
    figure: int                                 #: the figure of the page that the thumbnail shows
    box: tuple[float, float, float, float]      #: the part of it: left, top, right, bottom, in fractions of its size
    related: tuple[str, ...]                    #: the pages of the site on what it uses


#: The groups of the gallery, by folder of ``examples/``, in the order of the page.
GROUPS = {"basic_examples": "Basic examples", "usecase": "Use cases"}
EXAMPLES = {
    "01_modal_plate": Example(
        "Modes of a plate", "modal analysis, shells, Kirchhoff's frequencies", 6, (0.1, 0.1, 0.76, 0.96),
        ("analyses/modal", "elements/shells", "theory/structural_elements", "theory/eigenproblems")),
    "02_static_beam_3d": Example(
        "Bending of a 3D beam", "statics, hexahedra, stresses, Timoshenko's beam", 2, (0.06, 0.16, 0.76, 0.84),
        ("analyses/static", "mesh/files", "elements/solids", "theory/finite_elements")),
    "03_harmonic_beam_1d": Example(
        "Harmonic response of a beam", "harmonic analysis, beam elements, damping", 3, (0.0, 0.045, 0.5, 0.49),
        ("analyses/harmonic", "materials/damping", "theory/frequency_response")),
    "04_contact_hertz": Example(
        "Hertz's contact", "contact, plane strain, penalty, multipliers, augmented Lagrangian", 2,
        (0.0, 0.0, 1.0, 1.0), ("models/contact", "theory/contact")),
    "CEA_homotopique": Example(
        "Squeal of a disc brake", "complex modes, friction, reduced models, homotopy", 3, (0.13, 0.12, 0.88, 0.84),
        ("analyses/complex_modes", "models/reduced_models", "theory/eigenproblems", "theory/reduction")),
    "CEA_temporal_comparaison": Example(
        "Squeal of a pin-on-disc", "complex modes, transient analysis, reduced model, GPU", 3,
        (0.13, 0.15, 0.87, 0.86),
        ("analyses/complex_modes", "analyses/transient", "solvers/devices", "theory/contact",
         "theory/time_integration")),
}
#: What the tool writes in the index: the cards and the menu; the rest of the page is written by hand.
CARDS = re.compile(r"(<!-- cards: tools/site/examples.py -->\n).*?(<!-- end of the cards -->)", re.S)
THUMBNAIL = (640, 400)
_log = logging.getLogger("site_examples")


def notebooks() -> list[Path]:
    """The notebooks of ``examples/`` that git tracks (one still being written is left out); all of them outside a
    checkout."""
    found = sorted(path for folder in GROUPS for path in (ROOT / "examples" / folder).glob("*.ipynb"))
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "examples"], capture_output=True, text=True)
    tracked = set(listed.stdout.splitlines()) if listed.returncode == 0 else set()
    return [path for path in found if not tracked or path.relative_to(ROOT).as_posix() in tracked]


def cells(path: Path) -> list[tuple[str, str]]:
    """The cells of a notebook: ``("markdown" | "code", source)``."""
    return [(cell["cell_type"], "".join(cell["source"])) for cell in json.loads(path.read_text("utf-8"))["cells"]]


def _code(path: Path) -> str:
    return "\0".join(source for kind, source in cells(path) if kind == "code")


def meshes(path: Path) -> list[Path]:
    """The gmsh files that the code of a notebook reads."""
    return [(path.parent / mesh).resolve() for mesh in re.findall(r"[\"']([^\"']+\.msh)[\"']", _code(path))]


def run_key(path: Path) -> str:
    """The name of a run of a notebook, from its code and the meshes it reads: a change of its text keeps it."""
    key = hashlib.sha256(_code(path).encode())
    for mesh in meshes(path):
        key.update(mesh.read_bytes())
    return key.hexdigest()[:16]


def head(path: Path) -> str:
    """The line under the title of a page: the notebook on GitHub and to download, its mesh and its geometry."""
    where = path.relative_to(ROOT).as_posix()
    links = [f"{{repo}}`Notebook on GitHub <{where}>`", f"{{download}}`Download it <../../../{where}>`"]
    for mesh in dict.fromkeys(meshes(path)):
        for file in (mesh, mesh.with_suffix(".geo")):
            if file.is_file():
                links.append(f"{{repo}}`{file.name} <{file.relative_to(ROOT).as_posix()}>`")
    return " · ".join(links)


def cards(paths: list[Path]) -> str:
    """The two groups of cards of the index and its ``toctree``."""
    lines, entries = [], []
    for folder, group in GROUPS.items():
        lines += [f"## {group}", "", "::::{grid} 1 2 2 2", ":gutter: 3", ":class-container: dj-examples", ""]
        for path in (p for p in paths if p.parent.name == folder):
            example = EXAMPLES[path.stem]
            lines += [f":::{{grid-item-card}} {example.title}", f":link: {path.stem}", ":link-type: doc",
                      f":img-top: images/{path.stem}_thumb.png", f":img-alt: {example.title}", "", example.keywords,
                      ":::", ""]
            entries.append(f"{example.title} <{path.stem}>")
        lines[-1:] = ["::::", ""]
    return "\n".join([*lines, "```{toctree}", ":hidden:", ":maxdepth: 1", "", *entries, "```"]) + "\n"


def thumbnail(path: Path) -> bytes:
    """The picture of the card of a notebook: a part of a figure of its page, on white, at the size of the others."""
    from PIL import Image

    example = EXAMPLES[path.stem]
    with Image.open(PAGES / "images" / f"{path.stem}_{example.figure:02d}.png") as figure:
        shown = figure.convert("RGBA")
    left, top, right, bottom = example.box
    shown = shown.crop((round(left * shown.width), round(top * shown.height),
                        round(right * shown.width), round(bottom * shown.height)))
    scale = min(THUMBNAIL[0] / shown.width, THUMBNAIL[1] / shown.height)
    shown = shown.resize((round(shown.width * scale), round(shown.height * scale)), Image.LANCZOS)
    card, out = Image.new("RGB", THUMBNAIL, "white"), io.BytesIO()
    card.paste(shown, ((card.width - shown.width) // 2, (card.height - shown.height) // 2), shown)
    card.save(out, format="PNG", optimize=True)
    return out.getvalue()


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
            if number == 0:                                     # the links come under the title
                first, _, text = text.strip().partition("\n")
                lines += [first, "", head(path), ""]
            lines += [text.strip(), ""]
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
    lines += ["## See also", ""] + [f"* {{doc}}`/{target}`" for target in EXAMPLES[path.stem].related]
    return "\n".join(lines) + "\n", files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("notebooks", nargs="*", type=Path, help="the notebooks (all of examples/ by default)")
    parser.add_argument("--run", action="store_true", help="execute them even if their code did not change")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    (PAGES / "images").mkdir(parents=True, exist_ok=True)
    chosen = [p.resolve() for p in args.notebooks] or notebooks()
    shown = notebooks()                                         # those that git tracks: the cards of the index
    for path in dict.fromkeys([*chosen, *shown]):               # before any run: they take up to 20 minutes
        if path.stem not in EXAMPLES or not cells(path)[0][1].startswith("# "):
            raise SystemExit(f"{path.name}: its entry in EXAMPLES of this script, or its title '# ...', is missing")
        if path not in shown:
            raise SystemExit(f"{path.name}: git add it first, the index shows the tracked notebooks only")
    for path in chosen:
        text, files = page(path, executed(path, args.run))      # whole before the old figures go
        if f"{path.stem}_{EXAMPLES[path.stem].figure:02d}.png" not in files:
            raise SystemExit(f"{path.name}: `figure` of its entry in EXAMPLES is not one of its {len(files)} figures")
        for old in (PAGES / "images").glob(f"{path.stem}_[0-9][0-9].png"):
            old.unlink()
        for name, picture in files.items():
            (PAGES / "images" / name).write_bytes(picture)
        (PAGES / f"{path.stem}.md").write_text(text, encoding="utf-8")
        (PAGES / "images" / f"{path.stem}_thumb.png").write_bytes(thumbnail(path))
        _log.info("%s: page written", path.stem)
    index = PAGES / "index.md"
    index.write_text(CARDS.sub(lambda m: m[1] + cards(shown) + m[2], index.read_text("utf-8")), "utf-8")


if __name__ == "__main__":
    main()
