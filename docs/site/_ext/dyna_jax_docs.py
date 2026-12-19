"""The local Sphinx extension of the DynaJAX site.

* ``api/<package>.rst`` written at each build from the ``__all__`` of the ten packages (functions, classes and results,
  exceptions, constants with their ``#:`` comment, the modules of ``elements``): a new public name appears in the
  reference without an edit. The helpers that read the names and the comments are those of
  ``tools/api_reference.py`` (the Markdown reference of the agents), imported, not copied.
* The default role ``dj``: a backquoted name of a docstring (`Setup.build`, `model.Setup`, `dj.analysis.modal_analysis`)
  becomes a link when it names a public object, and stays code otherwise (the convention of the docstrings, decision
  ``2026-12-11-reference-docs.md``).
* ``.. example-meta::`` (the level, the domain, the run time of a script of the checks or of the learning path) draws
  badges, and ``.. examples-by-level::`` lists the scripts by level, read from their sources: one place per fact.
* The scraper and the reset of pyvista for Sphinx-Gallery (an off-screen render, closed after each script).
"""
from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive, directives
from sphinx import addnodes
from sphinx.util import logging

sys.path.insert(0, str(Path(__file__).parent))              # already there in a build (conf.py)
from public_text import without_notes  # noqa: E402

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
ROOT = SITE.parents[1]
LOG = logging.getLogger(__name__)

#: The levels of an example, in the order of the index; the class of its badge.
LEVELS = {"beginner": "Beginner", "intermediate": "Intermediate", "advanced": "Advanced",
          "research": "Research application"}
#: The galleries whose scripts carry an ``example-meta`` block, and the folder of their generated pages.
GALLERIES = {"sources/learn": "learn", "sources/checks": "verification/checks",
             "sources/first_steps": "getting_started/first_steps"}
#: The options of an ``example-meta`` block, as a script's docstring writes them.
_META = re.compile(r"^\.\. example-meta::\s*\n((?:[ \t]+:[\w-]+:.*\n?)+)", re.M)


def _api_reference():
    """``tools/api_reference.py``, loaded as a module (it is a script of ``tools/``, not a package)."""
    name = "dyna_jax_api_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "api_reference.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ------------------------------------------------------------------------------------------- the pages of the API

def _write_if_changed(path: Path, text: str) -> None:
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _title(text: str, char: str) -> str:
    return f"{text}\n{char * len(text)}\n"


def _constant_block(package: str, name: str, value, ref) -> str:
    init = ROOT / "dyna_jax" / package / "__init__.py"
    comment = ref._comment_of(ref._module_file(init, name), name) or ""
    shown = repr(value)
    if len(shown) > ref.VALUE_LIMIT:
        shown = shown[:ref.VALUE_LIMIT] + " ..."
    shown = shown.replace("\n", " ")
    lines = [f".. py:data:: {name}", f"   :value: {shown}", ""]
    if comment:
        comment = _escaped(public_text(comment))
        lines += [f"   {comment}", ""]
    return "\n".join(lines)


def write_api_pages(app) -> None:
    """One page per package of ``dyna_jax.__all__``, and the index of the reference (``api/index.rst`` is written by
    hand: it holds the prose; this writes ``api/<package>.rst``)."""
    import dyna_jax
    ref = _api_reference()
    out = SITE / "api"
    written = {out / "index.rst"}
    for package in dyna_jax.__all__:
        module = getattr(dyna_jax, package)
        if not inspect.ismodule(module):
            continue
        names = list(getattr(module, "__all__", []))
        groups: dict[str, list[str]] = {"function": [], "class": [], "exception": [], "constant": [], "module": []}
        for name in names:
            kind = ref._kind(getattr(module, name))
            groups["class" if kind == "record" else kind].append(name)
        title = ref.TITLES.get(package, package)
        parts = [f".. _api-{package}:", "", _title(f"{title}: ``dyna_jax.{package}``", "="),
                 f".. automodule:: dyna_jax.{package}", "   :no-members:", "",
                 f".. currentmodule:: dyna_jax.{package}", ""]
        if not names:
            parts += ["This package has no public name: its private protocol serves the analyses "
                      "(see :doc:`/developer/architecture`).", ""]
        sections = (("function", "Functions", "autosummary/dj_function.rst"),
                    ("class", "Classes and results", "autosummary/dj_class.rst"),
                    ("exception", "Exceptions", "autosummary/dj_class.rst"))
        for kind, heading, template in sections:
            if groups[kind]:
                parts += [_title(heading, "-"), ".. autosummary::", "   :toctree: generated",
                          f"   :template: {template}", "   :nosignatures:", ""]
                parts += [f"   {name}" for name in groups[kind]] + [""]
        if groups["module"]:
            parts += [_title("Modules", "-"), ".. toctree::", "   :maxdepth: 1", ""]
            parts += [f"   modules/dyna_jax.{package}.{name}" for name in groups["module"]] + [""]
            for name in groups["module"]:
                write_module_page(f"dyna_jax.{package}.{name}", ref)
                written.add(out / "modules" / f"dyna_jax.{package}.{name}.rst")
        if groups["constant"]:
            parts += [_title("Constants", "-")]
            parts += [_constant_block(package, name, getattr(module, name), ref) for name in groups["constant"]]
        _write_if_changed(out / f"{package}.rst", "\n".join(parts) + "\n")
        written.add(out / f"{package}.rst")
    # The pages of a package or a module that no longer exists: autodoc would fail on them (an incremental build).
    for stale in {*out.glob("*.rst"), *(out / "modules").glob("*.rst")} - written:
        stale.unlink()


def write_module_page(fullname: str, ref) -> None:
    """The page of a module of ``elements``: its docstring, then each public name it defines, by kind."""
    module = importlib.import_module(fullname)
    short = fullname.rsplit(".", 1)[1]
    parts = [_title(f"``{short}``: ``{fullname}``", "="), f".. automodule:: {fullname}", "   :no-members:", "",
             f".. currentmodule:: {fullname}", ""]
    directive = {"function": "autofunction", "record": "autoclass", "class": "autoclass",
                 "exception": "autoexception", "constant": "autodata", "module": None}
    for name in ref._public_names(module):
        kind = ref._kind(getattr(module, name))
        if directive.get(kind):
            parts += [f".. {directive[kind]}:: {name}"]
            if kind in ("record", "class"):
                parts += ["   :members:"]
            parts += [""]
    _write_if_changed(SITE / "api" / "modules" / f"{fullname}.rst", "\n".join(parts) + "\n")


def module_members(fullname: str) -> list[str]:
    """The public names a module of ``elements`` defines (the rule of ``tools/api_reference.py``)."""
    module = importlib.import_module(fullname)
    return _api_reference()._public_names(module)


# ------------------------------------------------------------------------------------------- the default role

_TARGETS: dict[str, str] = {}


def _targets() -> dict[str, str]:
    """Every way a docstring writes a public name, to its full name: ``static_analysis``, ``analysis.static_analysis``,
    ``dj.analysis.static_analysis``, ``Setup.build``, ``model.Setup.build`` (a short name in two packages is left
    out)."""
    if _TARGETS:
        return _TARGETS
    import dyna_jax
    seen: dict[str, set[str]] = {}

    def add(key: str, full: str) -> None:
        seen.setdefault(key, set()).add(full)

    for package in dyna_jax.__all__:
        module = getattr(dyna_jax, package)
        if not inspect.ismodule(module):
            add(package, f"dyna_jax.{package}")
            add(f"dj.{package}", f"dyna_jax.{package}")
            continue
        add(package, f"dyna_jax.{package}")
        for name in getattr(module, "__all__", []):
            obj = getattr(module, name)
            full = f"dyna_jax.{package}.{name}"
            for key in (name, f"{package}.{name}", f"dj.{package}.{name}", full):
                add(key, full)
            if inspect.isclass(obj):
                for member in vars(obj):
                    if not member.startswith("_"):
                        for key in (f"{name}.{member}", f"{package}.{name}.{member}",
                                    f"dj.{package}.{name}.{member}"):
                            add(key, f"{full}.{member}")
            if inspect.ismodule(obj):
                for member in module_members(obj.__name__):
                    for key in (f"{name}.{member}", f"{package}.{name}.{member}"):
                        add(key, f"{full}.{member}")
    _TARGETS.update({key: next(iter(full)) for key, full in seen.items() if len(full) == 1})
    return _TARGETS


def dj_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    """`name`: a link to a public object when the name resolves, inline code otherwise (never a warning)."""
    shown = text.strip()
    key = re.split(r"[(\s\[]", shown, maxsplit=1)[0].rstrip(".,;:")
    full = _targets().get(key)
    literal = nodes.literal(rawtext, shown, classes=["xref", "py", "dj-name"])
    if full is None:
        return [nodes.literal(rawtext, shown)], []
    ref = addnodes.pending_xref(rawtext, refdomain="py", reftype="obj", reftarget=full, refexplicit=True,
                                refwarn=False, dj_soft=True)
    ref += literal
    return [ref], []


# ------------------------------------------------------------------------------------------- levels and badges

class ExampleMeta(Directive):
    """The level, the domain and the run time of an example, as badges under its title."""
    option_spec = {"level": directives.unchanged_required, "domain": directives.unchanged,
                   "runtime": directives.unchanged, "features": directives.unchanged}

    def run(self):
        level = self.options.get("level", "").strip().lower()
        if level not in LEVELS:
            raise self.error(f"example-meta: level {level!r} is not one of {sorted(LEVELS)}")
        line = nodes.paragraph(classes=["dj-meta"])
        line += nodes.inline(text=LEVELS[level], classes=["dj-badge", f"dj-level-{level}"])
        for domain in filter(None, (d.strip() for d in self.options.get("domain", "").split(","))):
            line += nodes.Text(" ")
            line += nodes.inline(text=domain, classes=["dj-badge", "dj-domain"])
        for feature in filter(None, (f.strip() for f in self.options.get("features", "").split(","))):
            line += nodes.Text(" ")
            line += nodes.inline(text=feature, classes=["dj-badge", "dj-feature"])
        if self.options.get("runtime"):
            line += nodes.Text(" ")
            line += nodes.inline(text=f"CPU time {self.options['runtime']}", classes=["dj-badge", "dj-runtime"])
        return [line]


def read_examples() -> list[dict]:
    """The scripts of the galleries with their title, level, domains and page, read from their sources."""
    found = []
    for source, target in GALLERIES.items():
        for path in sorted((SITE / source).rglob("*.py")):
            if path.name.startswith("_"):
                continue
            text = path.read_text(encoding="utf-8")
            match = _META.search(text)
            if not match:
                continue
            options = dict(re.findall(r":([\w-]+):[ \t]*(.*)", match.group(1)))
            doc = re.search(r'^r?"""\s*\n(.+?)\n[=#*-]{3,}', text, re.S | re.M)
            title = doc.group(1).strip() if doc else path.stem
            page = f"/{target}/{path.relative_to(SITE / source).with_suffix('').as_posix()}"
            found.append({"path": path, "title": title, "level": options.get("level", "").strip().lower(),
                          "domain": options.get("domain", "").strip(), "runtime": options.get("runtime", "").strip(),
                          "page": page, "gallery": target})
    return found


class ExamplesByLevel(Directive):
    """A table of the examples of one gallery (or all), grouped by level."""
    option_spec = {"gallery": directives.unchanged}

    def run(self):
        env = self.state.document.settings.env
        wanted = self.options.get("gallery")
        examples = [e for e in read_examples() if wanted is None or e["gallery"] == wanted]
        for e in examples:
            env.note_dependency(str(e["path"]))
        out = []
        for level, label in LEVELS.items():
            chosen = [e for e in examples if e["level"] == level]
            if not chosen:
                continue
            section = nodes.rubric(text=label, classes=[f"dj-level-heading-{level}"])
            listing = nodes.bullet_list(classes=["dj-level-list"])
            for e in chosen:
                item = nodes.list_item()
                para = nodes.paragraph()
                ref = addnodes.pending_xref("", refdomain="std", reftype="doc", reftarget=e["page"],
                                            refexplicit=True)
                ref += nodes.inline(text=e["title"])
                para += ref
                if e["domain"]:
                    para += nodes.Text(" ")
                    para += nodes.inline(text=e["domain"], classes=["dj-badge", "dj-domain"])
                if e["runtime"]:
                    para += nodes.Text(" ")
                    para += nodes.inline(text=e["runtime"], classes=["dj-badge", "dj-runtime"])
                item += para
                listing += item
            out += [section, listing]
        return out


# ------------------------------------------------------------------------------------------- autodoc

def skip_member(app, what, name, obj, skip, options):
    """Leave out the field aliases of the NamedTuples (their fields are named in the class docstring) and the pytree
    protocol, which no user calls."""
    if name in ("tree_flatten", "tree_unflatten"):
        return True
    doc = getattr(obj, "__doc__", None) or ""
    if isinstance(doc, str) and doc.startswith("Alias for field number"):
        return True
    return None


_LITERAL = re.compile(r"(``.+?``)")


_STAR = re.compile(r"(?<=[\s(,\[])(\*{1,2})(?=\w)")


def _escaped(text: str) -> str:
    """A bar (``|x|``, a norm) and a star of an argument (``*parameters``) are text, never markup of reST."""
    out = []
    for part in _LITERAL.split(text):
        if not part.startswith("``"):
            part = _STAR.sub(lambda m: "\\*" * len(m.group(1)), part.replace("|", r"\|"))
        out.append(part)
    return "".join(out)


def escape_docstring(app, what, name, obj, options, lines):
    """The markup that the prose of the docstrings does not mean, escaped outside the literals (`_escaped`). A
    constant without a comment of its own gets the docstring of its type from autodoc (that of ``tuple``, with
    links to Python's glossary): dropped."""
    if what in ("data", "attribute") and lines:
        from sphinx.util.docstrings import prepare_docstring
        given = "\n".join(lines).strip()
        inherited = (getattr(obj, "__doc__", None), type(obj).__doc__)      # an ndarray: two different texts
        if any(doc and given == "\n".join(prepare_docstring(doc)).strip() for doc in inherited):
            lines.clear()
            return
    for index, line in enumerate(lines):
        if "|" in line or "*" in line:
            lines[index] = _escaped(line)


# ------------------------------------------------------------------------------- docstrings for a reader of the site

#: The guides of the repository (``docs/guide/``) that the docstrings cite, and the page of the user guide of the
#: site on the same subject; ``setup.md`` by its anchors.
_GUIDES = {"doe": "design_of_experiments", "exchange": "files", "model": "mesh", "numerics": "assembly_and_solvers",
           "reduction": "reduction", "spectral-analyses": "dynamics", "static-analysis": "static",
           "transient-analysis": "dynamics", "viewer": "postprocessing"}
_SETUP = {"setupmaterial": "materials", "setupdamping": "materials", "setupcontact": "contact",
          "setupelements": "elements", "setupfrom_deck": "files", "setupto_mapping": "files"}
_GUIDE = re.compile(r"``?docs/guide/([a-z-]+)\.md(?:#([a-z_]+))?``?")


def _guide_page(match) -> str:
    guide, part = match.group(1), match.group(2) or ""
    page = _SETUP.get(part, "boundary_conditions") if guide == "setup" else _GUIDES.get(guide)
    return f":doc:`/user_guide/{page}`" if page else match.group(0)


def public_text(text: str) -> str:
    """A docstring or a comment as a reader of the site reads it: the notes of the development it cites
    left out (`without_notes`), the guides of the repository (``docs/guide/``) it points to replaced by the page of
    the user guide on the same subject. The source keeps both (the trace of the development); only the pages
    change."""
    return _GUIDE.sub(_guide_page, without_notes(text))


def public_docstring(app, what, name, obj, options, lines):
    """`public_text` on the docstrings that autodoc reads."""
    text = "\n".join(lines)
    if any(word in text for word in ("ask", "ecision", "docs/")):
        lines[:] = public_text(text).split("\n")


class DocstringMarkup:
    """The markup warnings of the docstrings (their prose predates the site: decision
    ``2026-12-15-documentation-site.md``), counted and left out of the warnings of the build, which stay errors for
    the pages of the site. ``DYNA_JAX_DOCS_DOCSTRINGS=show`` shows them."""

    def __init__(self):
        self.count = 0
        self.show = __import__("os").environ.get("DYNA_JAX_DOCS_DOCSTRINGS") == "show"

    def filter(self, record) -> bool:
        if record.levelno < 30 or self.show:
            return True
        location = getattr(record, "location", None)              # a string, a (docname, line) or a node
        location = str(getattr(location, "source", None) or location or "")
        message = record.getMessage() if hasattr(record, "getMessage") else ""
        if getattr(record, "type", None) == "ref":       # a broken reference warns, docstring or not
            return True
        if "docstring of" in location or "docstring of" in message:
            self.count += 1
            return False
        return True


_MARKUP = DocstringMarkup()


def install_filter(app) -> None:
    import logging as std
    for handler in std.getLogger("sphinx").handlers:
        if _MARKUP not in handler.filters:
            handler.filters.insert(0, _MARKUP)            # before Sphinx's counter of warnings (WarningSuppressor)


def report_markup(app, exception) -> None:
    if _MARKUP.count:
        LOG.info("dyna_jax_docs: %d markup warnings of docstrings left out (DYNA_JAX_DOCS_DOCSTRINGS=show shows "
                 "them)", _MARKUP.count)


# ------------------------------------------------------------------------------------------- pyvista

def pyvista_scraper(block, block_vars, gallery_conf):
    """The images of the pyvista plotters a block left open (pyvista's own scraper), nothing without pyvista."""
    try:
        import pyvista
        from pyvista.plotting.utilities.sphinx_gallery import Scraper
    except ImportError:
        return ""
    pyvista.BUILDING_GALLERY = True
    # A plotter closed by its script (the viewer, dj.view, closes its own) stays registered while a gallery is built
    # (pyvista.BUILDING_GALLERY) and pyvista's scraper would fail on its screenshot: only the open ones are shown.
    plotters = pyvista.plotting.plotter._ALL_PLOTTERS
    for key in [key for key, plotter in plotters.items() if getattr(plotter, "_closed", False)]:
        del plotters[key]
    return Scraper()(block, block_vars, gallery_conf)


#: The figures of the viewer already shown in the example being run: held, not their ``id`` (a figure freed
#: gives its ``id`` to the next one).
_SCRAPED: list = []


def _figures(value):
    """The matplotlib figures held by ``value`` (itself, or a list, tuple or dict of them)."""
    from matplotlib.figure import Figure

    values = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else (value,)
    return [v for v in values if isinstance(v, Figure)]


def view_scraper(block, block_vars, gallery_conf):
    """The figures of the viewer that a block made and bound to a name: Sphinx-Gallery's matplotlib scraper sees
    only pyplot's figures, and `dj.view.figure` returns a `Figure` made without pyplot.

    Runs before the matplotlib scraper (``conf.py``): a figure that pyplot still manages is that scraper's, and is
    remembered so that it is not taken again once that scraper has closed it (its manager is then gone)."""
    from sphinx_gallery.scrapers import figure_rst

    paths = []
    for value in list(block_vars["example_globals"].values()):
        for fig in _figures(value):
            if any(fig is seen for seen in _SCRAPED):
                continue
            _SCRAPED.append(fig)
            if getattr(fig.canvas, "manager", None) is not None:
                continue
            path = next(block_vars["image_path_iterator"])
            fig.savefig(path, dpi=110)
            paths.append(path)
    return figure_rst(paths, gallery_conf["src_dir"])


def reset_pyvista(gallery_conf, fname):
    """Close the plotters a script left open, keep the render off-screen, forget the figures of the viewer shown."""
    _SCRAPED.clear()
    try:
        import pyvista
    except ImportError:
        return
    pyvista.OFF_SCREEN = True
    pyvista.close_all()


def soft_reference(app, env, node, contnode):
    """An unresolved Python name outside ``dyna_jax`` is shown as code, without a warning: the types that napoleon
    reads in the docstrings ("int array", "optional"), the names of JAX or NumPy (no intersphinx: the build needs no
    network), the names a backquote found (`dj_role`) that are no documented object. A ``dyna_jax.`` name in a
    signature is often written with its private module (``dyna_jax.analysis.modal.ModalSettings``): it links to the
    public name of the same last name when there is one; the rest of a private path (a name with a leading
    underscore, a name of a private module) and a field of a public class (``TransientResult.state``, documented as a
    field) is shown as code. A public-shaped name, ``dyna_jax.<package>.<name>``, that does not resolve warns, in a
    page or in a docstring: a broken link."""
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    if node.get("dj_soft") or not target.startswith("dyna_jax"):
        return contnode
    public = _targets().get(target.rsplit(".", 1)[-1])
    if public and public != target:
        found = env.get_domain("py").resolve_xref(env, node.get("refdoc", ""), app.builder, node.get("reftype", "obj"),
                                                  public, node, contnode)
        if found is not None:
            return found
    parts = target.split(".")
    public_names = set(_targets().values())
    private = any(part.startswith("_") for part in parts)
    beyond = len(parts) > 3 and (".".join(parts[:3]) not in public_names or inspect.isclass(_object(parts[:3])))
    return contnode if private or beyond else None


def _object(parts):
    """The object of a dotted name of ``dyna_jax`` (None when it does not import)."""
    import dyna_jax
    obj = dyna_jax
    for part in parts[1:]:
        obj = getattr(obj, part, None)
    return obj


def setup(app):
    app.connect("missing-reference", soft_reference, priority=900)
    app.add_role("dj", dj_role)
    app.add_directive("example-meta", ExampleMeta)
    app.add_directive("examples-by-level", ExamplesByLevel)
    app.connect("config-inited", lambda app, config: write_api_pages(app))
    app.connect("autodoc-skip-member", skip_member)
    app.connect("autodoc-process-docstring", public_docstring, priority=390)
    app.connect("autodoc-process-docstring", escape_docstring, priority=400)   # before napoleon
    app.connect("builder-inited", install_filter)
    app.connect("build-finished", report_markup)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
