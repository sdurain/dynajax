"""The pages of the site speak to a reader who does not know how the library was developed: no task identifier
(``T02.11``, ``task E8``), no first name of the author, no internal folder (``to_do/``, ``docs/plans``), no "README
section" (the README of this repository is not the public one), no note of the development (``docs/decisions``,
``docs/api-audit``, which the public repository leaves out) and no "development machine".

The pages are the sources of ``docs/site`` that git tracks (Markdown, reStructuredText, the scripts of the
examples), ``conf.py`` (it names the author for the copyright) and the extension ``_ext`` (it names the forms of the
tasks to leave out) excepted; the generated pages are not read. No
tolerance: a word found is a failure; about 0.1 s.
"""
import importlib
import importlib.util
import inspect
import pkgutil
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = re.compile(
    r"\bT\d{2}\.\d+\b"                 # a task of a plan
    r"|\b(?:PV|RB|MD)\d\b"             # the tasks of the plans of the archive, the reduced basis, the model
    r"|\b[Tt]asks? [A-Z]{1,2}\d"       # "task E8", "tasks T01.1"
    r"|\bSacha\b"
    r"|development machine"
    r"|README section"
    r"|\bto_do/|docs/(?:plans|decisions|api-audit|reviews)"
    r"|20\d\d-\d\d-\d\d-[a-z]"          # the name of a note
)


def site_sources() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "docs/site"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [ROOT / name for name in listed.stdout.split()
            if name.endswith((".md", ".rst", ".py")) and name != "docs/site/conf.py"
            and not name.startswith("docs/site/_ext/")]


def test_the_pages_of_the_site_use_no_internal_vocabulary():
    sources = site_sources()
    assert len(sources) > 50, len(sources)
    found = [f"{path.relative_to(ROOT)}:{number}: {match.group(0)!r}"
             for path in sources
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             for match in [INTERNAL.search(line)] if match]
    assert not found, "\n".join(found)


def test_the_api_pages_leave_out_the_notes_and_link_the_guides():
    """`public_text` of the extension of the site (``docs/site/_ext``), on the forms the docstrings use; skipped
    without the extra ``docs`` (docutils)."""
    pytest.importorskip("docutils")
    spec = importlib.util.spec_from_file_location("dyna_jax_docs", ROOT / "docs/site/_ext/dyna_jax_docs.py")
    docs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(docs)
    cases = {
        "solved to about 1e-2 only (task T02.3).": "solved to about 1e-2 only.",
        "of a sliding contact, task T02.4): the left": "of a sliding contact): the left",
        "the eigenvalues (\n    task P4), elsewhere": "the eigenvalues, elsewhere",
        "the crossing measured by task E0 (a": "the crossing measured (a",
        "The details: ``docs/guide/setup.md#setupmaterial``.": "The details: :doc:`/materials/index`.",
        "see ``docs/guide/viewer.md#shot``": "see :doc:`/mesh/results`",
        "``docs/guide/spectral-analyses.md#harmonic_analysis``": ":doc:`/analyses/harmonic`",
        "``docs/guide/setup.md#setupforce``": ":doc:`/models/supports_and_loads`",
        "public\nsince task T09.4 for the second order": "public for the second order",
        "(`exact_motion`, `motion`: task TR4), from": "(`exact_motion`, `motion`), from",
        "the factors (task T02.1, decision ``docs/decisions/2026-12-02-harmonic.md``).": "the factors.",
        "(``\"Tsit5\"``: task TR2, decision\n``2026-12-04-a.md``; `_a`), b": "(``\"Tsit5\"``; `_a`), b",
        "a law (decision\n``docs/decisions/2026-12-04-a.md``): its": "a law:\nits",
        "x (decisions `2026-12-04-a.md`, `2026-12-05-b.md`\nand `2026-12-06-c.md`, \"The rule\").": "x.",
        "the modes (``modes=n``, decision `2026-12-04-a`)": "the modes (``modes=n``)",
        "the reader (schema 3, D-018) and its groups (D-018 point 1)": "the reader (schema 3) and its groups",
        "It converges. Decision ``docs/decisions/2026-12-04-a.md``.": "It converges.",
        "one decision for the cases of a `vmap`": "one decision for the cases of a `vmap`",
        "a frame: task T03.4).\nWherever": "a frame).\nWherever",
    }
    for given, expected in cases.items():
        assert docs.public_text(given) == expected, given
    for page in {*docs._GUIDES.values(), *docs._PARTS.values()}:
        assert (ROOT / "docs/site" / f"{page}.md").is_file(), page


def test_the_api_pages_keep_the_emphasis_and_the_types_of_the_docstrings():
    """`_escaped`, `literal_types` and `left_over_markup` of the extension: a pair of stars stays emphasis, the star of
    an argument and a bar are text, a shape is one literal with the word before it; skipped without docutils."""
    pytest.importorskip("docutils")
    spec = importlib.util.spec_from_file_location("dyna_jax_docs", ROOT / "docs/site/_ext/dyna_jax_docs.py")
    docs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(docs)
    cases = {
        "**The frame** (`f`): |v|": r"**The frame** (`f`): \|v\|",
        "the title, *A note\non mass*, 1976": "the title, *A note\non mass*, 1976",
        "psi(eps, *parameters), **options": r"psi(eps, \*parameters), \*\*options",
        "**the field ``x``**: 2 * 2**30": "the field ``x``: 2 * 2**30",
        "``*args`` and *b\n\nc*": "``*args`` and \\*b\n\nc*",
    }
    for given, expected in cases.items():
        assert docs._escaped(given) == expected, given
    types = {
        ":type a: dict[str, dict[str, array [n, ...]]] or None":
            ":type a: ``dict[str, dict[str, array [n, ...]]]`` or None",
        ":type b: (xmin, xmax[, zmin]) or 0.5": ":type b: (xmin, ``xmax[, zmin]``) or ``0.5``",
        ':type c: strings: ``"pad[12].z"``': ':type c: strings: ``"pad[12].z"``',
    }
    for given, expected in types.items():
        lines = [given]
        docs.literal_types(None, None, None, None, None, lines)
        assert lines == [expected]
    assert docs.left_over_markup("<p>a **b** and dict``[n]</p><pre>**c**</pre>") and not docs.left_over_markup(
        "<p>f(**parameters), <code>``x``</code> 2**30</p>")


def _public_docstrings():
    """``(name, docstring)`` of the packages of dyna_jax, of their public names and of the public members of their
    classes."""
    import dyna_jax
    yield "dyna_jax", dyna_jax.__doc__
    for info in pkgutil.iter_modules(dyna_jax.__path__, "dyna_jax."):
        if info.name.split(".")[1].startswith("_"):
            continue
        package = importlib.import_module(info.name)
        yield info.name, package.__doc__
        for name in getattr(package, "__all__", ()):
            given = getattr(package, name)
            yield f"{info.name}.{name}", given.__doc__ if inspect.ismodule(given) else inspect.getdoc(given)
            if inspect.ismodule(given) or inspect.isclass(given):
                for member, value in vars(given).items():
                    if not member.startswith("_") and (callable(value) or isinstance(value, property)):
                        yield f"{info.name}.{name}.{member}", inspect.getdoc(value)


def test_the_public_docstrings_name_no_note_once_rewritten():
    """`without_notes` on every docstring that the API pages show: no task, no name of a decision or of a plan, no
    work package, no code of the author that is not public. Over 300 docstrings."""
    spec = importlib.util.spec_from_file_location("public_text", ROOT / "docs/site/_ext/public_text.py")
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    internal = re.compile(INTERNAL.pattern.replace(r"|\bSacha\b", "") + r"|\bD-\d{3}\b|\bWP\d+|(?i:hytwin)")
    docstrings = [(name, text) for name, text in _public_docstrings() if isinstance(text, str)]
    assert len(docstrings) > 300, len(docstrings)
    found = [f"{name}: {match.group(0)!r}" for name, text in docstrings
             for match in [internal.search(rules.without_notes(text))] if match]
    assert not found, "\n".join(found)
