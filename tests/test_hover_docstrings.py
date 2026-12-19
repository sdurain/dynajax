"""The docstrings of the public API are short and made for the cursor on an argument (task MD6, decision
``docs/decisions/2026-12-16-hover-docstrings.md``): the numpydoc format of PyAnsys.

Rules of each public function or method (the callables of ``dj.<package>.__all__`` and the public methods of their
classes), stated once:

* a first line that summarises it, alone in its paragraph;
* when it takes arguments besides ``self`` and ``cls``, a ``Parameters`` section that names exactly the arguments of
  its signature, in its order (``a, b : type`` names two; ``*args`` and ``**kwargs`` with their stars);
* at most ``max(MAX_LINES, FIXED_LINES + PER_PARAMETER * n)`` lines for ``n`` arguments: the summary, the ``Returns``,
  ``Notes`` and ``Examples`` sections cost about 20 lines, each argument 3 (``LENGTHS`` lists the exceptions, each with
  its reason);
* the examples (``>>>`` lines) run, against the real signatures: a call of a public function or method is bound to
  its signature (a wrong keyword or a missing argument fails), and returns a stand-in, for no mesh or file is needed.

Oracle: ``inspect`` and ``ast`` on the real ``dj.__all__``, not the generator of the reference. The code is checked
unchanged by ``tools/code_unchanged.py`` (the last test).
"""
import ast
import builtins
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import types
import typing
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj

ROOT = Path(__file__).resolve().parents[1]
MAX_LINES = 30
FIXED_LINES = 20
PER_PARAMETER = 3
#: A docstring longer than its allowance, with its limit and its reason.
LENGTHS: dict[str, tuple[int, str]] = {}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_reference = _load("test_reference_docs")
CALLABLES = list(_reference._callables())
SELF = ("self", "cls")


def _parameters(func):
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    return [p for p in signature.parameters.values() if p.name not in SELF]


def _documented(doc):
    """The names of the ``Parameters`` section, in order (None without the section)."""
    lines = doc.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line == "Parameters" and re.fullmatch(r"-{3,}", lines[i + 1]):
            break
    else:
        return None
    names = []
    for line in lines[i + 2:]:
        if re.fullmatch(r"-{3,}", line) or (line and not line.startswith(" ") and re.fullmatch(r"[A-Z]\w+", line)):
            break
        if line and not line.startswith(" "):
            names += [n.strip() for n in line.split(" : ")[0].split(", ")]
    return names


def _limit(label, func):
    if label in LENGTHS:
        return LENGTHS[label][0]
    n = len(_parameters(func) or [])
    return max(MAX_LINES, FIXED_LINES + PER_PARAMETER * n)


@pytest.mark.parametrize("label,func", CALLABLES, ids=[c[0] for c in CALLABLES])
def test_the_docstring_has_a_summary_the_arguments_in_order_and_a_bounded_length(label, func):
    doc = inspect.getdoc(func) or ""
    lines = doc.splitlines()
    assert lines and lines[0].strip() and (len(lines) == 1 or not lines[1].strip()), "no summary line"
    assert len(lines[0]) <= 105, "the summary is one line"
    parameters = _parameters(func)
    if parameters:
        expected = [("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "") + p.name
                    for p in parameters]
        assert _documented(doc) == expected, "Parameters must name the signature's arguments, in order"
    assert len(lines) <= _limit(label, func), f"{len(lines)} lines: shorten it, or list it in LENGTHS with a reason"


def test_the_exceptions_to_the_length_are_real_and_needed():
    labels = {label: func for label, func in CALLABLES}
    for label, (limit, reason) in LENGTHS.items():
        assert label in labels and reason, label
        assert len(inspect.getdoc(labels[label]).splitlines()) > MAX_LINES, f"{label} no longer needs its exception"


# -- the examples ---------------------------------------------------------------------------------------------------
class _Stand:
    """What an example's call returns: anything can be read from it, called, indexed or iterated."""

    def __getattr__(self, name):
        return _Stand()

    def __call__(self, *args, **kwargs):
        return _Stand()

    def __getitem__(self, key):
        return _Stand()

    def __iter__(self):
        return iter([_Stand()])

    def __neg__(self):
        return self

    def __mul__(self, other):
        return self

    __rmul__ = __add__ = __radd__ = __sub__ = __truediv__ = __mul__


def _bound(func, owner=None):
    """``func`` as an example sees it: the call is bound to the real signature, then answered by a stand-in."""
    signature = inspect.signature(func)

    def call(*args, **kwargs):
        signature.bind(*([owner] if owner is not None else []), *args, **kwargs)
        return _Stand()

    return call


class _Proxy:
    """A public object of ``dyna_jax`` seen by an example: its functions and methods are bound, its modules go on."""

    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        value = getattr(self._obj, name)
        if isinstance(value, types.ModuleType) or inspect.isclass(value):
            return _Proxy(value)
        if inspect.isfunction(value) or inspect.ismethod(value):
            return _bound(value)
        return value

    def __call__(self, *args, **kwargs):
        if inspect.isclass(self._obj):
            try:
                signature = inspect.signature(self._obj)
            except (TypeError, ValueError):
                return _Stand()
            signature.bind(*args, **kwargs)                  # a constructor is bound to its own signature too
        return _Stand()


class _Method(ast.NodeTransformer):
    """``receiver.name(args)`` of an example becomes ``__method__(args)``: the call is bound to the signature of
    the method under test, whatever the receiver is."""

    def __init__(self, name):
        self.name = name

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == self.name:
            node.func = ast.Name(id="__method__", ctx=ast.Load())
        return node


class _Recorder:
    """``setup`` of the examples: a `Setup` whose declarations are bound to the real signatures."""

    def __getattr__(self, name):
        member = getattr(dj.model.Setup, name)
        return _bound(member, _Stand()) if inspect.isfunction(member) else _Stand()


class _Names(dict):
    """The names of an example: ``dj``, NumPy, the public functions, ``setup``; anything else is a stand-in."""

    def __missing__(self, key):
        if hasattr(builtins, key):
            return getattr(builtins, key)
        return _Stand()


def _examples(doc):
    """The ``>>>`` statements of the docstring (continued by ``...``) as source texts."""
    sources, current = [], None
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.startswith(">>> "):
            current = [stripped[4:]]
            sources.append(current)
        elif stripped.startswith("... ") and current is not None:
            current.append(stripped[4:])
        else:
            current = None
    return ["\n".join(s) for s in sources]


EXAMPLES = [(label, func) for label, func in CALLABLES if _examples(inspect.getdoc(func) or "")]


@pytest.mark.parametrize("label,func", EXAMPLES, ids=[c[0] for c in EXAMPLES])
def test_the_examples_run_against_the_real_signatures(label, func):
    names = _Names(dj=_Proxy(dj), np=np, jnp=jnp, setup=_Recorder())
    for package in _reference.PACKAGES:
        for public in getattr(dj, package).__all__:
            obj = getattr(getattr(dj, package), public)
            names.setdefault(public, _Proxy(obj) if inspect.isclass(obj) else _bound(obj) if inspect.isfunction(obj)
                             else obj)
    if "." in getattr(func, "__qualname__", ""):                 # a method: its calls are bound to its signature
        names["__method__"] = _bound(func, owner=_Stand())
    for source in _examples(inspect.getdoc(func)):
        tree = ast.parse(source)
        if "__method__" in names:
            tree = ast.fix_missing_locations(_Method(func.__name__).visit(tree))
        exec(compile(tree, f"<example of {label}>", "exec"), names, names)


def test_the_reference_renders_the_numpydoc_sections_as_lists_and_a_code_block():
    """``tools/api_reference.py``: a ``Parameters`` entry is a list item with its text under it, ``Examples`` a Python
    block, and a link still resolves (checked on a small docstring and on the real page of ``analysis``)."""
    generator = _reference._generator()
    text = generator._convert("Do it.\n\nParameters\n----------\nx : float\n    The value.\n\nExamples\n--------\n"
                              ">>> f(1)\n", generator.Linker())
    assert "**Parameters**" in text and "- **x** (float)\n  The value." in text
    assert "```python\nf(1)\n```" in text
    stars = generator._convert("Do it.\n\nParameters\n----------\n**options : float\n"
                               "    See ``docs/guide/setup.md#setupmaterial``.\n", generator.Linker())
    assert "- **\\*\\*options** (float)" in stars
    assert "[docs/guide/setup.md#setupmaterial](../guide/setup.md#setupmaterial)" in stars
    page = generator.Reference(dj).build()["analysis.md"]
    assert "- **structure**" in page and "```python" in page and "----------" not in page


def test_the_code_is_what_main_has_without_docstrings_and_annotations():
    """``tools/code_unchanged.py``: the syntax trees at HEAD and at the merge base with main are the same.

    The one-off gate of the task MD6 (a later branch changes code on purpose): it runs only with
    ``DYNA_JAX_CODE_UNCHANGED=1``, which the check of MD6 sets by hand; the script stays in ``tools/``."""
    if not os.environ.get("DYNA_JAX_CODE_UNCHANGED"):
        pytest.skip("a gate of the task MD6 only: set DYNA_JAX_CODE_UNCHANGED=1")
    if subprocess.run(["git", "rev-parse", "--verify", "main"], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("no main branch to compare with")
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import code_unchanged
        assert code_unchanged.differing() == []
    finally:
        sys.path.remove(str(ROOT / "tools"))


# -- the paragraphs and the annotations -----------------------------------------------------------------------------
WIDTH = 120
_ITEM = re.compile(r"(- |\* |\d+\. |>>> |\.\.\. )")
_ENTRY = re.compile(r"[\w*,\s]+ : ")


def _indent(line):
    return len(line) - len(line.lstrip())


def _is_rule(line):
    text = line.strip()
    return len(text) >= 3 and set(text) <= set("-=")


def _literal_lines(lines):
    """The lines of a docstring that are not prose: a block after ``::``, the ``Examples`` section."""
    code, in_examples = set(), False
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and line.strip() and _is_rule(lines[i + 1]) and not _is_rule(line):
            in_examples = line.strip() == "Examples"
        if in_examples:
            code.add(i)
        if line.rstrip().endswith("::"):
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or _indent(lines[j]) > _indent(line)):
                code.add(j)
                j += 1
    return code


def _orphans(doc):
    """The lines of a paragraph of ``doc`` whose first word would have fitted at the end of the line before."""
    lines, code, found = doc.split("\n"), None, []
    code = _literal_lines(lines)
    for i in range(1, len(lines)):
        before, line = lines[i - 1], lines[i]
        if i in code or i - 1 in code or not before.strip() or not line.strip():
            continue
        text = line.strip()
        if _ITEM.match(text) or _ITEM.match(before.strip()) and before.strip().startswith((">>>", "...")):
            continue
        if _is_rule(text) or _is_rule(before) or (i + 1 < len(lines) and _is_rule(lines[i + 1])):
            continue
        if _indent(line) != _indent(before) + (2 if before.lstrip().startswith(("- ", "* ")) else 0):
            continue
        if _ENTRY.match(text) and _ENTRY.match(before.strip()):
            continue
        if len(before.rstrip()) + 1 + len(text.split()[0]) <= WIDTH:
            found.append(f"{i + 1}: {text[:40]}")
    return found


@pytest.mark.parametrize("label,func", CALLABLES, ids=[c[0] for c in CALLABLES])
def test_no_line_of_a_paragraph_starts_with_a_word_that_fitted_on_the_line_before(label, func):
    """The paragraphs are filled to 120 columns: a word left alone at the start of a line (what the hover shows as a
    ragged edge) fails. Measured: 0 lines over the 213 public functions after the task MD6 refilled 100 paragraphs."""
    assert _orphans(func.__doc__ or "") == []


#: The annotations that name an internal type are imported only under ``TYPE_CHECKING`` (a runtime import would
#: close a cycle between packages, or load matplotlib at ``import dyna_jax``): ``typing.get_type_hints`` cannot
#: resolve them. Everything else is imported at run time.
INTERNAL_NAMES = {"SecondOrderSystem", "Mesh", "DeckData", "SparseMatrix", "TransientState", "ProductTree",
                  "matplotlib", "IPython"}         # IPython: the Image of view.film(path=None), imported in it (T02.14)


@pytest.mark.parametrize("label,func", CALLABLES, ids=[c[0] for c in CALLABLES])
def test_the_annotations_resolve_but_the_internal_names(label, func):
    """``typing.get_type_hints`` passes on every public function, except for the names of INTERNAL_NAMES."""
    try:
        typing.get_type_hints(func)
    except NameError as error:
        assert re.search(r"'(\w+)'", str(error)).group(1) in INTERNAL_NAMES, str(error)
