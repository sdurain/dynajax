"""The reference of the API, generated from the docstrings (``tools/api_reference.py``, task T13.5), and the rule
of the docstrings of REGLES §5 that a test keeps for the next tasks.

Oracles: the introspection of Python (``inspect``, ``vars``, ``ast``) on the real ``__all__``, not the generator, for
(b) to (e); for (a) the pages the generator writes are read back; (f) reads the docstrings and the anchors.

Rules of the tests, stated once:

* (c) a parameter of a public function or method is named in its docstring, as a whole word; ``self``, ``cls``,
  ``*args`` and ``**kwargs`` need no name. No other exception. (``tests/test_hover_docstrings.py``, task MD6, asks more:
  a ``Parameters`` section with exactly the arguments of the signature, in order.)
* (d) a public field of a public record (NamedTuple or dataclass) is named in the docstring of its class; a field
  whose name starts with ``_`` is private and not checked.
* (f) a backquoted name of a docstring that starts with ``dj.`` or with the name of a package of ``dj.__all__``
  followed by a dot resolves to a documented name; ``EXCEPTIONS`` lists those that do not, each with its reason.

The check of (f) found the names of the docstrings that the reference cannot link: see ``EXCEPTIONS``.
"""
import ast
import dataclasses
import importlib.util
import inspect
import re
import subprocess
import sys
import types
from pathlib import Path

import dyna_jax as dj

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ("tree_flatten", "tree_unflatten")
#: Backquoted names of the docstrings that (f) does not resolve, each with its reason (empty: all resolve).
EXCEPTIONS = {
    "linalg.STORE.max_count": "an attribute of the instance `linalg.STORE` (its budget, set by `STORE.configure`)",
    "linalg.STORE.max_bytes": "an attribute of the instance `linalg.STORE` (its budget, set by `STORE.configure`)",
    "linalg.backends.SMALL": "the size threshold of the solvers, a constant of `linalg.backends`, not in `__all__`",
    "model.contact.PENALTY": "a default constant of the module `model.contact`, not in `__all__`",
    "model.contact.LAGRANGE_PENALTY": "a default constant of the module `model.contact`, not in `__all__`",
    "reduction.reduced.FROZEN": "a constant of the module `reduction.reduced`, not in `__all__`",
    "reduction.reduced.IDENTITY": "a constant of the module `reduction.reduced`, not in `__all__`",
}


def _generator():
    spec = importlib.util.spec_from_file_location("api_reference", ROOT / "tools" / "api_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The packages of ``dj.__all__``: its other names (``dj.log``) are functions of the package itself, not pages.
PACKAGES = [p for p in dj.__all__ if isinstance(getattr(dj, p), types.ModuleType)]


def _public_objects():
    """Every public name of ``dyna_jax.__all__`` packages: (package, name, object)."""
    for package in PACKAGES:
        module = getattr(dj, package)
        for name in module.__all__:
            yield package, name, getattr(module, name)


def _public_members(cls):
    """The public methods, properties and class methods a class defines (the names of the protocol included)."""
    for name, value in vars(cls).items():
        if name.startswith("_") and name not in PROTOCOL:
            continue
        if isinstance(value, (property, classmethod, staticmethod)) or inspect.isfunction(value):
            yield name, value


def _callables():
    """Every public function, and method of a public class: (label, function)."""
    for package, name, obj in _public_objects():
        if inspect.isfunction(obj):
            yield f"{package}.{name}", obj
        elif inspect.isclass(obj):
            for member, value in _public_members(obj):
                func = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
                yield f"{package}.{name}.{member}", func


def _is_record(obj):
    return dataclasses.is_dataclass(obj) or (issubclass(obj, tuple) and hasattr(obj, "_fields"))


def test_the_generator_writes_every_page_and_an_anchor_for_every_name(tmp_path):
    pages = _generator().Reference(dj).build()
    assert set(pages) == {"index.md", *(f"{p}.md" for p in PACKAGES)}
    for name, text in pages.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    anchors = set()
    for name in pages:
        anchors |= set(re.findall(r'<a id="([^"]+)"></a>', (tmp_path / name).read_text(encoding="utf-8")))
    for package, name, obj in _public_objects():
        assert f"{package}.{name}" in anchors, f"no anchor for {package}.{name}"
        if inspect.isclass(obj):
            for member, _ in _public_members(obj):
                assert f"{package}.{name}.{member}" in anchors, f"no anchor for {package}.{name}.{member}"
        if isinstance(obj, types.ModuleType):
            for member in _generator()._public_names(obj):
                assert f"{package}.{name}.{member}" in anchors


def test_the_generator_does_not_import_pyvista(tmp_path):
    """`import dyna_jax` and the generator do not load pyvista (`tests/test_view.py`), checked in a subprocess."""
    code = ("import sys; sys.path[:0] = ['tools']; import api_reference;"
            "api_reference.main(['--out', sys.argv[1]]);"
            "assert 'pyvista' not in sys.modules, 'pyvista loaded by the generator'")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                            check=False)
    assert result.returncode == 0, result.stderr[-2000:]


def test_html_refuses_without_markdown_it_and_says_so(tmp_path):
    """Without markdown-it-py the option stops with a message: no silent fallback."""
    code = ("import sys; sys.modules['markdown_it'] = None; sys.path[:0] = ['tools'];"
            "import api_reference; api_reference.main(['--html', '--out', sys.argv[1]])")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                            check=False)
    assert result.returncode != 0
    assert "markdown-it-py" in result.stderr and "optional" in result.stderr


def test_every_public_function_method_and_property_has_a_docstring():
    missing = [label for label, func in _callables() if not inspect.getdoc(func)]
    for package, name, obj in _public_objects():
        if inspect.isclass(obj) and not inspect.getdoc(obj):
            missing.append(f"{package}.{name}")
    assert missing == []


def test_every_parameter_of_a_public_function_is_named_in_its_docstring():
    missing = []
    for label, func in _callables():
        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            continue
        doc = inspect.getdoc(func) or ""
        for parameter in signature.parameters.values():
            if parameter.name in ("self", "cls") or parameter.kind in (parameter.VAR_POSITIONAL,
                                                                       parameter.VAR_KEYWORD):
                continue
            if not re.search(rf"(?<!\w){re.escape(parameter.name)}(?!\w)", doc):
                missing.append(f"{label}({parameter.name})")
    assert missing == []


def test_every_public_field_of_a_public_record_is_named_in_its_class_docstring():
    missing = []
    for package, name, obj in _public_objects():
        if inspect.isclass(obj) and _is_record(obj):
            doc = inspect.getdoc(obj) or ""
            fields = obj._fields if hasattr(obj, "_fields") else [f.name for f in dataclasses.fields(obj)]
            for field_name in fields:
                if not field_name.startswith("_") and not re.search(rf"(?<!\w){field_name}(?!\w)", doc):
                    missing.append(f"{package}.{name}.{field_name}")
    assert missing == []


def test_every_public_constant_has_a_comment_above_its_assignment():
    """A constant of ``__all__`` (neither a function, a class nor a module) has a ``#:`` line right above a
    module-level assignment of its name in ``dyna_jax`` (a re-exported constant is defined elsewhere)."""
    missing = []
    for package, name, obj in _public_objects():
        if inspect.isfunction(obj) or inspect.isclass(obj) or isinstance(obj, types.ModuleType):
            continue
        found = False
        for path in (ROOT / "dyna_jax").rglob("*.py"):
            lines = path.read_text(encoding="utf-8").splitlines()
            for node in ast.parse("\n".join(lines)).body:
                if not isinstance(node, ast.Assign):
                    continue
                targets = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
                if name in targets and node.lineno >= 2 and lines[node.lineno - 2].lstrip().startswith("#:"):
                    found = True
        if not found:
            missing.append(f"{package}.{name}")
    assert missing == []


def _is_module_path(key):
    """True when the reference names a module of the code (``model.contact``), not a public name."""
    parts = key.split(".")
    path = ROOT / "dyna_jax" / "/".join(parts)
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file() or (
        len(parts) > 1 and (ROOT / "dyna_jax" / "/".join(parts[:-1]) / f"{parts[-1]}.py").is_file())


def _documented_references(anchors):
    """The backquoted references of the docstrings that start with ``dj.`` or with a package name and a dot, that do
    not name a private object (``_``) nor a module of the code: {reference: the public name whose docstring has it}."""
    prefixes = ("dj.", *(f"{p}." for p in PACKAGES))
    unresolved = {}
    for package, name, obj in _public_objects():
        texts = [inspect.getdoc(obj) or ""]
        if inspect.isclass(obj):
            texts += [inspect.getdoc(value) or "" for _, value in _public_members(obj)]
        for text in texts:
            for ref in re.findall(r"`([A-Za-z_][\w.]*)(?:\(\))?`", text):
                if not ref.startswith(prefixes) or any(part.startswith("_") for part in ref.split(".")):
                    continue
                key = ref[3:] if ref.startswith("dj.") else ref
                if key not in anchors and not _is_module_path(key):
                    unresolved.setdefault(ref, f"{package}.{name}")
    return unresolved


def test_the_references_of_the_docstrings_resolve_or_are_excepted():
    anchors = set(PACKAGES)
    for package, name, obj in _public_objects():
        anchors.add(f"{package}.{name}")
        if inspect.isclass(obj):
            anchors.update(f"{package}.{name}.{member}" for member, _ in _public_members(obj))
        if inspect.isclass(obj) and _is_record(obj):
            fields = obj._fields if hasattr(obj, "_fields") else [f.name for f in dataclasses.fields(obj)]
            anchors.update(f"{package}.{name}.{f}" for f in fields if not f.startswith("_"))
        if isinstance(obj, types.ModuleType):
            anchors.update(f"{package}.{name}.{member}" for member in _generator()._public_names(obj))
    unresolved = _documented_references(anchors)
    unexplained = {ref: where for ref, where in unresolved.items() if ref not in EXCEPTIONS}
    assert unexplained == {}, f"references that do not resolve, to fix or to except with a reason: {unexplained}"
